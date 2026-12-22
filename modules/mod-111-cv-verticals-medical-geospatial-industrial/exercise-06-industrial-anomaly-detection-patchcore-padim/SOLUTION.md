# Exercise 06 — Industrial Anomaly Detection: PatchCore / PaDiM / Reverse Distillation

Module: `mod-111-cv-verticals-medical-geospatial-industrial`
Type: implementation walkthrough (data loader + three anomaly
detectors + evaluation harness + grading rubric)

---

## 1. Solution overview

The deliverable is a **reproducible industrial-anomaly-detection
walkthrough** on the **MVTec AD** benchmark that trains three
distinct families of detector on the same data:

- **PaDiM** — per-patch Gaussian density from pretrained
  features (2020),
- **PatchCore** — memory bank of coreset-sampled patch features
  with nearest-neighbour anomaly scoring (2022),
- **Reverse Distillation** — a student–teacher setup trained so
  the student reconstructs *only* nominal features, and anomaly
  is distillation error (CVPR 2022).

All three are run through the official **Anomalib** library
(Intel), which pins their reference implementations and provides
the shared training loop, data module, and metric suite.

The walkthrough's job is to **ground the industrial-anomaly
vocabulary** — image-level vs pixel-level AUROC, PRO, nominal-only
training, coreset sampling — and to produce a side-by-side
`results/anomaly_summary.json` that an industrial QA team could
treat as the release-time comparison.

Output artifacts (all in-repo):

- `src/data/mvtec_ad.py` — Anomalib `Folder` / `MVTec` data module
  configured for the standard category + split layout.
- `src/engine/run_detector.py` — thin driver over
  `anomalib.engine.Engine` that trains each detector with pinned
  hyper-parameters and writes its results in a canonical layout.
- `src/eval/anomaly_eval.py` — reporter that collates image-level
  AUROC, pixel-level AUROC, PRO, and inference latency.
- `configs/mvtec_bottle.yaml` — frozen config for the headline
  walkthrough (MVTec AD "bottle" category) + the full-dataset
  variant for the generalisation line.
- `README.md` — how to run it end-to-end.

---

## 2. Worked implementation

### 2.1 Dataset and scope

**MVTec AD** is the de-facto public benchmark for
industrial-anomaly detection. It contains 5354 high-resolution
images across 15 object and texture categories; each category
has a *nominal-only* training set and a test set containing
both nominal images and multiple defect types, with per-pixel
ground-truth segmentations for the defects.

Reference: Bergmann, P. et al. *MVTec AD — A Comprehensive
Real-World Dataset for Unsupervised Anomaly Detection.* CVPR
2019 / IJCV 2021.
<https://www.mvtec.com/company/research/datasets/mvtec-ad>.
Dataset homepage: <https://www.mvtec.com/company/research/datasets/mvtec-ad>.

The walkthrough uses the **"bottle" category** as the headline
walkthrough (it converges fastest), with a generalisation line
requiring the author to run all 15 categories and report a
per-category table.

MVTec AD is **nominal-only training**: the training split
contains no defective images. A detector that uses defective
images in training has mis-read the benchmark and the comparison
is invalid.

### 2.2 Primary references

Three original papers + one maintained library:

- **PaDiM.** Defard, T. et al. *PaDiM: a Patch Distribution
  Modeling Framework for Anomaly Detection and Localization.*
  ICPR 2020 Workshop.
  <https://arxiv.org/abs/2011.08785>.
- **PatchCore.** Roth, K. et al. *Towards Total Recall in
  Industrial Anomaly Detection.* CVPR 2022.
  <https://arxiv.org/abs/2106.08265>. Reference implementation
  by the authors:
  <https://github.com/amazon-science/patchcore-inspection>.
- **Reverse Distillation.** Deng, H. and Li, X. *Anomaly
  Detection via Reverse Distillation from One-Class Embedding.*
  CVPR 2022. <https://arxiv.org/abs/2201.10703>.
- **Anomalib.** Akçay, S. et al. *Anomalib: A Deep Learning
  Library for Anomaly Detection.* ICIP 2022.
  <https://arxiv.org/abs/2202.08341>. Source + docs:
  <https://github.com/open-edge-platform/anomalib>, formerly
  under `openvinotoolkit/anomalib`. Anomalib ships Intel's
  reference implementations of all three detectors.

### 2.3 Vocabulary

Terms used throughout:

- **Nominal-only training.** The training split contains only
  *good* samples. All defective supervision happens via anomaly
  *score*, not via class labels at train time.
- **Image-level AUROC.** Area under the ROC of per-image anomaly
  scores. Primary MVTec AD headline metric.
- **Pixel-level AUROC.** Area under the per-pixel ROC against
  the pixel ground-truth segmentations. Captures localisation.
- **PRO — Per-Region Overlap.** Average overlap of predicted
  anomaly maps with each connected anomalous region in the
  ground truth, integrated over the FPR axis. Introduced in
  Bergmann et al. (2020) specifically because pixel AUROC is
  dominated by the background class on MVTec AD.
- **Coreset.** A subsample of the full feature bank chosen so
  that the coverage of the feature space is approximately
  preserved. PatchCore uses greedy coreset sampling to shrink
  the memory bank by ~100× with ~0.1 AUROC regression.

### 2.4 Data module (`mvtec_ad.py`)

```python
# src/data/mvtec_ad.py
"""
MVTec AD data module.

Rationale: Anomalib already ships an MVTec data module
(`anomalib.data.MVTec`). This file is a thin wrapper that pins
category, image size, and center-crop behaviour, and documents
the shape conventions downstream metrics assume.
"""

from anomalib.data import MVTec


def build_datamodule(root: str, category: str,
                     image_size: int = 256,
                     center_crop: int = 224,
                     num_workers: int = 4,
                     seed: int = 42):
    return MVTec(
        root=root,
        category=category,
        image_size=(image_size, image_size),
        center_crop=(center_crop, center_crop),
        train_batch_size=32,
        eval_batch_size=32,
        num_workers=num_workers,
        seed=seed,
    )
```

Conventions:

1. **Image size and crop are fixed at the config level.**
   Changing the input size changes PaDiM's and PatchCore's
   feature statistics; the per-category numbers reported in the
   original papers are at specific sizes (typically 224 after a
   256-shortest-side resize + centre crop). The walkthrough
   matches the Anomalib defaults so numbers are comparable to
   the maintained benchmarks.
2. **Nominal-only training is the data module's job.**
   `anomalib.data.MVTec` enforces that the training split
   contains only good samples; this is non-negotiable and the
   wrapper does not override it.

### 2.5 Driver (`run_detector.py`)

```python
# src/engine/run_detector.py
"""
Train / evaluate one of {padim, patchcore, reverse_distillation}
on one MVTec AD category and dump a canonical result JSON.
"""

import json
from pathlib import Path

from anomalib.engine import Engine
from anomalib.models import Padim, Patchcore, ReverseDistillation


MODELS = {
    "padim": lambda: Padim(
        backbone="resnet18",
        layers=["layer1", "layer2", "layer3"],
        pre_trained=True,
    ),
    "patchcore": lambda: Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        coreset_sampling_ratio=0.10,
        num_neighbors=9,
        pre_trained=True,
    ),
    "reverse_distillation": lambda: ReverseDistillation(
        backbone="wide_resnet50_2",
        layers=["layer1", "layer2", "layer3"],
        pre_trained=True,
    ),
}


def run(name: str, datamodule, out_dir: Path):
    model = MODELS[name]()
    engine = Engine(
        default_root_dir=str(out_dir),
        max_epochs=1 if name in ("padim", "patchcore") else 200,
        accelerator="auto",
    )
    engine.fit(model=model, datamodule=datamodule)
    metrics = engine.test(model=model, datamodule=datamodule)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
```

Rules the driver commits to:

- **Backbones are pinned to the paper defaults.** PaDiM is
  reported on ResNet-18 in its original work; PatchCore and
  Reverse Distillation on WideResNet-50. Mixing backbones across
  the comparison without an ablation is a protocol error.
- **`max_epochs=1` for PaDiM and PatchCore.** Both are "fit"
  methods — they extract and aggregate features in a single pass
  over the training data; they are not iterative optimisation.
  Setting `max_epochs > 1` repeats the feature extraction and
  wastes time without changing the result.
- **Coreset sampling ratio pinned at 10%.** PatchCore's original
  paper reports 1%–25% ratios; 10% is the Anomalib default and
  is a defensible middle. The rubric's ablation line requires
  the author to also report 1% to document the memory trade.

### 2.6 Evaluation (`anomaly_eval.py`)

```python
# src/eval/anomaly_eval.py
import json
from pathlib import Path


def collate(run_dirs: dict[str, Path], out_path: Path,
            categories: list[str]):
    """run_dirs: {detector_name -> run root}; writes anomaly_summary.json."""
    rows = []
    for det, root in run_dirs.items():
        for category in categories:
            metrics_path = root / category / "metrics.json"
            m = json.loads(metrics_path.read_text())
            rows.append({
                "detector": det,
                "category": category,
                "image_auroc": m["image_AUROC"],
                "pixel_auroc": m["pixel_AUROC"],
                "pro": m["AUPRO"],
                "latency_ms": m.get("inference_latency_ms"),
            })
    out = {"rows": rows, "num_categories": len(categories)}
    out_path.write_text(json.dumps(out, indent=2))
    return out
```

Reporting rules:

- **Report image AUROC, pixel AUROC, and PRO together.** A
  detector may lead on image AUROC and trail on PRO (it
  localises poorly) or vice versa; reporting all three is the
  MVTec AD convention.
- **Report per-category.** MVTec AD aggregates are means over 15
  categories, each of which is a different task. A method that
  wins on average but fails on one category is a known MVTec AD
  pattern; the per-category table is what catches it.
- **Report inference latency alongside the quality numbers.**
  PaDiM and PatchCore have fundamentally different inference
  costs (dense feature extraction + Mahalanobis vs. nearest
  neighbour in a memory bank); the comparison is incomplete
  without latency.

### 2.7 Config (`configs/mvtec_bottle.yaml`)

```yaml
dataset:
  name: mvtec_ad
  root: data/MVTec_AD
  category: bottle                    # headline category
  image_size: 256
  center_crop: 224
  num_workers: 4
  seed: 42

detectors:
  - padim
  - patchcore
  - reverse_distillation

padim:
  backbone: resnet18
  layers: [layer1, layer2, layer3]
  pre_trained: true

patchcore:
  backbone: wide_resnet50_2
  layers: [layer2, layer3]
  coreset_sampling_ratio: 0.10
  num_neighbors: 9
  pre_trained: true

reverse_distillation:
  backbone: wide_resnet50_2
  layers: [layer1, layer2, layer3]
  max_epochs: 200
  pre_trained: true

eval:
  metrics: [image_AUROC, pixel_AUROC, AUPRO, inference_latency_ms]
  gate:
    image_auroc_floor: 0.98           # typical for bottle on all three
    pixel_auroc_floor: 0.97

generalisation:
  run_all_categories: true
  categories: [bottle, cable, capsule, carpet, grid, hazelnut,
               leather, metal_nut, pill, screw, tile,
               toothbrush, transistor, wood, zipper]
  report_mean_and_per_category: true
```

### 2.8 When each detector wins

A line the walkthrough makes explicit:

- **PaDiM** is the cheapest to deploy: single Gaussian per
  patch location, exact-form anomaly score. Weakest on
  texture categories where the per-location Gaussian is a poor
  model. First choice for tightly compute-constrained lines.
- **PatchCore** is the strongest average detector on MVTec AD at
  publication time, at the cost of a memory bank. First choice
  when inference-time memory is not tight.
- **Reverse Distillation** trades compute at training time for
  no memory bank at inference; it wins on some cable-like
  categories where PatchCore's locality assumption is weak.

Pretending there is a single "best" detector across all 15
categories is a common mis-reading of the leaderboard; the
rubric penalises it.

### 2.9 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Measure 2.1 / 2.3** — identify + evaluate performance metrics | Image AUROC, pixel AUROC, PRO per category via Anomalib metrics |
| NIST AI RMF **Measure 2.5** — robustness and shift | Generalisation line requires per-category results, so hidden category-level regressions are caught |
| NIST AI RMF **Govern 1.4** — accountability | Config pinned by hash; Anomalib + detector version recorded in `anomaly_summary.json` |
| OWASP ML Top 10 **ML06** — model and data provenance | MVTec AD license and version recorded; pretrained backbones referenced by weights hash |
| OWASP ML Top 10 **ML08** — model skewing | Nominal-only training is enforced by the data module; defective supervision at train time is caught as a protocol error |
| MITRE ATLAS — technique: *Erode ML Model Integrity* | Per-category floors prevent silent regressions in a single category from being hidden by a strong average |

---

## 3. Validation steps

1. **Install smoke test.** `python -c "import anomalib; print(anomalib.__version__)"`
   prints a pinned Anomalib version. A missing Anomalib is a
   hard stop — do not substitute hand-rolled reference
   implementations.
2. **Nominal-only training check.** `anomalib.data.MVTec`
   partitions the dataset; a CI check verifies that the
   training set contains zero defective images (the ground-
   truth masks for every training image must be absent / all-
   zero).
3. **PaDiM / PatchCore single-pass check.** The engine logs
   should show a single "training epoch" for PaDiM and
   PatchCore; multi-epoch logs indicate a configuration bug.
4. **Coreset shrink check.** PatchCore's memory bank size
   after coreset sampling must be approximately
   `0.10 × feature_count`. A near-identical size pre- and
   post-coreset indicates the coreset step was skipped.
5. **Backbone hash check.** Pretrained ResNet-18 and
   WideResNet-50 weight hashes are logged; a mismatch
   (e.g., different `torchvision` default) invalidates the
   comparison to published numbers.
6. **Per-category completeness.** `anomaly_summary.json` contains
   one row per `(detector, category)`. A missing category is
   caught by a CI check against the expected 45 rows
   (3 detectors × 15 categories).
7. **Latency measurement is isolated.** Inference latency is
   measured after warm-up with `torch.cuda.synchronize()` /
   CPU equivalent and is reported alongside the hardware label.
   A latency number without a hardware tag is incomplete.
8. **Reporting dump.** Final step writes `results/anomaly_summary.json`
   with the per-category table, the config hash, the Anomalib
   version, and the backbone weight hashes.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Three detectors reported** on the same data module and splits | one | two | three | three + ablation on at least one detector (coreset ratio or RD layer stack) |
| **Nominal-only training honoured** — defective images never used at fit time | violated | partial | honoured | honoured + CI check |
| **Metrics correct** — image AUROC + pixel AUROC + PRO | one | two | all three | all three + inference latency + hardware tag |
| **Per-category reporting** — all 15 MVTec AD categories reported | one | partial | all 15 for one detector | all 15 for all three + mean + per-category gate |
| **Backbones pinned to paper defaults** — ResNet-18 for PaDiM, WideResNet-50 for PatchCore / RD | wrong | one right | two right | all three + backbone weight hash logged |
| **Anomalib used as published** — no hand-rolled reference re-implementation | hand-rolled | mixed | Anomalib throughout | Anomalib throughout + version pinned in result JSON |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Using defective images during training.
- Reporting mean AUROC without per-category breakdown.
- Hand-rolling a "PatchCore-like" detector whose memory bank is
  the full feature set (coreset step skipped) while labelling
  it PatchCore.
- Running the three detectors with different input sizes or
  different backbones without declaring the ablation.
- Omitting inference latency from a report titled
  "industrial anomaly detection" — industrial deployment is
  latency-sensitive.

---

## 5. Common mistakes

1. **Supervised anomaly detection.** The temptation is to add
   defective images to training and treat anomaly detection as
   binary classification. That works, but it is a different
   task with a different data regime (defective supervision)
   and the MVTec AD numbers are not comparable.
2. **PaDiM at `max_epochs=100`.** PaDiM fits a Gaussian per
   patch location in a single pass; running 100 "epochs" refits
   the same Gaussian 100 times. Same result, 100× the compute.
3. **Mean-AUROC reporting only.** A method can win the mean and
   lose on one critical category. Per-category reporting is
   non-negotiable.
4. **Pixel AUROC without PRO.** Pixel AUROC is dominated by
   background pixels on MVTec AD (small defect regions on large
   images). PRO was designed to counter this; MVTec-aligned
   reports include it.
5. **Backbone drift.** Swapping ResNet-18 for ResNet-50 in PaDiM
   changes the feature statistics and the per-category number.
   Backbones must match the paper defaults for the comparison
   to be meaningful.
6. **PatchCore with no coreset.** A "PatchCore" whose memory
   bank is the full feature set is just dense nearest-neighbour;
   it loses PatchCore's main contribution (sublinear memory).
7. **Ignoring inference latency.** Industrial deployment is
   latency-bounded (production-line throughput). A detector
   that has 0.5 AUROC advantage but 10× the latency is not
   automatically preferred.
8. **Hand-rolling reference implementations.** Anomalib exists
   precisely to pin Intel's reference implementations of PaDiM,
   PatchCore, and Reverse Distillation. A hand-rolled
   implementation that reports slightly different numbers is
   not more "educational" — it is unmaintainable and
   non-comparable.

---

## 6. References

Models (original papers):

- Defard, T. et al. *PaDiM: a Patch Distribution Modeling
  Framework for Anomaly Detection and Localization.* ICPR 2020
  Workshop. <https://arxiv.org/abs/2011.08785>.
- Roth, K. et al. *Towards Total Recall in Industrial Anomaly
  Detection.* CVPR 2022. <https://arxiv.org/abs/2106.08265>.
  Reference code:
  <https://github.com/amazon-science/patchcore-inspection>.
- Deng, H. and Li, X. *Anomaly Detection via Reverse Distillation
  from One-Class Embedding.* CVPR 2022.
  <https://arxiv.org/abs/2201.10703>.

Library (official project):

- Akçay, S. et al. *Anomalib: A Deep Learning Library for
  Anomaly Detection.* ICIP 2022.
  <https://arxiv.org/abs/2202.08341>. Code and docs:
  <https://github.com/open-edge-platform/anomalib>.

Dataset:

- Bergmann, P. et al. *MVTec AD — A Comprehensive Real-World
  Dataset for Unsupervised Anomaly Detection.* CVPR 2019 / IJCV
  2021.
  <https://www.mvtec.com/company/research/datasets/mvtec-ad>.
- Bergmann, P. et al. *Uninformed Students: Student–Teacher
  Anomaly Detection with Discriminative Latent Embeddings.*
  CVPR 2020. PRO metric introduced here.
  <https://arxiv.org/abs/1911.02357>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.
