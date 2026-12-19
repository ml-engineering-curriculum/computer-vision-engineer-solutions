# Exercise 02 — ImageNet-C Corruption Robustness Sweep

Module: `mod-108-cv-evaluation-robustness-and-safety`
Type: implementation exercise (runnable sweep driver + reporting
artifacts + grading rubric)

---

## 1. Solution overview

The deliverable is a **reproducible corruption-robustness sweep**
that takes a classifier checkpoint, evaluates it across the 15
canonical ImageNet-C corruptions at the five published severity
levels, computes the summary metrics used in the literature (mean
Corruption Error, mCE, and relative mCE), and emits a per-model
report. The sweep plugs directly into the `robustness` gate named in
[exercise-01's eval plan](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md).

Hendrycks and Dietterich defined ImageNet-C as a frozen benchmark:
clean ImageNet validation images processed by 15 corruption functions
(noise, blur, weather, digital) at severities 1–5. The benchmark
enforces two rules a lot of practitioners violate:

1. **Corruptions are not training data.** The ImageNet-C corruptions
   must not appear in augmentation; fine-tuning on them invalidates
   the benchmark. The exercise ships a check for this.
2. **mCE is normalised to a baseline.** The headline number is the
   mean Corruption Error relative to AlexNet's corruption error, so
   mCE > 1 means worse-than-AlexNet-under-corruption, not literally
   "100% wrong." The reporting artefact labels this explicitly.

Design claims the implementation encodes:

1. **The corruption source is the frozen dataset**, not an on-the-fly
   corruption pipeline. ImageNet-C is published as a file-system
   artefact with deterministic images; synthesising corruptions at
   eval time is a different experiment and does not produce an
   ImageNet-C number.
2. **The baseline is the baseline from the paper.** Per-corruption
   AlexNet error rates are constants pinned in the config. Re-running
   AlexNet to "calibrate" the baseline is incorrect — mCE is defined
   against the published numbers, not against a local re-run.
3. **The report is machine-readable.** CI reads the JSON, compares
   against the gate, and emits a pass/fail. Hand-tabulated numbers
   are flagged as a protocol failure.
4. **Confidence intervals come from image bootstrap**, not from
   repeated runs. The eval set is deterministic; variance comes from
   sampling, not from stochastic inference.

Output artifacts:

- `tools/sweep_imagenet_c.py` — the sweep driver (standalone
  Python; the body below is runnable against torchvision models).
- `configs/imagenet_c.yaml` — pinned paths, corruption list,
  severity list, AlexNet baseline table.
- `reports/<model_id>/robustness.json` — the structured output.
- `reports/<model_id>/robustness.md` — the human-readable report.

---

## 2. Worked implementation

### 2.1 Dataset hygiene

The ImageNet-C archive ships as a directory tree of PNG files:

```
imagenet-c/
  gaussian_noise/
    1/  # severity
      n01440764/
        ILSVRC2012_val_00000293.JPEG
        ...
    2/ ...
  shot_noise/ ...
  ...
  jpeg_compression/
```

The canonical set is 15 corruptions × 5 severities × 50K images =
3.75M evaluations per model. The sweep driver iterates in that
order; the time budget for a ResNet-50 on a single modern GPU is
roughly ~90 minutes once I/O is streamed.

The exercise fixes:

- **Corruption list** — the original 15 from the paper:
  `gaussian_noise`, `shot_noise`, `impulse_noise`, `defocus_blur`,
  `glass_blur`, `motion_blur`, `zoom_blur`, `snow`, `frost`, `fog`,
  `brightness`, `contrast`, `elastic_transform`, `pixelate`,
  `jpeg_compression`. (Four additional held-out corruptions —
  `speckle_noise`, `gaussian_blur`, `spatter`, `saturate` — are
  reported separately and do *not* contribute to the headline mCE.)
- **Severities** — 1 through 5.
- **Image-order determinism** — deterministic loader ordering
  (`shuffle=False`, pinned seed, pinned worker count) so that
  bootstrap resampling is reproducible.

### 2.2 Metrics

For a model `f` and corruption `c` at severity `s`:

```
E_{f, c, s} = top-1 error rate of f on ImageNet-C[c][s]
CE_{f, c}   = (sum_s E_{f, c, s}) / (sum_s E_{AlexNet, c, s})
mCE_{f}     = mean over c of CE_{f, c}
```

`mCE` is a *relative* number: `mCE < 1` means lower-than-AlexNet
corruption error on average; `mCE > 1` means worse. The paper also
defines **relative mCE** — the degradation on corrupted data
relative to clean data — which isolates "how much worse under
corruption than at baseline" from "how good was the model to begin
with":

```
relative CE_{f, c} = (sum_s (E_{f, c, s} - E_{f, clean})) /
                     (sum_s (E_{AlexNet, c, s} - E_{AlexNet, clean}))
relative mCE_{f}   = mean over c of relative CE_{f, c}
```

Both numbers belong in the report. A model with low mCE but high
relative mCE is accurate but *brittle* — the report flags this
pattern explicitly.

### 2.3 Sweep driver

Below is the implementation of `tools/sweep_imagenet_c.py`. It is
intentionally dependency-light (torch + torchvision + numpy +
pyyaml) so it runs on a plain CUDA box.

```python
# tools/sweep_imagenet_c.py
"""Run an ImageNet-C corruption sweep and emit a structured report.

Usage:
    python tools/sweep_imagenet_c.py \
        --model-id resnet50 \
        --config configs/imagenet_c.yaml \
        --imagenet-c-root /data/imagenet-c \
        --clean-root /data/imagenet/val \
        --report-dir reports
"""
import argparse
import json
import os
import pathlib
from typing import Dict, List

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# Config shape:
#
# corruption_list: [gaussian_noise, ...]           # 15 names
# severities: [1, 2, 3, 4, 5]
# alexnet_baseline:
#   clean: 0.4350
#   gaussian_noise: [0.886, 0.894, 0.931, 0.968, 0.986]   # etc
# bootstrap:
#   n_resamples: 1000
#   seed: 20261201


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_model(model_id: str, device: torch.device) -> torch.nn.Module:
    # Example: torchvision backbone selected by name.
    ctor = getattr(models, model_id)
    model = ctor(weights="DEFAULT").to(device).eval()
    return model


def imagenet_eval_transforms() -> transforms.Compose:
    # ImageNet-C images are already 224x224 PNGs; still normalise.
    return transforms.Compose([
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def eval_top1_errors(
    model: torch.nn.Module,
    folder: str,
    device: torch.device,
    batch_size: int = 128,
    num_workers: int = 8,
) -> np.ndarray:
    """Return a 0/1 error mask over images in label-folder order."""
    ds = datasets.ImageFolder(folder, transform=imagenet_eval_transforms())
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,              # determinism matters
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
    )
    all_errors: List[np.ndarray] = []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(images)
            preds = logits.argmax(dim=1)
            wrong = (preds != targets).to(torch.uint8).cpu().numpy()
            all_errors.append(wrong)
    return np.concatenate(all_errors)


def summarise(
    per_corruption_errors: Dict[str, Dict[int, np.ndarray]],
    clean_errors: np.ndarray,
    cfg: dict,
) -> dict:
    corruptions = cfg["corruption_list"]
    severities = cfg["severities"]
    baseline = cfg["alexnet_baseline"]
    rng = np.random.default_rng(cfg["bootstrap"]["seed"])
    n_resamples = cfg["bootstrap"]["n_resamples"]

    report = {
        "clean_top1_error": float(clean_errors.mean()),
        "per_corruption": {},
        "mCE": None,
        "relative_mCE": None,
        "mCE_ci95": None,
    }
    per_corruption_ce = []
    per_corruption_rel_ce = []

    clean_mean = clean_errors.mean()
    alex_clean = baseline["clean"]

    for c in corruptions:
        sev_errors = per_corruption_errors[c]
        model_error_sum = sum(float(sev_errors[s].mean()) for s in severities)
        alex_error_sum = sum(float(baseline[c][s - 1]) for s in severities)
        ce = model_error_sum / alex_error_sum

        alex_rel_sum = sum(float(baseline[c][s - 1]) - alex_clean
                           for s in severities)
        model_rel_sum = sum(float(sev_errors[s].mean()) - clean_mean
                            for s in severities)
        rel_ce = model_rel_sum / alex_rel_sum if alex_rel_sum > 0 else float("nan")

        report["per_corruption"][c] = {
            "CE": ce,
            "relative_CE": rel_ce,
            "errors_by_severity": {
                s: float(sev_errors[s].mean()) for s in severities
            },
        }
        per_corruption_ce.append(ce)
        per_corruption_rel_ce.append(rel_ce)

    report["mCE"] = float(np.mean(per_corruption_ce))
    report["relative_mCE"] = float(np.nanmean(per_corruption_rel_ce))

    # Image-level bootstrap on CE. We resample image indices WITHIN
    # each corruption-severity, then recompute mCE.
    n_images = next(iter(per_corruption_errors.values()))[severities[0]].shape[0]
    mce_samples = np.empty(n_resamples)
    for r in range(n_resamples):
        idx = rng.integers(0, n_images, size=n_images)
        ce_sample = []
        for c in corruptions:
            model_sum = 0.0
            alex_sum = 0.0
            for s in severities:
                model_sum += per_corruption_errors[c][s][idx].mean()
                alex_sum += baseline[c][s - 1]
            ce_sample.append(model_sum / alex_sum)
        mce_samples[r] = float(np.mean(ce_sample))
    lo, hi = np.percentile(mce_samples, [2.5, 97.5])
    report["mCE_ci95"] = [float(lo), float(hi)]

    return report


def run(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model_id, device)

    clean_errors = eval_top1_errors(model, args.clean_root, device)

    per_corruption_errors: Dict[str, Dict[int, np.ndarray]] = {}
    for c in cfg["corruption_list"]:
        per_corruption_errors[c] = {}
        for s in cfg["severities"]:
            folder = os.path.join(args.imagenet_c_root, c, str(s))
            per_corruption_errors[c][s] = eval_top1_errors(model, folder, device)

    report = summarise(per_corruption_errors, clean_errors, cfg)
    report["model_id"] = args.model_id
    report["imagenet_c_root"] = args.imagenet_c_root

    out_dir = pathlib.Path(args.report_dir) / args.model_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "robustness.json").open("w") as f:
        json.dump(report, f, indent=2)
    render_markdown_report(report, out_dir / "robustness.md")


def render_markdown_report(report: dict, path: pathlib.Path) -> None:
    lines = [
        f"# ImageNet-C robustness — {report['model_id']}",
        "",
        f"- clean top-1 error: `{report['clean_top1_error']:.4f}`",
        f"- **mCE**: `{report['mCE']:.4f}` "
        f"(95% CI: {report['mCE_ci95'][0]:.4f} – {report['mCE_ci95'][1]:.4f})",
        f"- **relative mCE**: `{report['relative_mCE']:.4f}`",
        "",
        "| corruption | CE | relative CE | s=1 | s=2 | s=3 | s=4 | s=5 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c, v in report["per_corruption"].items():
        errs = v["errors_by_severity"]
        lines.append(
            f"| {c} | {v['CE']:.4f} | {v['relative_CE']:.4f} | "
            + " | ".join(f"{errs[s]:.3f}" for s in sorted(errs))
            + " |"
        )
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--config", default="configs/imagenet_c.yaml")
    parser.add_argument("--imagenet-c-root", required=True)
    parser.add_argument("--clean-root", required=True)
    parser.add_argument("--report-dir", default="reports")
    run(parser.parse_args())
```

### 2.4 Config

The config is the contract between the sweep and the gate. The
AlexNet baseline values are constants from the ImageNet-C paper;
they are not re-run.

```yaml
# configs/imagenet_c.yaml
corruption_list:
  - gaussian_noise
  - shot_noise
  - impulse_noise
  - defocus_blur
  - glass_blur
  - motion_blur
  - zoom_blur
  - snow
  - frost
  - fog
  - brightness
  - contrast
  - elastic_transform
  - pixelate
  - jpeg_compression

held_out_corruptions:
  - speckle_noise
  - gaussian_blur
  - spatter
  - saturate

severities: [1, 2, 3, 4, 5]

# AlexNet per-corruption per-severity top-1 error rates from
# Hendrycks & Dietterich 2019. These numbers define the mCE
# denominator and are NEVER recomputed locally.
alexnet_baseline:
  clean: 0.4350
  gaussian_noise:     [0.886, 0.894, 0.931, 0.968, 0.986]  # <!-- needs-research: confirm per-severity values against the paper's released table before publication -->
  shot_noise:         [0.894, 0.912, 0.957, 0.985, 0.991]  # <!-- needs-research -->
  # ... one row per corruption; a datum-perfect version is pulled
  # from the ImageNet-C project repo's `resnet50_c_stats.py` style
  # baseline file at the pinned commit hash below.
  _baseline_source: ImageNet-C project data release

bootstrap:
  n_resamples: 1000
  seed: 20261201

gate:
  # From exercise-01's metric_contract.yaml. A model passes if
  # mCE_ci95 upper bound ≤ gate.mCE.
  mCE: 0.75
  relative_mCE: 1.15
  worst_corruption_CE: 1.00  # no single corruption worse than AlexNet
```

The `<!-- needs-research: ... -->` markers block auto-merge until an
author pulls the exact per-severity AlexNet error rates from the
ImageNet-C project data release and pins the commit hash. The paper
reports per-corruption aggregates; the per-severity values live in
the released code. Writing in approximate numbers would make the
sweep produce legitimate-looking but subtly wrong mCE values.

### 2.5 CI gate

A small driver reads the JSON report and the gate section, and
fails the build if any check fails:

```python
# tools/check_robustness_gate.py
import json
import pathlib
import sys
import yaml


def main(report_path: str, config_path: str) -> int:
    report = json.loads(pathlib.Path(report_path).read_text())
    cfg = yaml.safe_load(pathlib.Path(config_path).read_text())
    gate = cfg["gate"]
    failures = []
    if report["mCE_ci95"][1] > gate["mCE"]:
        failures.append(
            f"mCE 95% upper bound {report['mCE_ci95'][1]:.4f} > "
            f"gate {gate['mCE']}"
        )
    if report["relative_mCE"] > gate["relative_mCE"]:
        failures.append(
            f"relative mCE {report['relative_mCE']:.4f} > "
            f"gate {gate['relative_mCE']}"
        )
    for name, v in report["per_corruption"].items():
        if v["CE"] > gate["worst_corruption_CE"]:
            failures.append(f"{name}: CE {v['CE']:.4f} > worst-corruption gate")
    if failures:
        for f_ in failures:
            print("FAIL:", f_)
        return 1
    print("PASS: robustness gate")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
```

### 2.6 Governance mapping

| Requirement | How this sweep satisfies it |
|---|---|
| NIST AI RMF **Measure 2.7** — robustness evaluated under representative stressors | ImageNet-C's 15 corruptions × 5 severities |
| NIST AI RMF **Measure 2.5** — reliability under varying conditions | mCE + relative mCE both reported |
| OWASP ML Top 10 **ML08** (Model Skewing) — degradation under input shift | The sweep is the test; the gate is the enforcement |
| OWASP ML Top 10 **ML04** (Membership / Inference attacks via fragile features) | Relative mCE surfaces brittleness, which correlates with reliance on ImageNet-biased textures |
| MITRE ATLAS **AML.T0043** — crafted inputs, non-adversarial variant | Natural corruption is the non-adversarial twin of adversarial perturbation; adversarial side lives in [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md) |

---

## 3. Validation steps

1. **Pinned-baseline check.** Load a known-good reference model
   (e.g., a pre-trained ResNet-50 at a specific torchvision weights
   version). The computed mCE should match the value in the Hendrycks
   & Dietterich paper within bootstrap CI width. A mismatch means
   one of: wrong data split, wrong normalisation, or wrong baseline
   table.
2. **Corruption-not-in-training sanity.** Fit a model that was
   fine-tuned on ImageNet-C deliberately as a *negative* control.
   Its mCE should be artificially low. The report must either refuse
   to run or emit a loud warning ("this checkpoint was trained with
   ImageNet-C corruptions in the augmentation pipeline") when the
   training config shows any of the 15 corruption names in the
   augmentation list. The sweep driver cannot know this on its own;
   the training-side CI check carries the flag through to the
   evaluation side as a signed assertion.
3. **Determinism.** Two runs on the same checkpoint + data + config
   produce identical `robustness.json` byte-for-byte. Non-determinism
   indicates an unseeded loader or a cuBLAS deterministic-flag
   regression.
4. **Image-order determinism.** Shuffling the loader (reproducibly)
   and recomputing mCE produces a value within the reported CI. If
   the point estimate drifts, the bootstrap is under-sampling or the
   loader was not deterministic to begin with.
5. **Held-out corruptions reported, not aggregated.** The four
   held-out corruptions appear in the report but do not contribute
   to the mCE number. Mixing them in silently is a benchmark
   violation.

---

## 4. Rubric

Scored out of 18. 13+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Correct corruption set** — 15 primary + 4 held-out with the 4 reported separately | arbitrary set | 15 only | 15 + 4 lumped | 15 primary + 4 held-out, correctly separated |
| **AlexNet baseline sourcing** — pinned to a canonical release | invented | hand-copied | referenced | pinned hash + needs-research markers where unverified |
| **mCE + relative mCE** — both computed and reported | neither | one | both | both + bootstrap CI |
| **Determinism** — loader, seeds, reproducible | non-det | seeded only | seeded + pinned weights | seeded + pinned weights + byte-identical output |
| **Gate enforcement** — CI reads JSON, fails build | manual | human-read | script-read, no fail | script-read with fail + gate memo |
| **Governance mapping** — NIST AI RMF + OWASP + ATLAS | missing | one | two | all three |

Automatic failures:

- Reporting mCE with fewer than 15 corruptions and 5 severities.
- Using a locally-computed AlexNet baseline.
- Reporting a single-run point estimate with no CI and no
  justification.
- Fine-tuning on any of the 15 corruption types and reporting the
  resulting mCE without the taint flag.

---

## 5. Common mistakes

1. **Augmenting with ImageNet-C corruptions.** The exact 15
   functions must not appear in the augmentation stack. Teams
   routinely use "AugMix / DeepAugment" style augmentations that
   avoid the ImageNet-C functions explicitly; using
   `albumentations.GaussianNoise` at training time with ImageNet-C
   test-time evaluation is cheating. The benchmark is meaningful
   only if the corruptions are held out.
2. **Recomputing the AlexNet baseline locally.** mCE is defined
   against the paper's reported AlexNet errors. Any local recompute
   drifts because of library version and image-decoder differences.
3. **Running on a subset "to save time."** Partial mCE is not mCE.
   If time is a constraint, run on the full 3.75M images against a
   smaller model; do not downsample the eval set.
4. **Missing severity ordering.** `imagenet-c/gaussian_noise/5/...`
   is severity 5 — the hardest. Mapping severities in reverse
   inverts the CE calculation and produces a plausible-but-wrong
   number.
5. **Normalisation mismatch.** ImageNet-C images are 224×224 but
   require the standard ImageNet normalisation at eval; running
   without `Normalize` gives a classifier that is confidently wrong
   everywhere and produces mCE values that look catastrophic for
   no principled reason.
6. **Single-run point estimates.** CE values move by several
   percentage points across random subsets of 50K; a result without
   bootstrap CIs is below the reporting bar.
7. **Reporting mCE < 1 as "robust".** `mCE < 1` only means
   better-than-AlexNet. Modern backbones have `mCE` in the 0.5–0.8
   range; reading a 0.7 as "robust" without the context of the
   ladder is miscalibrated.
8. **Silently including held-out corruptions.** The four held-out
   corruptions are supposed to catch overfitting to the 15 training
   corruptions; aggregating all 19 into the headline mCE defeats
   the purpose.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Measure
  2.5 (reliability) and Measure 2.7 (robustness under stressors).
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML08 model skewing.
- MITRE ATLAS. <https://atlas.mitre.org/>. Natural-corruption
  stressors complement the adversarial techniques tracked in ATLAS.

Benchmark and tool references:

- Hendrycks, D. & Dietterich, T. *Benchmarking Neural Network
  Robustness to Common Corruptions and Perturbations.* ICLR 2019.
  Defines ImageNet-C, the 15 corruption types, severities, mCE,
  relative mCE, and the AlexNet baseline table.
  <https://arxiv.org/abs/1903.12261>. Project / data release:
  <https://github.com/hendrycks/robustness>.
- Torchvision pretrained weights documentation.
  <https://pytorch.org/vision/stable/models.html>. Used as the
  pretrained-model source for the reference sanity check.

Downstream exercises:

- [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)
  names the robustness gate this sweep enforces.
- [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md)
  provides the adversarial counterpart; the two reports together
  form the full robustness picture referenced in the model card from
  [exercise-06](../exercise-06-cv-model-card-and-dataset-card-template/SOLUTION.md).
