# Exercise 04 — WILDS Distribution-Shift Walkthrough

Module: `mod-108-cv-evaluation-robustness-and-safety`
Type: implementation + walkthrough exercise (reproducible WILDS eval
driver + narrative + grading rubric)

---

## 1. Solution overview

The deliverable is a **reproducible distribution-shift evaluation**
on the WILDS benchmark that produces the in-distribution vs
out-of-distribution gap used as the distribution-shift gate in
[exercise-01's eval plan](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md).
The exercise walks through two complementary CV datasets from WILDS:

1. **Camelyon17-WILDS** — binary tumour detection from histology
   patches, with a *hospital* shift (five contributing hospitals;
   training and ID validation on three, OOD test on an unseen
   hospital). Metric: average accuracy.
2. **iWildCam-WILDS** — species classification from camera-trap
   images, with a *location/time* shift (training locations and
   test locations disjoint). Metric: macro-F1 (because the long-tail
   species distribution makes plain accuracy misleading).

WILDS's premise (Koh et al., ICML 2021) is that most reported model
accuracy numbers are on *in-distribution* evaluation; the real
question for a production system is **the gap between ID and OOD
performance**, not the headline ID number. The benchmark fixes the
exact splits so cross-paper comparisons are meaningful.

Design claims the walkthrough encodes:

1. **The ID vs OOD gap is the headline.** Reporting only the OOD
   number is as misleading as reporting only the ID number; the
   *gap* is what tells you whether your defence or training recipe
   changed anything.
2. **WILDS splits are frozen.** You evaluate on the official
   `val_ood` / `test_ood` splits; local resampling breaks
   comparability.
3. **The metric is the dataset's metric.** Camelyon17 reports mean
   accuracy; iWildCam reports macro-F1 — not classification accuracy
   (which would be trivially dominated by the common species).
4. **Group-wise worst performance is a separate column.** WILDS
   provides `metadata` (hospital id, location id, time) that
   defines evaluation groups; the worst-group metric is the "worst
   slice" value fed to [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)'s
   worst-slice contract.

Output artifacts:

- `tools/eval_wilds.py` — the eval driver, runs ID + OOD for both
  datasets.
- `configs/wilds.yaml` — pinned splits, metrics, gates.
- `reports/<model_id>/wilds_<dataset>.json` — per-dataset structured
  output.
- `reports/<model_id>/wilds.md` — combined human-readable report.

---

## 2. Worked implementation

### 2.1 Why these two datasets

Camelyon17 and iWildCam exercise *different* modes of
distribution shift and *different* metric regimes:

| Aspect | Camelyon17-WILDS | iWildCam-WILDS |
|---|---|---|
| Domain | Histopathology (medical) | Camera trap (ecology) |
| Modality shift | Staining and scanner variation across hospitals | Camera make, location, lighting, time of day |
| Class imbalance | Balanced (binary) | Severely long-tailed (hundreds of species) |
| Metric | Average accuracy | Macro-F1 |
| Group definition | Hospital ID | Location ID |
| Why worth running | Strong, clean shift effect typical of medical imaging | Strong class imbalance makes a naive accuracy metric uninformative |

A real evaluation plan for this module runs both, because a model
can look resilient on one and fragile on the other depending on
whether the shift is *stylistic* (scanner noise) or *compositional*
(which species appear). The CV engineer's job is to detect the
latter early.

### 2.2 Dataset wiring

WILDS ships a Python package (`pip install wilds`) with a canonical
dataloader API. The driver uses `get_dataset(...)` to load the data
and `WILDSDataset.get_subset(...)` to pull the fixed splits.

```python
# Snippet — loading splits
from wilds import get_dataset
from wilds.common.data_loaders import get_eval_loader

dataset = get_dataset(dataset=name, root_dir=root, download=False)
id_loader = get_eval_loader(
    "standard", dataset.get_subset("id_val", transform=transform), batch_size=64
)
ood_val_loader = get_eval_loader(
    "standard", dataset.get_subset("val", transform=transform), batch_size=64
)
ood_test_loader = get_eval_loader(
    "standard", dataset.get_subset("test", transform=transform), batch_size=64
)
```

Key points:

- **Split names are dataset-specific.** Camelyon17 has `id_val`,
  `val` (OOD val), and `test` (OOD test, unseen hospital). iWildCam
  has `id_val`, `val` (OOD by location), `test`. The config
  below records both.
- **`download=False`** at eval time. Downloads are a one-time setup
  action; a silent download in CI is a reproducibility risk.
- **Transform mirrors training.** For a CV classifier, the eval
  transform must be the *eval* transform the model was trained with
  (usually `CenterCrop(224)` + `ToTensor()` + `Normalize(...)`).

### 2.3 Eval driver

```python
# tools/eval_wilds.py
"""Run the WILDS evaluation suite for CV distribution shift.

Usage:
    python tools/eval_wilds.py \
        --model-id resnet50_camelyon \
        --model-builder tools.builders:build_camelyon_backbone \
        --model-weights path/to/weights.pt \
        --dataset camelyon17 \
        --root /data/wilds \
        --config configs/wilds.yaml \
        --report-dir reports
"""
import argparse
import importlib
import json
import pathlib
from typing import Dict

import torch
import yaml
from torchvision import transforms
from wilds import get_dataset
from wilds.common.data_loaders import get_eval_loader


def load_builder(dotted: str):
    mod, func = dotted.rsplit(":", 1)
    return getattr(importlib.import_module(mod), func)


def eval_transforms(name: str) -> transforms.Compose:
    if name == "camelyon17":
        return transforms.Compose([
            transforms.CenterCrop(96),   # Camelyon17 patches are 96x96
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.7, 0.6, 0.6], std=[0.2, 0.2, 0.2]),
        ])
    if name == "iwildcam":
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    raise ValueError(f"unknown dataset {name}")


def predict(model, loader, device) -> Dict[str, torch.Tensor]:
    all_preds, all_targets, all_meta = [], [], []
    with torch.no_grad():
        for x, y, meta in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            preds = logits.argmax(dim=1).cpu()
            all_preds.append(preds)
            all_targets.append(y)
            all_meta.append(meta)
    return {
        "preds": torch.cat(all_preds),
        "targets": torch.cat(all_targets),
        "meta": torch.cat(all_meta),
    }


def run(args):
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    ds_cfg = cfg["datasets"][args.dataset]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_builder(args.model_builder)(args.model_weights).to(device).eval()

    dataset = get_dataset(
        dataset=args.dataset, root_dir=args.root, download=False
    )
    transform = eval_transforms(args.dataset)
    results = {}
    for split in ds_cfg["splits"]:
        loader = get_eval_loader(
            "standard",
            dataset.get_subset(split, transform=transform),
            batch_size=64,
        )
        out = predict(model, loader, device)
        # Use WILDS's official evaluator — it computes the dataset's
        # canonical metric (acc for Camelyon17, macro-F1 for iWildCam)
        # and group-wise numbers via the metadata.
        metric_val, per_group = dataset.eval(
            out["preds"], out["targets"], out["meta"]
        )
        # `metric_val` is a dict keyed by metric name (e.g.
        # 'acc_avg', 'F1-macro_all'); `per_group` is a dict of
        # group-wise values. Shape varies per dataset.
        results[split] = {
            "metric": metric_val,
            "per_group": per_group,
        }

    report = {
        "model_id": args.model_id,
        "dataset": args.dataset,
        "splits": results,
    }
    # Compute the ID-vs-OOD gap for the headline metric.
    headline_key = ds_cfg["headline_metric_key"]
    id_val = results["id_val"]["metric"][headline_key]
    ood_val = results["val"]["metric"][headline_key]
    ood_test = results["test"]["metric"][headline_key]
    report["summary"] = {
        "metric_key": headline_key,
        "id_val": id_val,
        "ood_val": ood_val,
        "ood_test": ood_test,
        "ood_gap_val": id_val - ood_val,
        "ood_gap_test": id_val - ood_test,
        # worst-group: the smallest group metric on the OOD test set
        "worst_group_test": min(results["test"]["per_group"].values())
        if isinstance(results["test"]["per_group"], dict) else None,
    }

    out = pathlib.Path(args.report_dir) / args.model_id
    out.mkdir(parents=True, exist_ok=True)
    (out / f"wilds_{args.dataset}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--model-builder", required=True)
    p.add_argument("--model-weights", required=True)
    p.add_argument("--dataset", required=True, choices=["camelyon17", "iwildcam"])
    p.add_argument("--root", required=True)
    p.add_argument("--config", default="configs/wilds.yaml")
    p.add_argument("--report-dir", default="reports")
    run(p.parse_args())
```

### 2.4 Config

```yaml
# configs/wilds.yaml
datasets:
  camelyon17:
    splits: [id_val, val, test]   # test is the OOD unseen-hospital split
    headline_metric_key: acc_avg
    group_metadata: hospital
    # <!-- needs-research: confirm the exact metric key emitted by
    # dataset.eval() against the installed wilds version; some
    # versions use `acc_avg`, others `acc`. Pin the version. -->

  iwildcam:
    splits: [id_val, val, test]
    headline_metric_key: F1-macro_all
    group_metadata: location
    # <!-- needs-research: confirm metric-key naming — iWildCam has
    # historically used `F1-macro_all` but a version check is cheap. -->

gates:
  # The gates below are referenced by exercise-01's metric contract
  # and interpreted together as the distribution-shift gate.
  camelyon17:
    ood_test_min: 0.75
    ood_gap_test_max: 0.15     # ID val − OOD test ≤ 15 pp
    worst_group_test_min: 0.65
  iwildcam:
    ood_test_min: 0.30         # macro-F1 is on a different scale
    ood_gap_test_max: 0.10
    worst_group_test_min: 0.15
```

### 2.5 Gate check

```python
# tools/check_wilds_gate.py
import json
import pathlib
import sys
import yaml


def main(model_id: str, dataset: str, config_path: str, report_dir: str) -> int:
    cfg = yaml.safe_load(pathlib.Path(config_path).read_text())
    gate = cfg["gates"][dataset]
    rep = json.loads(
        (pathlib.Path(report_dir) / model_id / f"wilds_{dataset}.json")
        .read_text()
    )
    s = rep["summary"]
    failures = []
    if s["ood_test"] < gate["ood_test_min"]:
        failures.append(
            f"OOD test metric {s['ood_test']:.4f} < {gate['ood_test_min']}"
        )
    if s["ood_gap_test"] > gate["ood_gap_test_max"]:
        failures.append(
            f"ID–OOD test gap {s['ood_gap_test']:.4f} > "
            f"{gate['ood_gap_test_max']}"
        )
    if (s["worst_group_test"] is not None
            and s["worst_group_test"] < gate["worst_group_test_min"]):
        failures.append(
            f"worst-group test metric {s['worst_group_test']:.4f} < "
            f"{gate['worst_group_test_min']}"
        )
    if failures:
        for f_ in failures:
            print("FAIL:", f_)
        return 1
    print(f"PASS: WILDS {dataset} gate")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]))
```

### 2.6 Interpreting the report

The combined report answers three questions:

1. **Is the model performant at all?** If `id_val` is already low,
   the model is not trained well enough for the OOD question to be
   meaningful. Diagnose the ID baseline first.
2. **How much does the shift cost?** The `ood_gap_test` is the
   number a defence must *shrink*. A model that goes from 0.90 →
   0.85 on OOD has a 5 pp gap; a model that goes from 0.90 → 0.60
   is catastrophically brittle on this shift and is reported as
   such.
3. **Does any group collapse?** `worst_group_test` catches cases
   where the average OOD number looks acceptable but one hospital or
   one camera location is near-random. On Camelyon17 this is the
   classic failure mode — three test hospitals look fine, one
   collapses because its staining is out of distribution.

### 2.7 Governance mapping

| Requirement | How this walkthrough satisfies it |
|---|---|
| NIST AI RMF **Measure 2.7** — robustness under representative stressors | WILDS's documented ID/OOD splits are the stressor |
| NIST AI RMF **Measure 2.11** — fairness and bias | Per-group worst performance surfaces group-level failure |
| NIST AI RMF **Measure 3.2** — deployment context documented | The walkthrough names two domains and their shift causes |
| OWASP ML Top 10 **ML08** (Model Skewing) — degradation under input shift | ID–OOD gap directly measures skew |
| OWASP ML Top 10 **ML02** (Data Poisoning) — indirectly | Hospital shift reveals whether a single site's label noise dominated training |
| MITRE ATLAS — broader than a single technique; shift is a root cause for several evasion and inference techniques | Reports entered into the module's cross-stage robustness view |

---

## 3. Validation steps

1. **Reference checkpoint.** Run the driver against a reported
   WILDS leaderboard checkpoint (e.g., an ERM-trained ResNet-50 for
   Camelyon17). The computed OOD-test number must match the
   leaderboard entry within the published CI. A systematic
   mismatch is a split or transform bug, not a new result.
2. **Transform-at-eval parity.** The transform fed into
   `dataset.get_subset(split, transform=...)` at eval time must
   match the transform the model was trained with. Verify by
   temporarily swapping in the training transform and confirming
   the ID val number matches training-time val.
3. **Split integrity.** The OOD test split must contain group IDs
   (hospital or location) that do *not* appear in `id_val`. A simple
   `assert set(id_meta) & set(ood_meta) == set()` check confirms it.
4. **Worst-group independence.** The worst-group metric must come
   from `dataset.eval`'s `per_group` output, not from a local
   re-group. WILDS defines the groups canonically.
5. **Determinism.** Fix seeds for any shuffled loader (eval loader
   should be `shuffle=False`); two runs on the same checkpoint and
   splits produce byte-identical reports.

---

## 4. Rubric

Scored out of 18. 13+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Two datasets, two shift types** | one dataset | two datasets, same shift type | two datasets, two shift types | two datasets, two shift types + narrative on *why* each |
| **Correct metric per dataset** | accuracy for all | right metric for one | right metric for both | right metric + justification on long-tail |
| **ID vs OOD gap** — reported as a first-class number | only OOD | only ID | both | both + gap + CI |
| **Worst-group reporting** — per the dataset's canonical groups | missing | computed locally | computed via `dataset.eval` | via `dataset.eval` + gate |
| **Gate enforcement** — CI reads JSON, fails build | manual | human-read | script-read, no fail | script-read + fail + agreement with [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md) |
| **Governance mapping** — NIST AI RMF + OWASP + ATLAS | missing | one | two | all three |

Automatic failures:

- Reporting a WILDS "accuracy" for iWildCam as the headline (ignores
  the long tail).
- Evaluating on a locally resampled subset of the OOD split.
- Running without disjoint group IDs across ID and OOD splits.

---

## 5. Common mistakes

1. **"Accuracy" on iWildCam.** iWildCam's class distribution is
   long-tailed; ~50% of test images are from a handful of species.
   A trivial baseline that predicts the majority species achieves
   high accuracy. Macro-F1 is the dataset's canonical metric for a
   reason.
2. **ID val confused with OOD val.** WILDS uses `id_val` as the
   in-distribution validation split and `val` as the OOD
   validation split — the naming is counter-intuitive the first
   time. Reading `val` as "the validation split" and reporting it
   as the ID baseline will produce a misleading OOD gap.
3. **Eval transform mismatch.** Using the training transform
   (random crops, random flips) at eval gives a jittery accuracy
   estimate that moves across runs. The eval transform is
   deterministic.
4. **Group-worst computed locally.** If you re-define groups
   locally (e.g., clustering by image statistics), you can
   accidentally define a "group" that does not generalise to the
   deployment context. Use `dataset.eval`'s canonical groups.
5. **Reporting a single checkpoint without training-time control.**
   WILDS's contribution is that it compares *training strategies*
   (ERM vs IRM vs GroupDRO) on a fixed shift. A model card that
   reports an ERM number as "robust" without the alternative-recipe
   comparison is reporting a baseline.
6. **Trusting leaderboard rank, not the absolute number.** The
   WILDS leaderboard moves; the absolute gap your model must beat
   is what the gate enforces. Rank is a weaker signal than value.
7. **Treating OOD val as the test set.** The OOD val split exists
   for hyperparameter selection; reporting it as the final OOD
   number leaks validation signal into the test claim. The test
   split is the one that shows up on the model card.
8. **Downloading at CI time.** WILDS downloads are large (tens of
   GB). A CI job that silently downloads is slow and fragile; the
   data should be pre-staged in the eval environment.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Measure
  2.7, 2.11, 3.2.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML08 Model Skewing.
- MITRE ATLAS. <https://atlas.mitre.org/>. Distribution shift as a
  prerequisite to several evasion and inference techniques.

Benchmark and tool references:

- Koh, P. W. et al. *WILDS: A Benchmark of in-the-Wild
  Distribution Shifts.* ICML 2021.
  <https://arxiv.org/abs/2012.07421>. Camelyon17-WILDS, iWildCam
  split definitions, canonical metrics.
- WILDS project.
  <https://wilds.stanford.edu/> and
  <https://github.com/p-lambda/wilds>. Python package, splits,
  evaluators.
- Bandi, P. et al. *From Detection of Individual Metastases to
  Classification of Lymph Node Status at the Patient Level: The
  CAMELYON17 Challenge.* IEEE TMI, 2019. Source for the underlying
  Camelyon17 data.
- Beery, S. et al. *The iWildCam 2021 Competition Dataset.*
  2021. Source for the iWildCam camera-trap data.

Downstream exercises:

- [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)
  defines the distribution-shift gate this walkthrough enforces.
- [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md)
  applies the same "worst-group matters more than the average"
  discipline to demographic subgroups.
- [exercise-06](../exercise-06-cv-model-card-and-dataset-card-template/SOLUTION.md)
  publishes the ID/OOD split definitions and the gap values on the
  model card.
