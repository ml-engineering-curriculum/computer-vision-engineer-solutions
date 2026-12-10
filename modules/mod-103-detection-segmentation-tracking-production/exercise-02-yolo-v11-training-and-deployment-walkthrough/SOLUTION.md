# Exercise 02 — YOLOv11 Training and Deployment Walkthrough

Module: `mod-103-detection-segmentation-tracking-production`
Type: implementation exercise (runnable script + methodology)

---

## 1. Solution overview

The deliverable is a **reproducible YOLOv11 run book**: a small, auditable
training script, a deterministic export path to ONNX and TensorRT, and an
operational report. Nothing in the walkthrough deviates from the official
Ultralytics API; the point is to produce a run that another engineer can
replay bit-for-bit, not to invent a new recipe.

The choice of YOLOv11 is inherited from
[exercise-01](../exercise-01-detector-family-choice-drill/SOLUTION.md).

> **Licensing gate — read first.** Ultralytics YOLOv11 ships under
> **AGPL-3.0**. Commercial use that does not satisfy AGPL distribution
> requirements requires an Ultralytics Enterprise license. The walkthrough
> below assumes this has been resolved by the Govern function (NIST AI RMF).
> If it has not, stop and either (a) comply with AGPL, (b) procure an
> Enterprise license, or (c) fall back to the Apache-2 Faster R-CNN path in
> [exercise-03](../exercise-03-detectron2-mmdetection-cross-framework-port/SOLUTION.md).

Output artifacts:

- `data/pallet.yaml` — dataset manifest in Ultralytics format.
- `train.py` — runs training end-to-end from a pretrained checkpoint.
- `export.py` — exports the best checkpoint to ONNX and TensorRT.
- `evaluate.py` — runs validation on the hold-out split and emits per-slice
  metrics.
- `run_report.md` — the narrative deliverable that cites the artifacts.

---

## 2. Worked implementation

### 2.1 Dataset manifest

YOLO expects a YAML manifest that names splits and class list. One file,
checked into the repo, is the ground truth that `train.py`, `evaluate.py`,
and all downstream consumers read.

```yaml
# data/pallet.yaml
path: /data/pallet
train: images/train
val:   images/val
test:  images/test

names:
  0: person
  1: forklift
  2: pallet
  3: cone
```

Rules:

- Paths are absolute inside the container. Do not use relative `~` or
  environment variables inside the YAML — reproducibility regresses the
  moment the shell changes.
- The `names` map is ordered; renumbering a class renumbers the output. The
  model card and the downstream tracker in
  [exercise-06](../exercise-06-bytetrack-and-oc-sort-multi-object-tracking/SOLUTION.md)
  must reference the same ordering.

### 2.2 Training script

```python
# train.py
"""Train a YOLOv11 detector against data/pallet.yaml.

License note: this script imports Ultralytics YOLO (AGPL-3.0). Downstream
code built on top inherits AGPL obligations unless an Ultralytics Enterprise
license is in place.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/pallet.yaml")
    parser.add_argument("--weights", default="yolo11m.pt")
    parser.add_argument("--project", default="runs/pallet")
    parser.add_argument("--name", default="yolo11m_v1")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        seed=args.seed,
        project=args.project,
        name=args.name,
        device=args.device,
        deterministic=True,
        workers=8,
        patience=20,
        optimizer="auto",
        cos_lr=True,
        amp=True,
        plots=True,
        exist_ok=False,
    )

    best = Path(args.project) / args.name / "weights" / "best.pt"
    assert best.exists(), f"best weights not found at {best}"
    print(f"best weights: {best}")


if __name__ == "__main__":
    main()
```

Why these flags:

- `deterministic=True` and an explicit `seed` make the run replay the same
  numerical trajectory on the same hardware + Ultralytics version. Without
  it, dataloader shuffling and augmentation sampling drift.
- `imgsz=1280` matches the production camera resolution class; training at
  a smaller size than inference is a common silent bug. Keep training and
  serving resolution aligned or document the resize contract explicitly.
- `patience=20` short-circuits plateaued runs; it does **not** replace a
  learning-rate schedule — `cos_lr=True` is the schedule.
- `amp=True` uses mixed precision. Confirm that the target serving path
  supports the same numerics (TensorRT FP16 is standard; INT8 is a
  separate calibration step, see §2.4).
- `plots=True` writes the confusion matrix, PR curves, and label histograms
  into the run directory. These are mandatory review artifacts; do not
  disable.

### 2.3 Evaluation with per-slice metrics

```python
# evaluate.py
"""Validate the trained checkpoint and emit per-slice metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="data/pallet.yaml")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--out", default="runs/pallet/eval.json")
    args = parser.parse_args()

    model = YOLO(args.weights)
    metrics = model.val(
        data=args.data,
        imgsz=args.imgsz,
        split=args.split,
        plots=True,
        save_json=True,
    )

    out = {
        "map50_95": float(metrics.box.map),
        "map50": float(metrics.box.map50),
        "per_class": {
            name: {
                "map50_95": float(metrics.box.maps[i]),
            }
            for i, name in model.names.items()
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
```

For slices that matter to the safety case (night-shift, rain, crowded aisle)
the evaluation **must** be rerun with a separate `pallet_night.yaml` manifest
that points only at the sliced images. Averaging over the full val set hides
the exact failure mode the safety bar in
[exercise-01](../exercise-01-detector-family-choice-drill/SOLUTION.md) was
written to catch.

### 2.4 Export to ONNX and TensorRT

```python
# export.py
"""Export the trained YOLOv11 checkpoint to ONNX and TensorRT."""
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--half", action="store_true", help="FP16 export")
    parser.add_argument("--int8", action="store_true", help="INT8 TensorRT (needs calibration data)")
    parser.add_argument("--data", default="data/pallet.yaml")
    args = parser.parse_args()

    model = YOLO(args.weights)

    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        batch=args.batch,
        half=args.half,
        opset=17,
        dynamic=False,
        simplify=True,
    )
    print(f"onnx: {onnx_path}")

    trt_path = model.export(
        format="engine",
        imgsz=args.imgsz,
        batch=args.batch,
        half=args.half,
        int8=args.int8,
        data=args.data,
    )
    print(f"tensorrt: {trt_path}")


if __name__ == "__main__":
    main()
```

Rules of thumb for export:

- Fix `imgsz` and `batch` at export time to match the production path
  (dynamic shapes are allowed but add engine complexity). TensorRT engines
  are **device-specific** — an engine built on A10 is not portable to T4
  or Orin; re-export per target.
- `opset=17` is a stable floor for current TensorRT. Bumping opset to chase
  a new operator is a change ticket, not a convenience edit.
- `int8=True` requires a calibration dataset and runs a PTQ pass; expect a
  measurable accuracy delta and re-run §2.3 on the INT8 engine before ship.
- The exported `*.pt`, `*.onnx`, and `*.engine` file hashes are logged in
  `run_report.md`. The hash is the provenance anchor for MITRE ATLAS
  supply-chain claims.

### 2.5 Inference smoke test

```python
# smoke.py
"""Ten-image sanity check that the exported engine returns the same boxes."""
from ultralytics import YOLO

pt = YOLO("runs/pallet/yolo11m_v1/weights/best.pt")
trt = YOLO("runs/pallet/yolo11m_v1/weights/best.engine")

images = ["data/pallet/images/test/%03d.jpg" % i for i in range(10)]
pt_pred = pt.predict(images, imgsz=1280, conf=0.25, iou=0.5, verbose=False)
trt_pred = trt.predict(images, imgsz=1280, conf=0.25, iou=0.5, verbose=False)

for i, (p, t) in enumerate(zip(pt_pred, trt_pred)):
    nb_p, nb_t = len(p.boxes), len(t.boxes)
    print(f"{i:03d}: pt={nb_p} trt={nb_t} delta={nb_t - nb_p}")
```

A non-zero count delta is not automatically a bug — FP16 and INT8 shift
borderline detections across the confidence threshold. Set a tolerance in
`run_report.md` and decide if the engine is accepted.

### 2.6 Run report (required artifact)

The run report lives next to the checkpoint and names, at minimum:

1. Dataset manifest commit hash, split sizes per class.
2. Exact command line used for `train.py`, `evaluate.py`, `export.py`.
3. Ultralytics version, torch version, CUDA version, GPU model.
4. `best.pt`, `best.onnx`, `best.engine` SHA-256 hashes.
5. mAP50-95 overall, mAP50-95 per class, and **per-slice** metrics on every
   slice named in the safety case.
6. License attestation — AGPL-3.0 compliance path or Enterprise license
   reference.
7. Known-failures log: at least one listed failure per class on real data,
   with image hashes.
8. Red-team surface review: adversarial-patch susceptibility (MITRE ATLAS)
   and label-flip risk during active-learning rounds.

---

## 3. Validation steps

A walkthrough passes review when all of these hold:

1. `train.py` runs end-to-end from a clean checkout on the exact dataset in
   `pallet.yaml`, with no manual edits in the middle of the run.
2. `evaluate.py` produces an `eval.json` whose per-class mAP50-95 values
   match the Ultralytics stdout to the printed precision.
3. Per-slice evaluation exists for every slice named in the safety case.
4. `export.py` produces an ONNX file that passes `onnx.checker.check_model`
   and a TensorRT engine that `smoke.py` runs without exception on 10 test
   images.
5. `run_report.md` includes the eight items from §2.6. Missing the license
   attestation blocks ship.
6. Versions of `ultralytics`, `torch`, `onnx`, and TensorRT are pinned in
   the environment lockfile. "Current" is not a version.
7. The exported engine was built on the same GPU class as the production
   target. TensorRT engines are not portable across GPU generations.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Reproducibility** — seed, deterministic flag, pinned versions | none | seed only | seed + versions | seed + versions + container hash |
| **Dataset manifest** — explicit class map, absolute paths, split sizes | missing | partial | complete | complete + slice manifests for safety case |
| **Training flags** — `imgsz`, `batch`, `epochs`, schedule, AMP justified | defaults copied | partial justification | all justified | justified + ties to §2.1 task envelope |
| **Evaluation discipline** — per-class + per-slice metrics | overall mAP only | per-class | per-class + one slice | per-class + every safety slice |
| **Export path** — ONNX + TensorRT with pinned opset, hashed artifacts | none | ONNX only | ONNX + TRT | ONNX + TRT + hashes + device match |
| **Governance** — AGPL-3.0 flagged, compliance path named | missing | flagged only | flagged + path | flagged + path + mapped to NIST AI RMF Govern |
| **Operational readiness** — smoke test, known-failures log, red-team surface | none | smoke only | smoke + failures | smoke + failures + MITRE ATLAS surface |

---

## 5. Common mistakes

1. **Shipping YOLOv11 without resolving AGPL-3.0.** The license obligates
   distribution of derivative source when the model is used to provide a
   service over a network. A memo or run report that does not attest to
   compliance or Enterprise license fails Govern review. See NIST AI RMF
   Govern function.
2. **Training at 640 and serving at 1280 (or vice versa).** The model
   learns an implicit scale assumption. Match training and serving `imgsz`
   or document the resize contract explicitly in the model card.
3. **Enabling `augment=True` at inference time to "boost accuracy".** This
   runs test-time augmentation and changes the latency budget. If TTA is
   required, re-evaluate latency on the production path.
4. **Treating the `*.engine` as portable.** TensorRT engines bind to the
   specific GPU, TRT version, and precision. An engine built on A10 FP16
   is not an engine for T4 INT8. Rebuild per target and log the build
   environment.
5. **INT8 export without calibration data from the real distribution.**
   PTQ calibration on a handful of images produces engines that silently
   under-perform on the long tail. Calibrate on a representative sample
   and re-run §2.3 on the INT8 engine.
6. **Skipping per-slice evaluation.** Overall mAP hides the exact failure
   mode the safety case was written to catch. "The night-shift slice
   regressed by 3 % on `person`" is only visible in a slice metric.
7. **No NMS audit.** Ultralytics' NMS defaults (`iou=0.7`, `conf=0.25`) are
   general. Dense-class tasks (forklift + pallet adjacent) often need
   lower IoU; safety-critical recall often needs lower `conf`. Record the
   chosen operating point in the model card.
8. **Ignoring adversarial-patch surface.** Printed patches that defeat YOLO
   detectors are a studied MITRE ATLAS evasion technique. The run report
   should at minimum name this surface even if mitigation lives in the
   project-level threat model.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. The Govern
  function covers the AGPL compliance decision.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Pretrained-weight supply chain and transfer-learning risks apply to the
  Ultralytics checkpoint pipeline.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering evasion at
  inference (adversarial patches against single-stage detectors) and model
  supply-chain compromise apply.

Official project documentation:

- Ultralytics YOLO. <https://github.com/ultralytics/ultralytics>. License:
  AGPL-3.0. Enterprise license information at
  <https://www.ultralytics.com/license>. Model family, training, and
  export APIs at <https://docs.ultralytics.com/>.
- NVIDIA TensorRT. <https://docs.nvidia.com/deeplearning/tensorrt/>.
  Engine portability constraints, INT8 calibration workflow, and dynamic
  shape support.
- ONNX. <https://onnx.ai/> and <https://github.com/onnx/onnx>. Operator
  set versioning (`opset`) and model checker.

Cross-references:

- [exercise-01](../exercise-01-detector-family-choice-drill/SOLUTION.md) —
  upstream family-choice memo whose envelope this walkthrough inherits.
- [exercise-03](../exercise-03-detectron2-mmdetection-cross-framework-port/SOLUTION.md)
  — Apache-2 fallback path if the AGPL gate is not cleared.
- [exercise-06](../exercise-06-bytetrack-and-oc-sort-multi-object-tracking/SOLUTION.md)
  — downstream tracker that consumes the per-frame detections.
