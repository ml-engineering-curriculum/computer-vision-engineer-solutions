# Exercise 03 — Detectron2 ↔ MMDetection Cross-Framework Port

Module: `mod-103-detection-segmentation-tracking-production`
Type: implementation exercise (runnable configs + parity report)

---

## 1. Solution overview

The deliverable is a **cross-framework parity port**: take a reference
Faster R-CNN R50-FPN configuration from one toolkit (Detectron2) and
reproduce it in the other (MMDetection), with a short, auditable parity
report that shows the two trained checkpoints land within an agreed
tolerance on the same validation set. Both toolkits are Apache-2 licensed
and widely used in production; the drill makes the differences in **config
semantics** explicit so that an engineer who inherits either repo can read
across.

Output artifacts:

- `d2/faster_rcnn_R_50_FPN_1x.py` — Detectron2 Python config (LazyConfig-style
  override of the model-zoo entry) that fully specifies the training job.
- `mmdet/faster-rcnn_r50_fpn_1x_coco.py` — MMDetection config that targets
  the same optimizer, schedule, dataset, and model.
- `tools/parity_report.py` — evaluates both checkpoints with pycocotools
  on the same val set and writes `parity.json`.
- `parity.md` — one-page narrative tying numbers to decisions.

---

## 2. Worked implementation

### 2.1 Reference recipe (the single source of truth)

Both configs target the same recipe. Pin these numbers in `parity.md`
first, then drive both configs from them.

| Setting | Value |
|---|---|
| Model | Faster R-CNN R50-FPN |
| Dataset | COCO 2017 train / val |
| Image preprocessing | Resize short side ∈ {640, 672, 704, 736, 768, 800}; max long 1333 (training). Resize short=800, max=1333 (eval). |
| Normalization | ImageNet mean/std (BGR in D2 default, RGB in MMDet default — note the swap) |
| Batch size (effective) | 16 images across 8 GPUs (2 per GPU) |
| Optimizer | SGD, momentum 0.9, weight decay 1e-4 |
| Learning rate | 0.02 base, linear warmup 1000 iters, step decays |
| Schedule | 1× (90k iters at bs=16; step at 60k and 80k) |
| RoI head | 512 proposals per image, 0.25 positive fraction |
| RPN head | NMS top-N 2000 train / 1000 test |
| Backbone init | ImageNet-1k R50-caffe weights from the respective zoo |
| Seed | 0 |
| Expected mAP | Each toolkit's published 1× Faster R-CNN R50-FPN zoo entry |

### 2.2 Detectron2 config

Detectron2 uses LazyConfig in modern versions; the equivalent YAML style
is retained in `configs/COCO-Detection/`. Either is acceptable. The port
below uses LazyConfig because it is the one the maintainers recommend for
new code.

```python
# d2/faster_rcnn_R_50_FPN_1x.py
"""Detectron2 Faster R-CNN R50-FPN 1x — the parity-baseline config.

Drives the port against mmdet/faster-rcnn_r50_fpn_1x_coco.py.
"""
from detectron2.config import LazyCall as L
from detectron2.model_zoo import get_config

# Start from the official model-zoo recipe.
cfg = get_config("COCO-Detection/faster_rcnn_R_50_FPN_1x.py")

# Dataset
cfg.dataloader.train.dataset.names = "coco_2017_train"
cfg.dataloader.test.dataset.names = "coco_2017_val"

# Explicit optimizer / schedule (do not inherit silently)
cfg.optimizer.lr = 0.02
cfg.optimizer.momentum = 0.9
cfg.optimizer.weight_decay = 1e-4

cfg.train.max_iter = 90_000
cfg.lr_multiplier.scheduler.milestones = [60_000, 80_000]
cfg.lr_multiplier.warmup_length = 1000 / cfg.train.max_iter
cfg.lr_multiplier.warmup_factor = 0.001

# Batch
cfg.dataloader.train.total_batch_size = 16

# Head knobs (match the zoo defaults but name them for the parity report)
cfg.model.roi_heads.batch_size_per_image = 512
cfg.model.roi_heads.positive_fraction = 0.25
cfg.model.proposal_generator.pre_nms_topk = (2000, 1000)   # train, test
cfg.model.proposal_generator.post_nms_topk = (1000, 1000)

# Determinism
cfg.train.seed = 0
cfg.dataloader.train.num_workers = 4
```

Launch:

```bash
python tools/lazyconfig_train_net.py \
    --config-file d2/faster_rcnn_R_50_FPN_1x.py \
    --num-gpus 8 \
    SOLVER.AMP.ENABLED True
```

### 2.3 MMDetection config

```python
# mmdet/faster-rcnn_r50_fpn_1x_coco.py
"""MMDetection Faster R-CNN R50-FPN 1x — port of d2/faster_rcnn_R_50_FPN_1x.py."""
_base_ = [
    "mmdet::_base_/models/faster-rcnn_r50_fpn.py",
    "mmdet::_base_/datasets/coco_detection.py",
    "mmdet::_base_/schedules/schedule_1x.py",
    "mmdet::_base_/default_runtime.py",
]

# -- dataset -----------------------------------------------------------------
# Confirm the dataset root and annotation paths match.
data_root = "data/coco/"

# -- preprocessing -----------------------------------------------------------
# D2 default is BGR; MMDet default pipeline is RGB. Pick one convention and
# hold it. Here we hold RGB (MMDet default) and match the normalization.
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],   # ImageNet RGB
    std=[58.395, 57.12, 57.375],
    to_rgb=True,
)

# -- optimizer ---------------------------------------------------------------
# Matches the schedule_1x base: SGD, lr=0.02, momentum=0.9, wd=1e-4.
optim_wrapper = dict(
    type="OptimWrapper",
    optimizer=dict(type="SGD", lr=0.02, momentum=0.9, weight_decay=1e-4),
    clip_grad=None,
)

# Warmup + step, matching D2's 1000-iter warmup and 60k/80k milestones at bs=16.
param_scheduler = [
    dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=1000),
    dict(
        type="MultiStepLR",
        begin=0,
        end=12,
        by_epoch=True,
        milestones=[8, 11],   # equivalent to 60k/80k iters at bs=16 on COCO
        gamma=0.1,
    ),
]

# -- runtime -----------------------------------------------------------------
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

# -- RoI / RPN knobs ---------------------------------------------------------
model = dict(
    rpn_head=dict(
        anchor_generator=dict(scales=[8], ratios=[0.5, 1.0, 2.0], strides=[4, 8, 16, 32, 64]),
    ),
    train_cfg=dict(
        rpn_proposal=dict(nms_pre=2000, max_per_img=1000),
        rcnn=dict(sampler=dict(num=512, pos_fraction=0.25)),
    ),
    test_cfg=dict(
        rpn=dict(nms_pre=1000, max_per_img=1000),
        rcnn=dict(score_thr=0.05, nms=dict(type="nms", iou_threshold=0.5)),
    ),
)

# -- determinism -------------------------------------------------------------
randomness = dict(seed=0, deterministic=True)
```

Launch:

```bash
bash tools/dist_train.sh mmdet/faster-rcnn_r50_fpn_1x_coco.py 8
```

### 2.4 The port-semantics table (the artifact that teaches)

This table is the deliverable that makes the port auditable. For every
category below, write what Detectron2 calls the setting and what MMDetection
calls it, and confirm they agree.

| Concept | Detectron2 | MMDetection | Parity check |
|---|---|---|---|
| Batch size (effective) | `dataloader.train.total_batch_size` | `train_dataloader.batch_size × num_gpus` | Both = 16 |
| Base LR | `optimizer.lr` | `optim_wrapper.optimizer.lr` | Both = 0.02 |
| Weight decay | `optimizer.weight_decay` | `optim_wrapper.optimizer.weight_decay` | Both = 1e-4 |
| Schedule unit | iterations (`train.max_iter`) | epochs (`max_epochs`) | 90k iters ≈ 12 epochs on COCO at bs=16 |
| Warmup | `lr_multiplier.warmup_length` (fraction) | `LinearLR` with `end=1000` (iters) | Both = 1000 iters |
| Image normalization | `MODEL.PIXEL_MEAN/STD`, default BGR | `img_norm_cfg`, `to_rgb=True` | Means agree numerically after the BGR/RGB swap |
| RoI samples / image | `roi_heads.batch_size_per_image` | `rcnn.sampler.num` | Both = 512 |
| RoI positive fraction | `roi_heads.positive_fraction` | `rcnn.sampler.pos_fraction` | Both = 0.25 |
| RPN top-N (train, test) | `proposal_generator.pre_nms_topk`, `post_nms_topk` | `rpn_proposal.nms_pre`, `rpn.nms_pre` | Both = (2000, 1000) |
| Score threshold (eval) | `MODEL.ROI_HEADS.SCORE_THRESH_TEST` | `test_cfg.rcnn.score_thr` | Both = 0.05 |
| NMS IoU (eval) | `MODEL.ROI_HEADS.NMS_THRESH_TEST` | `test_cfg.rcnn.nms.iou_threshold` | Both = 0.5 |
| Backbone init | `MODEL.WEIGHTS` (caffe URL) | `model.backbone.init_cfg.checkpoint` | Same caffe weights or equivalently converted torchvision weights, named in parity.md |
| Seed | `train.seed` | `randomness.seed` | Both = 0 |

### 2.5 Parity evaluation

```python
# tools/parity_report.py
"""Score both checkpoints on COCO val2017 and emit parity.json."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def run_d2_eval(config: str, weights: str, out: Path) -> dict:
    subprocess.check_call([
        "python", "tools/lazyconfig_train_net.py",
        "--config-file", config,
        "--eval-only",
        f"train.init_checkpoint={weights}",
        f"train.output_dir={out}",
    ])
    metrics = json.loads((out / "metrics.json").read_text().splitlines()[-1])
    return {"bbox_AP": metrics["bbox/AP"], "bbox_AP50": metrics["bbox/AP50"]}


def run_mmdet_eval(config: str, weights: str, out: Path) -> dict:
    subprocess.check_call([
        "python", "tools/test.py", config, weights,
        "--work-dir", str(out),
    ])
    metrics = json.loads((out / "eval.json").read_text())
    return {"bbox_AP": metrics["bbox_mAP"], "bbox_AP50": metrics["bbox_mAP_50"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--d2-config", required=True)
    parser.add_argument("--d2-weights", required=True)
    parser.add_argument("--mmdet-config", required=True)
    parser.add_argument("--mmdet-weights", required=True)
    parser.add_argument("--out", default="parity.json")
    parser.add_argument("--tol", type=float, default=0.5,
                        help="absolute AP tolerance in percentage points")
    args = parser.parse_args()

    d2 = run_d2_eval(args.d2_config, args.d2_weights, Path("runs/d2_eval"))
    mm = run_mmdet_eval(args.mmdet_config, args.mmdet_weights, Path("runs/mm_eval"))
    delta = {k: round(mm[k] - d2[k], 3) for k in d2}
    passed = all(abs(v) <= args.tol for v in delta.values())
    Path(args.out).write_text(json.dumps({
        "d2": d2, "mmdet": mm, "delta": delta,
        "tolerance_abs_pts": args.tol,
        "passed": passed,
    }, indent=2))
    print(json.dumps({"passed": passed, "delta": delta}, indent=2))


if __name__ == "__main__":
    main()
```

Set the tolerance in `parity.md` first. The tolerance is **not** an
expectation — it is a promise to accept differences within this band.
The typical published 1× R50-FPN entry on COCO is bbox AP in the mid-30s
depending on toolkit version; set the tolerance from the published-zoo
delta between the two toolkits' own reference entries, not from zero.

---

## 3. Validation steps

A port passes review when all of these hold:

1. Both configs train to completion on the same 8-GPU host without manual
   edits during the run.
2. `parity.json["passed"]` is `true`. A failing parity is not a reason to
   loosen the tolerance after the fact — it is a cue to re-check the
   port-semantics table in §2.4.
3. Any divergence is explained in `parity.md` with reference to a specific
   row of §2.4. "The datasets drifted" is not an explanation.
4. Both checkpoints and their configs are hash-logged so the port is
   replayable.
5. The licensing attestation is recorded: both Detectron2 and MMDetection
   are Apache-2; pretrained backbone weights (torchvision R50 /
   ImageNet R50-caffe) retain their original licenses.

---

## 4. Rubric

Scored out of 18. 13+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Recipe pinning** — §2.1 numbers named before coding | missing | partial | complete | complete + anchored to a specific zoo entry |
| **Config symmetry** — both configs fully specify the recipe | one framework only | both, with gaps | both, complete | both, complete + §2.4 table |
| **Preprocessing parity** — BGR/RGB, normalization, resize | ignored | one named | both named | both named + pre-training backbone source verified |
| **Schedule parity** — iters↔epochs conversion correct | wrong | ambiguous | correct | correct + warmup, milestones, batch-size interaction |
| **Parity measurement** — pycocotools eval on same val | missing | one framework | both | both + hashed artifacts + tolerance set before training |
| **Licensing / governance** — Apache-2 noted, backbone weights' license noted | missing | one | both | both + mapped to NIST AI RMF Govern |

---

## 5. Common mistakes

1. **Swapping BGR and RGB silently.** Detectron2 defaults to BGR on
   ImageNet means; MMDetection defaults to RGB. If the ported config
   forgets `to_rgb=True` (or the D2 equivalent) the backbone sees
   channel-swapped inputs and both mAP and per-class behavior drift.
2. **Converting epochs↔iters by eye.** 1× on COCO is 90k iterations at
   batch size 16 (equivalently 12 epochs × 7330 images/epoch after
   rounding). Treat the conversion as arithmetic; record the number used.
3. **Forgetting the warmup when changing the batch size.** Linear warmup
   over 1000 iters is calibrated for batch 16. Changing batch to 32
   without rescaling warmup and base LR invalidates the comparison.
4. **Using different pretrained backbones.** Detectron2's model zoo lists
   caffe R50 weights; MMDetection sometimes defaults to a torchvision
   port. These are numerically close but not identical. Name the
   checkpoint URL in `parity.md`.
5. **Setting the tolerance after seeing the result.** Publish the
   tolerance in `parity.md` before training. A post-hoc tolerance makes
   the parity report meaningless.
6. **Forgetting the licensing surface.** Both toolkits are Apache-2, but
   pretrained-weight provenance remains a governance surface under NIST
   AI RMF and a supply-chain surface under OWASP ML Top 10. Record the
   source and license for every weights file used.
7. **Treating the port as a one-off.** A working port is a template for
   ongoing updates. Write `parity.md` so that "bump to 2× schedule" is a
   one-line change to §2.1 followed by two symmetric config edits and a
   re-run of `tools/parity_report.py`.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. The Govern
  function covers checkpoint provenance.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Supply-chain risk around pretrained weights applies to both toolkits.
- MITRE ATLAS. <https://atlas.mitre.org/>. Model supply-chain compromise
  techniques apply to any cross-framework port that swaps weights.

Official project documentation:

- Detectron2. <https://github.com/facebookresearch/detectron2>.
  LazyConfig docs at
  <https://detectron2.readthedocs.io/en/latest/tutorials/lazyconfigs.html>.
  Model zoo at
  <https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md>.
  License: Apache-2.
- MMDetection. <https://github.com/open-mmlab/mmdetection>. Config system
  docs at
  <https://mmdetection.readthedocs.io/en/latest/user_guides/config.html>.
  License: Apache-2.
- pycocotools. <https://github.com/cocodataset/cocoapi>. Reference COCO
  evaluation implementation used by both toolkits.

Foundational paper:

- Ren, S., He, K., Girshick, R., Sun, J. *Faster R-CNN: Towards Real-Time
  Object Detection with Region Proposal Networks.* NeurIPS 2015
  (arXiv:1506.01497).

Cross-references:

- [exercise-01](../exercise-01-detector-family-choice-drill/SOLUTION.md) —
  upstream family-choice memo.
- [exercise-02](../exercise-02-yolo-v11-training-and-deployment-walkthrough/SOLUTION.md)
  — the Ultralytics path; this port is the Apache-2 fallback.
- [exercise-04](../exercise-04-mask2former-panoptic-segmentation-production-recipe/SOLUTION.md)
  — the segmentation head that reuses a Detectron2 or MMDet trunk.
