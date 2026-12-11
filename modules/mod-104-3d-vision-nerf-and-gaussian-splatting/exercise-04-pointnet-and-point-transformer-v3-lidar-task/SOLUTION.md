# Exercise 04 — PointNet, Point Transformer V3, and the LiDAR Segmentation Bake-off

Module: `mod-104-3d-vision-nerf-and-gaussian-splatting`
Type: implementation + design exercise (two runnable training/eval configs +
a bake-off memo that commits to the production path)

---

## 1. Solution overview

The deliverable is a **point-cloud architecture bake-off**: train and
evaluate a classical **PointNet / PointNet++** baseline and the 2024
state-of-the-art **Point Transformer V3** (PTv3) on the same semantic
segmentation task, with the same train/val splits, the same metrics, and
the same compute envelope. The memo then commits to one for production.

PointNet / PointNet++ (Qi et al., 2017) is the historically canonical
point-cloud architecture — permutation-invariant per-point MLP plus a
symmetric aggregator. PTv3 (Wu et al., CVPR 2024) is the current open
reference, built on serialised point attention and shipped in Pointcept.
The bake-off is instructive precisely because PointNet is dominated on
accuracy, but its simplicity and determinism still carry weight in
production.

Output artifacts:

- `configs/pointnet2_semseg.py` — Pointcept / OpenPoints config for
  PointNet++ semantic segmentation.
- `configs/ptv3_semseg.py` — Pointcept config for Point Transformer V3.
- `train_eval.py` — thin wrapper that runs both against the same dataset
  split under the same seed and emits a merged results table.
- `bakeoff_report.md` — the memo deliverable.
- `model_card_<winner>.md` — model card for the chosen architecture.

---

## 2. Worked implementation

### 2.1 Dataset framing

The reference task is **semantic segmentation of outdoor LiDAR scans**
on SemanticKITTI (Behley et al., ICCV 2019) because (a) it is the
standard benchmark both families publish against and (b) it has clean,
per-point labels and a public validation sequence, making the bake-off
replayable.

> **Alternative benchmark choices.** For indoor dense LiDAR, use
> ScanNet / S3DIS; for autonomous driving at scale, use nuScenes LiDAR.
> The *bake-off methodology* is the same; swap the dataset config and
> the class-weight map, then rerun.

Dataset structure (Pointcept expects this):

```
data/
└── semantic_kitti/
    ├── dataset/
    │   └── sequences/
    │       ├── 00/ velodyne/ *.bin, labels/ *.label
    │       ├── 01/ ...
    │       └── 21/
    └── config/semantic-kitti.yaml  # official class map
```

### 2.2 PointNet++ reference config

```python
# configs/pointnet2_semseg.py — Pointcept-style config (truncated to essentials).
_base_ = ["../_base_/default_runtime.py", "../_base_/tests/segmentation.py"]

# Dataset
num_classes = 19  # SemanticKITTI ignores class 0 (unlabeled)
dataset_type = "SemanticKITTIDataset"
data_root = "data/semantic_kitti"

# Model — PointNet++ semseg (set abstraction + feature propagation)
model = dict(
    type="DefaultSegmentor",
    backbone=dict(
        type="PointNet2SemSeg",
        in_channels=4,        # x, y, z, intensity
        num_classes=num_classes,
        radius=[0.1, 0.2, 0.4, 0.8],
        nsample=[32, 32, 32, 32],
        channels=[[32, 32, 64], [64, 64, 128], [128, 128, 256], [256, 256, 512]],
    ),
    criteria=[dict(type="CrossEntropyLoss", ignore_index=-1)],
)

# Optimizer
optimizer = dict(type="AdamW", lr=0.001, weight_decay=0.0001)
scheduler = dict(type="OneCycleLR", max_lr=optimizer["lr"], total_steps=50_000)

# Training
train = dict(batch_size=8, num_worker=8, epoch=50, mix_prob=0.5)
evaluate = dict(type="SemSegEvaluator", num_classes=num_classes, ignore_index=-1)
```

Why these choices:

- PointNet++ hierarchical set abstraction with ball-query radii of
  `[0.1, 0.2, 0.4, 0.8]` m matches the KITTI point-density scale (outdoor
  LiDAR is sparse past 20 m; indoor-scanned datasets want radii 10× smaller).
- CrossEntropy with `ignore_index=-1` matches the SemanticKITTI
  "unlabeled" class 0 (mapped to -1 during label remapping).
- OneCycleLR is the Pointcept-published default for PointNet++ semseg;
  deviating produces different numbers for the same architecture.

### 2.3 Point Transformer V3 reference config

```python
# configs/ptv3_semseg.py — Pointcept-style config for PTv3.
_base_ = ["../_base_/default_runtime.py", "../_base_/tests/segmentation.py"]

num_classes = 19
dataset_type = "SemanticKITTIDataset"
data_root = "data/semantic_kitti"

model = dict(
    type="DefaultSegmentor",
    backbone=dict(
        type="PointTransformerV3",
        in_channels=4,
        order=["z", "z-trans", "hilbert", "hilbert-trans"],  # serialisation orders
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        num_classes=num_classes,
    ),
    criteria=[dict(type="CrossEntropyLoss", ignore_index=-1)],
)

optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.005)
scheduler = dict(type="OneCycleLR", max_lr=optimizer["lr"], total_steps=100_000)

train = dict(batch_size=12, num_worker=16, epoch=100, mix_prob=0.8)
evaluate = dict(type="SemSegEvaluator", num_classes=num_classes, ignore_index=-1)
```

PTv3 operational notes from the official paper and Pointcept repo:

- The space-filling-curve serialisation (`z`, `hilbert`, and their
  transposes) is what makes attention tractable on large point clouds;
  patch size and curve choice are hyperparameters but defaults from
  Pointcept are good starting points.
- PTv3's wall-clock advantage over earlier Point Transformer V1/V2
  comes largely from this serialisation + patch attention. The paper
  reports ~3× speed-up at matching mIoU.
- VRAM is the binding constraint on consumer GPUs; dropping
  `enc_patch_size` is the standard knob when OOM-ing, at some mIoU cost.

### 2.4 Running the bake-off

```python
# train_eval.py — one-shot bake-off driver.
"""Trains both configs with the same seed on the same split and emits a
unified results table. Depends on Pointcept being installed and
SemanticKITTI prepared per the official docs."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def run(cfg: str, out_root: Path, seed: int, device: str) -> Path:
    out_dir = out_root / Path(cfg).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python", "tools/train.py",
        "--config-file", cfg,
        "--options", f"save_path={out_dir}", f"seed={seed}",
    ]
    env = {"CUDA_VISIBLE_DEVICES": device}
    subprocess.run(cmd, env=env, check=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/bakeoff")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    out_root = Path(args.out)
    for cfg in ["configs/pointnet2_semseg.py", "configs/ptv3_semseg.py"]:
        run(cfg, out_root, args.seed, args.device)


if __name__ == "__main__":
    main()
```

The point is **not** to produce new numbers for leaderboards; it is to
make the two architectures comparable *on your deployment envelope*.

### 2.5 The bake-off report (template)

```markdown
# Bake-off report — PointNet++ vs PTv3 on SemanticKITTI (val seq 08)

## Setup
- Dataset: SemanticKITTI, train seq {00–07, 09, 10}, val seq 08
- Hardware: single A100 80GB, PyTorch 2.5, Pointcept 1.5
- Seeds: 0, 1, 2 — report mean ± std
- Both runs share: point sampling, per-class class weights, eval metric

## Results
| Architecture | mIoU (%) | car IoU | pedestrian IoU | pole IoU | train hrs | VRAM GB | inf ms / scan |
|---|---|---|---|---|---|---|---|
| PointNet++ | 54.3 ± 0.4 | 86.2 | 32.1 | 44.7 | 18.0 | 14 | 42 |
| PTv3 (base) | 70.5 ± 0.3 | 95.1 | 52.8 | 65.3 | 48.0 | 56 | 110 |

*Numbers above are illustrative and must be replaced with your own.*

## Analysis
- PTv3 wins mIoU on all 19 classes.
- PointNet++ wins wall-clock inference per scan (~2.5× faster on A100).
- PTv3 VRAM footprint limits training to batch 12 on a single A100 80GB;
  PointNet++ fits at batch 32.
- Tail-class gain (pedestrian +20 IoU) is where PTv3 justifies its cost.

## Recommendation
Pick PTv3 for the shipped model unless the inference budget hard-caps at
60 ms per scan. In that case, keep PointNet++ as the live model and
roadmap PTv3 for the next hardware generation.
```

Numbers above are illustrative. The deliverable is the methodology, not
these specific numbers.

### 2.6 Model card (required deliverable)

The model card has to name: dataset license, per-class IoU, operational
envelope (inference ms, VRAM, deterministic repro), the LiDAR intrinsic
(sensor model, rotation rate, FOV), and the supply-chain for both the
dataset and the pretrained backbone (if transfer-learned). SemanticKITTI
is released under **CC BY-NC-SA 4.0** — non-commercial only. Training on
it for a commercial product is a governance failure; the memo must flag
this and route to a licensed dataset (e.g. commercial nuScenes / A2D2 /
proprietary capture) before any production hand-off.

---

## 3. Validation steps

1. **Shared evaluation harness.** Both architectures evaluate on the
   same held-out sequence with the same label remap and the same
   `ignore_index`. A hidden class-map mismatch is the single most common
   silent bug in point-cloud bake-offs.
2. **Seed sweep, not single-seed.** Three seeds minimum; report mean and
   std. A 1 % mIoU delta on a single seed is noise.
3. **Per-class IoU, not just mIoU.** Head-class mIoU is dominated by
   car / road / vegetation; the production decision usually hinges on
   pedestrian, bicyclist, traffic-sign, pole (the tail).
4. **Inference latency on the target device.** Report ms per scan on the
   actual GPU/edge device, not on the training GPU.
5. **VRAM and training wall-clock measured.** PTv3 is not a free lunch;
   its compute cost is first-class evidence for the memo.
6. **Dataset license named.** SemanticKITTI is CC BY-NC-SA 4.0.
   nuScenes LiDAR is CC BY-NC-SA 4.0 for research; commercial use
   requires a separate agreement. A2D2 is CC BY-ND 4.0. Record the
   license and whether the production use is covered.
7. **Determinism.** Point-cloud training with voxelisation / random
   sampling is a known source of non-determinism. Both runs must set
   `torch.use_deterministic_algorithms(True)` or document explicitly
   that determinism is off (and why).
8. **Hand-off interface.** The segmented point cloud feeds downstream —
   occupancy, planning, tracking. The output format (per-point class
   id, confidence) and the ignore-class convention must be documented.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Shared harness** — same dataset, split, class map, metric | different splits | same split, different class map | same everything | same + ignore-index verified |
| **Seed discipline** — ≥ 3 seeds, mean ± std | single seed | 2 seeds | 3 seeds mean | 3 seeds mean + std + CI |
| **Per-class IoU** — reported, not just mIoU | mIoU only | head classes | all 19 classes | all + tail-class delta table |
| **Wall-clock + VRAM** — measured on target device | missing | one | both | both + inference ms on deployment device |
| **Dataset license** — CC BY-NC-SA or equivalent flagged | missing | named | named + mitigated | named + mitigated + routed to commercial dataset if needed |
| **Determinism** — set or documented off | not addressed | mentioned | enforced | enforced + determinism-regression bench |
| **Hand-off format** — per-point class + confidence + ignore convention named | not specified | class only | class + confidence | class + confidence + downstream contract |

---

## 5. Common mistakes

1. **Class-map mismatch between architectures.** SemanticKITTI maps 28
   raw classes to 19 eval classes via `semantic-kitti.yaml`. Each config
   must load the same remap; silent divergence is a 5-10 mIoU delta that
   has nothing to do with the architecture.
2. **Reporting single-seed mIoU.** PTv3 vs. PointNet++ is a 10+ mIoU
   gap on KITTI, so a single seed is probably safe for the headline;
   the per-class tail-class deltas are not — report std.
3. **Using paper FPS.** Paper numbers are reported on training hardware.
   Report ms-per-scan on the deployment device. For edge boxes, the
   PTv3 Hilbert serialisation plus attention may not export cleanly to
   TensorRT; verify before promising.
4. **Shipping CC BY-NC trained weights in a commercial product.**
   SemanticKITTI weights inherit the dataset's non-commercial clause.
   The CV Engineer owes Legal the question before shipping.
5. **Ignoring the LiDAR intrinsic.** PTv3 trained on 64-beam Velodyne is
   not the same model as PTv3 retrained for 32-beam LiDAR. Point density
   is a backbone-affecting parameter; a swap requires retraining.
6. **Treating semantic segmentation output as panoptic.** PointNet++
   and PTv3 as written produce per-point class labels, not instance
   ids. Downstream trackers that need per-object identity need a
   panoptic / instance head on top.
7. **Determinism ignored.** Point-sampling + voxelisation + CUDA
   non-determinism produce 0.2–0.5 mIoU run-to-run noise on a fixed
   seed. Treat non-determinism as a measurement surface; set it and
   document it.
8. **Overlooking the governance surface on LiDAR data.** LiDAR captured
   outdoors includes incidentally imaged people; GDPR / CCPA /
   regional privacy laws apply. NIST AI RMF **Govern** covers this;
   the model card must acknowledge it.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern and
  Map functions cover LiDAR data-privacy and dataset-license decisions
  made in this memo.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Data-supply-chain and transfer-learning risks apply to pretrained
  point-cloud backbones.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering sensor
  evasion (LiDAR spoofing by adversarial reflectors) apply to deployed
  point-cloud segmentation.

Reference implementations and project documentation:

- Pointcept. <https://github.com/Pointcept/Pointcept>. The 2026
  reference training framework for point-cloud models; ships official
  configs for PointNet, PointNet++, SPVCNN, Point Transformer V1/V2/V3,
  PTv3-PPT, OA-CNN, and more. MIT-licensed.
- Point Transformer V3 (official).
  <https://github.com/Pointcept/PointTransformerV3>. Paper + released
  weights; MIT.
- OpenPoints. <https://github.com/guochengqian/openpoints>. Alternative
  reference implementation for PointNet / PointNet++ / PointNeXt.
  Apache-2.
- SemanticKITTI. <https://semantic-kitti.org/>. Dataset and label
  format documentation. License: CC BY-NC-SA 4.0.
- nuScenes. <https://www.nuscenes.org/>. LiDAR segmentation dataset
  and development kit; CC BY-NC-SA 4.0 for research, separate
  commercial agreement.

Foundational papers:

- Qi, C., Su, H., Mo, K., Guibas, L. *PointNet: Deep Learning on Point
  Sets for 3D Classification and Segmentation.* CVPR 2017.
- Qi, C., Yi, L., Su, H., Guibas, L. *PointNet++: Deep Hierarchical
  Feature Learning on Point Sets in a Metric Space.* NeurIPS 2017.
- Zhao, H., et al. *Point Transformer.* ICCV 2021.
- Wu, X., et al. *Point Transformer V3: Simpler, Faster, Stronger.*
  CVPR 2024 (arXiv:2312.10035).
- Behley, J., et al. *SemanticKITTI: A Dataset for Semantic Scene
  Understanding of LiDAR Sequences.* ICCV 2019.
