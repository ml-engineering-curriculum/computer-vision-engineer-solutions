# Exercise 02 — BEV + Occupancy Prediction Recipe

Module: `mod-110-perception-for-autonomous-systems`
Type: implementation recipe (BEV detector + 3D occupancy
predictor + evaluation harness + grading rubric)

---

## 1. Solution overview

The deliverable is a **BEV + occupancy prediction recipe** that
extends the fusion backbone from
[exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md)
into two prediction heads:

1. A **BEV object-detection head** evaluated on nuScenes.
2. A **3D occupancy head** evaluated on the Occ3D-nuScenes benchmark.

The recipe grounds a second fusion vocabulary term — "the BEV
representation is not the output; it is the *substrate*." Detection
and occupancy are two decoders on top of the same BEV substrate.
This is the structural move behind BEVFormer (for BEV detection
from cameras) and Occ3D / OccNet / SurroundOcc (for occupancy).

Design claims the recipe commits to:

1. **One backbone, two heads.** The BEV features feed both the
   detection head and the occupancy head. Teams that train two
   independent networks pay 2× the inference cost at serving time
   and lose the ability to have one head's loss inform the other.
2. **Occupancy is not detection with voxels.** Detection asks
   "where are the objects, and what are they?" Occupancy asks
   "which voxels in a 3D grid are filled, and with what semantic
   class?" The two tasks disagree on how to score a false negative
   on a pedestrian: detection says "missed the box," occupancy
   says "flipped these voxels free when they should be occupied."
3. **The occupancy grid is the geometry contract to the planner.**
   Downstream [exercise-06](../exercise-06-perception-contract-to-autonomy-team/SOLUTION.md)
   publishes both a detection list and an occupancy grid; the two
   are *not* redundant, and the planner is required to consume
   both.
4. **Metrics are from the benchmarks, not invented.** Detection
   uses nuScenes NDS / mAP (centre-distance matching, same as in
   exercise-01). Occupancy uses the mean-IoU-over-classes score
   published with Occ3D-nuScenes.

Output artifacts (all in-repo):

- `src/models/bev_backbone.py` — the shared BEV substrate (reused
  from exercise-01, with the 3D voxel-feature output enabled).
- `src/heads/bev_detection_head.py` — BEV detection head (reused /
  slightly adapted from exercise-01).
- `src/heads/occupancy_head.py` — 3D occupancy head that regresses
  per-voxel semantic classes.
- `src/eval/occupancy_eval.py` — thin wrapper around the Occ3D
  evaluator (mean-IoU over semantic classes, matched against the
  Occ3D-nuScenes ground truth).
- `configs/bev_occ_mini.yaml` — frozen config for the mini-split
  walkthrough.
- `README.md` — how to run detection-only, occupancy-only, and
  joint-training variants.

---

## 2. Worked implementation

### 2.1 The BEV substrate (recap)

The BEV substrate is a tensor `F ∈ R^{B × C × H_bev × W_bev}` plus,
for occupancy, a lifted 3D feature tensor `V ∈ R^{B × C × Z × H × W}`
indexed by voxel. The two heads consume these differently:

- The **detection head** consumes `F` and regresses per-cell
  centre-ness, size, heading, velocity, and class logits
  (CenterPoint-style; see
  [exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md)
  §2.3).
- The **occupancy head** consumes `V` and regresses per-voxel
  occupancy + semantic class.

To build `V` from `F`, the recipe uses a learned height
distribution (a 1D analog of the LSS depth distribution), following
the structure in OccNet / SurroundOcc. This is a design choice —
the alternative is to voxelise the LiDAR directly and skip the
height distribution. The recipe runs both as an ablation.

### 2.2 Occupancy head (`occupancy_head.py`)

The occupancy benchmark the recipe trains against is
**Occ3D-nuScenes** (Tian, X. et al. *Occ3D: A Large-Scale 3D
Occupancy Prediction Benchmark for Autonomous Driving.* NeurIPS
Datasets & Benchmarks 2023. <https://tsinghua-mars-lab.github.io/Occ3D/>).

- Voxel grid: 200 × 200 × 16 voxels around the ego vehicle.
- Voxel size: 0.4 m in the horizontal plane, 0.4 m in height.
- Grid extent: ±40 m in X, ±40 m in Y, −1 m to +5.4 m in Z (these
  are the benchmark defaults; the recipe pins them in the config).
- Classes: 18 output channels total — the 17 Occ3D-nuScenes
  semantic IDs (0–16, drawn from the nuScenes LiDAR-seg taxonomy)
  plus the `free` label at ID 17. The released Occ3D-nuScenes
  labels use this exact 0..17 ID layout; a 17-channel head would
  raise an out-of-bounds error on `free` voxels under cross-entropy.

Head sketch:

```python
# src/heads/occupancy_head.py
import torch
from torch import nn


class OccupancyHead(nn.Module):
    """
    Predicts per-voxel semantic occupancy on the Occ3D-nuScenes grid.

    Input:  V -- (B, C, Z, H, W) voxel features from the BEV substrate.
    Output: logits -- (B, K, Z, H, W) per-voxel class logits over K
            Occ3D-nuScenes classes (17 semantic IDs 0–16 + `free`
            at ID 17 = 18 total).
    """

    def __init__(self, in_channels: int, num_classes: int = 18):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, 3, padding=1),
            nn.GroupNorm(32, in_channels),
            nn.GELU(),
            nn.Conv3d(in_channels, in_channels, 3, padding=1),
            nn.GroupNorm(32, in_channels),
            nn.GELU(),
            nn.Conv3d(in_channels, num_classes, 1),
        )

    def forward(self, voxels: torch.Tensor) -> torch.Tensor:
        return self.decoder(voxels)

    @staticmethod
    def loss(logits, targets, ignore_index: int = 255):
        # Cross-entropy with ignore for unlabelled voxels. Occ3D
        # releases per-voxel semantic labels; unlabelled voxels are
        # set to `ignore_index` by the Occ3D loader.
        return nn.functional.cross_entropy(
            logits, targets, ignore_index=ignore_index)
```

Two design choices to flag in the writeup:

1. **Per-voxel softmax, not per-voxel sigmoid.** Occupancy is a
   semantic segmentation problem, not independent binary
   detections per class. A free voxel competes with "car" in the
   softmax so that the model cannot simultaneously predict the
   voxel is free *and* a car.
2. **Ignore-index for unlabelled voxels.** Occ3D's labels are
   dense but imperfect at long range and near occlusions. The
   `ignore_index` mechanism excludes those voxels from the loss
   rather than training the model to predict `free` where the
   benchmark did not supervise.

### 2.3 Joint training

The joint loss is a sum of the detection loss and the occupancy
loss, both normalised to unit scale:

```
L = λ_det * L_det / sg(L_det)  +  λ_occ * L_occ / sg(L_occ)
```

where `sg(·)` is a stop-gradient on a running estimate of the mean.
This is equivalent to scale-free loss balancing; without it the
much larger occupancy loss drowns out the detection gradient. The
coefficients the config ships with are `λ_det = 1.0, λ_occ = 1.0`,
and the writeup shows the sensitivity table for 0.5 / 1.0 / 2.0.

Alternative schedules the recipe lists but does not recommend:

- **Pretrain-then-finetune.** Train occupancy first, then freeze
  the backbone and train the detection head. Loses the ability for
  detection supervision to improve occupancy and is strictly
  worse on both benchmarks in practice.
- **GradNorm / dynamic weighting.** Works but adds a hyperparameter
  the recipe would rather not own. The scale-free sum above is
  "good enough" and its failure modes are visible in the loss
  dashboards.

### 2.4 Evaluation harness

Detection: unchanged from
[exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md)
— report NDS and mAP (centre-distance) from the devkit, plus the
five TP metrics.

Occupancy: use the Occ3D-nuScenes evaluation protocol — report
**mean-IoU over the 16 semantic classes** on the official val
split. Unlabelled voxels are excluded from the IoU computation.
The protocol script lives in the Occ3D repo; the recipe calls it
rather than reimplementing it.

```python
# src/eval/occupancy_eval.py
from occ3d.eval import OccEval   # from the Occ3D-nuScenes repo


def run_occupancy_eval(predictions_dir: str, gt_dir: str,
                       output_dir: str) -> dict:
    evaluator = OccEval(
        predictions_dir=predictions_dir,
        ground_truth_dir=gt_dir,
        output_dir=output_dir,
    )
    return evaluator.run()
```

> **Pin-before-merge note.** Confirm that the Occ3D-nuScenes
> public eval API is exposed as `OccEval` with these constructor
> kwargs; the public reference lists mIoU as the headline metric
> but the class name and signature should be verified against the
> released repo before merging.

### 2.5 Config (`configs/bev_occ_mini.yaml`)

```yaml
data:
  dataroot: data/nuscenes/v1.0-mini
  occ3d_dataroot: data/occ3d-nuscenes/mini
  version: v1.0-mini
  image_size: [256, 704]
  voxel_size: [0.4, 0.4, 0.4]           # Occ3D grid
  point_cloud_range: [-40.0, -40.0, -1.0, 40.0, 40.0, 5.4]

model:
  backbone: bevfusion                   # reused from exercise-01
  bev_shape: [200, 200]                 # matches Occ3D X/Y count
  bev_channels: 256
  voxel_channels: 64                    # lifted 3D features
  heads:
    detection:
      enabled: true
      type: centerpoint
      report_classes: [car, truck, bus, trailer, construction_vehicle,
                       pedestrian, motorcycle, bicycle,
                       traffic_cone, barrier]
    occupancy:
      enabled: true
      num_classes: 18                   # Occ3D IDs 0–16 (semantic) + 17 (free)
      ignore_index: 255

train:
  optimizer: adamw
  lr: 1.0e-4
  weight_decay: 0.01
  batch_size: 4
  epochs: 20
  loss_balance:
    detection: 1.0
    occupancy: 1.0

eval:
  detection:
    protocol: detection_cvpr_2019
  occupancy:
    protocol: occ3d_nuscenes
    headline: mIoU
```

### 2.6 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Measure 2.1 / 2.3** — identify + evaluate performance | Uses two published benchmarks (nuScenes detection and Occ3D-nuScenes) with their official metrics |
| NIST AI RMF **Measure 2.6** — AI system is fit for purpose | Two heads force the recipe to report on *both* object-level and geometry-level performance, which is what a planner consumes |
| OWASP ML Top 10 **ML06** — model and data provenance | Occ3D version pinned; nuScenes version pinned; evaluator loaded from the released repo, not forked |
| MITRE ATLAS — *ML Model Degradation* | Joint training exposes the metric trade-off explicitly; a release that improves mAP by degrading mIoU is flagged by the rubric |

---

## 3. Validation steps

1. **Occupancy GT loader sanity.** For a random sample, render the
   Occ3D ground-truth voxel grid and overlay it on the LiDAR
   points. Occupied voxels must contain points (modulo
   quantisation). If the overlay looks shifted, the ego-frame
   alignment is wrong.
2. **Detection-only ablation.** Disable the occupancy head and run
   detection training. The NDS at the end of this ablation must be
   within ±0.01 of the exercise-01 baseline. A larger gap means
   the backbone has drifted; the shared substrate is not supposed
   to change.
3. **Occupancy-only ablation.** Disable the detection head; the
   mIoU ceiling with occupancy-only training is the "no joint
   training" baseline the joint model is compared against.
4. **Joint training.** Both heads enabled, loss balance as in
   §2.3. The recipe passes if joint-training NDS is not more than
   0.02 below detection-only NDS, and joint-training mIoU is not
   more than 0.01 below occupancy-only mIoU. Larger drops mean
   loss balancing is broken.
5. **Overfit-one-batch (both heads).** Both heads must drive
   training loss to near-zero on a single sample. This catches
   gradient-flow bugs that are specific to the 3D decoder.
6. **Devkit + Occ3D report dump.** Final step writes
   `results/det_summary.json` (nuScenes devkit output) and
   `results/occ_summary.json` (Occ3D evaluator output). Both are
   consumed by [exercise-06](../exercise-06-perception-contract-to-autonomy-team/SOLUTION.md).

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **One backbone, two heads** — the recipe explicitly reuses the BEV substrate | two independent models | shared backbone, hand-coded | shared backbone with ablations | shared backbone + joint training + ablation table |
| **Benchmark fidelity** — detection + occupancy metrics come from released evaluators | neither | one | both | both + pinned versions |
| **Loss balancing** — explicit, justified, reproducible | missing | named | named + rationale | named + rationale + sensitivity table |
| **Joint vs. per-head ablations** — no cherry-picking | one number | per-head only | per-head + joint | per-head + joint + regression check |
| **Occ3D config pinned** — voxel size, grid extent, class list | none | partial | complete | complete + `ignore_index` behaviour documented |
| **Reproducibility** — seeds + CI drift bound | no seeding | seeded | seeded + rerun check | seeded + two-rerun drift ≤ 0.002 on both metrics |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Re-implementing the Occ3D mIoU evaluator instead of calling the
  published one.
- Reporting IoU-matching mAP on nuScenes (the protocol is
  centre-distance).
- Sigmoid per-class occupancy instead of softmax over `free` +
  semantic classes.
- Training the occupancy head on free voxels under the
  `ignore_index` (i.e., using 255-labelled voxels as if they were
  free); this is a silent label-leakage bug.

---

## 5. Common mistakes

1. **Treating occupancy as detection-with-voxels.** A pedestrian
   is a handful of voxels. Scoring occupancy with box IoU
   understates the importance of thin, filled geometry. Use
   per-voxel mIoU.
2. **Sigmoid per-class vs. softmax.** Per-class sigmoids let the
   model predict a voxel is both `free` and `car`. The Occ3D
   benchmark's `free` class is a real class; softmax is the right
   decoder.
3. **Voxel grid mismatch.** The Occ3D grid is 200 × 200 × 16 with
   0.4 m voxels and X/Y range ±40 m. Training on ±54 m (the
   detection range from exercise-01) silently truncates the grid.
   The recipe pins the Occ3D grid in `configs/bev_occ_mini.yaml`.
4. **Loss balancing with hand-picked coefficients.** The scale of
   the detection and occupancy losses differs by ~100× before
   normalisation. Picking `λ_occ = 0.01` by trial-and-error works
   on the mini split and fails on the full split. Use a
   scale-free balancer.
5. **Pretrain-then-freeze.** Freezing the backbone after
   pretraining on occupancy is a common speed-up — but it loses
   the ability of the detection supervision to refine shared
   features and is strictly worse on both benchmarks.
6. **Reporting mIoU without excluding unlabelled voxels.** Occ3D
   publishes an ignore list for voxels where the benchmark could
   not verify the label. Including them in the denominator
   inflates both the model's apparent success and the ceiling.
7. **Ignoring the Z axis in BEV.** A BEV detector often lifts
   height from a 1-D head; an occupancy predictor needs the full
   Z axis. Teams that reuse the 1-D height head for occupancy are
   effectively projecting the ground truth into 2D and calling it
   occupancy.
8. **Mismatched taxonomies.** The 10-class detection taxonomy is
   not the 16-class Occ3D semantic taxonomy. The recipe never
   collapses one to the other; the two heads report against their
   own benchmark's class list.

---

## 6. References

Official benchmarks:

- Caesar, H. et al. *nuScenes: A multimodal dataset for autonomous
  driving.* CVPR 2020. <https://www.nuscenes.org/nuscenes>.
- Tian, X. et al. *Occ3D: A Large-Scale 3D Occupancy Prediction
  Benchmark for Autonomous Driving.* NeurIPS Datasets &
  Benchmarks 2023. <https://tsinghua-mars-lab.github.io/Occ3D/>.
  Reference implementation and evaluator are released by the
  authors on the project page.

Canonical architectures:

- Li, Z. et al. *BEVFormer: Learning Bird's-Eye-View Representation
  from Multi-Camera Images via Spatiotemporal Transformers.* ECCV
  2022. <https://github.com/fundamentalvision/BEVFormer>.
- Wei, Y. et al. *SurroundOcc: Multi-Camera 3D Occupancy
  Prediction for Autonomous Driving.* ICCV 2023.
  <https://github.com/weiyithu/SurroundOcc>.
- Tong, W. et al. *Scene as Occupancy (OccNet).* ICCV 2023.
  <https://github.com/OpenDriveLab/OccNet>.
- Liu, Z. et al. *BEVFusion: Multi-Task Multi-Sensor Fusion with
  Unified Bird's-Eye View Representation.* ICRA 2023.
  <https://bevfusion.mit.edu/>. Used here as the shared backbone.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Upstream / downstream exercises:

- [exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md)
  — the fusion backbone this recipe extends.
- [exercise-03](../exercise-03-isaac-sim-sim-to-real-recipe/SOLUTION.md)
  — synthesises additional training data for the occupancy head.
- [exercise-05](../exercise-05-iso-26262-sotif-r157-engineering-slice/SOLUTION.md)
  — uses the joint eval results as the performance leg of the
  SOTIF case.
- [exercise-06](../exercise-06-perception-contract-to-autonomy-team/SOLUTION.md)
  — publishes the detections *and* the occupancy grid on the
  perception-to-autonomy interface.
