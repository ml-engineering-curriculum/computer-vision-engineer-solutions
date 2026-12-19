# Exercise 01 — nuScenes Camera–LiDAR Fusion Walkthrough

Module: `mod-110-perception-for-autonomous-systems`
Type: implementation walkthrough (data loader + fusion baseline +
evaluation harness + grading rubric)

---

## 1. Solution overview

The deliverable is a **runnable fusion baseline** on the nuScenes
multimodal dataset that fuses one ring of six surround cameras with
the roof-mounted 32-beam LiDAR, outputs 3D object detections in the
ego frame, and reports nuScenes-protocol metrics on the mini split.

The walkthrough's job is not to beat the leaderboard. Its job is to
**ground the fusion vocabulary** that the rest of the module reuses:

- *Early fusion* — raw LiDAR points are painted with per-point image
  features (point-painting / point-decoration) before any backbone
  runs.
- *Mid-level / feature fusion* — camera features and LiDAR features
  are projected into a shared representation (typically a BEV grid)
  and combined there. BEVFusion is the canonical recipe.
- *Late fusion* — independent per-sensor detectors are run, their
  box outputs are fused with calibration + non-maximum-suppression.
- *Query-based transformer fusion* — a set of object queries attends
  into both modalities. TransFusion is the canonical recipe.

Each strategy has a different failure mode. The walkthrough picks
**BEVFusion-style mid-level fusion** as the primary baseline because
its interface — "image features and LiDAR features in a shared BEV
grid" — is the same one the occupancy predictor in
[exercise-02](../exercise-02-bev-and-occupancy-prediction-recipe/SOLUTION.md)
uses, and because the BEVFusion authors have published a reference
implementation we can read and cite.

Output artifacts (all in-repo):

- `src/data/nuscenes_loader.py` — nuScenes loader using the official
  `nuscenes-devkit`. Loads synchronized camera + LiDAR samples,
  returns calibration (`cam_intrinsic`, `cam_from_lidar`,
  `ego_pose`) in a form the fusion head consumes.
- `src/fusion/bev_backbone.py` — the mid-level BEV-fusion backbone:
  image feature extractor, LiDAR voxel encoder, BEV projection,
  BEV fusion.
- `src/fusion/transfusion_head.py` — an alternative transformer
  detection head, used for the comparison table in the grading
  rubric.
- `src/eval/nuscenes_eval.py` — thin wrapper around the official
  `nuscenes.eval.detection` evaluator so the walkthrough reports
  the canonical mAP + NDS numbers.
- `configs/fusion_mini.yaml` — frozen config for the mini-split
  walkthrough so numbers are reproducible.
- `README.md` — how to run it end-to-end on the mini split.

---

## 2. Worked implementation

### 2.1 Dataset and scope

nuScenes is a multimodal dataset of 1,000 20-second driving scenes
collected in Boston and Singapore, released by Motional (formerly
nuTonomy). Each scene contains:

- 6 cameras covering 360° at ~12 Hz,
- 1 roof-mounted 32-beam LiDAR at 20 Hz,
- 5 radars,
- 6-DOF ego-vehicle pose,
- 3D bounding-box annotations at 2 Hz for 23 object classes
  (collapsed to 10 for the detection benchmark).

Full citation and dataset documentation: Caesar, H. et al.
*nuScenes: A multimodal dataset for autonomous driving.* CVPR 2020.
<https://www.nuscenes.org/nuscenes>.

The walkthrough uses the **mini split** (10 scenes) so the whole
pipeline runs on a single workstation GPU in under an hour. The
same config runs on the full `trainval` split with no code changes
— only a larger `batch_size`, `max_epochs`, and GPU count.

### 2.2 Loader (`nuscenes_loader.py`)

```python
# src/data/nuscenes_loader.py
"""
nuScenes multimodal loader.

Returns, per sample:
  - images:       Dict[camera_name -> Tensor[3, H, W]]
  - points:       Tensor[N, 5]  (x, y, z, intensity, ring)
  - calibration:  Dict with cam_intrinsics, cam_from_lidar, ego_pose
  - targets:      List[dict] in nuScenes detection format

The loader intentionally does NO augmentation. Augmentation lives
in the BEV backbone's transforms module so that geometric augments
(flip, rotate, scale) are applied consistently to points, images,
and annotations.
"""

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from torch.utils.data import Dataset


CAMERAS = [
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]


class NuScenesFusion(Dataset):
    def __init__(self, dataroot: str, version: str = "v1.0-mini",
                 split: str = "mini_train", transform=None):
        self.nusc = NuScenes(version=version, dataroot=dataroot,
                             verbose=False)
        self.sample_tokens = self._collect(split)
        self.transform = transform

    def _collect(self, split: str) -> List[str]:
        # Use the official split helper to avoid redefining the splits.
        from nuscenes.utils.splits import create_splits_scenes
        scenes = create_splits_scenes()[split]
        tokens = []
        for scene in self.nusc.scene:
            if scene["name"] in scenes:
                sample_token = scene["first_sample_token"]
                while sample_token:
                    tokens.append(sample_token)
                    sample_token = self.nusc.get(
                        "sample", sample_token)["next"]
        return tokens

    def __len__(self) -> int:
        return len(self.sample_tokens)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.nusc.get("sample", self.sample_tokens[idx])

        images, intrinsics, cam_from_lidar = {}, {}, {}
        for cam in CAMERAS:
            img, K, T = self._load_camera(sample, cam)
            images[cam] = img
            intrinsics[cam] = K
            cam_from_lidar[cam] = T

        points = self._load_lidar(sample)
        targets = self._load_annotations(sample)
        ego_pose = self._load_ego_pose(sample)

        item = {
            "images": images,
            "points": points,
            "calibration": {
                "cam_intrinsics": intrinsics,
                "cam_from_lidar": cam_from_lidar,
                "ego_pose": ego_pose,
            },
            "targets": targets,
            "sample_token": sample["token"],
        }
        return self.transform(item) if self.transform else item

    # _load_camera / _load_lidar / _load_annotations / _load_ego_pose
    # use the devkit's standard helpers. Sketched here; see the repo
    # for the filled implementation.
```

The loader is intentionally thin. Three conventions it commits to:

1. **Calibration travels with the sample.** Every downstream module
   gets `cam_intrinsic` and `cam_from_lidar` from the same dict; no
   module recomputes calibration from scratch.
2. **No augmentation in the loader.** Fusion augmentations must be
   consistent across modalities (if the scene is flipped, both the
   LiDAR points and the camera images are flipped, and the box
   annotations are flipped the same way). Doing that in the loader
   makes it impossible to later turn augmentation off for eval.
3. **Official splits only.** The `create_splits_scenes()` helper is
   the source of truth; redefining splits downstream is how
   leaderboards get gamed.

### 2.3 Mid-level BEV fusion (`bev_backbone.py`)

The BEV-fusion recipe follows Liu, Z. et al. *BEVFusion: Multi-Task
Multi-Sensor Fusion with Unified Bird's-Eye View Representation.*
ICRA 2023. <https://bevfusion.mit.edu/>. The structure:

```python
# src/fusion/bev_backbone.py  (sketch)
import torch
from torch import nn


class BEVFusionBackbone(nn.Module):
    """
    BEVFusion-style mid-level camera + LiDAR fusion.
      1. Per-camera image encoder (ResNet / Swin) -> image features
      2. Lift image features to BEV using depth distribution (LSS).
      3. LiDAR voxelization + sparse 3D conv -> LiDAR BEV features.
      4. Concatenate camera-BEV and LiDAR-BEV along channel dim.
      5. BEV encoder (2D conv stack) -> fused BEV features.
    The output is a (B, C, H_bev, W_bev) feature map that the
    detection head consumes.
    """

    def __init__(self, img_backbone, lidar_backbone,
                 bev_shape=(180, 180), bev_channels=256):
        super().__init__()
        self.img = img_backbone
        self.lidar = lidar_backbone
        self.lss = LiftSplatShoot(out_channels=bev_channels,
                                  bev_shape=bev_shape)
        self.fuse = nn.Sequential(
            nn.Conv2d(bev_channels * 2, bev_channels, 1),
            nn.GroupNorm(32, bev_channels),
            nn.GELU(),
        )

    def forward(self, batch):
        cam_feats = self._encode_cameras(batch["images"])  # list per cam
        cam_bev = self.lss(cam_feats, batch["calibration"])
        lidar_bev = self.lidar(batch["points"])
        return self.fuse(torch.cat([cam_bev, lidar_bev], dim=1))
```

The LSS ("Lift-Splat-Shoot") step is Philion & Fidler, ECCV 2020
<https://nv-tlabs.github.io/lift-splat-shoot/>. The detection head
is a CenterPoint-style center regression on the BEV grid
(Yin, T. et al. *Center-based 3D Object Detection and Tracking.*
CVPR 2021. <https://github.com/tianweiy/CenterPoint>).

### 2.4 Transformer alternative (`transfusion_head.py`)

The TransFusion head is Bai, X. et al. *TransFusion: Robust LiDAR–
Camera Fusion for 3D Object Detection with Transformers.* CVPR
2022. <https://github.com/XuyangBai/TransFusion>. It replaces the
BEV detection head with a set of object queries that attend first
over LiDAR BEV tokens, then over camera tokens projected via the
calibration. The important property for this walkthrough: it does
*not* require the LSS depth-distribution step, so it is a useful
ablation for teams whose camera depth priors are weak.

The two heads consume the same encoded features; the config picks
one. The grading rubric below includes a line requiring a
comparison table with both heads on the same frozen split.

### 2.5 Evaluation (`nuscenes_eval.py`)

The walkthrough reports nuScenes-protocol metrics only — the
official devkit is the sole evaluator:

```python
# src/eval/nuscenes_eval.py
from nuscenes.eval.detection.evaluate import DetectionEval
from nuscenes.eval.detection.config import config_factory


def run_eval(results_path: str, nusc, eval_set: str, output_dir: str):
    cfg = config_factory("detection_cvpr_2019")
    evaluator = DetectionEval(
        nusc, config=cfg, result_path=results_path,
        eval_set=eval_set, output_dir=output_dir, verbose=False,
    )
    return evaluator.main(render_curves=False)
```

Primary numbers reported (full names from the nuScenes detection
protocol):

- **NDS** (nuScenes Detection Score) — the aggregate.
- **mAP** — mean average precision across the 10 benchmark classes,
  using **centre-distance** matching (not IoU), which is the
  nuScenes convention.
- **mATE / mASE / mAOE / mAVE / mAAE** — the five "True Positive"
  metrics (translation / scale / orientation / velocity / attribute
  error). NDS is a weighted combination.

Reporting these numbers verbatim from the devkit's output is a
hard requirement. Any re-implementation of the evaluation harness
is a protocol failure and is caught by the rubric.

### 2.6 Config (`configs/fusion_mini.yaml`)

```yaml
data:
  dataroot: data/nuscenes/v1.0-mini
  version: v1.0-mini
  train_split: mini_train
  eval_split: mini_val
  image_size: [256, 704]
  voxel_size: [0.075, 0.075, 0.2]
  point_cloud_range: [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]

model:
  head: bevfusion   # or: transfusion
  bev_shape: [180, 180]
  bev_channels: 256
  image_backbone: resnet50
  lidar_backbone: voxelnet_sparse

train:
  optimizer: adamw
  lr: 1.0e-4
  weight_decay: 0.01
  batch_size: 4
  epochs: 20
  grad_clip: 35.0
  augment:
    flip_horizontal: 0.5
    gt_paste: true
    rotate_z: [-0.3925, 0.3925]  # ±π/8

eval:
  protocol: detection_cvpr_2019
  report_classes:
    - car
    - truck
    - bus
    - trailer
    - construction_vehicle
    - pedestrian
    - motorcycle
    - bicycle
    - traffic_cone
    - barrier
```

### 2.7 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Measure 2.1 / 2.3** — identify + evaluate performance metrics | Uses the official nuScenes detection protocol (mAP + NDS); does not invent metrics |
| NIST AI RMF **Measure 2.11** — fairness and bias | Delegated to [exercise-05 of mod-108](../../mod-108-cv-evaluation-robustness-and-safety/exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md); nuScenes itself has limited demographic annotation |
| OWASP ML Top 10 **ML06** — model and data provenance | nuScenes version pinned (`v1.0-mini`), splits read from the devkit helper (not hand-rolled) |
| MITRE ATLAS — technique: *Sensor spoofing* | The late-fusion ablation is used in [exercise-05](../exercise-05-iso-26262-sotif-r157-engineering-slice/SOLUTION.md) as a sensor-drop drill |

---

## 3. Validation steps

1. **Device and devkit smoke test.** Run
   `python -c "from nuscenes.nuscenes import NuScenes; NuScenes(version='v1.0-mini', dataroot='data/nuscenes/v1.0-mini')"`.
   If the devkit cannot find scenes, no fusion will work. The
   devkit is the single source of truth for calibration.
2. **Calibration round-trip.** For a random sample, project the
   LiDAR points into each camera using the loader's calibration.
   Because the nuScenes LiDAR is a 360° sweep and each camera sees
   only a narrow sector, the check must first restrict to points
   with positive camera-frame depth (`z > 0` in the camera frame)
   — points behind the camera, or in a different camera's sector,
   are expected to miss. Then verify ≥90% of those forward-depth
   points land inside the image. A low in-image fraction on the
   forward-depth subset means `cam_from_lidar` is reversed or the
   intrinsics are off. (Exercise 03's exporter reuses this same
   positive-depth gating as its rejection criterion.)
3. **Overfit-one-batch.** With `batch_size=1` and `epochs=200`, the
   model must drive training loss to near-zero on a single sample.
   A model that cannot overfit one batch has an architecture or
   gradient-flow bug; no amount of training data fixes it.
4. **Reproducibility.** Running `train.py --config configs/fusion_mini.yaml --seed 42`
   twice must yield mAP values within ±0.002. Larger drift means a
   non-deterministic data loader or augmentation.
5. **Devkit-report dump.** The final step writes
   `results/eval_summary.json` — the *raw* output of
   `DetectionEval.main`. This is the artefact
   [exercise-06](../exercise-06-perception-contract-to-autonomy-team/SOLUTION.md)
   consumes.
6. **Ablation parity.** The BEVFusion head and TransFusion head
   must be evaluated on the same frozen split with the same seed.
   Reporting one head on `mini_val` and the other on a hand-picked
   scene subset is grounds for the "ablation gaming" failure in the
   rubric.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Loader correctness** — official splits, devkit calibration | ad-hoc loader | official splits | splits + devkit calibration | splits + devkit calibration + calibration round-trip test |
| **Fusion level is explicit** — the plan names which fusion level is used and why | unstated | named | named + rationale | named + rationale + ablation vs. one alternative |
| **Head choice is justified** — BEVFusion vs TransFusion vs late-fusion | one head, no rationale | one head, written rationale | two heads compared | two heads compared on same frozen split with CI |
| **Metrics come from the devkit** — NDS, mAP, mATE/mASE/mAOE/mAVE/mAAE | no metrics | one metric | all five TP metrics | all five + NDS + mAP, from devkit JSON |
| **Config is frozen** — single YAML, versioned, hashable | no config | partial | full YAML | full YAML + hash in result JSON |
| **Reproducibility** — seed + CI-reproducibility test | no seeding | seeded | seeded + one-rerun check | seeded + two-rerun CI drift ≤ 0.002 |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Re-implementing the nuScenes evaluation harness instead of using
  `nuscenes.eval.detection.evaluate`.
- Mixing splits (training on `mini_val`, evaluating on scenes
  cherry-picked by hand).
- Reporting IoU-based matching for nuScenes detection — the
  protocol is centre-distance.
- A fusion backbone that silently drops a camera if calibration is
  missing. Calibration completeness is a precondition; a missing
  calibration must fail loudly.

---

## 5. Common mistakes

1. **Re-implementing the devkit.** Teams write their own
   `NuScenes` parser because the official one is slow to initialise.
   The slow initialisation is a fixed cost paid once per process;
   re-implementing it drifts from the leaderboard definition and
   the field cannot compare numbers.
2. **Centre-distance vs IoU matching.** KITTI uses IoU matching for
   detection; nuScenes uses centre-distance. Using IoU-matching mAP
   on nuScenes produces numbers that look lower than the leaderboard
   for reasons that have nothing to do with the model.
3. **Augmentation inconsistency.** Flipping the LiDAR points but
   not the camera image (or flipping both but not flipping the
   annotations) silently destroys supervision. Fusion augments must
   be applied to all three streams as a unit.
4. **Depth prior for LSS not pinned.** The Lift-Splat-Shoot step
   depends on a learned depth distribution. Without a pinned
   initialisation (or at least a pinned depth-range), the
   camera-only ablation is non-reproducible.
5. **Late fusion claimed as "fusion."** Running a camera detector
   and a LiDAR detector and NMS-ing the boxes is late fusion. It is
   a valid baseline — but it is not what the module means by
   "fusion," and reporting it under the fusion heading is a scope
   error.
6. **Reporting cherry-picked scenes.** The nuScenes `mini_val`
   split is small enough that a bad model can look good on a
   subset. The rubric requires the full `mini_val` split for the
   walkthrough; `val` for full-scale work.
7. **No calibration round-trip test.** The single most common
   source of silent fusion failure is a flipped calibration matrix.
   A 30-line unit test prevents a week of debugging.
8. **Treating the LiDAR as a depth sensor and nothing else.** LiDAR
   returns are sparse at range; camera features are dense. The
   whole point of fusion is to resolve this asymmetry, which is why
   the BEV grid is the fusion space — LiDAR and camera features
   both reach the BEV at full resolution.

---

## 6. References

Official dataset and devkit:

- Caesar, H. et al. *nuScenes: A multimodal dataset for autonomous
  driving.* CVPR 2020. <https://www.nuscenes.org/nuscenes>.
- `nuscenes-devkit` reference implementation:
  <https://github.com/nutonomy/nuscenes-devkit>. The detection
  evaluator (`nuscenes.eval.detection.evaluate`) is the only
  allowed evaluator for the metrics reported here.

Canonical fusion architectures:

- Liu, Z. et al. *BEVFusion: Multi-Task Multi-Sensor Fusion with
  Unified Bird's-Eye View Representation.* ICRA 2023.
  <https://bevfusion.mit.edu/>. Reference implementation at
  <https://github.com/mit-han-lab/bevfusion>.
- Bai, X. et al. *TransFusion: Robust LiDAR–Camera Fusion for 3D
  Object Detection with Transformers.* CVPR 2022.
  <https://github.com/XuyangBai/TransFusion>.
- Philion, J. and Fidler, S. *Lift, Splat, Shoot: Encoding Images
  from Arbitrary Camera Rigs by Implicitly Unprojecting to 3D.*
  ECCV 2020. <https://nv-tlabs.github.io/lift-splat-shoot/>.
- Yin, T. et al. *Center-based 3D Object Detection and Tracking.*
  CVPR 2021. <https://github.com/tianweiy/CenterPoint>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Downstream exercises that consume this baseline:

- [exercise-02](../exercise-02-bev-and-occupancy-prediction-recipe/SOLUTION.md)
  extends the BEV backbone into a 3D occupancy predictor.
- [exercise-03](../exercise-03-isaac-sim-sim-to-real-recipe/SOLUTION.md)
  trains the same backbone on Isaac-Sim-generated data and
  compares against the nuScenes baseline reported here.
- [exercise-05](../exercise-05-iso-26262-sotif-r157-engineering-slice/SOLUTION.md)
  uses the frozen `fusion_mini.yaml` and devkit report as the
  item-level evidence for the safety-case worksheet.
- [exercise-06](../exercise-06-perception-contract-to-autonomy-team/SOLUTION.md)
  publishes the detections against the perception-to-autonomy
  interface contract.
