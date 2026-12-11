# Exercise 03 — COLMAP SfM and ORB-SLAM3 Walkthrough

Module: `mod-104-3d-vision-nerf-and-gaussian-splatting`
Type: implementation + design exercise (two runnable pipelines + a comparison
memo + a model card for the resulting 3D artifact)

---

## 1. Solution overview

The deliverable is a **two-track reconstruction walkthrough**: a Structure
from Motion (SfM) pipeline that runs COLMAP end-to-end on a photo set, and
a visual-inertial SLAM pipeline that runs ORB-SLAM3 end-to-end on a stereo
or stereo-inertial sequence. Both produce calibrated camera poses and a
sparse point cloud; the difference is the deployment envelope.

- **COLMAP** is an offline SfM system (Schönberger & Frahm, CVPR 2016). It
  is the de-facto reference for producing camera poses that NeRF and 3DGS
  in [exercise-05](../exercise-05-instant-ngp-nerf-scene-reconstruction/SOLUTION.md)
  and [exercise-06](../exercise-06-3d-gaussian-splatting-reconstruction-and-render/SOLUTION.md)
  will consume.
- **ORB-SLAM3** (Campos et al., 2021) is a real-time SLAM system with
  stereo and visual-inertial support. It is the reference for online
  pose estimation in robotics and AR, where COLMAP's offline cost is
  not an option.

Output artifacts:

- `run_colmap.sh` — reproducible COLMAP shell script.
- `colmap_reconstruction/` — sparse model, optional dense model, undistorted
  images.
- `run_orbslam3.sh` — ORB-SLAM3 invocation against a calibrated sequence.
- `reconstruction_card.md` — the model card required for any downstream
  consumer (NeRF / 3DGS / robotics planner).

---

## 2. Worked implementation

### 2.1 Pre-flight (inherited from exercise-01)

Both tools need calibrated intrinsics. The `calibration.yaml` from
[exercise-01](../exercise-01-multi-view-geometry-and-calibration-drill/SOLUTION.md)
is the source of truth. ORB-SLAM3 reads a camera YAML in a specific
format (see §2.4); COLMAP lets you either auto-estimate intrinsics or
fix them. For rigs you own, fix them; letting COLMAP re-estimate focal
length and principal point introduces an extra unknown that often fights
with pose when images are repetitive.

### 2.2 COLMAP shell pipeline

The 2026 reference is the COLMAP CLI (v3.9+), optionally with the
patch-match dense stereo module. `pycolmap` offers the same bindings in
Python; this walkthrough uses the CLI because the CLI is what the
official COLMAP tutorial documents and what CI can replay unmodified.

```bash
#!/usr/bin/env bash
# run_colmap.sh — end-to-end SfM on a photo directory.
# Reference: https://colmap.github.io/tutorial.html
set -euo pipefail

IMG_DIR="${1:?usage: run_colmap.sh <image_dir> <workspace>}"
WORK="${2:?usage: run_colmap.sh <image_dir> <workspace>}"
DB="${WORK}/database.db"
SPARSE="${WORK}/sparse"
DENSE="${WORK}/dense"

mkdir -p "${SPARSE}" "${DENSE}"

# 1) Feature extraction (SIFT, GPU when available).
colmap feature_extractor \
    --database_path "${DB}" \
    --image_path "${IMG_DIR}" \
    --ImageReader.camera_model OPENCV \
    --ImageReader.single_camera 1 \
    --SiftExtraction.use_gpu 1

# 2) Feature matching. Vocab-tree for > 300 images; exhaustive otherwise.
colmap exhaustive_matcher \
    --database_path "${DB}" \
    --SiftMatching.use_gpu 1

# 3) Incremental Structure-from-Motion.
colmap mapper \
    --database_path "${DB}" \
    --image_path "${IMG_DIR}" \
    --output_path "${SPARSE}" \
    --Mapper.ba_refine_focal_length 0 \
    --Mapper.ba_refine_principal_point 0

# 4) Undistort images for downstream dense stereo / NeRF / 3DGS.
colmap image_undistorter \
    --image_path "${IMG_DIR}" \
    --input_path "${SPARSE}/0" \
    --output_path "${DENSE}" \
    --output_type COLMAP \
    --max_image_size 2000

# 5) (Optional) Dense stereo + fusion. Skip for NeRF/3DGS; they want the
#    sparse cloud + poses, not COLMAP dense.
# colmap patch_match_stereo --workspace_path "${DENSE}" --workspace_format COLMAP
# colmap stereo_fusion --workspace_path "${DENSE}" --workspace_format COLMAP \
#     --input_type geometric --output_path "${DENSE}/fused.ply"

# 6) Export COLMAP model → NeRF / 3DGS consumer formats.
colmap model_converter \
    --input_path "${SPARSE}/0" \
    --output_path "${SPARSE}/0_txt" \
    --output_type TXT
```

Operational notes:

- `OPENCV` camera model matches the OpenCV pinhole + radial-tangential
  distortion you calibrated in exercise-01. If the lens is fisheye, use
  `OPENCV_FISHEYE`; mismatching models silently biases every pose.
- `--single_camera 1` tells COLMAP all images share the same intrinsics.
  If you captured with a single camera (the common NeRF/3DGS case), this
  halves the parameter count and stabilises the solve.
- `ba_refine_focal_length 0` and `ba_refine_principal_point 0` disable
  intrinsic refinement in bundle adjustment. Use with fixed, trusted
  intrinsics; enable only if you did not calibrate in exercise-01.
- The default sequential matcher is wrong for unordered photo sets; for
  ordered sequences (walk-through capture), `colmap sequential_matcher`
  is faster and more accurate than exhaustive matching past ~300 frames.
- For > 1000 frames: switch to `vocab_tree_matcher` with a downloaded
  vocab tree from the COLMAP tutorial page; exhaustive matching is
  quadratic and will dominate wall-clock.

Expected COLMAP output per frame (the artifact NeRF / 3DGS need):

- `cameras.txt` — one row per intrinsic (OpenCV `fx, fy, cx, cy, k1, k2,
  p1, p2`).
- `images.txt` — one row per image with `quaternion (w,x,y,z), tvec,
  camera_id, image_name` and the 2D feature list.
- `points3D.txt` — sparse cloud with 3D point id, XYZ, RGB, per-point
  track (image id, feature id pairs).

These three files are the hand-off to NeRF/3DGS. Keep them unmodified in
the workspace.

### 2.3 Sanity checks on the COLMAP result

```python
# colmap_sanity.py — refuses to hand the model to NeRF/3DGS if it is bad.
import numpy as np
import pycolmap

model = pycolmap.Reconstruction("colmap_reconstruction/sparse/0")

n_images = len(model.images)
n_points = len(model.points3D)
mean_track_length = np.mean([len(p.track.elements) for p in model.points3D.values()])
mean_reproj_error = np.mean([p.error for p in model.points3D.values()])

assert n_images >= 50, f"too few registered images: {n_images}"
assert mean_track_length >= 4, f"mean track length {mean_track_length:.1f} < 4"
assert mean_reproj_error <= 1.0, f"mean reproj error {mean_reproj_error:.2f} px > 1 px"
```

Thresholds are defaults; retune for the specific capture. The point is to
block an unreviewed hand-off, not to find the perfect number.

### 2.4 ORB-SLAM3 setup

ORB-SLAM3 is a research-grade system written in C++ (released under
GPLv3). It has stereo, stereo-inertial, monocular, and monocular-inertial
modes and uses the ORB feature detector with DBoW2 for place recognition.

Camera YAML (stereo):

```yaml
# EuRoC-style stereo YAML for ORB-SLAM3
%YAML:1.0

Camera.type: "PinHole"
Camera.fx: 1200.0
Camera.fy: 1200.0
Camera.cx: 960.0
Camera.cy: 540.0
Camera.k1: -0.182
Camera.k2:  0.041
Camera.p1:  0.0
Camera.p2:  0.0

Camera.width: 1920
Camera.height: 1080
Camera.fps: 20
Camera.RGB: 1
Camera.bf: 144.4   # baseline (m) * fx — stereo-specific

# Right camera and T_LR transform taken from exercise-01 stereo_extrinsics
Camera2.fx: 1200.0
Camera2.fy: 1200.0
Camera2.cx: 960.0
Camera2.cy: 540.0

Tlr: !!opencv-matrix
  rows: 4
  cols: 4
  dt: f
  data: [1.0, 0.0, 0.0, 0.120,
         0.0, 1.0, 0.0, 0.000,
         0.0, 0.0, 1.0, 0.000,
         0.0, 0.0, 0.0, 1.000]

# ORB extractor settings — do not change without testing.
ORBextractor.nFeatures: 1500
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
```

Run script:

```bash
#!/usr/bin/env bash
# run_orbslam3.sh — stereo mode against a calibrated image folder.
set -euo pipefail

ORBSLAM3=/opt/ORB_SLAM3
SEQ_DIR="${1:?usage: run_orbslam3.sh <seq_dir> <yaml>}"
YAML="${2:?usage: run_orbslam3.sh <seq_dir> <yaml>}"
TIMES="${SEQ_DIR}/times.txt"

"${ORBSLAM3}/Examples/Stereo/stereo_euroc" \
    "${ORBSLAM3}/Vocabulary/ORBvoc.txt" \
    "${YAML}" \
    "${SEQ_DIR}/mav0/cam0/data" \
    "${SEQ_DIR}/mav0/cam1/data" \
    "${TIMES}" \
    "run_$(date +%s)"
```

Operational notes:

- ORB-SLAM3 is **GPLv3**. Linking it into a closed-source binary violates
  GPL; the CV Engineer owes Legal a decision here before anything ships.
  For research and internal use, GPL is usually fine; for a SaaS product,
  the GPL network-service argument still applies via linking. Record the
  decision in the reconstruction card.
- The pre-trained `ORBvoc.txt` (DBoW2 vocabulary) is required; it is
  distributed under GPLv3 alongside the code. Do not rebuild from
  scratch casually — the published vocab is tuned for the ORB
  descriptor.
- For monocular-inertial mode, IMU calibration (bias stability,
  noise density) matters more than camera calibration. Use
  Kalibr (<https://github.com/ethz-asl/kalibr>) for camera-IMU
  extrinsics; the Kalibr manual is the practitioner reference.

### 2.5 The reconstruction model card (required deliverable)

```markdown
# Reconstruction model card — scene <id>, run <date>

## Source
- Pipeline: COLMAP 3.9 (incremental SfM)
- Images: 412 at 1920×1080
- Intrinsics: fixed from calibration.yaml hash <...> (exercise-01)
- Capture conditions: single camera, handheld, outdoor, overcast
- Dynamic content: none (static scene policy enforced at capture)

## Solve quality
- Registered images: 404 / 412 (98 %)
- Mean track length: 5.8
- Mean reprojection error: 0.52 px
- Scale: metric, from stereo baseline (exercise-01)

## Hand-off
- cameras.txt / images.txt / points3D.txt released to:
  - exercise-05 (Instant-NGP) under NeRF Studio data format conversion
  - exercise-06 (3DGS) via `convert.py` from the official 3DGS repo

## Governance
- Image copyright: <project-owner>
- Data residency: on-prem; no cloud upload during capture
- License: COLMAP is BSD-licensed (safe for commercial use)
- NIST AI RMF: Map (sensor provenance), Measure (reprojection + registration)
- MITRE ATLAS surfaces: dataset tampering on image inputs → reconstruction
  is deterministic given the images, so image provenance is the surface
```

The model card is non-optional. Any downstream NeRF/3DGS run that cannot
cite it is unauditable.

---

## 3. Validation steps

1. **Intrinsics are fixed and consumed.** The COLMAP camera model and
   distortion match the `calibration.yaml` from exercise-01 bit-for-bit.
   `ba_refine_*` flags are set explicitly; defaults are refined, which is
   wrong when you already calibrated.
2. **Registration rate ≥ 90 %.** If COLMAP drops > 10 % of frames,
   capture is the issue (motion blur, insufficient overlap, textureless
   views). Adding more frames of the same problem will not fix it.
3. **Mean reprojection error ≤ 1 px.** Above that, either calibration is
   stale or dynamic content leaked in. Rerun capture, do not force the
   solve.
4. **Mean track length ≥ 4.** Shorter tracks mean the bundle solve is
   under-constrained on 3D structure. Expect brittle poses.
5. **Scale is documented.** SfM from a monocular camera is scale-free;
   fixing scale from the stereo baseline, a known object size, or a GCP
   must be recorded. NeRF/3DGS consumers that assume "metres" without
   this are shipping a bug.
6. **Static scene assumption documented.** COLMAP has no dynamic-object
   handling. If capture included moving people/cars, either mask them
   out before feature extraction or expect ghosts and drift.
7. **Licensing decision recorded.** ORB-SLAM3 is GPLv3; COLMAP is BSD;
   DAM v2 Metric Large is CC-BY-NC. The reconstruction card names which
   license governs the output artifact.
8. **ATE (absolute trajectory error) reported for SLAM.** For ORB-SLAM3
   on a sequence with a known trajectory (EuRoC MAV ground truth, a
   motion-capture track, or RTK GPS), report ATE RMS before any
   downstream consumer trusts the poses.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Intrinsic discipline** — fixed from calibration.yaml, correct camera model | not pinned | pinned, wrong model | pinned, correct | pinned, correct, with BA-refine flags explicit |
| **Pipeline completeness** — feature extraction → match → mapper → undistort | partial | all stages but default params | all stages with tuned params | all + sanity checks + sequential/vocab matcher chosen by size |
| **Solve diagnostics** — registration %, mean reproj, track length | missing | one metric | two metrics | three metrics + histogram per camera |
| **Scale handling** — scale fixing documented and consumed | ignored | mentioned | documented | documented + propagated to downstream |
| **ORB-SLAM3 setup** — YAML matches calibration, GPL noted | wrong | matches partially | matches fully | matches + ATE reported on a known traj |
| **Dynamic / capture-quality** — static-scene policy, masking, retakes | ignored | mentioned | enforced | enforced + capture retry criteria |
| **Governance** — BSD/GPL/CC licenses named in model card; NIST / OWASP / ATLAS mapped | none | partial | complete | complete + dataset-provenance hash chain |

---

## 5. Common mistakes

1. **Letting COLMAP re-estimate intrinsics.** With a calibrated rig,
   refining focal length and principal point in bundle adjustment adds
   unknowns and often converges to a plausible-but-wrong pose that
   drifts in all downstream NeRF/3DGS training.
2. **Exhaustive matching on > 1000 images.** Wall-clock explodes; vocab
   tree matching is the documented remedy. Setting a 72-hour COLMAP run
   because exhaustive match didn't finish is a common capture-vs-tooling
   confusion.
3. **Ignoring dynamic content.** People walking through a NeRF capture
   produce ghosts and poor registration. Either enforce a static-scene
   capture policy or mask movers (see masking in
   `mod-103/exercise-05`).
4. **Shipping ORB-SLAM3 code in a closed-source product.** GPLv3 is not
   compatible with proprietary linkage. This is a governance surface the
   CV Engineer must flag to Legal before integration, not after.
5. **Treating COLMAP dense stereo as the depth source.** COLMAP's
   patch-match stereo is fine for coarse meshing but is not competitive
   with a calibrated stereo rig or a learned monocular model. Use it
   only when you have no better option (see
   [exercise-02](../exercise-02-monocular-and-stereo-depth-production-recipe/SOLUTION.md)).
6. **Un-anchored scale.** Monocular SfM is scale-free; many NeRF repos
   accept this silently and produce "arbitrary units". Fix scale once
   and document.
7. **Trusting ATE on an un-synced ground truth.** SLAM ATE requires
   time-aligned ground truth. A 20 ms clock offset on EuRoC MAV data
   can produce a 20 cm "error" that is actually a sync bug.
8. **Skipping the reconstruction model card.** NeRF / 3DGS consumers
   need the provenance; without the card, every downstream training
   run is unauditable under NIST AI RMF Map.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. The Map
  function covers dataset and sensor-chain provenance; SfM outputs are
  dataset-tier artifacts for NeRF / 3DGS downstream.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Data-supply-chain risks apply directly to image sets consumed by SfM.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques on training-data
  tampering apply to image-set provenance for SfM/SLAM.

Reference implementations and project documentation:

- COLMAP. <https://colmap.github.io/>. BSD-licensed; the official
  tutorial and CLI reference are canonical.
- pycolmap. <https://github.com/colmap/pycolmap>. Python bindings for
  COLMAP; convenient for sanity checks and NeRF Studio ingestion.
- ORB-SLAM3. <https://github.com/UZ-SLAMLab/ORB_SLAM3>. GPLv3; includes
  pretrained ORB vocabulary and example configs for EuRoC MAV, KITTI,
  TUM-VI datasets.
- Kalibr (ETH Zurich). <https://github.com/ethz-asl/kalibr>. Reference
  camera-IMU calibration for visual-inertial SLAM pipelines.
- NeRF Studio ingestion from COLMAP.
  <https://docs.nerf.studio/quickstart/custom_dataset.html>. Shows the
  exact COLMAP-to-NeRF conversion used in
  [exercise-05](../exercise-05-instant-ngp-nerf-scene-reconstruction/SOLUTION.md).
- Official 3DGS data preparation.
  <https://github.com/graphdeco-inria/gaussian-splatting#before-the-first-run>
  (`convert.py`, which wraps COLMAP). Used in
  [exercise-06](../exercise-06-3d-gaussian-splatting-reconstruction-and-render/SOLUTION.md).

Foundational papers:

- Schönberger, J., Frahm, J.-M. *Structure-from-Motion Revisited.* CVPR
  2016 (COLMAP SfM).
- Schönberger, J., Zheng, E., Frahm, J.-M., Pollefeys, M.
  *Pixelwise View Selection for Unstructured Multi-View Stereo.* ECCV
  2016 (COLMAP dense).
- Campos, C., Elvira, R., Gómez Rodríguez, J. J., Montiel, J. M. M.,
  Tardós, J. D. *ORB-SLAM3: An Accurate Open-Source Library for Visual,
  Visual-Inertial, and Multimap SLAM.* IEEE TRO 37(6), 2021
  (arXiv:2007.11898).
