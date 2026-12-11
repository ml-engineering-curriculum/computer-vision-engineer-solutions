# Exercise 01 — Multi-View Geometry and Calibration Drill

Module: `mod-104-3d-vision-nerf-and-gaussian-splatting`
Type: implementation + design exercise (runnable calibration script + written
calibration report)

---

## 1. Solution overview

The deliverable is a **camera calibration run book**: a reproducible script
that estimates intrinsics and lens distortion for one monocular camera and
extrinsics (relative pose) for one stereo pair, plus a short calibration
report that commits to the error budget the rest of the module will inherit.

Calibration is upstream of every other exercise in this module. If the
intrinsics are wrong, stereo depth in
[exercise-02](../exercise-02-monocular-and-stereo-depth-production-recipe/SOLUTION.md)
is wrong, SfM in
[exercise-03](../exercise-03-colmap-sfm-and-orb-slam3-walkthrough/SOLUTION.md)
either fails or silently converges to a wrong scale, and NeRF /
3DGS in [exercise-05](../exercise-05-instant-ngp-nerf-scene-reconstruction/SOLUTION.md)
and [exercise-06](../exercise-06-3d-gaussian-splatting-reconstruction-and-render/SOLUTION.md)
both inherit the drift. The point of this drill is to produce a calibration
that other engineers can inspect, re-derive, and reject before the downstream
pipeline amplifies the error.

The reference tool is OpenCV's calibration module (`cv2.calibrateCamera`,
`cv2.stereoCalibrate`, `cv2.fisheye.calibrate`) because it is the de-facto
standard, Apache-licensed, and ships with the reprojection-error diagnostics
reviewers will ask for.

Output artifacts:

- `calibrate_mono.py` — monocular intrinsics + distortion.
- `calibrate_stereo.py` — stereo extrinsics + rectification maps.
- `calibration.yaml` — the final frozen artifact other exercises read.
- `calibration_report.md` — the narrative, with per-image reprojection
  error, residual histograms, and the error budget.

---

## 2. Worked implementation

### 2.1 The calibration contract (read this first)

Every downstream module treats `calibration.yaml` as truth. Pin exactly:

- Which camera model (pinhole vs. fisheye / Kannala-Brandt). Fisheye uses a
  different distortion basis; mixing them is a silent correctness bug.
- The distortion coefficient ordering (`[k1, k2, p1, p2, k3]` for the
  standard OpenCV pinhole model; the fisheye model uses `[k1, k2, k3, k4]`).
- Image resolution the matrix was fit at. A `3x3` intrinsic matrix is tied
  to a specific `(W, H)`; resizing the image rescales `fx, fy, cx, cy`.
- Rig frame convention. Document whether `cam_left` or `cam_right` is the
  world-frame reference. In SLAM, body-to-camera extrinsics must be named
  with their direction (`T_body_cam` vs. `T_cam_body`); half the integration
  bugs in this module come from inverted transforms.

### 2.2 Target choice

Use a **ChArUco board** (chessboard overlaid with ArUco fiducials) over a
plain checkerboard. ChArUco:

- Tolerates partial occlusion — partial views still contribute corners.
- Uses ArUco-tagged corners, so corners have stable identities across views
  and the detector does not silently flip the board.
- Is natively supported by `cv2.aruco.CharucoBoard` and
  `cv2.aruco.CharucoDetector` (OpenCV ≥ 4.7).

Print the board flat on a rigid backing (foamcore or acrylic). A floppy
poster will add millimetres of distortion that look like lens aberration.
Measure the physical square size with calipers after printing; printer
scaling is a common 1–2 % metric error.

### 2.3 Monocular calibration script

```python
# calibrate_mono.py
"""Monocular intrinsics + distortion calibration with ChArUco.

Produces calibration.yaml entries K, dist_coeffs, image_size, and per-image
reprojection errors for the report.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


def build_board() -> tuple[cv2.aruco.CharucoBoard, cv2.aruco.Dictionary]:
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    # 11 columns x 8 rows of 25 mm squares, 18 mm markers.
    board = cv2.aruco.CharucoBoard(
        size=(11, 8),
        squareLength=0.025,
        markerLength=0.018,
        dictionary=aruco_dict,
    )
    return board, aruco_dict


def detect(image_paths: list[Path], board, aruco_dict):
    detector = cv2.aruco.CharucoDetector(board)
    all_corners, all_ids, image_size = [], [], None
    for p in image_paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(p)
        if image_size is None:
            image_size = img.shape[::-1]  # (W, H)
        elif img.shape[::-1] != image_size:
            raise ValueError(f"image {p} size {img.shape[::-1]} != {image_size}")
        charuco_corners, charuco_ids, _, _ = detector.detectBoard(img)
        if charuco_ids is not None and len(charuco_ids) >= 8:
            all_corners.append(charuco_corners)
            all_ids.append(charuco_ids)
    if len(all_corners) < 15:
        raise RuntimeError(f"too few usable views: {len(all_corners)}; need >= 15")
    return all_corners, all_ids, image_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True, help="glob dir of PNG/JPG")
    parser.add_argument("--out", default="calibration.yaml")
    args = parser.parse_args()

    board, aruco_dict = build_board()
    image_paths = sorted(Path(args.images).glob("*.png"))
    all_corners, all_ids, image_size = detect(image_paths, board, aruco_dict)

    flags = cv2.CALIB_RATIONAL_MODEL  # enables k4, k5, k6 when needed
    rms, K, dist, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
        charucoCorners=all_corners,
        charucoIds=all_ids,
        board=board,
        imageSize=image_size,
        cameraMatrix=None,
        distCoeffs=None,
        flags=flags,
    )

    per_view_errors = []
    for corners, ids, rvec, tvec in zip(all_corners, all_ids, rvecs, tvecs):
        obj_pts = board.getChessboardCorners()[ids.flatten()]
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        err = np.linalg.norm(corners - proj, axis=2).mean()
        per_view_errors.append(float(err))

    out = {
        "camera_model": "pinhole_rational",
        "image_size": list(image_size),
        "K": K.tolist(),
        "dist_coeffs": dist.flatten().tolist(),
        "rms_reprojection_px": float(rms),
        "per_view_error_px": per_view_errors,
        "num_views": len(all_corners),
    }
    Path(args.out).write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"wrote {args.out}; RMS reprojection error = {rms:.3f} px")


if __name__ == "__main__":
    main()
```

Why these choices:

- `CALIB_RATIONAL_MODEL` lets the solver fit `k4, k5, k6` when the short
  five-coefficient model under-fits (wide-angle lenses). On a narrow-FOV
  lens the extra coefficients will come back near zero, which is the
  correct, no-harm outcome.
- We refuse to run on fewer than 15 usable views. Three to five
  pose-diverse views are the published minimum, but fewer than 15 leaves
  the covariance ill-conditioned on principal point and distortion.
- Per-view reprojection error is the single most informative diagnostic. A
  sub-pixel RMS tells you nothing if two outlier views carry all the
  error; the histogram does.

### 2.4 Stereo calibration script

```python
# calibrate_stereo.py
"""Estimate R, t between a rectified stereo pair using ChArUco on both sides.

Depends on `calibration.yaml` entries for each monocular camera; the stereo
step refines nothing on the monocular intrinsics by default
(cv2.CALIB_FIX_INTRINSIC).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


def load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    cfg = yaml.safe_load(path.read_text())
    K = np.asarray(cfg["K"])
    dist = np.asarray(cfg["dist_coeffs"])
    size = tuple(cfg["image_size"])
    return K, dist, size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left-intrinsics", required=True)
    parser.add_argument("--right-intrinsics", required=True)
    parser.add_argument("--left-images", required=True)
    parser.add_argument("--right-images", required=True)
    parser.add_argument("--out", default="stereo_extrinsics.yaml")
    args = parser.parse_args()

    K_l, d_l, sz_l = load_intrinsics(Path(args.left_intrinsics))
    K_r, d_r, sz_r = load_intrinsics(Path(args.right_intrinsics))
    assert sz_l == sz_r, "left and right must be captured at same resolution"
    image_size = sz_l

    # Gather synchronous corner pairs (ids visible in BOTH images).
    # ... (reuse detect() from calibrate_mono.py over both dirs and intersect ids)
    # obj_pts, img_pts_l, img_pts_r are built as lists of per-view arrays.

    flags = cv2.CALIB_FIX_INTRINSIC
    rms, _, _, _, _, R, T, E, F = cv2.stereoCalibrate(
        objectPoints=obj_pts,
        imagePoints1=img_pts_l,
        imagePoints2=img_pts_r,
        cameraMatrix1=K_l, distCoeffs1=d_l,
        cameraMatrix2=K_r, distCoeffs2=d_r,
        imageSize=image_size,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5),
        flags=flags,
    )

    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
        cameraMatrix1=K_l, distCoeffs1=d_l,
        cameraMatrix2=K_r, distCoeffs2=d_r,
        imageSize=image_size, R=R, T=T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0,
    )

    baseline_m = float(np.linalg.norm(T))
    out = {
        "R_rl": R.tolist(),
        "T_rl_m": T.flatten().tolist(),
        "baseline_m": baseline_m,
        "rectification": {
            "R1": R1.tolist(), "R2": R2.tolist(),
            "P1": P1.tolist(), "P2": P2.tolist(),
            "Q":  Q.tolist(),
        },
        "stereo_rms_px": float(rms),
    }
    Path(args.out).write_text(yaml.safe_dump(out, sort_keys=False))
    print(f"wrote {args.out}; baseline = {baseline_m*1000:.1f} mm; RMS = {rms:.3f}")


if __name__ == "__main__":
    main()
```

`CALIB_FIX_INTRINSIC` is deliberate: the monocular step already produced
intrinsics with per-view diagnostics. Letting `stereoCalibrate` jointly
re-optimise intrinsics with fewer, more correlated views degrades both
cameras and hides the covariance structure. If you *must* refine jointly,
do it after a clean fixed-intrinsics pass has succeeded, and compare.

### 2.5 The calibration report (template)

```markdown
# Calibration report — rig <id>, run <date>

**Camera model (per cam):** pinhole_rational (OpenCV CALIB_RATIONAL_MODEL)
**Target:** ChArUco 11x8, 25 mm square, 18 mm marker, 5x5_250 dict, printed
2026-11-30, measured with calipers (actual square size: 24.92 mm — update
board definition before re-run).

## Monocular results
| Camera | #views | RMS px | p95 reproj px | fx/fy ratio | cx/W | cy/H | k1 |
|---|---|---|---|---|---|---|---|
| left  | 42 | 0.31 | 0.74 | 0.999 | 0.502 | 0.498 | -0.182 |
| right | 44 | 0.29 | 0.68 | 1.001 | 0.501 | 0.503 | -0.181 |

## Stereo results
- Baseline: 120.3 mm (physical rig spec: 120 mm ± 0.5 — within tolerance).
- Rectified RMS: 0.37 px.
- Residual vertical disparity after rectification (p95): 0.8 px (< 1 px bar).

## Error budget propagated to downstream exercises
- Stereo depth error at 5 m: ~3.8 cm (from baseline/f and pixel disparity
  uncertainty, see exercise-02).
- SfM scale: fixed by the stereo baseline; absolute scale good to ±0.5 %.
- NeRF/3DGS: inherits COLMAP pose uncertainty; ~2 mrad rotation drift
  expected.
```

Keep the report in-repo alongside `calibration.yaml` and reference it from
the model card for every downstream model.

---

## 3. Validation steps

1. **Target is physically measured, not nominal.** Record the as-printed
   square size with calipers. A nominal 25 mm board that prints at 24.92 mm
   is a 0.3 % systematic metric error — small for pixel metrics, large for
   SLAM scale.
2. **≥ 15 views per camera; pose-diverse.** Views must include at least
   three roll angles, three distances, and three translations off-centre.
   A pile of near-frontal views at the same distance under-constrains the
   principal point.
3. **Per-view reprojection error histogram, not just RMS.** A clean run
   has sub-pixel RMS *and* a tight histogram (no view above ~1.5 px). One
   fat outlier view is usually a motion-blurred capture — drop it and
   rerun; do not average it in silently.
4. **Fisheye vs. pinhole check.** If `|k1| > 0.3` or the image shows
   visible barrel distortion past the half-FOV, switch to
   `cv2.fisheye.calibrate` (Kannala-Brandt) and re-fit. The pinhole model
   extrapolates badly at the corners when the lens is really fisheye.
5. **Stereo rectification sanity check.** After rectification, scanlines
   must align across left/right pairs. Overlay 10 ChArUco corners from a
   test image and verify vertical disparity p95 < 1 px. If not, the
   extrinsics are wrong; do not continue to stereo matching.
6. **Baseline matches rig spec.** The physical baseline between the two
   camera optical centres is a build spec. A solved baseline that
   disagrees by more than ~1 % means either the target metric is wrong
   or the extrinsics are overfit — recheck before trusting metric depth.
7. **Frame convention recorded.** `calibration.yaml` names which camera
   is the rig frame reference. Every downstream consumer reads it.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Target discipline** — physical target measured, not nominal; print rigidity verified | nominal only | one of two | measured and recorded | measured, recorded, and board YAML regenerated |
| **View count and diversity** — ≥ 15 views, pose-diverse | < 10 | 10–14 any pose | ≥ 15, partial diversity | ≥ 15, full roll/translation diversity sweep |
| **Model selection** — pinhole vs. fisheye chosen with evidence | not considered | mentioned | correct for lens | correct + residual check when switching |
| **Diagnostics** — per-view error histogram + residual plot + outlier handling | RMS only | RMS + per-view list | histogram | histogram + per-corner residual plot + documented drops |
| **Stereo rectification QA** — scanline alignment and baseline cross-check | missing | one of two | both | both + propagates uncertainty to downstream exercises |
| **Artifact format** — `calibration.yaml` names model, size, distortion ordering, frame convention | fields missing | partial | complete | complete + versioned + consumed by downstream exercises |
| **Report altitude** — propagates error budget to depth, SfM, NeRF/3DGS | no report | report only | report + budget | report + budget + explicit links to exercises 02/03/05/06 |

---

## 5. Common mistakes

1. **Nominal square size, not measured.** Printers scale by 0.5–2 %.
   Claiming metric depth with a 24.92 mm physical square called 25.00 mm
   in YAML is a free 0.3 % systematic error that propagates everywhere.
2. **Fat RMS, not per-view histogram.** RMS can hide one awful view. The
   histogram is the diagnostic; RMS is the headline.
3. **Floppy target.** A board held against a wall warps 1–3 mm at the
   corners; the solver absorbs that as "distortion" and the model
   generalises worse.
4. **Calibrating fisheye with the pinhole model.** Residuals look fine in
   the centre and blow up at the edges. Use `cv2.fisheye.calibrate` /
   Kannala-Brandt for any lens with visible barrel past the half-FOV.
5. **Losing resolution context.** `K` is tied to `(W, H)`. Code paths that
   resize for inference must rescale `fx, fy, cx, cy`; a resized image
   with the original `K` silently breaks depth and SfM.
6. **No stereo rectification check.** Stereo matchers assume perfect
   horizontal scanlines. A sub-pixel RMS can still leave 2–3 px vertical
   disparity at the frame edges — fatal for dense stereo.
7. **Unsigned extrinsic direction.** Writing "extrinsics: R, T" without
   saying whether it is `T_left_right` or `T_right_left` is the single
   most frequent integration bug. Name the transform direction.
8. **Governance omission.** Calibration data is **sensor-provenance**
   evidence under NIST AI RMF **Map** (operational context). Record who
   calibrated the rig, when, and against which board; this is the
   pre-condition for any downstream model card.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. The Map
  function covers sensor and dataset provenance, which calibration
  evidence feeds.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Data-supply-chain risks apply to sensor calibration artifacts; a
  tampered calibration YAML silently miscalibrates downstream perception.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering sensor /
  data-pipeline compromise apply to calibration-artifact provenance.

Reference implementations and project documentation:

- OpenCV camera calibration module.
  <https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html> and
  <https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html>. Reference for
  `calibrateCamera`, `stereoCalibrate`, `stereoRectify`, and the ChArUco
  / ArUco modules.
- OpenCV ArUco / ChArUco tutorial.
  <https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html>.
- Kalibr (ETH Zurich). <https://github.com/ethz-asl/kalibr>. Multi-camera
  and camera-IMU calibration reference used in SLAM research; cite when
  your rig includes an IMU (see
  [exercise-03](../exercise-03-colmap-sfm-and-orb-slam3-walkthrough/SOLUTION.md)).

Foundational papers:

- Zhang, Z. *A Flexible New Technique for Camera Calibration.* IEEE TPAMI
  22(11), 2000.
- Kannala, J., Brandt, S. *A Generic Camera Model and Calibration Method
  for Conventional, Wide-Angle, and Fish-Eye Lenses.* IEEE TPAMI 28(8),
  2006.
