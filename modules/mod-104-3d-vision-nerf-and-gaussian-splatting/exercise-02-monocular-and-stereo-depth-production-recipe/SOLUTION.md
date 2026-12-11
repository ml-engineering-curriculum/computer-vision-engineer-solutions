# Exercise 02 — Monocular and Stereo Depth: The Production Recipe

Module: `mod-104-3d-vision-nerf-and-gaussian-splatting`
Type: implementation + design exercise (two runnable pipelines + a comparison
memo that commits to the production path)

---

## 1. Solution overview

The deliverable is a **two-track depth recipe**: one monocular pipeline using
a 2026-era learned depth model (Depth Anything V2 is the reference), one
classical stereo pipeline using OpenCV's semi-global matcher, and a short
memo that picks one — or both — for the production task.

Monocular depth and stereo depth answer different questions. Monocular
produces **relative or metric-affine** depth from a single RGB frame and
generalises to new scenes zero-shot; stereo produces **metric** depth with
scale fixed by the baseline from
[exercise-01](../exercise-01-multi-view-geometry-and-calibration-drill/SOLUTION.md)
but needs a calibrated rig and textured scenes. Picking one as "the depth
model" is almost always wrong; the production answer is usually a fused
pipeline where stereo provides metric anchors and monocular fills textureless
regions.

Output artifacts:

- `mono_depth_infer.py` — Depth Anything V2 inference and post-processing.
- `stereo_sgbm.py` — stereo semi-global block matching + WLS filter.
- `fuse_depth.py` — monocular-scale-aligned-to-stereo fused depth.
- `evaluate_depth.py` — AbsRel, RMSE, δ<1.25, per-slice metrics on a labelled
  depth hold-out.
- `depth_recipe_memo.md` — the production decision.

---

## 2. Worked implementation

### 2.1 Metric framing (before any model runs)

A depth pipeline is characterised by four numbers, in order:

1. **Range** — near and far planes the application cares about.
2. **Resolution** — pixels per metre at the typical working distance.
3. **Reliability** — fraction of pixels where depth is actually valid
   (textureless, occluded, specular, dynamic regions push this down).
4. **Error budget** — AbsRel and RMSE *per slice* (near / mid / far),
   not just global.

Depth Anything V2 and OpenCV SGBM have very different profiles on all
four. Write the memo with numbers, not adjectives.

### 2.2 Monocular depth with Depth Anything V2

Depth Anything V2 (DAM v2; Yang et al., 2024) is the reference 2026 open
monocular depth model, released as `Depth-Anything-V2-{S,B,L}` in the
official Hugging Face repo under Apache-2 (for the Small/Base) and
CC-BY-NC-4.0 (for the Large metric variant — commercial use blocked). Check
the exact license on the specific checkpoint before shipping; the metric
variants are governed differently from the relative-depth variants.

```python
# mono_depth_infer.py
"""Depth Anything V2 inference with Hugging Face transformers.

Produces float32 depth maps in the model's native units (relative inverse
depth unless a metric variant is used), plus a mask of invalid pixels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument(
        "--model",
        default="depth-anything/Depth-Anything-V2-Base-hf",
        help="hub id; use a -Metric variant for scale-aware depth",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    proc = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForDepthEstimation.from_pretrained(args.model).to(args.device).eval()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(Path(args.images).glob("*.png")):
        img = Image.open(path).convert("RGB")
        inputs = proc(images=img, return_tensors="pt").to(args.device)
        with torch.inference_mode():
            pred = model(**inputs).predicted_depth  # (1, H', W')

        depth = torch.nn.functional.interpolate(
            pred.unsqueeze(1),
            size=img.size[::-1],
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy().astype(np.float32)

        np.save(out_dir / f"{path.stem}.npy", depth)

    print(f"wrote {len(list(out_dir.glob('*.npy')))} depth maps to {out_dir}")


if __name__ == "__main__":
    main()
```

Key facts about DAM v2 output (from the official model card at
<https://huggingface.co/depth-anything>):

- The non-metric variants return **inverse relative depth**. Larger values
  are closer. Take `1 / depth` only after masking non-positive pixels;
  the model does not emit zeros, but downstream float ops can.
- The metric variants (`-Metric-Hypersim-Large`, `-Metric-VKITTI-Large`)
  return depth in metres but are **domain-specific** — indoor (Hypersim)
  vs. outdoor (VKITTI). Using the outdoor variant on indoor imagery or
  vice-versa produces a confident-looking but systematically wrong metric
  scale.
- Input resolution matters. The model expects multiples of 14 (DINOv2
  patch size). The processor handles this, but preserving aspect ratio
  is worth checking on wide-aspect camera feeds.

### 2.3 Stereo depth with OpenCV SGBM

OpenCV's `StereoSGBM` is the 2026 production classical reference for
calibrated-rig stereo: fast, deterministic, no training data.

```python
# stereo_sgbm.py
"""Rectified-stereo SGBM + WLS filter for dense depth on a calibrated rig.

Consumes calibration.yaml + stereo_extrinsics.yaml from exercise-01.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


def build_matcher(num_disp: int = 128, block_size: int = 5) -> cv2.StereoSGBM:
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,          # must be divisible by 16
        blockSize=block_size,
        P1=8 * 3 * block_size ** 2,
        P2=32 * 3 * block_size ** 2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--intrinsics", required=True, help="left intrinsics yaml")
    parser.add_argument("--stereo", required=True, help="stereo_extrinsics.yaml")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    intr = yaml.safe_load(Path(args.intrinsics).read_text())
    stereo = yaml.safe_load(Path(args.stereo).read_text())
    K = np.asarray(intr["K"])
    baseline_m = float(stereo["baseline_m"])
    f = float(K[0, 0])

    left = cv2.imread(args.left, cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(args.right, cv2.IMREAD_GRAYSCALE)

    sgbm_l = build_matcher()
    sgbm_r = cv2.ximgproc.createRightMatcher(sgbm_l)
    wls = cv2.ximgproc.createDisparityWLSFilter(matcher_left=sgbm_l)
    wls.setLambda(8000.0)
    wls.setSigmaColor(1.5)

    disp_l = sgbm_l.compute(left, right).astype(np.float32) / 16.0
    disp_r = sgbm_r.compute(right, left).astype(np.float32) / 16.0
    disp = wls.filter(disp_l, left, None, disp_r)

    valid = disp > 0
    depth = np.zeros_like(disp)
    depth[valid] = (f * baseline_m) / disp[valid]  # Z = f * B / d (metres)

    np.save(args.out, depth)
    np.save(args.out.replace(".npy", "_valid.npy"), valid)
    print(f"depth p50 = {np.median(depth[valid]):.2f} m; valid frac = {valid.mean():.2%}")


if __name__ == "__main__":
    main()
```

Why these numbers:

- `numDisparities=128` sets the maximum disparity the matcher searches.
  Depth range follows directly: with `f = 1200 px` and `B = 120 mm`, the
  closest point `Z_min = f*B/numDisp = 1.125 m`. If the camera sees
  nearer objects, raise `numDisparities` (always a multiple of 16).
- `P1` and `P2` are the smoothness penalties. The `8*ch*block^2` and
  `32*ch*block^2` form is the OpenCV-documented default and a good
  starting point; retune only if a specific scene regime demands it.
- The WLS filter (left/right matching + edge-aware filtering) is the
  pragmatic fix for the holes SGBM leaves in textureless regions. It
  does *not* invent depth — holes become depth propagated from the
  nearest textured neighbour, which is a lie near depth discontinuities
  and must be masked for high-stakes consumers.
- The `/ 16.0` is not an opinion: `StereoSGBM.compute` returns disparity
  in `Q4.4` fixed-point (16× the real disparity) per the OpenCV docs.

Metric depth error for stereo:

> `dZ/Z = Z/(f*B) * dd`

A 1 px disparity error at `f = 1200 px`, `B = 120 mm` gives ~7 cm error at
3 m, ~28 cm at 6 m. This is why stereo degrades fast past ~5× the baseline.

### 2.4 Fusing monocular into stereo (the production answer)

A monocular model outputs relative or domain-metric depth; a stereo model
outputs metric depth with holes. Fusing means: use stereo as the anchor
where it is valid, and use a per-image **affine fit** of monocular depth
to stereo to fill holes.

```python
# fuse_depth.py (sketch — see depth_recipe_memo.md for full version)
def align_mono_to_stereo(mono, stereo, valid):
    """Solve least-squares s, t: stereo = s * mono + t on valid pixels."""
    m = mono[valid].ravel()
    s_vals = stereo[valid].ravel()
    A = np.stack([m, np.ones_like(m)], axis=1)
    coef, *_ = np.linalg.lstsq(A, s_vals, rcond=None)
    s, t = coef
    return s * mono + t


def fuse(mono, stereo, valid):
    aligned = align_mono_to_stereo(mono, stereo, valid)
    out = np.where(valid, stereo, aligned)
    return out, aligned
```

Operational notes:

- The affine fit is per-image; do not pretend one `(s, t)` generalises
  across a sequence. Scenes change, and a single-scalar scale would hide
  temporal drift that oncall should see.
- Evaluate the fusion with an AbsRel-on-held-out-pixels bootstrap: hold
  out 20 % of the stereo-valid pixels from the fit, measure AbsRel of
  the aligned mono against them. If > 15 %, the mono is fighting the
  scene and you should trust stereo-only + mask.

### 2.5 Evaluation

```python
# evaluate_depth.py (metrics only)
def abs_rel(pred, gt, mask):
    return float(np.abs(pred[mask] - gt[mask]).sum() / gt[mask].sum())


def rmse(pred, gt, mask):
    return float(np.sqrt(((pred[mask] - gt[mask]) ** 2).mean()))


def delta_1_25(pred, gt, mask):
    ratio = np.maximum(pred[mask] / gt[mask], gt[mask] / pred[mask])
    return float((ratio < 1.25).mean())
```

Report these per slice: near (< 3 m), mid (3–10 m), far (10–30 m), and per
scene type. Reporting only the global number is how a model with a great
mid-range and a catastrophic near-range ships.

---

## 3. Validation steps

1. **Calibration is signed and consumed.** Stereo depth without the signed
   `calibration.yaml` is pseudo-metric. The script must fail fast if the
   calibration is missing or stale (hash check).
2. **Monocular license is checked per checkpoint.** The DAM v2 Small/Base
   are Apache-2; the Metric-Large variants are CC-BY-NC-4.0 (non-commercial).
   Shipping a CC-BY-NC checkpoint in a commercial product is a governance
   failure. Record the checkpoint hash and license in the model card.
3. **Depth error is reported per slice.** Global AbsRel on indoor+outdoor
   mix lies. Split by range and by scene regime.
4. **Stereo valid-fraction is reported.** Depth maps with 40 % holes are
   not usable for free-space or occupancy consumers. The number is a
   first-class metric, not a footnote.
5. **Near plane is stated and enforced.** The minimum disparity determines
   `Z_min`; if the scene has points closer than `Z_min`, they fold into
   the plane or produce artefacts. Document and clamp.
6. **Temporal stability on video.** For sequence inputs, report
   frame-to-frame depth variance on static regions. Monocular models can
   jitter 5–10 % frame-to-frame; applications that run a Kalman filter on
   depth must account for this.
7. **Dynamic objects flagged.** Both pipelines misbehave on fast movers;
   stereo produces smeared disparity; monocular produces plausible but
   inconsistent scale. Any downstream consumer handling dynamic scenes
   must receive a dynamic-object mask (see tracking in
   `mod-103/exercise-06`).

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Metric framing** — range, resolution, reliability, error budget named | missing | adjectival | two of four quantified | all four, per slice |
| **Monocular pipeline** — runs end-to-end on official checkpoint with correct processor | broken | runs, wrong preprocessing | runs, correct | runs, correct, with uncertainty handling |
| **Stereo pipeline** — SGBM with correct `/16` scaling and baseline + f pulled from calibration | broken | runs, pseudo-metric | runs, metric | runs, metric, with WLS + valid mask |
| **Fusion** — affine mono-to-stereo alignment with per-image fit | not attempted | global fit only | per-image fit | per-image + held-out eval of fit |
| **Evaluation discipline** — AbsRel + RMSE + δ<1.25 per slice | one metric global | all metrics global | all per slice | all per slice + per scene regime |
| **Licensing / governance** — DAM v2 variant license named + checkpoint hashed | missing | license named | license + hash | license + hash + model card entry |
| **Operational surface** — dynamic-object mask, temporal stability, near-plane handling named | none | one | two | all three |

---

## 5. Common mistakes

1. **Shipping the CC-BY-NC DAM v2 Large variant in a commercial product.**
   The metric-depth Large checkpoints are released under CC-BY-NC-4.0. This
   is a governance failure that an audit will catch; use the Small/Base
   (Apache-2) or fine-tune your own metric head.
2. **Treating relative depth as metric.** The default DAM v2 variants emit
   relative inverse depth. Multiplying by a globally fit scale then calling
   it "metric depth" is a hallucination; the scale is per-scene at best.
3. **Forgetting the `/16` on SGBM output.** `StereoSGBM.compute` returns
   disparity in 16× fixed-point. Dividing wrong yields depth 16× too deep
   or too shallow — which looks "weird but convergent" until someone
   measures.
4. **Using the wrong metric variant.** Hypersim (indoor) metric depth
   applied to outdoor imagery is systematically wrong in a way that
   validation on in-distribution data cannot catch. Match variant to
   domain or fine-tune.
5. **Not clamping the near plane.** Points closer than `f*B/numDisp` fold
   or produce artefacts. The pipeline must clamp or mask, not pretend.
6. **Ignoring valid-fraction.** A 95 % AbsRel on 40 % of pixels is not
   a good depth map; it is a thin depth map. Report the fraction.
7. **No per-slice evaluation.** Near and far ranges fail in different
   ways. Slice the eval; the global number is diagnostic-free.
8. **Treating depth error as an afterthought.** Depth errors propagate
   quadratically through downstream 3D reasoning. The error budget from
   [exercise-01](../exercise-01-multi-view-geometry-and-calibration-drill/SOLUTION.md)
   is what the depth model inherits, not a fresh budget.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Measure
  function: per-slice error accounting and valid-fraction are first-class
  measurement obligations here.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Pretrained-weight supply-chain risk applies to DAM v2 checkpoint
  provenance.
- MITRE ATLAS. <https://atlas.mitre.org/>. Evasion techniques against
  depth models (adversarial patches that spoof depth) apply to this
  pipeline.

Reference implementations and project documentation:

- Depth Anything V2 (official HF org).
  <https://huggingface.co/depth-anything>. Model cards include per-variant
  license and training-data summary. Code:
  <https://github.com/DepthAnything/Depth-Anything-V2>.
- 🤗 Transformers depth-estimation API.
  <https://huggingface.co/docs/transformers/tasks/monocular_depth_estimation>.
- OpenCV stereo module.
  <https://docs.opencv.org/4.x/d9/dba/classcv_1_1StereoSGBM.html> and
  <https://docs.opencv.org/4.x/d3/d14/tutorial_ximgproc_disparity_filtering.html>.
- Monodepth2 and ZoeDepth (prior-generation references).
  <https://github.com/nianticlabs/monodepth2> (self-supervised baseline);
  <https://github.com/isl-org/ZoeDepth> (metric head on top of relative
  depth backbones).

Foundational papers:

- Yang, L., et al. *Depth Anything V2.* arXiv:2406.09414, 2024.
- Hirschmüller, H. *Stereo Processing by Semiglobal Matching and Mutual
  Information.* IEEE TPAMI 30(2), 2008 (SGBM foundation).
- Eigen, D., Puhrsch, C., Fergus, R. *Depth Map Prediction from a Single
  Image using a Multi-Scale Deep Network.* NeurIPS 2014 (AbsRel / δ<1.25
  metric definitions).
