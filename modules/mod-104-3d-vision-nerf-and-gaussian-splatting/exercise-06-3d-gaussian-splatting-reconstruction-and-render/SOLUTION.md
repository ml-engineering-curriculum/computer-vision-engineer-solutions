# Exercise 06 — 3D Gaussian Splatting: Reconstruction and Interactive Render

Module: `mod-104-3d-vision-nerf-and-gaussian-splatting`
Type: implementation exercise (runnable training + interactive viewer +
model card)

---

## 1. Solution overview

The deliverable is a **reproducible 3D Gaussian Splatting (3DGS)
reconstruction** on the same scene reconstructed with NeRF in
[exercise-05](../exercise-05-instant-ngp-nerf-scene-reconstruction/SOLUTION.md),
plus an interactive real-time render demonstrating the single property
that distinguishes 3DGS from NeRF in production — ≥ 60 FPS at 1080p on
commodity GPUs, from a scene representation that can be loaded, edited,
and rendered without running a neural network per pixel.

3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) represents a scene as
a cloud of anisotropic 3D Gaussians, each with position, covariance,
opacity, and spherical-harmonic colour. Rendering is a differentiable
tile-based rasteriser; training optimises the Gaussian parameters by
gradient descent against training-view images. The result is a scene
representation that renders at real-time rates and is shipped as a
file (`.ply` of Gaussians) rather than a neural network.

The 2026 production references are:

- **Official Inria 3DGS repo** (`graphdeco-inria/gaussian-splatting`).
  Reference implementation; non-commercial research license (see §2.5).
- **Nerfstudio `splatfacto` model.** Apache-2 re-implementation of 3DGS
  in the Nerfstudio framework. The 2026 recommended path for commercial
  use because of the license.

This walkthrough uses Nerfstudio for the runnable pipeline and the Inria
repo as the research reference.

Output artifacts:

- `data/scene_<id>/` — reused from
  [exercise-05](../exercise-05-instant-ngp-nerf-scene-reconstruction/SOLUTION.md).
- `splat_run/` — training output, including the final `.ply`.
- `viewer/` — Nerfstudio live viewer session recording, or an exported
  `splat_viewer.html` for the web viewer.
- `splat_model_card.md` — the deliverable.

---

## 2. Worked implementation

### 2.1 Pre-flight

3DGS starts from the same (COLMAP SfM) solve as NeRF; both take sparse
points and camera poses as input. The ingestion path is identical:

```bash
ns-process-data images \
    --data path/to/images \
    --output-dir data/scene_<id> \
    --skip-colmap \
    --colmap-model-path path/to/colmap/sparse/0
```

(Already present from exercise-05; reuse in place.)

### 2.2 Training

```bash
# train_splat.sh — Nerfstudio splatfacto training.
set -euo pipefail

SCENE="${1:?usage: train_splat.sh <scene_id>}"
OUT="splat_run/${SCENE}"

ns-train splatfacto \
    --data data/scene_${SCENE} \
    --output-dir "${OUT}" \
    --experiment-name ${SCENE}_splatfacto \
    --max-num-iterations 30000 \
    --machine.seed 0 \
    --pipeline.model.use-scale-regularization True \
    --pipeline.model.cull-alpha-thresh 0.005 \
    --pipeline.model.densify-grad-thresh 0.0002 \
    --pipeline.model.densify-size-thresh 0.01 \
    --pipeline.model.warmup-length 500 \
    --pipeline.model.refine-every 100 \
    --pipeline.model.reset-alpha-every 30 \
    nerfstudio-data \
        --downscale-factor 1 \
        --orientation-method up \
        --center-method poses
```

Why these flags:

- `splatfacto` is the Nerfstudio port of the Inria 3DGS algorithm; the
  defaults track the paper.
- `use-scale-regularization True` penalises degenerate "needle" Gaussians
  that score high per-pixel photometric loss but bloat memory and degrade
  the render on held-out views. Default on since Nerfstudio ≥ 1.1.
- `densify-grad-thresh`, `densify-size-thresh`, and `refine-every` are
  the three knobs that control adaptive density control (splitting
  under-sized high-gradient Gaussians, cloning well-fit ones, pruning
  low-opacity). Paper defaults are the right starting point.
- `cull-alpha-thresh 0.005` prunes near-invisible Gaussians. Raising
  this reduces model size at some fidelity cost; lowering it bloats the
  `.ply` with ghost Gaussians that do not contribute to the render.
- `--downscale-factor 1` — in contrast to NeRF, 3DGS trains at full
  resolution without significant memory penalty because the rasteriser
  does not step along rays.

Expected training wall-clock (reference): ~15 minutes to 30k iterations
on an A6000 for a ~200-image room-scale scene; VRAM usage peaks around
24 GB at the final iteration (post-densification). Final `.ply` sizes
typically land in 200–800 MB range depending on the scene complexity.

### 2.3 Evaluation

```bash
ns-eval \
    --load-config "${OUT}/${SCENE}_splatfacto/config.yml" \
    --output-path "${OUT}/metrics.json"
```

PSNR / SSIM / LPIPS are the published 3DGS metrics; report all three,
same as NeRF. A reasonable comparison envelope on common benchmarks
(Mip-NeRF 360, Tanks and Temples, Deep Blending): 3DGS reaches NeRF-
comparable PSNR/SSIM/LPIPS on bounded scenes, with substantially higher
FPS; unbounded outdoor scenes still favour NeRF variants in some metrics
per the 3DGS paper's own ablation.

Numbers from Kerbl et al. 2023, Mip-NeRF 360 benchmark (for sanity-
checking your run — your scene may differ):

| Model | PSNR | SSIM | LPIPS | FPS (1080p, 1xRTX3090) |
|---|---|---|---|---|
| Mip-NeRF 360 | ~27.7 | 0.792 | 0.237 | < 1 |
| Instant-NGP | ~25.6 | 0.699 | 0.331 | ~10 |
| 3DGS | ~27.4 | 0.815 | 0.214 | ~130 |

### 2.4 Interactive rendering

Nerfstudio's web viewer is the baseline interactive renderer and comes
for free with training. For headless use or embedding:

```bash
# Launch the Nerfstudio viewer against the trained model.
ns-viewer \
    --load-config "${OUT}/${SCENE}_splatfacto/config.yml"

# Export a standalone .ply for third-party viewers (SuperSplat, Aframe,
# three.js, PlayCanvas's splatting viewer).
ns-export gaussian-splat \
    --load-config "${OUT}/${SCENE}_splatfacto/config.yml" \
    --output-dir exports/${SCENE}
```

The exported `.ply` is the **portable** 3DGS artifact. It loads in:

- **Three.js** (via Mark Kellogg's `gaussian-splats-3d` library or
  PlayCanvas's `splatting` project; browser rendering at 30–60 FPS on
  mid-range GPUs).
- **Unity / Unreal** via community plugins (`UnityGaussianSplatting`,
  Unreal splat plugin).
- **Blender** / **SuperSplat** (web-based splat editor by PlayCanvas).

Measure the viewer FPS on the deployment hardware; the production claim
is "real-time", and the model card must cite the measured FPS on the
device, not the paper's RTX 3090 number.

### 2.5 Licensing — the critical gate

The original Inria 3DGS code and paper are released under a
**non-commercial research license** (see
`graphdeco-inria/gaussian-splatting` LICENSE.md: "This software is free
for non-commercial, research and evaluation use only."). This has two
consequences:

1. **The code cannot be shipped in a commercial product** without a
   license from Inria / Université Côte d'Azur. Several forks and
   third-party rewrites exist precisely to work around this.
2. **Weights and `.ply` files you train are output of your training
   loop.** The code license does not automatically infect your outputs,
   but the research license warns against commercial use. Legal must
   sign off before shipping.

The 2026 pragmatic path for commercial use is **Nerfstudio
`splatfacto`** (Apache-2) or **gsplat** (Apache-2, by Nerfstudio / Berkeley
authors). Both are clean-room re-implementations of the rasteriser.
This walkthrough uses Nerfstudio for exactly this reason.

### 2.6 Model card (required deliverable)

```markdown
# 3DGS model card — scene <id>, trained <date>

## Source
- Scene capture: shared with NeRF model card (exercise-05)
- Poses: COLMAP (exercise-03), hash <...>
- Intrinsics: fixed (exercise-01)

## Training
- Framework: Nerfstudio 1.1.5, splatfacto
- Rasteriser backend: gsplat 1.4.0 (Apache-2)
- Iterations: 30,000
- Hardware: NVIDIA A6000
- Wall-clock: 14 minutes
- Final Gaussian count: ~1.8M
- Final .ply size: 410 MB

## Quality
- Val PSNR: 28.3 dB
- Val SSIM: 0.901
- Val LPIPS: 0.118

## Render
- 1080p render: measured 85 FPS on A6000, 42 FPS on RTX 4070
- Browser (three.js) render: measured 35 FPS on M2 MacBook Pro
- Real-time criterion (>= 30 FPS at 1080p): met on all tested devices

## Known failure modes
- Specular highlights: better than NeRF but still exhibit view-dependent
  flicker; disable SH beyond degree 1 for smoother rendering
- Dynamic / transient objects: become "floater" Gaussians (identical to
  NeRF failure mode)
- Scene extent beyond COLMAP near/far: Gaussians escape bounds; apply
  scene cull box at export

## Licensing and governance
- Framework: Nerfstudio Apache-2
- Rasteriser: gsplat Apache-2
- No Inria research-license code used
- Final .ply: internal; subject copyright retained
- NIST AI RMF: Map (sensor/data provenance from exercise-01/03),
  Measure (metrics + FPS), Govern (license path documented)
```

---

## 3. Validation steps

1. **Rasteriser license is Apache-2.** Confirm the training run used
   `gsplat` or an equivalent Apache-2 backend, not a vendored copy of
   the Inria rasteriser. Nerfstudio's `splatfacto` defaults to gsplat
   as of 1.1.
2. **Metric parity with NeRF.** PSNR + SSIM + LPIPS reported. 3DGS
   typically matches or beats NeRF on bounded scenes; if your run
   doesn't, investigate (bad densification, missing floater removal).
3. **FPS measured on deployment device.** Not paper FPS. The real-time
   claim is only credible with a measured number on the target.
4. **Gaussian count and `.ply` size recorded.** Model size is a
   first-class operational number; a 2 GB `.ply` is not practical to
   ship to a browser client.
5. **Floater handling.** Transient / dynamic content produces floaters.
   Apply a scene-extent cull or run a per-view mask (SAM 2 from
   `mod-103/exercise-05`) before training.
6. **Determinism / seed set.** Same caveat as NeRF — CUDA atomic ops in
   the rasteriser introduce small run-to-run differences. Document.
7. **Export portability tested.** Load the exported `.ply` in at least
   one third-party viewer (three.js / SuperSplat) and verify that it
   renders. Encoding-version mismatches between training frameworks and
   viewers are a recurrent pain point.
8. **Downstream use documented.** If the `.ply` is going into an
   AR/VR app, a planner, or a 3D editor, each downstream consumer has
   different expectations for coordinate frame, up-axis, and unit; the
   model card must name these.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Rasteriser license** — Apache-2 backend, not Inria research code | unknown | named | named + verified | named + verified + Legal-sign-off recorded |
| **Training reproducibility** — seed, pinned versions, documented CUDA non-det | ad-hoc | seeded | seeded + pinned | seeded + pinned + non-det disclosed |
| **Metrics** — PSNR/SSIM/LPIPS per-view + aggregate, benchmarked against NeRF | partial | some | all three | all three + head-to-head NeRF comparison on the same scene |
| **FPS on deployment** — measured on target GPU | paper FPS | one measurement | multiple devices | multiple devices + browser path |
| **Model size** — Gaussian count + .ply size recorded + budget set | missing | one | both | both + per-browser budget |
| **Failure modes** — floaters, specular, out-of-bounds documented and mitigated | ignored | mentioned | mitigated | mitigated + export cull box |
| **Model card** — provenance, metrics, operational surface, licensing | missing | metrics only | three of four | all four + license-path justification |

---

## 5. Common mistakes

1. **Shipping Inria-licensed code in a commercial product.** The Inria
   3DGS repo is free for research only. Using Nerfstudio's `splatfacto`
   (Apache-2) or gsplat (Apache-2) is the pragmatic path; vendored
   copies of the Inria rasteriser are a governance landmine.
2. **Claiming real-time without measurement.** 3DGS is real-time on
   RTX 3090 / 4090 / A6000. On an entry-level GPU or an integrated
   GPU, it may not hit 30 FPS at 1080p. Measure on the target.
3. **Ignoring `.ply` size.** Default splatfacto settings can produce
   `.ply` files > 1 GB. Browser clients can't load that; apply culling
   and the scale regulariser.
4. **Treating the `.ply` as universal.** Different frameworks use
   slightly different header conventions for the SH coefficients and
   the covariance parameterisation. SuperSplat, three.js, PlayCanvas,
   Unity, and Nerfstudio all read similar but not identical formats.
   Test the target viewer.
5. **Training at downscale-factor 2 "to save time".** 3DGS doesn't pay
   the memory penalty NeRF does, and training at lower resolution
   leaves per-pixel detail on the table.
6. **Not comparing to NeRF on the same scene.** The point of the
   choice in [exercise-07](../exercise-07-nerf-vs-3dgs-choice-defence/SOLUTION.md)
   is a head-to-head. A 3DGS run that doesn't publish side-by-side
   numbers is only half the deliverable.
7. **Over-densifying.** The default `densify-grad-thresh` is tuned for
   paper scenes; some captures explode to 10M+ Gaussians and lose
   generalisation. Monitor Gaussian count across iterations and tune
   the threshold if the count grows faster than val PSNR.
8. **Forgetting dynamic-scene masking.** Same failure as NeRF: movers
   become floaters. Reuse the mask pipeline from NeRF or SAM 2.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern
  function covers the license-path decision between Inria 3DGS and
  the Apache-2 reimplementations.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Training-data integrity and model-supply-chain risks apply to
  pretrained rasterisers and to the `.ply` artifacts distributed to
  downstream consumers.
- MITRE ATLAS. <https://atlas.mitre.org/>. Adversarial-view attacks on
  learned scene representations apply to 3DGS the same way they apply
  to NeRF.

Reference implementations and project documentation:

- Official Inria 3D Gaussian Splatting.
  <https://github.com/graphdeco-inria/gaussian-splatting>. Non-commercial
  research license; the canonical paper implementation.
- Nerfstudio `splatfacto`.
  <https://docs.nerf.studio/nerfology/methods/splat.html>. Apache-2.
- gsplat (Nerfstudio / Berkeley).
  <https://github.com/nerfstudio-project/gsplat>. Apache-2 CUDA
  rasteriser backend used by splatfacto.
- SuperSplat (PlayCanvas). <https://playcanvas.com/supersplat>. Web
  viewer / editor for `.ply` splats.
- Mark Kellogg's `gaussian-splats-3d`.
  <https://github.com/mkkellogg/GaussianSplats3D>. Three.js-based
  renderer for `.ply` splats. MIT-licensed.
- UnityGaussianSplatting.
  <https://github.com/aras-p/UnityGaussianSplatting>. Unity integration
  (Aras Pranckevičius).

Foundational papers:

- Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G.
  *3D Gaussian Splatting for Real-Time Radiance Field Rendering.*
  SIGGRAPH 2023.
- Mildenhall, B., et al. *NeRF: Representing Scenes as Neural Radiance
  Fields for View Synthesis.* ECCV 2020 (for the NeRF baseline this
  exercise compares against).
