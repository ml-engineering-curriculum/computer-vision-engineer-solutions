# Exercise 05 — Instant-NGP NeRF: Scene Reconstruction Walkthrough

Module: `mod-104-3d-vision-nerf-and-gaussian-splatting`
Type: implementation exercise (runnable training run + model card + render)

---

## 1. Solution overview

The deliverable is a **reproducible NeRF reconstruction**: run Instant-NGP
(Müller et al., SIGGRAPH 2022) through the Nerfstudio reference pipeline on
a scene captured and SfM-solved in
[exercise-03](../exercise-03-colmap-sfm-and-orb-slam3-walkthrough/SOLUTION.md),
emit a trained model, novel-view renders, and a model card that commits to
the operational envelope.

Instant-NGP is picked over classic NeRF (Mildenhall et al., ECCV 2020)
because the ~1000× training speed-up from the multiresolution hash
encoding makes NeRF reconstruction a practical pipeline rather than a
multi-day experiment. In 2026 the reference implementation lives in two
places:

- **`instant-ngp`** (Müller et al., NVIDIA Labs) — the original CUDA
  implementation, fastest but opinionated and hard to extend.
- **Nerfstudio** — open-source NeRF research + production framework
  that re-implements Instant-NGP (`nerfacto` model inherits the hash
  encoding + proposal sampler) with a cleaner data pipeline and a
  Python training loop. Apache-2 licensed. This walkthrough uses it.

Output artifacts:

- `data/scene_<id>/` — Nerfstudio-formatted dataset derived from the
  COLMAP output.
- `nerf_run/` — Nerfstudio output (checkpoints, config, tensorboard).
- `renders/` — novel-view video + stills.
- `nerf_model_card.md` — the deliverable, which inherits provenance
  from the reconstruction card in exercise-03.

---

## 2. Worked implementation

### 2.1 Pre-flight

Nerfstudio ingests several input formats. The most common pipeline is:

1. Capture images (~100–300 for a room-scale scene; ~500+ for large
   outdoor scenes).
2. Run COLMAP SfM (from
   [exercise-03](../exercise-03-colmap-sfm-and-orb-slam3-walkthrough/SOLUTION.md))
   to produce poses and sparse points.
3. Convert to the Nerfstudio transforms format with `ns-process-data`.

```bash
# Convert a folder of images + COLMAP output into Nerfstudio format.
# Reference: https://docs.nerf.studio/quickstart/custom_dataset.html
ns-process-data images \
    --data path/to/images \
    --output-dir data/scene_<id> \
    --skip-colmap \
    --colmap-model-path path/to/colmap/sparse/0
```

The `--skip-colmap` flag tells Nerfstudio to reuse the COLMAP solve from
exercise-03 rather than re-running SfM. This is the right move: the
exercise-03 solve already has a signed model card and fixed intrinsics.

### 2.2 Training

```bash
# train_nerf.sh — single-GPU training with the nerfacto model.
set -euo pipefail

SCENE="${1:?usage: train_nerf.sh <scene_id>}"
OUT="nerf_run/${SCENE}"

ns-train nerfacto \
    --data data/scene_${SCENE} \
    --output-dir "${OUT}" \
    --experiment-name ${SCENE}_nerfacto \
    --max-num-iterations 30000 \
    --machine.seed 0 \
    --pipeline.model.proposal-initial-sampler uniform \
    --pipeline.model.near-plane 0.05 \
    --pipeline.model.far-plane 1000.0 \
    --pipeline.model.use-average-appearance-embedding True \
    --pipeline.datamanager.train-num-rays-per-batch 4096 \
    --pipeline.datamanager.eval-num-rays-per-batch 4096 \
    --viewer.quit-on-train-completion True \
    nerfstudio-data \
        --downscale-factor 2 \
        --orientation-method up \
        --center-method poses
```

Why these flags:

- `nerfacto` is Nerfstudio's hash-encoding-based NeRF model. It composes
  the Instant-NGP multi-resolution hash encoding with a proposal network
  for efficient sampling, and defaults to the configuration the
  Nerfstudio team benchmarks against.
- `--max-num-iterations 30000` is the published default for room-scale
  scenes. Short-circuit sooner only if validation PSNR plateaus; longer
  does not meaningfully help once the proposal network is converged.
- `--downscale-factor 2` is the default for 1080p+ captures and keeps
  training VRAM in the 12–16 GB range on a consumer GPU. Scenes that
  need the full resolution for texture fidelity should set 1 and
  expect ~2× wall-clock.
- `--machine.seed 0` makes the run replayable on the same hardware +
  Nerfstudio version. Non-deterministic CUDA kernels still introduce
  small per-pixel noise; document it.
- `use-average-appearance-embedding True` mitigates per-camera exposure
  variation (a common capture-phase bug for outdoor scenes). Disable it
  for controlled captures with fixed exposure.

Expected training wall-clock on a single A6000 (48GB):

- Room-scale scene (~200 images, 1920×1080 downscaled 2×): ~20 minutes
  to published-paper PSNR.
- Outdoor large scene (~500 images): 45–90 minutes.
- Pass criteria: validation PSNR trending upward through step 20k, no
  sudden drops (proposal collapse).

### 2.3 Evaluation and rendering

```bash
# Evaluate on the Nerfstudio-split held-out views.
ns-eval \
    --load-config "${OUT}/${SCENE}_nerfacto/config.yml" \
    --output-path "${OUT}/metrics.json"

# Render a smoothed camera path.
ns-render camera-path \
    --load-config "${OUT}/${SCENE}_nerfacto/config.yml" \
    --camera-path-filename camera_path.json \
    --output-path renders/${SCENE}.mp4 \
    --output-format video \
    --image-format png
```

`ns-eval` emits per-image PSNR, SSIM, and LPIPS on the held-out views.
These three are the standard NeRF evaluation triplet; report all three
in the model card. PSNR alone is misleading because high-frequency
texture often costs PSNR but benefits SSIM and LPIPS.

Paper-scale reference numbers (for sanity-checking your run):

- On Mip-NeRF 360 benchmark scenes, `nerfacto` reaches ~27 dB PSNR with
  default settings; the specialised `nerfacto-huge` variant reaches ~29
  dB at the cost of ~4× training time and ~4× VRAM.
- Numbers below ~22 dB usually mean either (a) too few images, (b) poor
  pose quality from COLMAP (exercise-03 solve was marginal), or (c)
  moving objects in the scene (NeRF produces floaters).

### 2.4 NeRF model card (required deliverable)

```markdown
# NeRF model card — scene <id>, trained <date>

## Source
- Scene capture: ~220 images, Sony A7IV + 24mm prime, f/5.6, ISO 400,
  fixed exposure, 2026-11-28 10:00 UTC
- Poses: COLMAP (reconstruction card hash <...>, exercise-03)
- Intrinsics: fixed, OPENCV model, from calibration.yaml
- Static-scene assumption: enforced; people excluded during capture

## Training
- Framework: Nerfstudio 1.1.5, PyTorch 2.5.1
- Model: nerfacto (Instant-NGP hash encoding + proposal network)
- Iterations: 30,000
- Hardware: NVIDIA A6000, 48GB VRAM
- Wall-clock: 22 minutes
- Seed: 0
- Deterministic: partial (CUDA non-determinism noted)

## Quality
- Train PSNR (final): 29.4 dB
- Val PSNR: 27.8 dB
- Val SSIM: 0.892
- Val LPIPS (AlexNet): 0.142

## Operational surface
- Rendering latency: ~120 ms per 1920×1080 frame on A6000
- Not real-time for VR/AR (use 3DGS instead, exercise-06)
- Known failure modes: specular surfaces (floater artifacts), far
  background (proposal network under-samples past ~50 m)

## Licensing and governance
- Nerfstudio: Apache-2
- Model weights: internal; no third-party pretrained weights used
- Data: internal capture; subject copyright retained by <team>
- NIST AI RMF: Map (sensor/data provenance inherited from exercise-01/03),
  Measure (PSNR/SSIM/LPIPS per view)
- MITRE ATLAS surfaces: image-pipeline tampering upstream, adversarial
  view attacks (less studied for NeRF but should be flagged)
```

### 2.5 Choosing Instant-NGP vs. `nerfacto` vs. `splatfacto`

The walkthrough uses `nerfacto` because it is the Instant-NGP-flavoured
reference model in a maintained open framework. For scenes where
rendering speed matters more than per-pixel photometric accuracy, see
[exercise-06](../exercise-06-3d-gaussian-splatting-reconstruction-and-render/SOLUTION.md)
(3D Gaussian Splatting / `splatfacto`). The architectural choice between
the two is the explicit subject of
[exercise-07](../exercise-07-nerf-vs-3dgs-choice-defence/SOLUTION.md).

For maximum Instant-NGP fidelity (matching the paper numbers exactly),
use the original NVIDIA `instant-ngp` codebase — but expect to pay for
the win in integration effort: no Python training loop, custom scene
format, CUDA-only build.

---

## 3. Validation steps

1. **Inputs are signed.** The input `transforms.json` was generated from
   a signed COLMAP reconstruction card (exercise-03). Any run that
   starts from unsigned poses is unauditable.
2. **Enough views, pose-diverse.** NeRF needs ~100 pose-diverse views
   for a room-scale scene; captures that orbit around a single point are
   under-constrained and produce "pancake" reconstructions.
3. **Validation PSNR ≥ 22 dB.** Below that, do not accept the model.
   Common cause: a bad COLMAP solve or moving objects.
4. **Training is seeded.** `--machine.seed` set. CUDA non-determinism
   documented, not pretended away.
5. **Full metrics triplet reported.** PSNR + SSIM + LPIPS, per-view
   and aggregated.
6. **Known failure modes documented.** Specular surfaces, reflective
   glass, far background — all produce floater / under-sampling
   artifacts. The model card names them so downstream consumers do not
   rely on NeRF for those regions.
7. **Rendering latency measured.** NeRF is not real-time; the model
   card must cite ms-per-frame on the deployment GPU and name the
   fallback (3DGS, image-based rendering) if the use-case needs > 30 FPS.
8. **Non-static content masked.** People, moving vehicles, animated
   shadows show up as floaters. Either enforce a static-capture policy
   or run a dynamic masker (e.g. SAM 2 from `mod-103/exercise-05`) and
   ingest the masks via `--masks-dir`.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Input provenance** — signed COLMAP card consumed | missing | referenced | consumed + hash | consumed, hash, propagated to NeRF card |
| **Capture discipline** — ≥ 100 views, pose-diverse, static scene | fewer views | views ok, static ok, diversity weak | diverse, static, named | diverse + static + exposure-locked + masks for movers |
| **Training reproducibility** — seed, fixed Nerfstudio version, determinism disclosure | ad-hoc | seeded only | seeded + version pinned | seeded + version + CUDA non-det noted |
| **Metrics** — PSNR/SSIM/LPIPS per-view and aggregate | PSNR only | PSNR + one other | all three aggregate | all three per-view + aggregate |
| **Failure modes** — specular, far bg, floaters named | missing | one named | two | all three + mitigations |
| **Model card** — provenance + metrics + operational surface + licensing | missing | metrics only | metrics + provenance | all four + inherits exercise-01/03 chain |
| **Downstream link** — references 3DGS alternative + choice exercise | none | mentioned | linked | linked + conditions under which to switch |

---

## 5. Common mistakes

1. **Re-running COLMAP inside Nerfstudio.** `ns-process-data` can run
   COLMAP itself, but doing so bypasses the exercise-03 signed card.
   Use `--skip-colmap` with the exercise-03 output.
2. **Training on moving content.** NeRF has no dynamic-content prior;
   movers become floaters. Either enforce static capture or ingest
   per-frame masks.
3. **Comparing PSNR to classic-NeRF paper numbers.** Different scenes,
   different splits, different metric definitions. The comparison that
   matters is PSNR on *your* scene vs. your target.
4. **Forgetting to report LPIPS.** PSNR rewards blur. Models with good
   PSNR and poor LPIPS look visibly worse; report both.
5. **Assuming real-time rendering.** `nerfacto` at 1080p renders at
   ~8–10 FPS on a single A6000 under default settings. Real-time
   use-cases (VR/AR, in-the-loop robotics) want 3DGS (exercise-06).
6. **Shipping without a model card.** NeRF outputs are first-class
   trained models under NIST AI RMF; without a card you cannot audit
   the lineage.
7. **Over-training.** Past ~30k iterations, `nerfacto` typically
   plateaus and then slightly overfits. Doubling iterations because
   "more training is better" wastes GPU-hours.
8. **Ignoring the CUDA non-determinism surface.** Even with a seed,
   CUDA atomic ops introduce run-to-run jitter in the hash encoding.
   Document this rather than pretending runs are bit-identical.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Map and
  Measure cover the data-chain (capture → COLMAP → NeRF) and the metric
  reporting in the model card.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Training-data integrity applies to image-set and pose provenance.
- MITRE ATLAS. <https://atlas.mitre.org/>. Adversarial-view attacks on
  learned scene representations are a recognised research surface.

Reference implementations and project documentation:

- Nerfstudio. <https://docs.nerf.studio/>. Documentation for
  `ns-process-data`, `ns-train`, `nerfacto`, and the camera-path
  rendering CLI. Apache-2.
- Instant-NGP (NVIDIA Labs). <https://github.com/NVlabs/instant-ngp>.
  Original fast-NeRF implementation; the hash-encoding reference.
- Nerfstudio's `nerfacto` model notes.
  <https://docs.nerf.studio/nerfology/methods/nerfacto.html>.
- Mip-NeRF 360.
  <https://jonbarron.info/mipnerf360/>. Benchmark scenes and metrics
  that Nerfstudio defaults are tuned against.

Foundational papers:

- Mildenhall, B., Srinivasan, P., Tancik, M., Barron, J., Ramamoorthi, R.,
  Ng, R. *NeRF: Representing Scenes as Neural Radiance Fields for View
  Synthesis.* ECCV 2020.
- Müller, T., Evans, A., Schied, C., Keller, A.
  *Instant Neural Graphics Primitives with a Multiresolution Hash
  Encoding.* SIGGRAPH 2022.
- Barron, J., Mildenhall, B., Verbin, D., Srinivasan, P., Hedman, P.
  *Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields.*
  CVPR 2022.
