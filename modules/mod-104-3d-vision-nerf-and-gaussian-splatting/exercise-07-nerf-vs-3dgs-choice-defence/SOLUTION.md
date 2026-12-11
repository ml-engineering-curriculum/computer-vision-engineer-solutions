# Exercise 07 — NeRF vs 3DGS: The Staff-Level Choice Defence

Module: `mod-104-3d-vision-nerf-and-gaussian-splatting`
Type: design exercise (written memo with scored comparison + fallback plan +
change-of-mind trigger)

---

## 1. Solution overview

The deliverable is a **scene-representation choice memo**: for a concrete
application, pick either a NeRF-family model (from
[exercise-05](../exercise-05-instant-ngp-nerf-scene-reconstruction/SOLUTION.md))
or 3D Gaussian Splatting (from
[exercise-06](../exercise-06-3d-gaussian-splatting-reconstruction-and-render/SOLUTION.md)),
and justify the choice against seven axes. As in
[mod-103 exercise-01](../../mod-103-detection-segmentation-tracking-production/exercise-01-detector-family-choice-drill/SOLUTION.md),
the drill is not about declaring one family globally best — both ship in
production in 2026 — but about making the trade-off **legible**.

The output is a one-page memo that:

1. Names the task, inputs, outputs, and deployment envelope (device,
   target FPS, memory budget, scene type, dynamic content, interactivity
   requirement).
2. Picks a family and a specific first-choice reference implementation.
3. Scores the choice on seven axes (see §2.2) against the other family.
4. States the fallback, the license path, and the "would-change-my-mind"
   signal.

---

## 2. Worked implementation

### 2.1 Problem framing (example)

To make the drill concrete, the memo targets this task:

> **Task:** real-estate walkthroughs delivered as web-embedded interactive
> 3D scenes. ~500 listings per week, each captured by a single operator
> with a 360° handheld camera (~300–800 images per listing). Deployment
> target: web browser, minimum iPad-class GPU, 60 FPS at 1440×900,
> bundle size budget < 500 MB per scene. Scenes are indoor, bounded,
> static (captured empty). Latency to first interactive frame: < 10 s.
> Zero neural-network inference on the client is a hard requirement
> (compliance team won't audit on-device models per scene).

Candidates kept on the short list:

- **NeRF-family:** Nerfstudio `nerfacto` (Instant-NGP hash encoding).
- **3DGS-family:** Nerfstudio `splatfacto` → gsplat Apache-2 → export
  `.ply` → three.js browser viewer.

The memo recommends **3DGS via Nerfstudio `splatfacto`** as the
first-choice representation. NeRF `nerfacto` is kept as the fallback
for scenes that exceed the 500 MB client budget (because 3DGS `.ply`
files bloat on highly detailed captures).

### 2.2 The seven axes

Score each candidate 1–5 on each axis. Write one sentence of evidence
per cell. Totals are tie-breakers, not decisions.

| Axis | What to compare | Why it matters |
|---|---|---|
| **Render speed on target device** | Measured FPS at target resolution on the deployment GPU/browser, not paper FPS | Real-time use-cases hard-fail below 30 FPS. NeRF `nerfacto` is 5–10× too slow for browser VR; 3DGS at 500 MB scenes renders at 30–60 FPS on iPad-class GPUs. |
| **Training time** | Wall-clock to usable quality on target hardware | 500 scenes/week at 20 min/scene = 170 GPU-hours/week; at 2 hours/scene it's 1000 GPU-hours. Budget decides. |
| **Representation size on disk** | Trained model file size (NeRF: ~100 MB for MLP + hash grid; 3DGS: ~200–800 MB per scene, more for detailed) | Shipping scenes to clients is a bandwidth problem; browser cache evictions hit the 500 MB tier fast. |
| **Quality on bounded vs unbounded scenes** | PSNR/SSIM/LPIPS on the scene type | Mip-NeRF 360 + 3DGS paper benchmarks both report 3DGS slightly ahead on bounded indoor scenes; NeRF variants stay competitive on unbounded outdoor. |
| **Dynamic/semantic flexibility** | Can the representation handle moving content, re-lighting, mesh extraction, scene editing? | 3DGS edits by moving Gaussians (SuperSplat); NeRF edits via per-point methods (SPIn-NeRF, NeRF editing papers). If the product needs edit tooling, this is an axis. |
| **Licensing / supply-chain** | Framework license, rasteriser license, dataset and pretrained-weights license | The Inria 3DGS reference repo is research-only; commercial use needs Apache-2 forks (Nerfstudio splatfacto, gsplat). NeRF-family tooling is uniformly Apache-2 / permissive. |
| **Operational surface** | Failure-mode catalogue: floaters, specular, out-of-frustum artifacts, dynamic content, deterministic replay | Both families have well-documented failure modes; the memo names the observed modes, not the theoretical ones. |

### 2.3 Family cheatsheet (keep in the memo appendix)

- **NeRF (Mildenhall 2020) + Instant-NGP (Müller 2022).** Implicit MLP +
  multi-resolution hash encoding. Trained by sampling rays from training
  views and matching rendered pixels to ground truth. Paper-reference
  quality on unbounded outdoor scenes; render speed bounded by ray
  marching (~1–10 FPS at 1080p on consumer GPUs without extensive
  optimisation). Frameworks: Nerfstudio (Apache-2), NVIDIA `instant-ngp`
  (custom license). Edit tooling: SPIn-NeRF, Instruct-NeRF2NeRF
  (research-stage).
- **3DGS (Kerbl 2023).** Explicit anisotropic Gaussian cloud + tile-based
  rasteriser. Trained by gradient descent on Gaussian parameters.
  Paper-reference quality on bounded indoor scenes, now competitive on
  outdoor too. Renders at 30–150 FPS on commodity GPUs at 1080p.
  Frameworks: Inria original (research-only license), Nerfstudio
  splatfacto + gsplat (Apache-2), PlayCanvas / three.js viewers.
  Edit tooling: SuperSplat, Splatfacto-editor; file-based editing
  genuinely practical because the representation is explicit.

### 2.4 The scoring (illustrative, filled)

| Axis | 3DGS (splatfacto → three.js) | NeRF (nerfacto) |
|---|---|---|
| Render speed on target device (iPad-class GPU, 1440×900) | 5 — measured 42 FPS in three.js | 1 — measured 2–4 FPS, not viable |
| Training time (500 scenes/week budget) | 5 — ~15 min/scene = 125 GPU-hr/week | 3 — ~25 min/scene = 210 GPU-hr/week |
| Representation size (budget: 500 MB/scene) | 3 — 200–800 MB `.ply`, typically 350 MB; largest scenes bust the budget | 5 — ~50–120 MB (MLP + hash grid) |
| Quality (bounded indoor, PSNR/SSIM/LPIPS) | 5 — slightly ahead per Kerbl 2023 ablation | 4 — strong; `nerfacto` is Instant-NGP flavoured |
| Dynamic / semantic flexibility (edit tooling) | 4 — SuperSplat ships today | 2 — edit tooling is research-stage |
| Licensing (Apache-2 path required) | 5 — Nerfstudio splatfacto + gsplat are Apache-2; Inria reference not used | 5 — Nerfstudio + Instant-NGP open implementations cover commercial use |
| Operational surface (floaters, specular, dynamic) | 4 — floater and specular failure modes known; mitigation documented | 4 — same failure modes, same mitigations |
| **Total** | **31** | **24** |

Numbers above are illustrative. The point of the drill is for the
candidate to produce numbers backed by actual measurements on the target
device and actual license checks.

### 2.5 The recommendation (one paragraph)

> Recommend **3DGS via Nerfstudio `splatfacto`** as the first-choice
> representation. The decision is dominated by the render-speed axis:
> the requirement of 60 FPS at 1440×900 on an iPad-class GPU inside a
> browser is only reachable with 3DGS and the three.js / PlayCanvas
> viewer path. **Licensing caveat:** the Inria 3DGS reference code is
> research-only. The pipeline must use Nerfstudio `splatfacto` + gsplat
> (both Apache-2) and avoid vendored Inria kernels. **Fallback:** for
> scenes where the `.ply` exceeds the 500 MB client budget (highly
> detailed outdoor or high-SH scenes), fall back to NeRF `nerfacto`
> rendered server-side and streamed to the client as video, accepting
> the loss of client-side interactivity for those listings. **Keep
> `nerfacto` on the roadmap** for scene types with heavy transient
> content where NeRF's implicit regularisation is a (small) advantage.
> **Would change my mind if:** (a) a 3DGS `.ply` compressor that
> reliably halves file size with no visible quality loss ships, in
> which case there's no fallback case; (b) a 2026 release supersedes
> `splatfacto` and crosses the 500 MB barrier generically; (c) edit
> tooling moves to a format other than `.ply`; or (d) a legal review
> concludes gsplat has an unaddressed patent risk, in which case the
> NeRF path is the compliance-safe default.

### 2.6 How to run the bake-off yourself

Pick two of your own scenes — one easy indoor, one hard outdoor /
transient — and:

1. Run exercise-05 (NeRF) and exercise-06 (3DGS) on the same inputs
   with the same seed.
2. Collect PSNR/SSIM/LPIPS from both, plus training wall-clock, final
   artifact size, and measured render FPS on your deployment hardware.
3. Fill the scoring table from §2.4 with *your* numbers and commit to
   a recommendation.

A memo written without doing this is an opinion, not a trade-off.

---

## 3. Validation steps

A memo passes review when all of these hold:

1. **Task envelope is quantitative, not adjectival.** Resolution, FPS,
   bundle size, latency to first frame, scene type, dynamic-content
   policy — all are explicit numbers, not "fast" and "accurate".
2. **Both families are compared, not just the winner.** The scoring
   table shows the losing family's scores and the axis where it beats
   the winner, if any. A memo that mentions only the winner is an
   opinion.
3. **At least one axis is backed by measurement on the target device.**
   Render FPS in a browser on an iPad-class GPU is not derivable from
   paper reports; measure.
4. **Licensing is checked per candidate.** Inria 3DGS research license
   is called out. The actual code path used (Nerfstudio splatfacto,
   gsplat, Apache-2) is named.
5. **Fallback is named.** "No fallback" is not a plan. The memo names a
   second-choice family and the operational signal that would trigger
   it (bundle size, scene type, legal finding).
6. **Change-of-mind trigger.** One sentence that would void the
   recommendation, operational (not aspirational).
7. **Downstream path is named.** The memo references the capture
   pipeline (exercise-03 COLMAP), the depth path (exercise-02) if the
   product uses it, and the scene-reconstruction model cards
   (exercise-05, exercise-06).

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Task envelope precision** — resolution, FPS, bundle size, scene type, dynamic policy named | missing | some axes | all axes | all axes + latency-to-first-frame + browser class |
| **Family coverage** — NeRF and 3DGS both scored on all seven axes | one family | two but partial | two full | two + explicit tie-breaker rationale |
| **Measurement discipline** — target-device FPS and size measured | paper numbers only | one axis measured | render FPS + training time measured | all compute axes measured, cross-device |
| **Scene-type reasoning** — bounded indoor vs. unbounded outdoor named, correlated with family strengths | ignored | mentioned | tied to published benchmark | tied + names the scene where loser would overtake |
| **Licensing / governance trace** — Inria 3DGS research license flagged, Apache-2 path named, legal sign-off noted | missing | license named | Apache-2 path named | named + maps to NIST AI RMF Govern + OWASP ML supply chain |
| **Fallback and change-of-mind** | neither | fallback only | both, vague | both, with operational trigger |
| **Downstream link** — references capture (exercise-03) + both reconstruction exercises (05, 06) | none | one | two | three with concrete dependencies |

---

## 5. Common mistakes

1. **Picking 3DGS "because it is newer".** 3DGS is faster at render
   time; it is not uniformly better. NeRF-family representations are
   smaller on disk, more mature for unbounded outdoor scenes, and
   have simpler compression paths. A memo that doesn't score both
   families is not a decision.
2. **Picking NeRF "because it is implicit and compresses better".**
   NeRF's compactness is real, but if the use-case needs 60 FPS
   interactive rendering on commodity GPUs, no amount of implicit
   compression closes that gap. Measure first.
3. **Using paper FPS.** Paper FPS is measured on RTX 3090s / A100s on
   the authors' preferred renderer. Browser three.js FPS on iPad is
   a different number; the memo must cite the measured one.
4. **Vendoring the Inria 3DGS rasteriser into a commercial build.**
   The Inria license is research-only. This is the single most
   common governance failure on 3DGS projects. Nerfstudio splatfacto
   plus gsplat (both Apache-2) is the pragmatic path and must be named
   explicitly.
5. **Ignoring dynamic content.** Both families produce floaters on
   movers. If the capture pipeline cannot enforce a static-scene
   policy, dynamic-content masking is a prerequisite and must be in
   the memo.
6. **Treating the choice as independent of the capture pipeline.**
   NeRF and 3DGS consume the same COLMAP output, but at different
   input-image counts and pose-accuracy budgets. The memo must
   reference the capture SOP (exercise-03) and name the
   image-count / overlap requirements.
7. **Missing the mesh-extraction question.** Some downstream consumers
   want a classical mesh (CAD, physics, planners). NeRF can extract
   meshes via marching cubes on the density field; 3DGS extraction
   is active-research (SuGaR, etc.). If the downstream needs a mesh,
   the memo must say which family it is coming from.
8. **Omitting MITRE ATLAS / OWASP ML surface.** Scene representations
   are trained models under NIST AI RMF; adversarial-view attacks on
   both families are a published research surface. The memo must
   acknowledge even if mitigation is out of scope.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern
  function covers the Inria research-license vs. Apache-2 path decision
  in this memo.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Pretrained-weight and third-party-framework supply-chain risks are
  explicit categories.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering model-
  supply-chain compromise and adversarial inputs to learned scene
  representations apply to both families.

Reference implementations and project documentation:

- Nerfstudio. <https://docs.nerf.studio/>. Apache-2 framework shipping
  both `nerfacto` (NeRF-family) and `splatfacto` (3DGS-family)
  references.
- NVIDIA `instant-ngp`.
  <https://github.com/NVlabs/instant-ngp>. Fast NeRF reference;
  check license on specific use.
- Inria 3D Gaussian Splatting.
  <https://github.com/graphdeco-inria/gaussian-splatting>. The
  canonical 3DGS implementation; research-only license — not for
  commercial use.
- gsplat (Nerfstudio / Berkeley).
  <https://github.com/nerfstudio-project/gsplat>. Apache-2 CUDA
  rasteriser backend, used by `splatfacto` for commercial-safe 3DGS.
- Mip-NeRF 360 benchmark.
  <https://jonbarron.info/mipnerf360/>. Standard quality benchmark
  both families publish against.

Foundational papers:

- Mildenhall, B., Srinivasan, P., Tancik, M., Barron, J., Ramamoorthi, R.,
  Ng, R. *NeRF: Representing Scenes as Neural Radiance Fields for View
  Synthesis.* ECCV 2020.
- Müller, T., Evans, A., Schied, C., Keller, A. *Instant Neural Graphics
  Primitives with a Multiresolution Hash Encoding.* SIGGRAPH 2022.
- Barron, J., et al. *Mip-NeRF 360: Unbounded Anti-Aliased Neural
  Radiance Fields.* CVPR 2022.
- Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G. *3D Gaussian
  Splatting for Real-Time Radiance Field Rendering.* SIGGRAPH 2023.
