# Exercise 02 — SDXL and FLUX.1 Backbone Choice

Module: `mod-106-generative-vision-and-diffusion`
Type: design exercise (written memo with scored comparison + fallback plan +
change-of-mind trigger)

---

## 1. Solution overview

The deliverable is a **generative-backbone choice memo**: for a concrete
image-generation application, pick either **Stability AI's Stable Diffusion
XL (SDXL)** or **Black Forest Labs' FLUX.1**, and justify the choice
against seven axes. As in
[mod-103 exercise-01](../../mod-103-detection-segmentation-tracking-production/exercise-01-detector-family-choice-drill/SOLUTION.md)
and
[mod-104 exercise-07](../../mod-104-3d-vision-nerf-and-gaussian-splatting/exercise-07-nerf-vs-3dgs-choice-defence/SOLUTION.md),
the drill is not about declaring one family globally best — both ship in
production in 2026 — but about making the trade-off **legible** and tying
the recommendation to the module's inherited scheduler defaults from
[exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md).

The output is a one-page memo that:

1. Names the task, inputs, outputs, and the deployment envelope (device,
   peak VRAM, latency, batch, throughput target, image size, prompt
   complexity, and any legal-review posture).
2. Picks a backbone and a specific first-choice reference implementation
   (release tag, Hugging Face revision).
3. Scores the choice on seven axes (see §2.2) against the other backbone.
4. States the fallback head, the ecosystem path to ControlNet / IP-Adapter
   from [exercise-03](../exercise-03-controlnet-ip-adapter-composition/SOLUTION.md),
   the distillation path from
   [exercise-04](../exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md),
   and the "would-change-my-mind" signal.

---

## 2. Worked implementation

### 2.1 Problem framing (example)

To make the drill concrete, the memo targets this task:

> **Task:** on-platform product photography generation for a mid-market
> apparel retailer. Operators type a short prompt plus an on-model
> reference image (handled in exercise-03); the system renders four 1024 ×
> 1024 PNGs per request. Volume: ~2,000 requests / day at peak. Latency
> target: < 8 s end-to-end per 4-image batch. Infrastructure: a shared
> pool of H100 80 GB SXM nodes (self-hosted). Legal posture: all inference
> weights must either be permissively licensed for commercial use, or
> have a commercial license already executed with the vendor; outputs
> must be attributable to a named model and revision. Prompt complexity
> is moderate — short phrases, no multi-line typography requirements. The
> product photography style is editorial, not photoreal-fine-art.

Candidates kept on the short list:

- **SDXL:** Stability AI *Stable Diffusion XL 1.0* base + refiner, used
  via `diffusers` `StableDiffusionXLPipeline` and `...RefinerPipeline`.
- **FLUX.1:** Black Forest Labs *FLUX.1* (`[dev]` variant for prototyping;
  `[pro]` via the BFL API or `[dev]` on self-hosted inference; `[schnell]`
  as the distilled few-step path handed off to
  [exercise-04](../exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md)).

The memo recommends **SDXL 1.0 base + refiner** as the first-choice
backbone for this task; FLUX.1 `[dev]` is the fallback for prompts where
text rendering or compositional fidelity regress on SDXL. The decisive
axes are the ecosystem for ControlNet / IP-Adapter conditioning
(exercise-03) and license certainty for commercial deployment.

### 2.2 The seven axes

Each axis is scored from the official documentation and model cards, and
is written so a reviewer can disagree with the weight without disagreeing
with the fact.

| # | Axis | What to compare |
|---|---|---|
| 1 | **License and commercial path** | license file, commercial-use clauses, redistribution terms, output ownership |
| 2 | **Generation quality** | model-card eval, prompt-adherence, text rendering, compositional fidelity on the target prompt family |
| 3 | **Resolution, aspect ratio, and token limits** | native resolution, max tokens, aspect-ratio flexibility |
| 4 | **Inference footprint** | peak VRAM at `fp16`/`bf16`, ability to run on a single H100 without offload, batching behaviour |
| 5 | **Conditioning ecosystem** | ControlNet variants, IP-Adapter support, T2I-Adapter, LoRA availability, community weight count |
| 6 | **Distillation / few-step path** | official turbo / schnell / LCM path; see exercise-04 |
| 7 | **Operational maturity** | `diffusers` revision stability, release cadence, benchmarks, provenance of training data (as documented by the vendor) |

### 2.3 Scoring the example

Scores are 1–5 against the task in §2.1. Each cell is a judgement; the
rationale comes from the cited model cards and `diffusers` docs.

| Axis | SDXL | FLUX.1 `[dev]` | Rationale (brief) |
|---|---|---|---|
| License and commercial path | 4 | 3 | SDXL 1.0 ships under the **CreativeML Open RAIL++-M** license, which permits commercial use subject to RAIL use-restrictions. FLUX.1 `[dev]` is released under a **non-commercial license**; commercial use requires FLUX.1 `[pro]` via the BFL API or explicit license from Black Forest Labs. For this retailer, the SDXL license path is the shorter one. See `huggingface.co/stabilityai/stable-diffusion-xl-base-1.0` and `huggingface.co/black-forest-labs/FLUX.1-dev` for current terms — **re-verify at memo signing**. |
| Generation quality | 4 | 5 | FLUX.1 model card and independent community evals report stronger prompt adherence and dramatically better in-image text rendering. For editorial product photography with short prompts, the gap narrows; for signage / packaging / logo-bearing shots it is decisive. |
| Resolution / aspect ratios | 4 | 4 | SDXL base is trained at 1024², supports common aspect ratios natively. FLUX.1 supports multiple aspect ratios natively. Both meet the 1024² spec for this task. |
| Inference footprint | 4 | 3 | SDXL base+refiner fits comfortably on a single H100 80 GB at `bf16` and batches four 1024² images with headroom. FLUX.1 `[dev]` is a ~12B-parameter transformer; without `fp8` / quantisation it is tighter on an 80 GB card at the same batch, and its inference cost per image is higher at matched step count. |
| Conditioning ecosystem | 5 | 3 | SDXL has the broadest community and first-party ControlNet / IP-Adapter / T2I-Adapter / LoRA ecosystem in 2026. FLUX.1 ControlNet-style tools exist but are younger; see the vendor's own tooling page. For this retailer (exercise-03 depends on IP-Adapter + canny/depth ControlNet), SDXL is the safer bet. |
| Distillation path | 4 | 4 | SDXL has an official **SDXL Turbo** distilled variant (research/non-commercial license — read carefully) and strong community LCM-LoRA support. FLUX.1 has an official **FLUX.1 `[schnell]`** few-step variant under **Apache-2.0**. Both are usable; see [exercise-04](../exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md). |
| Operational maturity | 5 | 4 | SDXL has been in production in `diffusers` since 2023; APIs are stable. FLUX.1 landed in 2024; revisions and tooling move faster, which is good for quality and bad for revision pinning. |

**Headline:** SDXL wins on licensing and ecosystem; FLUX.1 wins on raw
quality and text rendering. For this retailer, with a moderate-prompt
workload and an IP-Adapter dependency, the ecosystem advantage outweighs
the quality gap.

### 2.4 Decision and fallback

- **First choice:** SDXL 1.0 base + refiner, pinned to the `diffusers`
  pipeline revision. Scheduler default **DPM-Solver++ 25 steps** (inherited
  from [exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md)),
  with CFG scale ~ 6–7 for editorial realism.
- **Fallback:** FLUX.1 `[dev]` for prompts that fail SDXL's text-rendering
  or compositional-adherence gate (define the gate as a CLIPScore and
  prompt-adherence human-eval slice in
  [exercise-06](../exercise-06-fid-kid-clip-score-evaluation-plan/SOLUTION.md)).
  Commercial path to FLUX.1 goes via **FLUX.1 `[pro]` API** or executed
  license with BFL — **do not ship FLUX.1 `[dev]` commercially without
  this**.
- **Interactive / preview path:** SDXL Turbo for live previews; final
  high-fidelity render on SDXL base+refiner. See
  [exercise-04](../exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md).

### 2.5 "Would change my mind" signals

The memo must name conditions under which the recommendation flips. If
any fires, re-run the drill.

- **Text rendering becomes a hard requirement.** If the retailer starts
  rendering packaging / price overlays in-image, FLUX.1's text rendering
  advantage becomes decisive. Flip to FLUX.1 `[pro]` via API (no
  self-hosted license needed).
- **Peak VRAM budget drops.** If the H100 pool is replaced by A100 40 GB
  or L40S cards, SDXL+refiner still fits, FLUX.1 `[dev]` requires `fp8`
  quantisation; the margin for ControlNet stacking disappears.
- **IP-Adapter / ControlNet becomes optional.** If the product does not
  need reference-image conditioning, FLUX.1's quality lead becomes the
  dominant axis.
- **License audit changes.** If the retailer's legal team cannot accept
  RAIL use-restrictions, re-evaluate both; FLUX.1 `[pro]` (API, not
  self-hosted weights) may be the only path.
- **Latency budget tightens below 3 s.** Switch to the distilled few-step
  path in exercise-04 on whichever backbone wins there.

### 2.6 Memo template

```markdown
# Generative backbone memo — <project>, <date>

**Task:** <one-paragraph framing, including deployment envelope and prompt
family>

**Candidates on the short list:** SDXL 1.0 (stabilityai/stable-diffusion-
xl-base-1.0 + refiner); FLUX.1 [dev] (black-forest-labs/FLUX.1-dev).

**Scored comparison:**
<copy the §2.3 table here with this task's scores>

**Recommended backbone:** <SDXL | FLUX.1>, revision <hash>, served via
`diffusers` pipeline <class>.
**Scheduler default:** <inherited from exercise-01>.
**Downstream path:** ControlNet / IP-Adapter per exercise-03; distilled
few-step per exercise-04.

**License posture:** <RAIL++-M | FLUX.1 [dev] NC | FLUX.1 [pro] API | ...>,
Govern-function sign-off date <...>.

**Fallback:** <other backbone>, triggered when <signal>.

**Would change my mind if:** <list>.

**Evaluation plan link:** exercise-06.
```

---

## 3. Validation steps

1. **License verified against the current model card.** Re-read the
   license file linked from the Hugging Face model card on the day the
   memo is signed; terms have been revised in the past. Capture the
   license text in `govern/` alongside the memo.
2. **Revision pinned.** Reference the exact Hugging Face revision hash,
   not just the model name. `diffusers` revision bumps have broken
   pipelines in the past; the memo depends on a concrete snapshot.
3. **Inference footprint measured, not guessed.** Run a one-off profile
   of the chosen pipeline at the target batch and resolution on the
   actual deployment hardware; the memo's VRAM / latency numbers come
   from that run, not from a blog post.
4. **Prompt-family slice evaluated.** Run a small set (~50 prompts drawn
   from real product brief history, not generic benchmarks) through both
   candidates and compute CLIPScore and human preference per
   [exercise-06](../exercise-06-fid-kid-clip-score-evaluation-plan/SOLUTION.md).
   The axis-2 score must be grounded in that slice, not vendor marketing.
5. **ControlNet / IP-Adapter dry run.** Before committing, run the
   intended conditioning stack from
   [exercise-03](../exercise-03-controlnet-ip-adapter-composition/SOLUTION.md)
   against both candidates and confirm the ecosystem axis score is real.
6. **Scheduler contract carried over.** The chosen pipeline uses the
   scheduler default committed in exercise-01. If a release note from
   `diffusers` or the vendor changes the pipeline's default scheduler,
   re-pin.
7. **Change-of-mind signals monitored in production.** Each
   "would-change-my-mind" signal has a dashboard or alert; this is not
   a one-shot decision.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Problem framing** — task, deployment envelope, legal posture, prompt family | missing | partial | complete | complete + prompt-family slice captured |
| **License altitude** — current license verified, commercial path stated for each candidate | ignored | named | named + verified | named + verified + Govern sign-off recorded |
| **Scoring discipline** — all seven axes scored, rationale cites model card / official docs | < 4 axes | 4–5 axes | 7 axes | 7 axes + each cited |
| **Ecosystem fit** — ControlNet / IP-Adapter / LoRA path concrete | vague | named | named + sanity-run | named + sanity-run + exercise-03 link |
| **Distillation path** — few-step option for each candidate named, license verified | ignored | named | named + license | named + license + exercise-04 link |
| **Change-of-mind signals** — concrete, measurable triggers | absent | one | two | ≥ three + monitored |
| **Downstream altitude** — scheduler default inherited from exercise-01, evaluation plan links exercise-06 | none | one | both | both + governance tie-in to AI RMF Govern |

---

## 5. Common mistakes

1. **Benchmarking on generic prompts instead of the product's prompt
   family.** SDXL / FLUX leaderboard deltas rarely survive the switch to a
   retailer's actual briefs; the axis-2 score must come from a slice of
   real prompts, not a public benchmark.
2. **Ignoring the license on `[dev]` vs `[pro]`.** FLUX.1 `[dev]` and
   `[schnell]` have different licenses than FLUX.1 `[pro]` (API-only).
   Shipping the `[dev]` weights commercially without an executed license
   is a governance failure, not an engineering shortcut.
3. **Treating SDXL Turbo as the default.** SDXL Turbo is distributed under
   a **research / non-commercial** license (verify at the time of use).
   Commercial deployments need the base SDXL path or a licensed
   alternative; the few-step path lives in
   [exercise-04](../exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md).
4. **Omitting the refiner.** SDXL base + refiner is the officially
   recommended two-stage path for 1024² at launch quality. Running base
   alone is faster but visibly weaker on fine detail.
5. **Confusing `fp16` and `bf16` on H100.** Both are supported, but SDXL's
   VAE is fragile under `fp16` (NaNs in certain prompts); use `bf16` or
   the FP32 VAE repo variant. This has nothing to do with FLUX; it is
   SDXL-specific tribal knowledge that needs capture.
6. **Pinning a float revision.** `diffusers` revision hashes are the only
   reliable pin. "Latest" breaks reproducibility between the memo and
   production.
7. **Governance omission.** The memo must call out the NIST AI RMF
   **Govern** function expectations: documented license, documented
   training-data provenance (as the vendor reports it; do not invent
   details), human-eval slice evidence, and a periodic re-review date.
   This is also where OWASP ML Top 10 model-supply-chain concerns and
   MITRE ATLAS checkpoint-tampering mitigations are documented.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern and Map
  functions cover license, provenance, and change-of-mind monitoring.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML06 (model provenance) and ML02 (data-pipeline integrity) frame the
  diligence this memo documents.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain-compromise and
  model-poisoning techniques apply to pretrained backbone selection.

Project / vendor documentation (verify at memo signing):

- Stability AI. *Stable Diffusion XL 1.0 model card.*
  <https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0>.
- Stability AI. *Stable Diffusion XL Refiner 1.0 model card.*
  <https://huggingface.co/stabilityai/stable-diffusion-xl-refiner-1.0>.
- Stability AI. *SDXL Turbo model card.*
  <https://huggingface.co/stabilityai/sdxl-turbo>.
- Black Forest Labs. *FLUX.1 model family overview.*
  <https://huggingface.co/black-forest-labs> and
  <https://blackforestlabs.ai/>.
- Black Forest Labs. *FLUX.1 [dev] model card.*
  <https://huggingface.co/black-forest-labs/FLUX.1-dev>.
- Black Forest Labs. *FLUX.1 [schnell] model card.*
  <https://huggingface.co/black-forest-labs/FLUX.1-schnell>.
- Hugging Face `diffusers`. *SDXL pipeline docs.*
  <https://huggingface.co/docs/diffusers/using-diffusers/sdxl>.
- Hugging Face `diffusers`. *FLUX pipeline docs.*
  <https://huggingface.co/docs/diffusers/api/pipelines/flux>.

Foundational papers:

- Podell, D. et al. *SDXL: Improving Latent Diffusion Models for
  High-Resolution Image Synthesis.* arXiv:2307.01952, 2023.
- Esser, P. et al. *Scaling Rectified Flow Transformers for
  High-Resolution Image Synthesis.* ICML 2024. (Rectified-flow backbone
  family that FLUX is built on.)
