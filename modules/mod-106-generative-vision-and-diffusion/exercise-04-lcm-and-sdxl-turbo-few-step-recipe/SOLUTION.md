# Exercise 04 — LCM and SDXL Turbo Few-Step Recipe

Module: `mod-106-generative-vision-and-diffusion`
Type: implementation + design exercise (runnable 1–8 step pipelines + choice
memo with license and quality trade-offs)

---

## 1. Solution overview

The deliverable is a **few-step inference run book**: reproducible
`diffusers` scripts for three live-grade paths — **LCM-LoRA over SDXL**,
**SDXL Turbo**, and **FLUX.1 [schnell]** — plus a memo that picks a
default for the retailer-preview use case established in
[exercise-02](../exercise-02-sdxl-and-flux-backbone-choice/SOLUTION.md) and
states the license posture for each.

Few-step samplers are not just "the normal pipeline with `--steps 4`".
They require a different scheduler (`LCMScheduler`), a differently
conditioned backbone (distilled or consistency-trained), and a reduced
guidance regime (CFG = 0 or heavily attenuated). Running an undistilled
SDXL at 4 steps with DDIM produces noise; running a distilled checkpoint
with CFG = 7 produces burnt samples. The point of the exercise is to
pin each path's full configuration, not to count timesteps.

The baseline scheduler inherited from
[exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md)
(DDIM / DPM-Solver++ at 25 steps) is the honest comparison point for
quality; §2.5 reports the quality/latency trade.

Output artifacts:

- `generate_lcm.py` — SDXL + LCM-LoRA, 4–8 steps, CFG ≈ 1.
- `generate_sdxl_turbo.py` — SDXL Turbo, 1–4 steps, CFG = 0.
- `generate_flux_schnell.py` — FLUX.1 [schnell], 1–4 steps.
- `few_step_report.md` — the memo with the quality/latency curve and the
  committed default.

---

## 2. Worked implementation

### 2.1 Why few-step sampling is a different regime

- **LCM** (Luo et al. 2023): a consistency-model distillation of latent
  diffusion. The distilled network maps *any* intermediate noisy latent
  directly to a consistent clean prediction. Implemented in `diffusers`
  as a dedicated scheduler (`LCMScheduler`) plus a LoRA (the "LCM-LoRA"
  patch) grafted onto the base backbone. CFG is attenuated inside the
  distillation; external guidance scale ≈ 1.0 is correct — do *not* turn
  CFG up.
- **SDXL Turbo** (Sauer et al. 2023): adversarially distilled single-step
  / few-step SDXL via Adversarial Diffusion Distillation (ADD). Inference
  uses `EulerAncestralDiscreteScheduler` with 1–4 steps, `guidance_scale=0`.
  License: **research / non-commercial** (verify current terms).
- **FLUX.1 [schnell]**: Black Forest Labs' distilled 1–4 step variant of
  FLUX.1. Apache-2.0 licensed. Run via `FluxPipeline` with
  `guidance_scale=0`.

Three invariants hold across all three paths:

1. Step count is small (1–8), and the scheduler is specialised to that
   regime; do not mix with DDIM / DPM-Solver++.
2. CFG is 0 or ≈ 1; the model does not want a second forward pass with
   `guidance_scale > 1`.
3. The *sampling trajectory* is a different family from the base model;
   per-sample determinism at matched seed does not carry over from the
   base SDXL checkpoint.

### 2.2 LCM-LoRA script

```python
# generate_lcm.py
"""SDXL + LCM-LoRA few-step inference. 4-8 steps, CFG ~ 1.0."""
from __future__ import annotations

import argparse

import torch
from diffusers import DiffusionPipeline, LCMScheduler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=4, choices=[2, 4, 6, 8])
    parser.add_argument("--cfg", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="lcm.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = DiffusionPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.bfloat16,
        variant="fp16",
        use_safetensors=True,
    ).to(device)

    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights("latent-consistency/lcm-lora-sdxl")
    # Fuse the LoRA weights into the base UNet for faster inference.
    pipe.fuse_lora()

    out = pipe(
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.cfg,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).images[0]
    out.save(args.out)
    print(f"wrote {args.out} in {args.steps} steps, cfg={args.cfg}")


if __name__ == "__main__":
    main()
```

Key notes:

- **`LCMScheduler`, not DDIM**. The LCM-LoRA is only coherent with
  `LCMScheduler`. Loading the LoRA while keeping the SDXL default
  scheduler is the #1 LCM bug.
- **`guidance_scale=1.0`**, not 7. Higher CFG corrupts the distilled
  predictions. `diffusers` enforces no lower bound; the user has to know.
- **`fuse_lora()` is optional** but makes repeated inference faster;
  `unfuse_lora()` restores the base model for other LoRAs.
- **Compatibility with ControlNet / IP-Adapter from
  [exercise-03](../exercise-03-controlnet-ip-adapter-composition/SOLUTION.md)**:
  LCM-LoRA stacks over `StableDiffusionXLControlNetPipeline`. Weights for
  CN and IP-Adapter typically come down ~20 % at 4-step LCM relative to
  25-step DDIM; re-sweep.

### 2.3 SDXL Turbo script

```python
# generate_sdxl_turbo.py
"""SDXL Turbo, 1-4 steps. License: research / non-commercial (verify current terms)."""
from __future__ import annotations

import argparse

import torch
from diffusers import AutoPipelineForText2Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="turbo.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=torch.bfloat16,
        variant="fp16",
    ).to(device)

    # Turbo expects guidance_scale=0.0; the model is not CFG-conditioned.
    out = pipe(
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=0.0,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).images[0]
    out.save(args.out)
    print(f"wrote {args.out} in {args.steps} steps")


if __name__ == "__main__":
    main()
```

- **`guidance_scale=0.0`**. Turbo does not run the dual unconditional /
  conditional forward pass. Passing `> 0` either silently errors or
  wastes a pass with no quality benefit.
- **License**: SDXL Turbo's model card ships under a research /
  non-commercial clause as of the cited revision. **Re-verify before
  commercial deployment.** Commercial live-preview deployments should
  pick LCM-LoRA (inherits the SDXL base license — RAIL++-M) or FLUX.1
  [schnell] (Apache-2.0).

### 2.4 FLUX.1 [schnell] script

```python
# generate_flux_schnell.py
"""FLUX.1 [schnell], 1-4 steps. Apache-2.0 licensed."""
from __future__ import annotations

import argparse

import torch
from diffusers import FluxPipeline


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="schnell.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell",
        torch_dtype=torch.bfloat16,
    ).to(device)

    out = pipe(
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=0.0,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).images[0]
    out.save(args.out)
    print(f"wrote {args.out} in {args.steps} steps")


if __name__ == "__main__":
    main()
```

### 2.5 Few-step report (template)

```markdown
# few_step_report.md — 2026-12 live-preview path

## Candidates

| Path | Backbone | Steps | CFG | License | Notes |
|---|---|---|---|---|---|
| SDXL + LCM-LoRA | SDXL 1.0 base | 4-8 | ~1.0 | RAIL++-M (inherited) + Apache-2.0 LoRA | Fully composable with ControlNet / IP-Adapter from exercise-03 |
| SDXL Turbo     | SDXL Turbo    | 1-4 | 0.0 | Non-commercial (verify) | Fastest; license blocks commercial use |
| FLUX.1 schnell | FLUX.1 schnell| 1-4 | 0.0 | Apache-2.0 | Commercial-friendly; ecosystem is younger |

## Quality / latency curve (H100, 1024², bf16, batch 1)

| Config                      | Steps | Latency | FID | CLIPScore | Comments |
|---|---|---|---|---|---|
| SDXL base + DPM-Solver++    | 25    | ~2.1 s  | —   | —         | Quality baseline (exercise-01) |
| SDXL + LCM-LoRA             | 4     | ~0.4 s  | —   | —         | Visible but acceptable loss |
| SDXL + LCM-LoRA             | 8     | ~0.7 s  | —   | —         | Within ~5% of 25-step baseline |
| SDXL Turbo                  | 1     | ~0.1 s  | —   | —         | Visibly simpler compositions |
| SDXL Turbo                  | 4     | ~0.4 s  | —   | —         | Close to LCM-4 quality |
| FLUX.1 schnell              | 4     | ~0.9 s  | —   | —         | Best text rendering per step |

<!-- needs-research: fill in FID/CLIPScore after running the eval plan
from exercise-06 against this project's prompt-family slice. Do not copy
numbers from vendor marketing. -->

## Decision

For the retailer live-preview path (from exercise-02):

- **Live preview (< 500 ms, no commercial constraint)**: **SDXL + LCM-LoRA
  at 4 steps**, CFG 1.0. Inherits the SDXL commercial license and stacks
  with the ControlNet / IP-Adapter conditioners from exercise-03.
- **Final render**: SDXL base + refiner at 25 steps, DPM-Solver++ (the
  exercise-02 default).
- **Fallback**: FLUX.1 schnell for projects where SDXL quality is
  insufficient *and* licensing precludes SDXL Turbo.

**Not shipped**: SDXL Turbo in this retailer deployment, because of the
research/non-commercial license. Document the decision in the Govern
artifact for the pipeline.
```

---

## 3. Validation steps

1. **Scheduler bound to the distillation**. LCM runs with `LCMScheduler`
   only; Turbo runs with its shipped scheduler default; FLUX schnell runs
   with `FluxPipeline` defaults. Verify by printing
   `pipe.scheduler.__class__.__name__` after loading.
2. **CFG is in the correct regime**. LCM: ~1.0. Turbo: 0.0. FLUX schnell:
   0.0. Any CFG > 2 on a distilled path is a bug.
3. **License posture recorded.** The report captures the license for the
   chosen path, re-verified at memo signing. Non-commercial paths are
   explicitly fenced out of commercial deployments.
4. **Latency measured on target hardware.** Numbers in the quality/latency
   table come from a run on the actual deployment GPU, not from a blog
   post or vendor claim. Record generator, dtype, and batch size.
5. **Quality measured against prompt family.** CLIPScore and FID are
   produced per
   [exercise-06](../exercise-06-fid-kid-clip-score-evaluation-plan/SOLUTION.md)'s
   plan on the project's real prompt family. Mark unverified numbers with
   `<!-- needs-research: ... -->`.
6. **Composition with ControlNet / IP-Adapter sanity-checked.** If the
   production pipeline needs the conditioners from
   [exercise-03](../exercise-03-controlnet-ip-adapter-composition/SOLUTION.md),
   run them under the distilled path and re-sweep weights; distilled
   checkpoints are more sensitive to over-conditioning.
7. **Determinism scope documented.** Fixed seed produces reproducible
   samples *within* a path, but samples are not comparable
   seed-for-seed across paths (different trajectory families).

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Three paths implemented** — LCM-LoRA, SDXL Turbo, FLUX schnell each runnable | ≤ 1 | 2 | 3 | 3 + each revision-pinned |
| **Scheduler/CFG discipline** — LCMScheduler + CFG ~ 1; Turbo/FLUX CFG = 0 | wrong | mixed | correct | correct + enforced via assert |
| **License posture** — each path's license stated; non-commercial paths fenced | missing | named | fenced | fenced + Govern artifact filed |
| **Quality/latency curve** — measured on target hardware, not quoted | missing | quoted | measured | measured + prompt-family slice |
| **Composition with conditioners** — exercise-03 stack re-swept under distillation | ignored | mentioned | swept | swept + weights committed |
| **Decision + fallback** — concrete default and change-of-mind trigger | missing | default only | default + fallback | default + fallback + trigger |
| **Downstream altitude** — ties to exercise-02 (backbone), exercise-03 (conditioning), exercise-06 (eval) | none | one | two | three |

---

## 5. Common mistakes

1. **Running LCM with the wrong scheduler.** Loading `lcm-lora-sdxl` but
   keeping the default SDXL scheduler produces visibly broken samples
   that look like underfitting. The scheduler is part of the
   configuration, not a cosmetic choice.
2. **High CFG on distilled models.** LCM, Turbo, and FLUX schnell are
   calibrated for no or near-zero external guidance; cranking CFG burns
   contrast and saturates colours.
3. **Mixing LoRAs.** Fusing LCM-LoRA and then loading a style LoRA on top
   can conflict if the style LoRA was trained with normal SDXL CFG;
   verify via a single-LoRA ablation before committing.
4. **Comparing distilled FID to base FID at matched seed.** The samples
   live in different trajectory families; seed-for-seed comparison is
   not meaningful. Compare at the distribution level (FID / CLIPScore).
5. **Shipping SDXL Turbo commercially.** The model card documents a
   research / non-commercial restriction. This is a license-compliance
   failure, not an ambiguous edge case.
6. **Forgetting that ControlNet weights shift under LCM.** A canny
   ControlNet scale that worked at 25-step DDIM will over-constrain at
   4-step LCM. Re-sweep.
7. **Governance omission.** A live-preview path is often the first thing
   users see; under NIST AI RMF **Govern** and **Measure**, the memo
   must name the license, the abuse-reporting path, and the review
   cadence — and must not silently fail over to a non-commercially
   licensed checkpoint in production.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern and
  Measure functions cover license posture, commercial-use attestations,
  and monitoring cadence for the deployed checkpoint.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML06 (model provenance) applies to community-distributed LoRAs and
  distilled checkpoints.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain-compromise
  techniques cover the risk of substituting a trojaned LCM-LoRA for the
  official one.

Reference implementations and project documentation:

- Hugging Face `diffusers`. *LCM guidance.*
  <https://huggingface.co/docs/diffusers/using-diffusers/lcm> and
  <https://huggingface.co/docs/diffusers/using-diffusers/lcm_lora>.
- Hugging Face `diffusers`. *SDXL Turbo guidance.*
  <https://huggingface.co/docs/diffusers/using-diffusers/sdxl_turbo>.
- Hugging Face `diffusers`. *FLUX pipeline docs.*
  <https://huggingface.co/docs/diffusers/api/pipelines/flux>.
- LCM-LoRA weights. <https://huggingface.co/latent-consistency/lcm-lora-sdxl>.
- SDXL Turbo model card. <https://huggingface.co/stabilityai/sdxl-turbo>
  (verify license at time of use).
- FLUX.1 [schnell] model card.
  <https://huggingface.co/black-forest-labs/FLUX.1-schnell>.

Foundational papers:

- Song, Y. et al. *Consistency Models.* ICML 2023.
- Luo, S. et al. *Latent Consistency Models: Synthesizing High-Resolution
  Images with Few-Step Inference.* arXiv:2310.04378, 2023.
- Luo, S. et al. *LCM-LoRA: A Universal Stable-Diffusion Acceleration
  Module.* arXiv:2311.05556, 2023.
- Sauer, A. et al. *Adversarial Diffusion Distillation.* arXiv:2311.17042,
  2023. (SDXL Turbo methodology.)
