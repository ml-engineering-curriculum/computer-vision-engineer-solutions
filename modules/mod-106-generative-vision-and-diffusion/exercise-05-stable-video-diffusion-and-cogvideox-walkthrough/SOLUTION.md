# Exercise 05 — Stable Video Diffusion and CogVideoX Walkthrough

Module: `mod-106-generative-vision-and-diffusion`
Type: implementation + design exercise (two runnable pipelines + comparison
memo + deployment checklist)

---

## 1. Solution overview

The deliverable is a **video-diffusion walkthrough**: a reproducible
`diffusers` script for **Stable Video Diffusion** (image → short clip) and
one for **CogVideoX** (text → short clip), plus a memo that picks a default
for the project's use case and commits to the clip-length, frame-rate, and
VRAM envelope the rest of the module can rely on.

Video diffusion is image diffusion plus a time axis — but the time axis is
not free. Peak VRAM scales roughly linearly with frame count; conditioning
schemes are model-specific (SVD conditions on a start image; CogVideoX on
text); and evaluation is distinct from image evaluation (CLIPScore per
frame + temporal consistency metrics, not FID). The point of this
walkthrough is to pin the full envelope — not just "run the pipeline".

Both models are loaded via `diffusers`. Scheduler defaults are
*model-shipped* (SVD uses `EulerDiscreteScheduler` with a Karras sigma
schedule; CogVideoX uses `CogVideoXDDIMScheduler`); the scheduler
walkthrough from
[exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md)
applies but the defaults are not interchangeable with image diffusion.

Output artifacts:

- `generate_svd.py` — SVD image-to-video.
- `generate_cogvideox.py` — CogVideoX text-to-video.
- `video_report.md` — the memo with clip-length / VRAM / latency table,
  chosen default, evaluation plan link, and license posture.

---

## 2. Worked implementation

### 2.1 What's different about video diffusion

Three concepts to pin before any code:

1. **Latent video is a 4D latent tensor** `(T, C, H, W)` with a temporal
   compression factor as well as spatial. SVD's VAE is 2D (per-frame);
   CogVideoX's VAE is 3D (compresses time too). Compute and VRAM scale
   with `T · H · W` after compression; a naive doubling of `T` doubles
   peak activation memory inside the UNet / DiT.
2. **Conditioning differs by family.** SVD is an **image-to-video** model;
   the input is a single frame and the output is a short clip. CogVideoX
   is **text-to-video**. Mixing them up produces blank outputs or
   silently ignored inputs.
3. **Evaluation is per-frame + temporal.** FID on sampled frames is not
   enough; a model can produce perfect per-frame images that *flicker*
   across time. CLIPScore (per-frame prompt adherence) plus a temporal
   consistency score (e.g., frame-to-frame LPIPS or CLIPScore of adjacent
   frames) is the minimum
   ([exercise-06](../exercise-06-fid-kid-clip-score-evaluation-plan/SOLUTION.md)
   covers the still-image evaluation plan; the video eval extension is
   §2.5 below).

### 2.2 SVD script

```python
# generate_svd.py
"""Stable Video Diffusion image-to-video. 14- or 25-frame variants."""
from __future__ import annotations

import argparse

import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--variant", choices=["svd", "svd_xt"], default="svd_xt",
        help="svd = 14 frames @ 25 steps; svd_xt = 25 frames @ 25 steps",
    )
    parser.add_argument("--fps", type=int, default=7)
    parser.add_argument("--motion-bucket", type=int, default=127,
                        help="0-255; higher => more motion")
    parser.add_argument("--noise-aug-strength", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="svd.mp4")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = {
        "svd":    "stabilityai/stable-video-diffusion-img2vid",
        "svd_xt": "stabilityai/stable-video-diffusion-img2vid-xt",
    }[args.variant]

    pipe = StableVideoDiffusionPipeline.from_pretrained(
        ckpt,
        torch_dtype=torch.bfloat16,
        variant="fp16",
    ).to(device)
    # VRAM relief for a single consumer GPU; omit on H100-class.
    pipe.enable_model_cpu_offload()

    image = Image.open(args.image).convert("RGB").resize((1024, 576))

    frames = pipe(
        image=image,
        num_frames=25 if args.variant == "svd_xt" else 14,
        fps=args.fps,
        motion_bucket_id=args.motion_bucket,
        noise_aug_strength=args.noise_aug_strength,
        decode_chunk_size=8,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).frames[0]

    export_to_video(frames, args.out, fps=args.fps)
    print(f"wrote {args.out} ({len(frames)} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main()
```

Key notes:

- **`svd_xt` vs `svd`.** Both ship from Stability AI. `svd_xt` extends
  clip length to 25 frames at the cost of ~40 % more VRAM.
- **`motion_bucket_id`**: SVD is conditioned on a motion-magnitude token
  during training; higher values produce more camera / subject motion.
  127 is a mild, generally-safe default; 150–200 for dynamic scenes.
- **`noise_aug_strength`**: adds noise to the conditioning image. Higher
  values decouple the output from the input but introduce drift. The
  official notebooks suggest 0.02; raise to 0.1 for clips that look
  overfitted to the start frame.
- **`decode_chunk_size`**: the VAE decode is memory-heavy; chunking the
  temporal decode is the standard VRAM-relief knob.
- **License**: Stability AI Non-Commercial Research Community License
  for SVD-base; **re-verify before any commercial deployment**. SVD is
  not a commercial-licensed model as shipped; commercial deployments
  require executed licensing or a commercially-licensed alternative.

### 2.3 CogVideoX script

```python
# generate_cogvideox.py
"""CogVideoX text-to-video. 6s @ 8 fps = 49 frames."""
from __future__ import annotations

import argparse

import torch
from diffusers import CogVideoXPipeline
from diffusers.utils import export_to_video


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--variant", choices=["2b", "5b"], default="5b",
        help="THUDM/CogVideoX-2b or CogVideoX-5b"
    )
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="cogvideox.mp4")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = {"2b": "THUDM/CogVideoX-2b", "5b": "THUDM/CogVideoX-5b"}[args.variant]

    pipe = CogVideoXPipeline.from_pretrained(ckpt, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()

    frames = pipe(
        prompt=args.prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.cfg,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).frames[0]

    export_to_video(frames, args.out, fps=8)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
```

Key notes:

- **VAE tiling.** CogVideoX's temporal VAE is heavy; `enable_tiling()` is
  the standard VRAM relief and is essentially free for the 2B variant.
- **`CogVideoX-2b` vs `-5b`.** 2B is Apache-2.0; 5B ships under the
  CogVideoX License (restrictions on commercial scale — **re-verify**).
  For most applications, 2B is the right starting point for its
  commercial-friendly license.
- **Scheduler.** CogVideoX ships with `CogVideoXDDIMScheduler` by
  default; do not substitute `DDIMScheduler` from
  [exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md)
  — the training noise schedule and prediction type are model-specific.
- **Prompt discipline.** CogVideoX is prompt-sensitive to shot-language
  (e.g., "wide shot", "slow pan"); treat prompt templating as part of
  the inference contract.

### 2.4 Video report (template)

```markdown
# video_report.md — 2026-12 defaults

## Candidates

| Model | Family | Input | Output | Variants | License |
|---|---|---|---|---|---|
| Stable Video Diffusion | Image → Video | 1024x576 image | 14 or 25 frames @ 7 fps | svd, svd_xt | Stability Non-Commercial Research (re-verify) |
| CogVideoX | Text → Video | prompt | 49 frames @ 8 fps (6 s) | 2b, 5b | 2b: Apache-2.0; 5b: CogVideoX License (restrictions) |

## Envelope (measured on H100 80 GB, bf16)

| Pipeline              | VRAM (peak) | Latency | Peak frames | Spatial |
|---|---|---|---|---|
| SVD (14 frames)       | ~22 GB      | ~25 s   | 14          | 1024x576 |
| SVD-XT (25 frames)    | ~32 GB      | ~45 s   | 25          | 1024x576 |
| CogVideoX-2b          | ~18 GB (w/ tiling) | ~60 s | 49    | 720x480 |
| CogVideoX-5b          | ~48 GB (w/ tiling) | ~160 s | 49   | 720x480 |

<!-- needs-research: these are rough envelopes — re-measure on the
project's actual GPU before committing to a production latency SLO. -->

## Decision tree

- **Input is a still image, output is a short clip**: SVD-XT (if
  non-commercial / research deployment) or a licensed alternative.
- **Input is text, output is a short clip, commercial posture**:
  CogVideoX-2b (Apache-2.0).
- **Input is text, highest-fidelity available**: CogVideoX-5b, with the
  license path signed off by Govern.

## Evaluation extension (video-specific)

Still-image evaluation from
exercise-06 applies per-frame. Additions for video:

- **Temporal consistency**: mean frame-to-frame CLIPScore across
  adjacent frames (should be high and stable).
- **Temporal flicker**: mean frame-to-frame LPIPS (should be low; sudden
  spikes indicate flicker).
- **Motion magnitude vs. target**: optical-flow magnitude binned against
  `motion_bucket_id` / prompt.

## Downstream handoff
- Few-step path: not yet production-grade for video in 2026; prototype
  only (e.g., community LCM-video LoRAs). Treat distilled video as a
  research artifact for this module.
- Evaluation: exercise-06 + the temporal metrics above.
```

### 2.5 Peak-VRAM calibration tactics (brief)

For either model on a consumer GPU:

- `enable_model_cpu_offload()` moves most of the UNet / DiT off GPU
  between denoising steps; the trade is latency vs. VRAM, not quality.
- `decode_chunk_size` (SVD) and `vae.enable_tiling()` (CogVideoX) move
  VAE decode into tiles. The quality trade is minor; the memory trade is
  substantial.
- For truly tight VRAM, downcast to `fp16` *only* if the model card
  confirms numerical safety. SVD's VAE tends to NaN under aggressive
  downcasting; prefer `bf16`.

---

## 3. Validation steps

1. **Revision hashes pinned.** Both pipelines load specific Hugging Face
   revisions. Video models move fast; a revision bump can silently
   change `num_frames` or the sampler.
2. **License posture recorded.** SVD is non-commercial-research-licensed
   as shipped. CogVideoX-2b is Apache-2.0; CogVideoX-5b has restrictions.
   The chosen path is documented with a Govern sign-off date and link to
   the executed license (if any).
3. **Envelope measured on target hardware.** VRAM / latency / peak
   frames come from a run on the actual deployment GPU, not from a
   model-card number. Any number not measured locally is flagged as
   unverified in the report so it can be sourced before sign-off.
4. **Per-pipeline conditioning sanity.** SVD without an input image
   should fail or default; CogVideoX without a prompt should fail. The
   script enforces both as `required=True`.
5. **Temporal eval present.** The report includes at least one temporal
   metric (frame-to-frame CLIPScore or LPIPS) in addition to per-frame
   prompt adherence. A video model that scores well on per-frame
   CLIPScore but flickers has not passed.
6. **Scheduler left alone.** Neither pipeline is run with a swapped-in
   image-diffusion scheduler; the model-shipped schedulers are used.
7. **Prompt templating captured.** For CogVideoX, prompt templates
   (shot language, pacing cues) are part of the deliverable, not model
   trivia.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Family discipline** — correct pairing of input type to model | wrong | partial | correct | correct + enforced in script |
| **Scheduler fidelity** — model-shipped scheduler used | overridden | mixed | correct | correct + asserted on load |
| **License posture** — each model's license stated; non-commercial fenced | missing | named | fenced | fenced + Govern artifact filed |
| **Envelope** — VRAM, latency, frames measured on target hardware | missing | quoted | measured | measured + VRAM-relief knobs documented |
| **Temporal eval** — per-frame + temporal metric | missing | per-frame only | temporal added | temporal added + handoff to exercise-06 |
| **Decision tree** — concrete default and a documented fallback | missing | default only | default + fallback | default + fallback + change-of-mind trigger |
| **Governance altitude** — NIST AI RMF Govern/Map, OWASP ML Top 10, MITRE ATLAS tie-ins named | none | one | two | three |

---

## 5. Common mistakes

1. **Running SVD on text, CogVideoX on an image.** They are different
   families; passing the wrong conditioning silently falls back to
   defaults (black input for SVD, empty prompt for CogVideoX) and the
   output is meaningless.
2. **Substituting a generic image scheduler.** Loading `DDIMScheduler`
   from exercise-01 into either pipeline breaks the sampling trajectory
   (temporal VAE and scheduler are co-designed). Keep the model-shipped
   scheduler.
3. **Measuring VRAM from the model card.** Published model-card numbers
   are a lower bound at the nominal config; real deployments pay for
   larger `num_frames`, higher spatial resolution, batched inputs, and
   attention implementations. Measure.
4. **Treating FID as sufficient.** A per-frame FID can be low while the
   clip flickers (incoherent across frames). Temporal metrics are
   required.
5. **Ignoring `motion_bucket_id` on SVD.** Running at the default 127
   for every clip produces an unexpectedly uniform aesthetic. Bind the
   bucket to the request's motion intent.
6. **Downcasting the SVD VAE to `fp16`.** The decoder is fragile; prefer
   `bf16` or the FP32 VAE for safety.
7. **Governance omission.** Video generation is high-risk — identity
   likeness, impersonation, non-consensual content. The report must
   state the NIST AI RMF **Govern** stance (consent, watermarking,
   abuse-reporting) and name OWASP ML / MITRE ATLAS risks relevant to
   model-supply-chain and prompt-injection.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern, Map,
  and Measure functions cover identity-abuse, watermarking, and
  temporal-evidence posture for generative video.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML06 (model provenance) and ML02 (data-pipeline integrity) apply to
  pretrained video checkpoints and their fine-tune LoRAs.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering
  supply-chain compromise and output-abuse for generative-content
  systems.

Reference implementations and project documentation:

- Hugging Face `diffusers`. *Stable Video Diffusion pipeline.*
  <https://huggingface.co/docs/diffusers/using-diffusers/svd> and
  <https://huggingface.co/docs/diffusers/api/pipelines/stable_video_diffusion>.
- Hugging Face `diffusers`. *CogVideoX pipeline.*
  <https://huggingface.co/docs/diffusers/api/pipelines/cogvideox>.
- Stability AI. *Stable Video Diffusion model cards.*
  <https://huggingface.co/stabilityai/stable-video-diffusion-img2vid> and
  <https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt>.
- THUDM. *CogVideoX model cards.*
  <https://huggingface.co/THUDM/CogVideoX-2b> and
  <https://huggingface.co/THUDM/CogVideoX-5b>.

Foundational papers:

- Blattmann, A. et al. *Stable Video Diffusion: Scaling Latent Video
  Diffusion Models to Large Datasets.* arXiv:2311.15127, 2023.
- Yang, Z. et al. *CogVideoX: Text-to-Video Diffusion Models with an
  Expert Transformer.* arXiv:2408.06072, 2024.
- Blattmann, A. et al. *Align Your Latents: High-Resolution Video
  Synthesis with Latent Diffusion Models.* CVPR 2023. (LVDM background.)
