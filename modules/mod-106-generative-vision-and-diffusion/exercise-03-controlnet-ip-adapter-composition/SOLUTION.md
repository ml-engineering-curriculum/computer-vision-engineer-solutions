# Exercise 03 — ControlNet + IP-Adapter Composition

Module: `mod-106-generative-vision-and-diffusion`
Type: implementation + design exercise (runnable `diffusers` pipeline with
stacked conditioning + ablation report)

---

## 1. Solution overview

The deliverable is a **conditioning stack walkthrough**: a reproducible
`diffusers` script that runs **SDXL + canny ControlNet + IP-Adapter**
together on the same request, an ablation report that isolates each
conditioner's contribution, and a short memo that commits to the
guidance / weight defaults the rest of the module inherits.

Conditioning stacks compose multiplicatively, not additively. ControlNet
and IP-Adapter both route into the UNet's cross-attention and residual
pathways; cranking all of them to 1.0 produces over-constrained, muddy
samples. The point of this exercise is to produce a pipeline in which the
interaction is legible and the per-conditioner weight is controllable.

The reference backbone is **SDXL base 1.0** (from
[exercise-02](../exercise-02-sdxl-and-flux-backbone-choice/SOLUTION.md)),
with scheduler defaults inherited from
[exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md).
`diffusers` is the host library because every conditioner the exercise
touches ships a reference implementation there.

Output artifacts:

- `generate.py` — one-command SDXL + ControlNet + IP-Adapter pipeline.
- `ablate.py` — runs the same prompt across the 2³ on/off combinations of
  (text only | +ControlNet | +IP-Adapter) and writes a grid.
- `conditioning_report.md` — the narrative deliverable with the ablation
  grid, chosen weights, and the guidance / weight defaults the rest of
  the module inherits.

---

## 2. Worked implementation

### 2.1 What each conditioner actually does

Three concepts to pin down before any code:

1. **Text prompt + CFG (classifier-free guidance).** The baseline
   conditioning; the pipeline runs two forward passes (unconditional and
   conditional) and extrapolates. Guidance scale ≈ 5–8 on SDXL is the
   usable range; above that, saturation and artefacts.
2. **ControlNet** (Zhang, Rao, Agrawala 2023). A trainable, auxiliary copy
   of the UNet's encoder whose residuals are added back into the frozen
   backbone. Conditioned on a *structural* image (canny edge, depth,
   OpenPose keypoints, M-LSD lines, segmentation map, scribble). Weight
   controls how strongly the residuals are injected; `conditioning_scale`
   in `diffusers`.
3. **IP-Adapter** (Ye et al. 2023). An image-prompt adapter: a small
   projection network and extra cross-attention layers that let the UNet
   attend to **image features** (via a CLIP image encoder) *in addition
   to* the text prompt. Weight controls the balance between text and
   image guidance; `set_ip_adapter_scale(scale)` in `diffusers`.

ControlNet and IP-Adapter are **orthogonal conditioners**: ControlNet
controls structure (where things go), IP-Adapter controls style /
identity (what things look like). Stacking them is the common 2026
production pattern for reference-image-guided generation with layout
control.

### 2.2 The composition script

```python
# generate.py
"""SDXL + canny ControlNet + IP-Adapter composition.

Inputs:
- text prompt
- structure image (canny edges extracted from a sketch or photo)
- reference image (style / identity to transfer)

Outputs: 1024x1024 PNGs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    DPMSolverMultistepScheduler,
    StableDiffusionXLControlNetPipeline,
)
from PIL import Image


def canny(image_path: Path, low: int = 100, high: int = 200) -> Image.Image:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_path)
    edges = cv2.Canny(bgr, low, high)
    return Image.fromarray(np.stack([edges] * 3, axis=-1))


def build_pipeline(device: str) -> StableDiffusionXLControlNetPipeline:
    controlnet = ControlNetModel.from_pretrained(
        "diffusers/controlnet-canny-sdxl-1.0",
        torch_dtype=torch.bfloat16,
    )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet=controlnet,
        torch_dtype=torch.bfloat16,
        variant="fp16",
        use_safetensors=True,
    )
    # Scheduler default inherited from exercise-01.
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config
    )
    pipe = pipe.to(device)
    # IP-Adapter: SDXL variant hosted alongside the h94 IP-Adapter release.
    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="sdxl_models",
        weight_name="ip-adapter_sdxl.safetensors",
    )
    return pipe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative", default=(
        "lowres, blurry, oversaturated, extra fingers, watermark"
    ))
    parser.add_argument("--structure", required=True, help="path to a sketch or photo")
    parser.add_argument("--reference", required=True, help="path to the style/identity reference")
    parser.add_argument("--controlnet-scale", type=float, default=0.55)
    parser.add_argument("--ip-adapter-scale", type=float, default=0.6)
    parser.add_argument("--cfg", type=float, default=6.5)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="out.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = build_pipeline(device)

    control_image = canny(Path(args.structure))
    reference_image = Image.open(args.reference).convert("RGB")

    pipe.set_ip_adapter_scale(args.ip_adapter_scale)

    out = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative,
        image=control_image,
        ip_adapter_image=reference_image,
        controlnet_conditioning_scale=args.controlnet_scale,
        guidance_scale=args.cfg,
        num_inference_steps=args.steps,
        generator=torch.Generator(device=device).manual_seed(args.seed),
    ).images[0]

    out.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
```

Why these defaults (justified in §2.4):

- `controlnet_conditioning_scale=0.55`. On SDXL canny, values above ~0.7
  over-constrain the backbone; the generated image copies the edges
  pixel-for-pixel and visibly collapses to the control image's structure.
  0.4–0.6 is the usable range for "take this sketch as a strong hint".
- `ip_adapter_scale=0.6`. Values above ~0.8 start overriding the text
  prompt; below ~0.3 the reference image is barely visible. 0.5–0.7 is
  the usable band for "transfer this look, keep my prompt".
- `cfg=6.5`, `steps=25`. SDXL + DPM-Solver++ 25-step default from
  [exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md).

### 2.3 Ablation script

```python
# ablate.py
"""Produce the 2^3 on/off grid for (text | +ControlNet | +IP-Adapter).

Writes:
- ablation_grid.png — 2 rows x 4 cols, labelled.
- ablation.json     — per-cell config.
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from generate import build_pipeline, canny


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative", default="lowres, blurry")
    parser.add_argument("--structure", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="ablation")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = build_pipeline(device)
    control_image = canny(Path(args.structure))
    reference_image = Image.open(args.reference).convert("RGB")

    cases = []
    for use_cn, use_ip in product([False, True], [False, True]):
        cases.append({
            "use_controlnet": use_cn,
            "use_ip_adapter": use_ip,
            "controlnet_scale": 0.55 if use_cn else 0.0,
            "ip_adapter_scale": 0.6 if use_ip else 0.0,
        })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = []
    for i, c in enumerate(cases):
        pipe.set_ip_adapter_scale(c["ip_adapter_scale"])
        img = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative,
            image=control_image,
            ip_adapter_image=reference_image,
            controlnet_conditioning_scale=c["controlnet_scale"],
            guidance_scale=6.5,
            num_inference_steps=25,
            generator=torch.Generator(device=device).manual_seed(args.seed),
        ).images[0]
        label = f"CN={c['controlnet_scale']:.2f} IP={c['ip_adapter_scale']:.2f}"
        d = ImageDraw.Draw(img)
        d.text((16, 16), label, fill=(255, 255, 255))
        img.save(out_dir / f"case_{i}.png")
        tiles.append(img)

    # 2 x 2 contact sheet
    w, h = tiles[0].size
    sheet = Image.new("RGB", (w * 2, h * 2))
    for idx, tile in enumerate(tiles):
        r, col = divmod(idx, 2)
        sheet.paste(tile, (col * w, r * h))
    sheet.save(out_dir / "ablation_grid.png")
    (out_dir / "ablation.json").write_text(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
```

### 2.4 Conditioning report (template)

```markdown
# conditioning_report.md — 2026-12 production defaults

## What we fixed
Backbone: stabilityai/stable-diffusion-xl-base-1.0, revision <hash>.
ControlNet: diffusers/controlnet-canny-sdxl-1.0, revision <hash>.
IP-Adapter: h94/IP-Adapter, subfolder sdxl_models, revision <hash>.
Scheduler: DPMSolverMultistepScheduler, 25 steps (from exercise-01).

## Prompt: "<prompt>" | Reference: <path> | Structure: <path> | Seed: 0

| Cell | CN scale | IP scale | What it shows |
|---|---|---|---|
| (0,0) | 0.00 | 0.00 | Baseline SDXL — prompt-only; no layout control, no reference style. |
| (0,1) | 0.00 | 0.60 | Reference style transfers; layout is arbitrary. |
| (1,0) | 0.55 | 0.00 | Edge-locked composition; style follows prompt only. |
| (1,1) | 0.55 | 0.60 | Both — structure from edges, look from reference. The production target. |

## Sweep summary
- CN sweep at IP=0.60 across {0.3, 0.45, 0.55, 0.7, 0.9}: structural
  fidelity rises monotonically; at 0.9 the model copies edges pixel-wise
  and discards reference identity.
- IP sweep at CN=0.55 across {0.3, 0.45, 0.6, 0.75, 0.9}: reference
  influence rises; at 0.9 the text prompt is partially overridden.

## Recommended defaults (this backbone, this task family)
- CFG scale: 6.5
- ControlNet (canny) scale: 0.55
- IP-Adapter scale: 0.6
- Scheduler: DPM-Solver++ 25 steps

Alternates:
- Depth ControlNet instead of canny: scale starts at 0.4 (depth maps are
  spatially denser; same weight hits harder).
- OpenPose ControlNet: scale starts at 0.7 (sparse pose is weaker signal
  per step and tolerates stronger weights).

## Downstream handoff
- Few-step path: exercise-04 (LCM / SDXL Turbo). ControlNet-canny LoRAs
  exist for LCM-SDXL; IP-Adapter is compatible.
- Evaluation: exercise-06 (prompt adherence via CLIPScore + human-eval;
  structure adherence via edge-IoU against the input canny).
```

### 2.5 Multi-ControlNet note (brief)

`StableDiffusionXLControlNetPipeline` accepts a *list* of `ControlNetModel`
instances and a list of control images. The common production stack is
`[canny, depth]` with scales `[0.4, 0.3]`. Stacking two ControlNets at the
same weight you would use for one in isolation is a frequent mistake: the
residual contributions add, and the model over-constrains. Halve each
scale as a starting point and sweep.

---

## 3. Validation steps

1. **Revision hashes pinned.** Every component — SDXL base, ControlNet,
   IP-Adapter — is loaded at a specific Hugging Face revision. The report
   captures all three. `diffusers` has rev-dependent pipeline internals.
2. **Ablation grid exists and is interpretable.** The 2×2 grid must show
   a visible, named difference for each conditioner. If the IP-Adapter
   "on" cell and "off" cell look identical, either the loader failed
   silently or the scale is too low to matter — fix before continuing.
3. **CN / IP scale sweeps performed.** Do not trust the defaults blind;
   the sweep is the thing that justifies them. Record the sweep in the
   report, not just the chosen number.
4. **Classifier-free guidance scale in band.** CFG > 10 almost always
   overshoots on SDXL; the report must defend any value outside ~5–8.
5. **Scheduler contract carried over.** The chosen pipeline uses the
   scheduler default committed in
   [exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md).
   If a release note from `diffusers` changes the pipeline's default
   scheduler, re-pin explicitly.
6. **Negative prompt discipline.** Negative prompts silently change
   generation; they must be captured in the report alongside positives.
7. **Prompt-adherence smoke test.** Pick one prompt that *should* be
   overridden by the reference (e.g., prompt says "red dress", reference
   is a blue dress): if the ablation cell (CN off, IP on) does not
   produce blue, IP-Adapter is not working.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Conditioner semantics** — explains what ControlNet and IP-Adapter each control, and why they're orthogonal | not covered | one named | both named | both named + explained in terms of UNet residual / cross-attn paths |
| **Composition correctness** — pipeline loads and runs with both conditioners, revision-pinned | broken | runs, pins missing | runs + revision-pinned | revision-pinned + checksum-verified |
| **Ablation discipline** — all four on/off cells visualised | missing | partial | 4 cells | 4 cells + sweep per conditioner |
| **Weight defaults justified** — defaults come from the sweep, not from a blog post | vague | asserted | justified | justified + production-tested |
| **Negative prompt + CFG discipline** — both captured, in-band | missing | one | both | both + bounded with rationale |
| **Downstream altitude** — explicit handoff to exercise-04 (distillation) and exercise-06 (eval) | none | one | both | both + structure-adherence metric defined |
| **Multi-ControlNet guidance** — scale-halving rule stated | missing | mentioned | stated + sweep | stated + sweep + documented pattern |

---

## 5. Common mistakes

1. **Scaling both ControlNet and IP-Adapter to 1.0.** The sample collapses
   to a muddy over-constrained render. Treat 1.0 as a diagnostic upper
   bound, not a default.
2. **Confusing IP-Adapter with LoRA.** LoRA fine-tunes the model; IP-Adapter
   is inference-time image guidance. The licensing, storage, and
   governance stories are different.
3. **Preprocessing the control image wrong.** Canny ControlNet expects a
   canny edge map; passing the raw image breaks it silently. Depth
   ControlNet expects a depth map; passing a canny breaks depth. Match
   the preprocessor to the ControlNet variant.
4. **Mixing SD1.5 and SDXL weights.** SDXL ControlNets and IP-Adapters
   have SDXL-specific variants (`sdxl_models/` subfolder for IP-Adapter).
   Loading a SD1.5-trained adapter into SDXL does not raise an error —
   it just produces garbage.
5. **Forgetting the scheduler.** `StableDiffusionXLControlNetPipeline`
   defaults to `EulerDiscreteScheduler` on load. If the exercise-01
   default is DPM-Solver++, re-set it explicitly; otherwise the step
   count knee moves and the sweep is invalid.
6. **Treating CFG as a style knob.** CFG controls prompt adherence
   strength, not style. Pushing CFG up to compensate for a weak
   IP-Adapter scale is a category error.
7. **Governance omission.** A reference-image-conditioning pipeline can
   be abused to replicate a named person or a copyrighted work; the
   report must call out the NIST AI RMF **Govern** function
   expectations (consent / license for reference images, logging of
   reference-image hashes, abuse-reporting path). This is also where
   OWASP ML Top 10 prompt-injection and MITRE ATLAS techniques around
   dataset-poisoning via public adapters apply.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern and
  Measure functions cover conditioning-input provenance (reference
  images) and abuse-reporting posture.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (data-pipeline integrity) and ML06 (model provenance) cover
  community adapters and preprocessing shims loaded into the pipeline.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques around
  model-component tampering and supply-chain compromise apply to
  third-party ControlNet / IP-Adapter weights.

Reference implementations and project documentation:

- Hugging Face `diffusers`. *ControlNet pipelines overview.*
  <https://huggingface.co/docs/diffusers/using-diffusers/controlnet> and
  <https://huggingface.co/docs/diffusers/api/pipelines/controlnet_sdxl>.
- Hugging Face `diffusers`. *IP-Adapter usage.*
  <https://huggingface.co/docs/diffusers/using-diffusers/ip_adapter>.
- h94 / Tencent ARC. *IP-Adapter.* Weights and model cards.
  <https://huggingface.co/h94/IP-Adapter>.
- `diffusers`. *Canny ControlNet for SDXL.*
  <https://huggingface.co/diffusers/controlnet-canny-sdxl-1.0>.

Foundational papers:

- Zhang, L., Rao, A., Agrawala, M. *Adding Conditional Control to
  Text-to-Image Diffusion Models.* ICCV 2023. (ControlNet.)
- Ye, H. et al. *IP-Adapter: Text Compatible Image Prompt Adapter for
  Text-to-Image Diffusion Models.* arXiv:2308.06721, 2023.
- Mou, C. et al. *T2I-Adapter: Learning Adapters to Dig out More
  Controllable Ability for Text-to-Image Diffusion Models.* AAAI 2024.
  (Adjacent conditioner family for context.)
