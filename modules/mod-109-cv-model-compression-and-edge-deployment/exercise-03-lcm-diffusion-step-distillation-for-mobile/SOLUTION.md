# Exercise 03 — LCM-LoRA Diffusion Step-Distillation for Mobile

Module: `mod-109-cv-model-compression-and-edge-deployment`
Type: implementation + design exercise (worked LCM-LoRA distillation
recipe, few-step sampling pipeline, mobile export, grading rubric)

---

## 1. Solution overview

The deliverable is an **LCM-LoRA step-distillation recipe for mobile
diffusion inference**: given a Stable-Diffusion-family teacher (the
running example here is SD 1.5 / SDXL), produce a lightweight
**LoRA adapter** that, when merged in, lets the model generate
plausible 512×512 images in **4–8 sampling steps** on a mobile NPU
(Snapdragon 8 Gen 3, Apple Neural Engine, or NVIDIA Jetson Orin) and
then wire the resulting model into the export path that feeds
[exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md)
and
[exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md).

LCM (Latent Consistency Model; Luo et al. 2023) distils a many-step
diffusion sampler into a **consistency model** that produces a good
latent after very few steps. **LCM-LoRA** (Luo et al. 2023) is the
small-footprint variant: train only a LoRA adapter on top of the
teacher UNet. The LoRA format is why this recipe is mobile-tractable
— the adapter is 100–200 MB, it merges cleanly into the teacher at
export time, and it can be swapped on a per-style basis without
re-exporting the full UNet.

This exercise deliberately *does not* duplicate the DDPM/DDIM
scheduler walkthrough in
[mod-106 exercise-01](../../mod-106-generative-vision-and-diffusion/exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md)
or the few-step distillation theory in
[mod-106 exercise-04](../../mod-106-generative-vision-and-diffusion/exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md).
Those are prerequisites; the work here is the **deploy-side** recipe:
training targeted at a shipping on-device runtime, memory footprint,
and latency budget.

Output artifacts:

- `distill_lcm_lora.py` — training script.
- `sample_lcm_lora.py` — inference entry point using `LCMScheduler`
  (4–8 steps, `guidance_scale=1.0`).
- `export_mobile.py` — merges LoRA → UNet, exports ONNX / Core ML /
  LiteRT per target.
- `recipes/lcm-lora-sd15-mobile.yaml`,
  `recipes/lcm-lora-sdxl-mobile.yaml`.
- `REPORT.md` — final latency / memory / FID vs teacher report keyed
  to the LoRA checkpoint hash.

---

## 2. Worked implementation

### 2.1 Why LCM-LoRA, and what the few-step gate costs

The baseline SD 1.5 sampler needs ~25–50 DDIM steps at
`guidance_scale=7.5` to reach the usual quality bar. Each step runs
the full UNet forward *twice* (classifier-free guidance: one
conditional + one unconditional pass). Even at 512×512 that is hundreds
of UNet calls per image — intractable on a phone.

Two paradigms solve this:

1. **Progressive distillation** (Salimans & Ho 2022): train a student
   sampler to match the teacher's two-step output in one step; halve
   the step count; repeat. Requires full fine-tuning per halving.
2. **Consistency models / LCM** (Song et al. 2023; Luo et al. 2023):
   train the network to be **self-consistent along the diffusion
   trajectory** — any `x_t` maps to the same clean `x_0`. Once trained,
   the model can jump from any `t` to `x_0` directly, so very few steps
   suffice. **LCM-LoRA** does this in LoRA-space on top of the
   teacher.

The deploy-side implications:

- The LCM scheduler sets **`guidance_scale=1.0`** (no CFG at inference)
  — because guidance is baked into the distillation objective. This
  cuts the number of UNet calls *per step* in half, on top of cutting
  the number of steps from 25–50 to 4–8. The two speedups compound.
- The **LoRA** footprint is the deploy win: train only the adapter
  and ship a much smaller artifact than a full distilled UNet.
- There is a **FID / quality cost**. 4-step LCM is visibly rougher
  than 25-step DDIM on fine texture. The recipe here defaults to
  **8 steps for the mobile product build** and **4 steps only for
  previews / low-latency UX**.

### 2.2 Recipe

```yaml
# recipes/lcm-lora-sd15-mobile.yaml
name: lcm-lora-sd15-mobile
teacher:
  model_id: runwayml/stable-diffusion-v1-5
  dtype: fp16
  resolution: 512

lora:
  target_modules:
    - to_q
    - to_k
    - to_v
    - to_out.0
    - proj_in
    - proj_out
    - ff.net.0.proj
    - ff.net.2
  rank: 64
  alpha: 64
  dropout: 0.0

distillation:
  algorithm: latent_consistency_distillation
  teacher_cfg_scale_embedded: 7.5          # guidance baked into target
  consistency_time_schedule: skipping-step 20
  loss: huber
  precision: bf16
  grad_checkpointing: true

optimizer:
  type: adamw
  lr: 1.0e-4
  weight_decay: 0.01

training:
  dataset: laion_pop_cc_by_subset          # CC-BY-licensed captioned images only
  batch_size: 8                            # per-GPU, bf16 on an A100-80G
  steps: 25_000
  warmup_steps: 500

inference:
  scheduler: LCMScheduler
  num_inference_steps: 8
  guidance_scale: 1.0

acceptance:
  teacher_sampler: DPMSolverMultistepScheduler
  teacher_steps: 25
  teacher_guidance_scale: 7.5
  metric:
    fid_subset: 10_000
    clip_score_prompts: 1_000
    max_fid_gap: 5.0                       # vs teacher @ 25 steps
    min_clip_score: 0.26                   # same prompt set
  mobile_budget:
    target: snapdragon-8-gen-3-npu
    p99_s: 2.5                             # end-to-end image at 512x512, 8 steps
    resident_mb: 1400                      # full merged UNet, fp16
```

A matching `recipes/lcm-lora-sdxl-mobile.yaml` sets
`resolution: 1024`, `target_modules` adjusted for the SDXL UNet,
`lora.rank: 128`, and relaxes the mobile budget (SDXL at 1024² is at
the edge of what current NPUs can run interactively).

### 2.3 Training loop

LCM-LoRA has one subtlety that trips up first implementations: the
teacher's `guidance_scale` is **folded into the distillation target**
at training time (so the student can sample at
`guidance_scale=1.0`). The training step therefore computes a
`w_embedding` that represents the target guidance strength and
conditions the model on it. The Diffusers tutorial
`train_lcm_distill_lora_sd_wds.py` is the reference implementation
this recipe closely mirrors; the key routine below is a simplified
illustration.

```python
# distill_lcm_lora.py — illustrative
import torch
import torch.nn.functional as F

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    LCMScheduler,
    UNet2DConditionModel,
)
from peft import LoraConfig, get_peft_model


def prepare_target(
    teacher: UNet2DConditionModel,
    noise_scheduler: DDPMScheduler,
    prompt_embeds: torch.Tensor,
    uncond_embeds: torch.Tensor,
    latents: torch.Tensor,
    noise: torch.Tensor,
    t: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    """Classifier-free-guidance teacher prediction, folded into the LCM target.

    The student later samples at w=1 (no CFG) because the teacher's
    guidance is already in its training signal.
    """
    noisy = noise_scheduler.add_noise(latents, noise, t)
    with torch.no_grad():
        eps_cond = teacher(noisy, t, encoder_hidden_states=prompt_embeds).sample
        eps_uncond = teacher(noisy, t, encoder_hidden_states=uncond_embeds).sample
    eps_guided = eps_uncond + w[:, None, None, None] * (eps_cond - eps_uncond)
    return eps_guided


def distill_step(
    student: UNet2DConditionModel,              # UNet with LoRA attached
    teacher: UNet2DConditionModel,              # frozen FP16
    noise_scheduler: DDPMScheduler,
    lcm_scheduler: LCMScheduler,
    batch: dict,
    cfg: dict,
) -> torch.Tensor:
    latents = batch["latents"]                   # VAE-encoded, scaled
    noise = torch.randn_like(latents)
    bsz = latents.shape[0]
    device = latents.device

    # Sample a step index on the skipping-step schedule.
    t_index = torch.randint(0, lcm_scheduler.num_inference_steps, (bsz,), device=device)
    t = lcm_scheduler.timesteps[t_index]
    t_prev = lcm_scheduler.timesteps[torch.clamp(t_index - 1, min=0)]
    w = torch.full((bsz,), cfg["distillation"]["teacher_cfg_scale_embedded"], device=device)

    eps_teacher = prepare_target(
        teacher, noise_scheduler,
        batch["prompt_embeds"], batch["uncond_embeds"],
        latents, noise, t, w,
    )

    noisy = noise_scheduler.add_noise(latents, noise, t)
    eps_student = student(noisy, t, encoder_hidden_states=batch["prompt_embeds"]).sample

    # LCM consistency loss: the student at t must agree with the teacher's
    # jump to the earlier step t_prev. Huber loss is gentler than MSE on
    # the heavy-tailed epsilon residuals.
    target_x0_from_teacher = lcm_scheduler.get_scalings_for_boundary_condition_discrete(t)[0] * (
        noisy - eps_teacher * extract_into_tensor(noise_scheduler.alphas_cumprod, t, noisy.shape).sqrt()
    )
    pred_x0_from_student = lcm_scheduler.get_scalings_for_boundary_condition_discrete(t)[0] * (
        noisy - eps_student * extract_into_tensor(noise_scheduler.alphas_cumprod, t, noisy.shape).sqrt()
    )
    return F.huber_loss(pred_x0_from_student, target_x0_from_teacher, reduction="mean")


def main(cfg_path: str) -> None:
    cfg = yaml.safe_load(open(cfg_path))
    teacher = UNet2DConditionModel.from_pretrained(
        cfg["teacher"]["model_id"], subfolder="unet", torch_dtype=torch.float16
    ).cuda().eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = UNet2DConditionModel.from_pretrained(
        cfg["teacher"]["model_id"], subfolder="unet", torch_dtype=torch.float32
    ).cuda()
    lora_config = LoraConfig(
        r=cfg["lora"]["rank"],
        lora_alpha=cfg["lora"]["alpha"],
        target_modules=cfg["lora"]["target_modules"],
        lora_dropout=cfg["lora"]["dropout"],
    )
    student = get_peft_model(student, lora_config)
    student.print_trainable_parameters()      # typically < 1% of UNet params

    # ... scheduler, optimizer, dataloader, training step loop omitted for brevity
```

Only **LoRA parameters are trainable**; the base UNet stays frozen.
This is the property that keeps the artifact small and makes the
merged export feasible.

### 2.4 Inference and mobile export

```python
# sample_lcm_lora.py — illustrative
import torch

from diffusers import DiffusionPipeline, LCMScheduler


def build_pipeline(base_model: str, lora_ckpt: str, device: str = "cuda"):
    pipe = DiffusionPipeline.from_pretrained(base_model, torch_dtype=torch.float16).to(device)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(lora_ckpt)
    return pipe


def generate(pipe, prompt: str, steps: int = 8, seed: int = 0) -> list:
    g = torch.Generator(device=pipe.device).manual_seed(seed)
    return pipe(
        prompt=prompt,
        num_inference_steps=steps,
        guidance_scale=1.0,                   # do NOT raise; CFG is baked into LCM
        generator=g,
    ).images
```

```python
# export_mobile.py — illustrative
import torch

from diffusers import DiffusionPipeline, LCMScheduler


def merge_lora_and_export(base_model: str, lora_ckpt: str, target: str, out_dir: str) -> None:
    pipe = DiffusionPipeline.from_pretrained(base_model, torch_dtype=torch.float16)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(lora_ckpt)
    pipe.fuse_lora()                          # merges LoRA weights into the base UNet
    pipe.unload_lora_weights()                # LoRA params removed; UNet carries the delta

    if target == "coreml":
        export_coreml(pipe, out_dir)          # uses python_coreml_stable_diffusion
    elif target == "litert":
        export_tflite_litert(pipe, out_dir)   # AI Edge Torch / LiteRT converter
    elif target == "qaihub":
        submit_to_qai_hub(pipe, out_dir)      # see exercise-07
    else:
        raise ValueError(target)
```

**Fusing** the LoRA is the step that lets the mobile exporters see a
plain UNet. Without the fuse, the exporter has to serialise LoRA as
extra modules; most mobile runtimes do not special-case this.

### 2.5 Mobile runtime notes

- **iOS / Core ML.** Apple publishes the
  `apple/ml-stable-diffusion` repository with ANE-tuned exports.
  Run the official converter against the fused UNet; the
  `--chunk-unet` flag keeps intermediate sizes under the ANE's
  bandwidth limit for 512×512 at 8 steps.
- **Android / LiteRT.** The Google AI Edge Torch converter is the
  shipping path; it handles PyTorch → LiteRT with GPU / NNAPI /
  Hexagon delegate support.
- **Snapdragon.** The cross-vendor path is Qualcomm AI Hub: submit
  the ONNX graph, pick the Hexagon runtime, and consume the compiled
  artifact. See
  [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md).

### 2.6 Governance mapping

| Governance requirement | Where satisfied |
|---|---|
| NIST AI RMF **Govern 1.4** — permitted use of training data | Distillation dataset restricted to CC-BY (or equivalent) subsets; captions provenance recorded |
| NIST AI RMF **Measure 2.3** — performance under conditions of use | Acceptance: FID + CLIPScore vs teacher at the shipping step count on the actual mobile runtime |
| OWASP ML Top 10 **ML06** — Model and Data Provenance | LoRA checkpoint hash + teacher checkpoint hash + merged UNet hash all recorded in `REPORT.md` |
| OWASP ML Top 10 **ML08** — Model skewing | 4-step vs 8-step mode is called out explicitly; lower-step mode is tagged as a UX preview, not a production image |
| MITRE ATLAS **Model Access / Supply Chain** | Base model pulled from a pinned HF revision; LoRA merged with a pinned diffusers version; export toolchain versions pinned in the recipe |

---

## 3. Validation steps

1. **LoRA-only training.** Print `trainable_parameters` after
   `get_peft_model`. It should be < 1% of the UNet. Anything larger
   means the LoRA target list has drift — the full UNet is being
   trained and the "LoRA artifact" is really a fine-tuned UNet.
2. **`guidance_scale` at inference.** The sampling call must use
   `guidance_scale=1.0` with `LCMScheduler`. Setting it higher stacks
   guidance on a model that already has it baked in and produces
   over-saturated outputs. This is the most common bug in first LCM
   deployments.
3. **FID / CLIP gate.** On the pinned prompt set, FID gap to the
   teacher at 25 DDIM steps must be ≤ 5.0 and mean CLIPScore
   ≥ 0.26. Below that, train longer or reconsider the LoRA rank.
4. **Latency on target.** p99 end-to-end image on the actual device
   (not on the training GPU) must meet the mobile budget at the
   shipping step count. Measure after fused-LoRA export, not before.
5. **Preview vs product mode.** The 4-step preview output must be
   labelled as such in the UX; a user seeing a 4-step image should not
   be told it is the model's final-quality output.
6. **Rebuild from a pinned seed.** Same seed, same LoRA, same prompt →
   byte-identical latent on the host GPU. Non-bitwise reproducibility
   at the target device is acceptable (operator fusion and scheduler
   epsilon differ), but on the host it should be deterministic.
7. **Safety filters pass.** Re-run the teacher's safety / NSFW
   classifier over a representative generated sample from the student.
   Distillation sometimes erodes the implicit safety prior of the
   teacher; this is an OWASP ML08 (Model Skewing) check.

---

## 4. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Method choice defended** — LCM-LoRA vs full LCM vs progressive distillation | choice without rationale | one trade-off | artifact-size + licensing + step-count defended | artifact-size + licensing + step-count + CFG-fold defended with mobile context |
| **LoRA scope** — targeted modules and rank justified | all-or-nothing | rank picked, no module list | module list defended for UNet attention layers | module list + rank + alpha + target-adapter policy explained |
| **Guidance folding** — CFG at training vs inference clearly handled | not addressed | mentioned | `guidance_scale=1.0` at inference enforced | enforced + explained + tested against the bug of raising guidance |
| **Acceptance gate** — FID + CLIP + step-count-stratified | missing | one metric | FID + CLIP | FID + CLIP + 4-step preview mode labelled separately |
| **Mobile export path** — fused UNet, runtime target, artifact size | absent | ONNX only | ONNX + one runtime | fused export + Core ML + LiteRT or AI Hub paths |
| **Latency / memory budget** — measured on target device | not stated | listed | listed + measured host | listed + measured on target NPU with step-count conditions |
| **Provenance / reproducibility** — hashes, pinned seeds, pinned versions | absent | one hash | hashes + seed | hashes + seed + pinned HF revisions + pinned toolchain |
| **Governance mapping** — standards mapped | not addressed | one standard | two standards | NIST AI RMF, OWASP ML Top 10 (ML06 + ML08), MITRE ATLAS mapped |

Automatic failures:

- `guidance_scale > 1.0` is used at inference with the LCM scheduler
  (the classic bug).
- The LoRA is not merged before mobile export, so the shipping
  artifact ships LoRA separately into a runtime that cannot apply it.
- Training data licensing is not stated; the deployed model has an
  undefined training-data provenance chain.

---

## 5. Common mistakes

1. **Raising `guidance_scale` at inference.** The LCM teacher
   embedding already contains the CFG; raising it at inference is a
   double-count that over-saturates colours and crushes contrast. The
   fix is the one-line `guidance_scale=1.0` in the sampler.
2. **Training with the full UNet unfrozen.** Produces a usable model
   but a shipping artifact ~2.5 GB larger than a LoRA — the whole
   point of LCM-LoRA is the small-footprint adapter.
3. **Picking the wrong LoRA target modules.** Covering only `to_q`,
   `to_k`, `to_v` is insufficient on SD 1.5 — the adapter is too
   under-parameterised. Covering the entire UNet is overkill and
   explodes the artifact. The reference list (all attention projections
   plus the FFN linears) is the empirically defended middle.
4. **4-step mode shipped as the primary quality mode.** Visibly
   rougher than 8-step on texture and faces; 4-step is a UX preview,
   not a final-image mode.
5. **Running FID on a tiny prompt set.** FID below ~5k samples is
   noisy enough to hide a 2–3 point regression. The recipe pins
   10k samples deliberately.
6. **Skipping the fuse_lora step.** The model works but every
   inference pays the LoRA addition cost; on mobile that is wasted
   bandwidth. Fuse once at export.
7. **Latency measured on the training GPU.** The mobile NPU's latency
   is dominated by memory bandwidth and operator fusion, not by
   teraflops; a 2.5 s A100 latency is irrelevant to a 2.5 s Snapdragon
   latency.
8. **Ignoring the preview-vs-product distinction in the product UI.**
   An image labelled "4-step preview" being used as the saved result
   is a UX bug that leaks the distillation's accuracy cost into the
   product.
9. **Training on uncleared data.** LCM-LoRA inherits whatever biases
   and licensing posture the training dataset carries. Pin to a
   licensed subset and record the subset manifest in `REPORT.md`.

---

## 6. References

Official reference implementations:

- Luo, S. et al. *Latent Consistency Models: Synthesizing
  High-Resolution Images with Few-Step Inference.* 2023.
  <https://latent-consistency-models.github.io/>.
- Luo, S. et al. *LCM-LoRA: A Universal Stable-Diffusion
  Acceleration Module.* 2023.
  <https://huggingface.co/latent-consistency/lcm-lora-sdv1-5>.
- Hugging Face Diffusers LCM / LCM-LoRA documentation and training
  scripts.
  <https://huggingface.co/docs/diffusers/en/using-diffusers/inference_with_lcm_lora>.
- Hugging Face Diffusers reference LCM distillation training script
  (`train_lcm_distill_lora_sd_wds.py`).
  <https://github.com/huggingface/diffusers/tree/main/examples/consistency_distillation>.

Foundational references (cited for method, not numbers):

- Song, Y. et al. *Consistency Models.* ICML 2023. The underlying
  consistency-training formulation.
- Salimans, T. & Ho, J. *Progressive Distillation for Fast Sampling
  of Diffusion Models.* ICLR 2022. The predecessor that LCM supersedes
  for few-step mobile diffusion.
- Ho, J. et al. *Classifier-Free Diffusion Guidance.* NeurIPS 2021
  workshop paper. Foundation for the CFG term that LCM folds into
  training.

Mobile runtimes:

- Apple ML Stable Diffusion (ANE path).
  <https://github.com/apple/ml-stable-diffusion>.
- Google AI Edge Torch (LiteRT path).
  <https://github.com/google-ai-edge/ai-edge-torch>.
- Qualcomm AI Hub. <https://aihub.qualcomm.com/>. Shipping path for
  Snapdragon NPUs.

Governance:

- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP ML Top 10 — ML06, ML08.
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Related in-module exercises:

- INT8 recipe for the UNet backbone:
  [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md).
- Cross-platform port (Core ML + LiteRT):
  [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).
- Snapdragon deployment:
  [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md).
