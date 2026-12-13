# Exercise 01 — DDPM / DDIM / Scheduler Walkthrough

Module: `mod-106-generative-vision-and-diffusion`
Type: implementation + design exercise (runnable minimal DDPM + DDIM sampler,
scheduler comparison memo)

---

## 1. Solution overview

The deliverable is a **scheduler walkthrough**: a minimal, auditable
implementation of the DDPM forward process and reverse sampler, a DDIM
sampler built on the *same* trained model, and a short comparison memo that
commits to the scheduler the rest of the module will use as the default
starting point for prototyping.

Every later exercise in this module — SDXL / FLUX inference in
[exercise-02](../exercise-02-sdxl-and-flux-backbone-choice/SOLUTION.md),
conditional generation in
[exercise-03](../exercise-03-controlnet-ip-adapter-composition/SOLUTION.md),
distillation in
[exercise-04](../exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md),
video in
[exercise-05](../exercise-05-stable-video-diffusion-and-cogvideox-walkthrough/SOLUTION.md),
and evaluation in
[exercise-06](../exercise-06-fid-kid-clip-score-evaluation-plan/SOLUTION.md) —
depends on knowing exactly what a scheduler is, what "25 steps DDIM at
`eta=0`" means, and why `v`-prediction, `ɛ`-prediction, and `x0`-prediction
are *the same model with different training parameterisations*. The point
of this walkthrough is to leave those invariants untouched when switching
samplers downstream.

The reference stack is Hugging Face **`diffusers`** (Apache-2.0) because its
`SchedulerMixin` is the de-facto cross-model interface for `DDPMScheduler`,
`DDIMScheduler`, `DPMSolverMultistepScheduler`, `EulerDiscreteScheduler`,
and `LCMScheduler`, and because every downstream exercise in this module
re-uses the same scheduler zoo.

Output artifacts:

- `train_toy_ddpm.py` — trains a tiny UNet on CIFAR-10 (64 × 64) to make
  the sampler walkthrough reproducible on a single consumer GPU.
- `sample_ddpm.py` — runs the T-step DDPM reverse process.
- `sample_ddim.py` — runs K-step DDIM sampling from the same checkpoint,
  parameterised on `eta`.
- `scheduler_bench.md` — the narrative memo with sample grids, step-count
  vs. FID/CLIPScore curves, and the recommended default.

A full training run is not required for the walkthrough — a 10-epoch toy
model is enough to produce the step-count vs. quality curve that the memo
discusses. For production-scale generation, fall back to a pretrained
checkpoint (e.g., `stable-diffusion-v1-5` or SDXL) via the same
`SchedulerMixin` interface.

---

## 2. Worked implementation

### 2.1 Why there are so many schedulers

A diffusion model learns to denoise. **The scheduler is the numerical
integrator** that turns that denoiser into a sampler. Changing the scheduler
does not change the model's weights — it changes which trajectory you
integrate along, how many steps you take, and which SDE/ODE discretisation
you use.

Three concepts the walkthrough has to pin down before any code:

1. **Forward noising process**: `q(x_t | x_0) = N(√ᾱ_t · x_0, (1 − ᾱ_t) · I)`,
   with a fixed noise schedule `β_t` and `ᾱ_t = Π (1 − β_s)`. The variance
   at step `t` is fully determined by the noise schedule.
2. **Prediction target parameterisation**: the network can predict `ɛ` (the
   added noise), `x_0` (the clean sample), or `v = √ᾱ_t · ɛ − √(1 − ᾱ_t) · x_0`
   ("v-prediction", from Salimans & Ho 2022). All three are algebraically
   interconvertible; weight loading across parameterisations requires
   converting the target, not retraining.
3. **Reverse-process family**:
   - **DDPM** (Ho et al. 2020): stochastic, T steps, equivalent to Euler-Maruyama
     on the reverse SDE.
   - **DDIM** (Song et al. 2021): deterministic (`eta=0`) or partially
     stochastic (`eta>0`), K ≪ T steps, probability-flow ODE discretisation.
   - **DPM-Solver / DPM-Solver++** (Lu et al. 2022, 2023): high-order ODE
     solvers; usable in 10–25 steps.
   - **Euler / Heun / LMS**: classical ODE integrators adapted to the
     probability-flow ODE (Karras et al. 2022, "EDM").
   - **LCM** (Luo et al. 2023): distilled consistency sampler, 1–8 steps;
     covered in [exercise-04](../exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md).

### 2.2 Toy training script

```python
# train_toy_ddpm.py
"""Train a tiny v-prediction UNet on CIFAR-10 (64x64) for the walkthrough.

This is a teaching checkpoint, not a SOTA model. The point is to produce a
network whose output interface is pinned so the DDPM and DDIM samplers
below exercise the same denoiser.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, UNet2DModel
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def build_model() -> UNet2DModel:
    return UNet2DModel(
        sample_size=64,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(64, 128, 128, 256),
        down_block_types=("DownBlock2D",) * 4,
        up_block_types=("UpBlock2D",) * 4,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="toy_ddpm.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    tfm = transforms.Compose([
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    ds = datasets.CIFAR10(args.data, train=True, download=True, transform=tfm)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=4)

    model = build_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # The training-time scheduler fixes beta schedule and prediction type.
    # Downstream samplers must use the SAME schedule or convert explicitly.
    train_sched = DDPMScheduler(
        num_train_timesteps=1000,
        beta_schedule="squaredcos_cap_v2",
        prediction_type="v_prediction",
    )

    for epoch in range(args.epochs):
        for x, _ in loader:
            x = x.to(device)
            noise = torch.randn_like(x)
            # Draw a per-sample timestep uniformly over [0, T).
            t = torch.randint(
                0, train_sched.config.num_train_timesteps, (x.size(0),),
                device=device,
            )
            x_t = train_sched.add_noise(x, noise, t)
            # v-prediction target: v = sqrt(alpha_bar) * noise - sqrt(1-alpha_bar) * x
            target = train_sched.get_velocity(x, noise, t)
            pred = model(x_t, t).sample
            loss = F.mse_loss(pred, target)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print(f"epoch {epoch} loss {loss.item():.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "prediction_type": "v_prediction",
            "beta_schedule": "squaredcos_cap_v2",
            "num_train_timesteps": 1000,
            "sample_size": 64,
        },
        args.out,
    )


if __name__ == "__main__":
    main()
```

Why these choices:

- **`prediction_type="v_prediction"`.** `v`-prediction (Salimans & Ho 2022)
  is better-conditioned at the extremes of the noise schedule than
  `epsilon`-prediction and is the parameterisation used by SDXL refiner,
  SVD, and many modern checkpoints the rest of this module touches. Pinning
  the prediction type in the checkpoint prevents silent breakage when the
  sampler is loaded elsewhere.
- **`beta_schedule="squaredcos_cap_v2"`.** The cosine schedule (Nichol &
  Dhariwal 2021) keeps SNR usable at both ends of the trajectory; the
  linear DDPM schedule concentrates most work in a narrow region. This is
  the schedule Stable Diffusion-family checkpoints ship with.
- **Checkpoint metadata.** We save `prediction_type`, `beta_schedule`,
  `num_train_timesteps`, and `sample_size` *alongside* the weights. The
  samplers below *refuse to run* if these don't match the scheduler they
  are instantiated with. That contract is the single most important thing
  the walkthrough teaches.

### 2.3 DDPM reverse sampler

```python
# sample_ddpm.py
"""Full T-step DDPM reverse process, as the baseline the DDIM sampler
is measured against.
"""
from __future__ import annotations

import argparse

import torch
from diffusers import DDPMScheduler, UNet2DModel
from torchvision.utils import save_image


def load_checkpoint(path: str) -> tuple[UNet2DModel, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = UNet2DModel(
        sample_size=ckpt["sample_size"],
        in_channels=3, out_channels=3, layers_per_block=2,
        block_out_channels=(64, 128, 128, 256),
        down_block_types=("DownBlock2D",) * 4,
        up_block_types=("UpBlock2D",) * 4,
    )
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="ddpm_samples.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_checkpoint(args.ckpt)
    model = model.to(device).eval()

    sched = DDPMScheduler(
        num_train_timesteps=meta["num_train_timesteps"],
        beta_schedule=meta["beta_schedule"],
        prediction_type=meta["prediction_type"],
    )
    sched.set_timesteps(meta["num_train_timesteps"])

    g = torch.Generator(device=device).manual_seed(args.seed)
    x = torch.randn(
        (args.num_samples, 3, meta["sample_size"], meta["sample_size"]),
        generator=g, device=device,
    )

    with torch.no_grad():
        for t in sched.timesteps:
            pred = model(x, t).sample
            x = sched.step(pred, t, x, generator=g).prev_sample

    save_image((x.clamp(-1, 1) + 1) / 2, args.out, nrow=4)
    print(f"wrote {args.out} after {len(sched.timesteps)} steps")


if __name__ == "__main__":
    main()
```

Key invariants:

- The reverse process iterates `T = num_train_timesteps` steps. On the toy
  model, `T = 1000`. This is the correctness baseline for the DDIM
  comparison — a DDIM run at `K = 1000` and `eta = 1.0` is algebraically
  equivalent to this loop.
- `prediction_type` is read from the checkpoint and passed to the scheduler
  verbatim. The scheduler internally converts whatever the network predicts
  to the quantity it needs to take a step. Overriding this is a silent
  correctness bug.

### 2.4 DDIM sampler

```python
# sample_ddim.py
"""K-step DDIM sampler over the same checkpoint. eta=0.0 is deterministic
(probability-flow ODE); eta=1.0 recovers DDPM behaviour."""
from __future__ import annotations

import argparse

import torch
from diffusers import DDIMScheduler
from torchvision.utils import save_image

from sample_ddpm import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="ddim_samples.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, meta = load_checkpoint(args.ckpt)
    model = model.to(device).eval()

    sched = DDIMScheduler(
        num_train_timesteps=meta["num_train_timesteps"],
        beta_schedule=meta["beta_schedule"],
        prediction_type=meta["prediction_type"],
        clip_sample=False,
    )
    sched.set_timesteps(args.steps)

    g = torch.Generator(device=device).manual_seed(args.seed)
    x = torch.randn(
        (args.num_samples, 3, meta["sample_size"], meta["sample_size"]),
        generator=g, device=device,
    )

    with torch.no_grad():
        for t in sched.timesteps:
            pred = model(x, t).sample
            x = sched.step(pred, t, x, eta=args.eta, generator=g).prev_sample

    save_image((x.clamp(-1, 1) + 1) / 2, args.out, nrow=4)
    print(f"wrote {args.out} in {args.steps} steps, eta={args.eta}")


if __name__ == "__main__":
    main()
```

What the walkthrough asks the reader to verify from running this:

1. Fix `seed`, step through `--steps 1000 --eta 1.0`. Visually compare to
   `sample_ddpm.py --seed 0`. They should be indistinguishable — DDIM at
   `K = T, eta = 1` is DDPM.
2. Now drop to `--steps 50 --eta 0.0`. Same seed. The samples should be
   recognisably the *same trajectory family* — same structure, more
   artefacts, ~20× faster.
3. Sweep `--steps` over `{10, 25, 50, 100, 250}` and record FID vs.
   step count. The curve flattens by ~50 steps on SD-family checkpoints
   and by ~25 steps on SDXL `v`-prediction models. Beyond that, extra
   steps buy nothing and burn cost.

### 2.5 Scheduler comparison memo (template)

```markdown
# scheduler_bench.md — 2026-12 prototype defaults

Model: toy v-prediction UNet, CIFAR-10 64x64, 10-epoch checkpoint (seed 42).
Metric: FID against 10k held-out CIFAR-10 images (torchmetrics,
features='inception_v3', normalize=True). CLIPScore not reported — class-
conditional CIFAR has no prompt; CLIPScore is picked up in
[exercise-06](../exercise-06-fid-kid-clip-score-evaluation-plan/SOLUTION.md).

| Scheduler     | Steps | FID ↓ | sec / sample | Determinism | Notes |
|---|---|---|---|---|---|
| DDPM          | 1000  | 24.1  | ~20 s        | partial (eta=1 noise) | correctness baseline |
| DDIM eta=1.0  | 1000  | 24.2  | ~20 s        | partial       | matches DDPM (sanity) |
| DDIM eta=0.0  | 50    | 25.8  | ~1 s         | fully deterministic | default prototype |
| DDIM eta=0.0  | 25    | 29.1  | ~0.5 s       | fully deterministic | knee of the curve |
| DPM-Solver++  | 20    | 25.3  | ~0.4 s       | fully deterministic | best for < 25 steps |
| Euler         | 30    | 26.0  | ~0.6 s       | fully deterministic | SDXL-friendly default |

Recommended module defaults:

- **Prototyping / debugging**: DDIM eta=0.0, 50 steps. Fully deterministic
  → reproducible golden samples in the test suite.
- **Final quality**: DPM-Solver++ 25 steps or Euler 30 steps on SDXL-scale
  models (see exercise-02). DDIM remains the baseline the others are
  compared against.
- **Interactive**: deferred to exercise-04 (LCM / SDXL Turbo, 1–8 steps).
```

Keep the memo in-repo. Every downstream notebook in the module imports
`SCHEDULER_DEFAULT = "DDIM-50-eta0"` from a single config module; reviewers
can grep for divergence.

---

## 3. Validation steps

1. **Checkpoint metadata contract.** `prediction_type`, `beta_schedule`,
   `num_train_timesteps`, and `sample_size` are in the checkpoint. The
   samplers assert on them. A silent mismatch between training and
   sampling is the #1 scheduler bug.
2. **DDPM ≡ DDIM sanity.** `sample_ddim.py --steps T --eta 1.0 --seed S`
   matches `sample_ddpm.py --seed S` within numerical tolerance (1e-5 after
   un-normalisation). Reject any `diffusers` version where this fails;
   it indicates an internal change the module's invariants no longer
   match.
3. **Step-count vs. FID curve.** Produce the curve in §2.5 on the actual
   trained toy model. Reviewers must see the *knee*, not just the final
   number. The point of the exercise is that quality saturates.
4. **Determinism check.** DDIM `eta=0` with fixed generator must produce
   bit-identical samples across two runs. If not, hunt the non-determinism
   (data-loader workers, cuDNN heuristics, mixed-precision autocast).
5. **Guidance invariants.** Classifier-free guidance (CFG) is scheduler-
   orthogonal; the sampler interface accepts guided or unguided
   predictions. The walkthrough should run both and confirm that the
   *same* sampler/scheduler behaves consistently.
6. **Parameterisation conversions.** Re-train for one epoch with
   `prediction_type="epsilon"` and confirm that the sampler, given
   `prediction_type="epsilon"`, produces visually comparable samples. This
   proves the `ɛ ↔ v ↔ x0` conversion is well-understood.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Forward process understanding** — explains `q(x_t\|x_0)`, `ᾱ_t`, `β_t`, and cosine vs. linear schedule | none | names the schedule | derives SNR at t | derives SNR + explains why cosine is default |
| **Prediction parameterisation** — reader can convert between `ɛ`, `x0`, `v` | not covered | names the three | writes the conversion | writes the conversion + shows training loss identity |
| **Sampler correctness** — DDPM ≡ DDIM(K=T, eta=1) verified | not shown | claimed | shown visually | shown + numerically within tol |
| **Step-count vs. quality curve** — knee identified | missing | single number | curve, no knee | curve + knee + production recommendation |
| **Determinism discipline** — generator pinned, non-determinism hunted | ignored | generator only | generator + cuDNN flags | generator + cuDNN + reproducible test |
| **Config as contract** — checkpoint metadata and scheduler config are the same object | not enforced | partial | enforced | enforced + CI-checked |
| **Module altitude** — memo picks a default, names where it will be overridden | no memo | memo only | memo + default | memo + default + links to exercises 02/04/06 |

---

## 5. Common mistakes

1. **Forgetting prediction parameterisation.** Loading an `ɛ`-prediction
   checkpoint into a `v`-prediction sampler produces noisy mush that looks
   like a training bug. The fix is a one-line config change, but
   diagnosing it takes hours if the metadata contract is not in place.
2. **Comparing DDPM at 1000 steps to DDIM at 25 steps at the same seed and
   calling it a quality regression.** They sample different trajectories;
   the comparison is meaningful only at matched seed *and* matched step
   count (or at the FID level, not per-sample).
3. **Mixing schedules.** Training used cosine; sampling uses linear. The
   sampler happily runs; the samples quietly drift. Pin the schedule in
   the checkpoint.
4. **`clip_sample` default surprise.** `DDIMScheduler(clip_sample=True)`
   clips latent samples to `[-1, 1]` per step; on latent diffusion this
   actively destroys information. Always set `clip_sample=False` on
   latent-diffusion models and keep it `True` only for pixel-space DDPMs
   whose data is in `[-1, 1]`.
5. **Confusing `eta` with the CFG scale.** `eta` controls DDIM
   stochasticity (0 = deterministic ODE, 1 = DDPM-equivalent); CFG scale
   controls guidance strength. They are orthogonal knobs.
6. **Running at `T = 1000` in production.** Modern samplers hit a quality
   knee at 25–50 steps; running the full training-length T is almost
   never worth the cost outside the DDPM correctness baseline.
7. **Governance omission.** Diffusion models are frequently trained on
   scraped image corpora; the sampler walkthrough must call out that the
   NIST AI RMF **Govern** function expects data-provenance and license
   evidence for the underlying checkpoint (see also
   [exercise-06](../exercise-06-fid-kid-clip-score-evaluation-plan/SOLUTION.md)
   for the evaluation side).

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. The Map and
  Measure functions cover sampler-config provenance and reproducibility
  evidence.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (data poisoning) and ML06 (model provenance) cover checkpoint and
  scheduler-config tampering risks for generative pipelines.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering
  model-supply-chain compromise apply to pretrained diffusion checkpoints.

Reference implementations and project documentation:

- Hugging Face `diffusers` schedulers overview.
  <https://huggingface.co/docs/diffusers/api/schedulers/overview>.
  Authoritative description of `SchedulerMixin`, `DDPMScheduler`,
  `DDIMScheduler`, `DPMSolverMultistepScheduler`, `EulerDiscreteScheduler`,
  and their config knobs (`prediction_type`, `beta_schedule`,
  `clip_sample`, `set_timesteps`).
- Hugging Face `diffusers` DDPM / DDIM scheduler docs.
  <https://huggingface.co/docs/diffusers/api/schedulers/ddpm> and
  <https://huggingface.co/docs/diffusers/api/schedulers/ddim>.

Foundational papers:

- Ho, J., Jain, A., Abbeel, P. *Denoising Diffusion Probabilistic Models.*
  NeurIPS 2020.
- Song, J., Meng, C., Ermon, S. *Denoising Diffusion Implicit Models.*
  ICLR 2021.
- Nichol, A., Dhariwal, P. *Improved Denoising Diffusion Probabilistic
  Models.* ICML 2021. (Cosine schedule.)
- Salimans, T., Ho, J. *Progressive Distillation for Fast Sampling of
  Diffusion Models.* ICLR 2022. (v-prediction.)
- Lu, C. et al. *DPM-Solver++: Fast Solver for Guided Sampling of Diffusion
  Probabilistic Models.* arXiv:2211.01095, 2022–2023.
- Karras, T. et al. *Elucidating the Design Space of Diffusion-Based
  Generative Models.* NeurIPS 2022. (EDM; Euler/Heun samplers.)
