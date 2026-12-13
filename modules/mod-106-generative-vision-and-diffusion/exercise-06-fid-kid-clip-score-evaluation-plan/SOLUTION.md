# Exercise 06 — FID / KID / CLIPScore Evaluation Plan

Module: `mod-106-generative-vision-and-diffusion`
Type: design + implementation exercise (written evaluation plan + runnable
metric harness + rubric)

---

## 1. Solution overview

The deliverable is an **evaluation plan**: a one-page memo plus a runnable
metric harness (`torchmetrics`) that computes **FID**, **KID**, and
**CLIPScore** on a fixed evaluation slice; a short human-eval protocol
that covers what the automated metrics do *not*; and a governance
attestation that the plan is auditable under the NIST AI RMF **Measure**
function.

The point is not to produce a single number. Each metric answers a
different question and has known, well-documented failure modes. A memo
that reports only FID and calls a model "good" has ignored distributional,
perceptual, and prompt-adherence axes. The plan commits to three
automated metrics + one human-eval slice, and to the exact reference
distribution the model will be scored against — pinning the reference is
the single most decisive thing in the evaluation contract.

The plan spans everything generated in this module: SDXL / FLUX image
backbones from
[exercise-02](../exercise-02-sdxl-and-flux-backbone-choice/SOLUTION.md),
conditioned pipelines from
[exercise-03](../exercise-03-controlnet-ip-adapter-composition/SOLUTION.md),
few-step distillations from
[exercise-04](../exercise-04-lcm-and-sdxl-turbo-few-step-recipe/SOLUTION.md),
and per-frame video evaluation from
[exercise-05](../exercise-05-stable-video-diffusion-and-cogvideox-walkthrough/SOLUTION.md).
The scheduler-correctness baseline comes from
[exercise-01](../exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md).

Output artifacts:

- `eval_fid_kid.py` — computes FID and KID against a reference set.
- `eval_clipscore.py` — computes CLIPScore between generated images and
  their prompts.
- `human_eval_protocol.md` — pairwise human-preference protocol for the
  slice automated metrics cannot grade.
- `eval_plan.md` — the memo: reference distribution, slices, cadence,
  release gates, governance attestation.

---

## 2. Worked implementation

### 2.1 What each metric answers

| Metric | What it measures | Reference | Gotcha |
|---|---|---|---|
| **FID** (Heusel 2017) | Fréchet distance between Inception-v3 pool features of real vs. generated distributions | real reference set, Inception-v3 | Biased small-N estimator; needs ~10k samples minimum to stabilise. Different Inception weights → different numbers → not comparable across repos. |
| **KID** (Bińkowski 2018) | Kernel-based MMD on the same Inception features | real reference set, Inception-v3 | Unbiased, works on smaller N (~1k). Scale is in units of `×10⁻³`; a KID of 0.030 and 0.003 look similar, read carefully. |
| **CLIPScore** (Hessel 2021) | Cosine similarity between CLIP image embedding and CLIP text embedding of the prompt | CLIP model (specify which; ViT-L/14 is the common research default) | Measures *prompt adherence*, not quality. Pretty but unrelated images score well on generic prompts. Model choice matters — SigLIP vs. CLIP produces different numbers. |

All three are implemented in `torchmetrics` with a clear SemVer contract;
the official recommendation is to *pin the torchmetrics version* in the
model card so the numbers reproduce.

**None of these replace human evaluation.** Automated metrics catch
distributional and prompt-adherence regressions; they miss
compositional failures ("two cats" rendered as one), hands/faces, text
rendering, style mismatches, and safety issues. The plan includes a
scheduled human-eval slice.

### 2.2 Reference distribution contract

The single most important commitment in the plan:

> The reference set is **frozen** at `ref/v1/` on `<date>` with the
> captured source manifest (URLs, licenses, captions, hashes).
> Regenerating FID / KID against a different reference set makes the
> numbers incomparable across runs.

Rules:

- **Size**: ≥ 10k images for FID; ≥ 1k for KID. For a small project
  slice, use KID.
- **Preprocessing**: fixed resize + centre crop to the Inception-v3
  299² or CLIP's input resolution; capture the exact transform in code.
- **Resolution matching**: generated images and reference images must be
  at the same resolution before feature extraction. If the model
  generates at 1024² and the reference is 299², the resize path is part
  of the contract.
- **License and provenance**: every image in the reference set is
  tracked with its license, consent posture, and capture source. This
  is a NIST AI RMF **Map** artifact; audit evidence, not metadata.

### 2.3 FID / KID harness

```python
# eval_fid_kid.py
"""Compute FID and KID against a fixed reference directory.

Uses torchmetrics (MIT) to keep the harness small and the version
contract explicit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from torchvision import transforms


class ImageDir(Dataset):
    def __init__(self, root: Path, tfm) -> None:
        self.paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.tfm(Image.open(self.paths[i]).convert("RGB"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True, help="reference directory")
    parser.add_argument("--fake", required=True, help="generated directory")
    parser.add_argument("--features", type=int, default=2048,
                        help="Inception feature dim: 64, 192, 768, or 2048")
    parser.add_argument("--kid-subset-size", type=int, default=1000)
    parser.add_argument("--out", default="fid_kid.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tfm = transforms.Compose([
        transforms.Resize(299),
        transforms.CenterCrop(299),
        transforms.PILToTensor(),  # uint8 tensor; torchmetrics expects uint8 by default
    ])
    real_loader = DataLoader(ImageDir(Path(args.real), tfm), batch_size=32, num_workers=4)
    fake_loader = DataLoader(ImageDir(Path(args.fake), tfm), batch_size=32, num_workers=4)

    fid = FrechetInceptionDistance(feature=args.features, normalize=False).to(device)
    kid = KernelInceptionDistance(subset_size=args.kid_subset_size, normalize=False).to(device)

    for batch in real_loader:
        batch = batch.to(device)
        fid.update(batch, real=True)
        kid.update(batch, real=True)
    for batch in fake_loader:
        batch = batch.to(device)
        fid.update(batch, real=False)
        kid.update(batch, real=False)

    fid_v = fid.compute().item()
    kid_mean, kid_std = kid.compute()
    out = {
        "fid": fid_v,
        "kid_mean": kid_mean.item(),
        "kid_std": kid_std.item(),
        "num_real": len(real_loader.dataset),
        "num_fake": len(fake_loader.dataset),
        "inception_feature_dim": args.features,
        "kid_subset_size": args.kid_subset_size,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
```

Notes:

- **`normalize=False`** and uint8 tensors: `torchmetrics` has two input
  conventions (uint8 `[0, 255]` or float `[0, 1]` with `normalize=True`).
  The two paths produce *slightly different* numbers because of
  preprocessing differences. Pick one and document it; do not mix.
- **Feature dim 2048** is the published FID default.
- **KID subset size**: smaller than the `fake` set, used to compute the
  unbiased MMD estimator. The default (1000) is standard; smaller sets
  increase variance.

### 2.4 CLIPScore harness

```python
# eval_clipscore.py
"""Compute mean CLIPScore across paired (image, prompt) pairs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchmetrics.multimodal.clip_score import CLIPScore
from torchvision import transforms


def load_pairs(path: Path) -> list[tuple[Path, str]]:
    # JSONL: {"image": "...", "prompt": "..."}
    pairs = []
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        pairs.append((Path(entry["image"]), entry["prompt"]))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True,
                        help="JSONL with image + prompt per line")
    parser.add_argument("--model", default="openai/clip-vit-large-patch14",
                        help="HuggingFace CLIP checkpoint id (must be pinned)")
    parser.add_argument("--out", default="clipscore.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = CLIPScore(model_name_or_path=args.model).to(device)
    tfm = transforms.PILToTensor()  # uint8

    pairs = load_pairs(Path(args.pairs))
    scores = []
    for img_path, prompt in pairs:
        img = tfm(Image.open(img_path).convert("RGB")).to(device)
        clip.update(img.unsqueeze(0), [prompt])
    score = clip.compute().item()
    out = {
        "clipscore_mean": score,
        "n": len(pairs),
        "clip_model": args.model,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
```

Notes:

- **Model identity is part of the number.** CLIPScore with
  `openai/clip-vit-large-patch14` is not comparable to CLIPScore with
  `openai/clip-vit-base-patch32` or SigLIP. Pin the model in the model
  card.
- **Scale**: `torchmetrics` returns the mean of `max(cos_sim, 0) * 100`,
  roughly `[0, 40]` in practice; ~25–30 is a typical range for
  well-conditioned SDXL on short prompts. Higher is better, but the
  gradient saturates.

### 2.5 Human-eval protocol (template)

```markdown
# human_eval_protocol.md — pairwise preference, 2026-12

## Why human eval is in the plan

FID, KID, and CLIPScore do not measure:
- Compositional correctness (object counts, spatial relations).
- Hands, faces, and text rendering.
- Safety / content issues.
- Brand or style fidelity against a reference the model has not seen.

## Protocol

- **Format**: A/B pairwise preference, blind, side-by-side.
- **Comparators**: current production model vs. candidate.
- **Prompts**: 100 prompts sampled from the project's prompt-family
  slice (not generic benchmarks). Stratified by prompt type (product
  photography, scene composition, text-bearing, portrait).
- **Judges**: at least 3 per pair, from a vetted pool. Judges do not
  know which image is from which model.
- **Question**: "Which image better matches the prompt and is of
  higher quality?" Three options: A, B, no preference.
- **Decision rule**: candidate wins if preferred by ≥ 55% of judges,
  with ≥ 100 pairs, and no safety regressions.

## What we DO NOT do

- Collect names, personal data, or any identifying information about
  judges or prompt subjects beyond coarse demographic bands for sampling
  diversity.
- Reuse the prompt set across releases; sampling is refreshed per
  release so the set does not become a target.

## Governance

- The judge pool, sampling procedure, and decision rule are recorded
  under NIST AI RMF **Govern** (procedure) and **Measure** (evidence).
- Outcomes feed the release gate; a model that regresses on preference
  but improves on CLIPScore does not ship without a documented
  justification.
```

### 2.6 Evaluation plan memo (template)

```markdown
# eval_plan.md — <project>, <date>

## Scope
Models in scope: SDXL base + refiner (from exercise-02), the ControlNet +
IP-Adapter pipeline (exercise-03), the few-step variants (exercise-04),
and video pipelines (exercise-05, per-frame + temporal).

## Reference distribution
- Still images: `ref/v1/`, frozen <date>, N = 10,240, 299x299 (centre
  crop from captured originals).
- Hashes: sha256 manifest at `ref/v1/manifest.json`.
- License + consent: documented at `ref/v1/README.md`.

## Automated metrics
| Metric | Version | Scope |
|---|---|---|
| FID | torchmetrics 1.x, feature=2048, uint8 inputs | full generation set |
| KID | torchmetrics 1.x, subset_size=1000 | full generation set |
| CLIPScore | torchmetrics 1.x, clip-vit-large-patch14 | (image, prompt) pairs |

## Human eval
- 100 pairwise prompts / release, 3 judges / pair, ≥ 55% preference gate.

## Cadence
- Per PR: CLIPScore only on a 100-prompt mini slice.
- Per release candidate: full FID / KID / CLIPScore + human eval.
- Per quarter: refresh reference set; re-score the current production
  model to re-baseline.

## Release gates
A model can ship if:
1. FID does not regress by more than 5% relative to current production.
2. KID 95% CI does not regress.
3. CLIPScore mean is within 1 point of current production.
4. Human-eval preference is ≥ 50% (non-regression) or ≥ 55% (promotion).
5. No safety regressions on the safety slice (separate protocol).

## Governance
- NIST AI RMF **Measure** function: this plan is the measurement
  artifact; all numbers are reproducible from code + reference set +
  pinned library versions.
- NIST AI RMF **Govern**: judge pool, sampling, and gates are signed off
  by <role>, reviewed quarterly.
- OWASP ML Top 10: dataset provenance for the reference set is tracked
  (ML02); CLIP model checkpoint provenance is tracked (ML06).
- MITRE ATLAS: supply-chain compromise of the Inception-v3 or CLIP
  checkpoint is in scope; pinned revision hashes are the mitigation.
```

---

## 3. Validation steps

1. **Reference set frozen and hashed.** `ref/v1/` has a sha256 manifest.
   Regenerating the manifest returns the same hashes; regeneration is
   part of CI.
2. **Preprocessing path pinned.** Resize + centre crop + dtype are in
   code and in the memo. Mixing float/uint8 inputs to `torchmetrics`
   changes the number; the plan must pick one.
3. **Metric version pinned.** `torchmetrics` version in the lockfile
   matches the version used to compute the baseline. Re-running on a
   newer version is a re-baseline event, not an in-place update.
4. **Inception weights pinned.** `torchmetrics` downloads Inception-v3
   weights from a pinned location; the hash is in the model card.
   Different weights produce different FID — a published FID is not
   comparable to a local FID unless both use the same Inception.
5. **CLIP model pinned.** CLIPScore numbers are tied to the CLIP
   checkpoint. A quiet switch from `openai/clip-vit-large-patch14` to
   anything else invalidates the gate.
6. **Human-eval protocol executed as written.** Judges are blind;
   sampling is stratified; results are logged.
7. **Governance attestation signed.** The eval plan is a Measure
   artifact under NIST AI RMF; the sign-off path is in the memo.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Metric-choice literacy** — explains what each of FID, KID, CLIPScore does and does not measure | missing | one correct | two correct | three correct + failure modes named |
| **Reference contract** — set frozen, hashed, licensed, documented | ignored | frozen only | frozen + hashed | frozen + hashed + licensed + consented |
| **Pinning discipline** — library + Inception + CLIP checkpoint pinned | none | one | two | three |
| **Preprocessing discipline** — resize + dtype path captured in code | ad hoc | documented | code + doc | code + doc + CI-checked |
| **Human-eval protocol** — blind, stratified, decision rule stated | missing | present | blind + stratified | blind + stratified + sign-off path |
| **Release gates** — concrete numeric gates per metric + preference | missing | one | two–three | all four + safety slice |
| **Governance altitude** — NIST AI RMF Measure/Govern, OWASP ML Top 10, MITRE ATLAS tie-ins named | none | one | two | three |

---

## 5. Common mistakes

1. **Reporting FID without specifying the reference set.** The number is
   uninterpretable. "FID 24 on CIFAR-10" and "FID 24 on the project's
   real-image reference" are not comparable.
2. **Comparing FID across repos.** Different Inception weights, different
   preprocessing, different dtype → different FIDs. Only compare numbers
   produced by the same harness.
3. **Treating CLIPScore as quality.** CLIPScore measures prompt
   adherence. A model can max it with generic, blurry, prompt-matched
   outputs.
4. **Running FID on < 1k samples.** The biased estimator is unstable;
   the noise can swamp the signal. Use KID on small sets.
5. **No human eval.** Automated metrics are necessary; they are not
   sufficient. A plan with no human loop misses compositional,
   safety, and style failures.
6. **Reference-set drift.** Rebuilding `ref/` without capturing hashes
   means last quarter's FID is incomparable to this quarter's; the
   release gate silently erodes.
7. **Mixing `normalize=True` and `normalize=False` in torchmetrics.**
   The two paths produce different numbers because of internal
   preprocessing differences. Pick one convention and enforce it.
8. **Governance omission.** An evaluation plan without a documented
   Measure artifact and a signed Govern procedure cannot satisfy NIST
   AI RMF audit requirements. OWASP ML Top 10 and MITRE ATLAS tie-ins
   for reference-set and checkpoint provenance belong in this memo,
   not elsewhere.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. The Measure
  function is the explicit home for this plan; Govern covers the
  judge-pool and gate-signoff path; Map covers reference-set
  provenance.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (data-pipeline integrity) covers reference-set tampering; ML06
  (model provenance) covers Inception / CLIP checkpoint pinning.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain-compromise
  techniques apply to the metric-evaluator checkpoints.

Reference implementations and project documentation:

- `torchmetrics` image metrics.
  <https://lightning.ai/docs/torchmetrics/stable/image/>. Reference for
  `FrechetInceptionDistance` and `KernelInceptionDistance` (inputs,
  dtype, normalization).
- `torchmetrics` multimodal metrics.
  <https://lightning.ai/docs/torchmetrics/stable/multimodal/clip_score.html>.
  Reference for `CLIPScore` (model selection, batched update).
- OpenAI CLIP model cards.
  <https://huggingface.co/openai/clip-vit-large-patch14> and
  <https://huggingface.co/openai/clip-vit-base-patch32>.

Foundational papers:

- Heusel, M. et al. *GANs Trained by a Two Time-Scale Update Rule
  Converge to a Local Nash Equilibrium.* NeurIPS 2017. (FID.)
- Bińkowski, M. et al. *Demystifying MMD GANs.* ICLR 2018. (KID.)
- Hessel, J. et al. *CLIPScore: A Reference-free Evaluation Metric for
  Image Captioning.* EMNLP 2021. (Methodology that `torchmetrics`
  implements for image–prompt similarity.)
- Radford, A. et al. *Learning Transferable Visual Models from Natural
  Language Supervision.* ICML 2021. (CLIP.)
