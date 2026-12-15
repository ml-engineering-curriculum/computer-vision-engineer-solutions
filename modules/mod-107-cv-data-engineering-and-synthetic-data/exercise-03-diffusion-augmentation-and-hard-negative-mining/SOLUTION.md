# Exercise 03 — Diffusion Augmentation and Hard-Negative Mining

Module: `mod-107-cv-data-engineering-and-synthetic-data`
Type: implementation + design exercise (diffusion-based augmentation
pipeline + hard-negative mining loop + evaluation plan + grading rubric)

---

## 1. Solution overview

The deliverable is a **diffusion-augmentation + hard-negative-mining
pipeline** that answers a specific, provable question:

> For our ontology (exercise-01) and our labelled corpus (expanded by
> active learning in exercise-02), does inserting diffusion-generated
> variants of hard negatives actually improve the model on real
> validation data — and if so, by how much, on which classes, with
> what fairness and provenance cost?

The pipeline is deliberately gated: diffusion augmentation is *not*
assumed to help. Any augmentation policy that is not measured against a
held-out real-data slice is just hope. The exercise produces the
measurement harness alongside the generator.

Key design claims:

1. **Diffusion augmentation is most useful for the long tail**, where
   the detector fails because it has seen too few examples. Scaling up
   augmentation on head classes is strictly worse (adds training
   signal noise without recall gain).
2. **Hard negatives are the mining input**, not the generation input.
   We mine *real* frames the current model gets wrong, then condition
   the diffusion model on properties of those frames (prompt, control
   image, class label) to synthesise variants.
3. **The synthetic set is evaluated by its effect on a real-data
   validation slice**, never by FID against itself. FID says "these
   look like the training distribution" — which is exactly the wrong
   objective if the goal is coverage of the failure region.
4. **Every synthetic image is traceable**: prompt, seed, scheduler,
   checkpoint, ontology version, and license posture of the base
   checkpoint are recorded. This is what makes the synthetic set
   auditable under the NIST AI RMF **Map** and **Govern** functions.

Dependencies on the rest of the module:

- Ontology and class list from
  [exercise-01](../exercise-01-labelling-platform-choice-and-ontology-governance/SOLUTION.md).
- The hard-negative pool is the output of the detector from
  [exercise-02](../exercise-02-active-learning-loop-with-bald-and-coreset/SOLUTION.md).
- Scheduler and diffusion backbone choices lean on the walkthrough in
  [mod-106 exercise-01](../../mod-106-generative-vision-and-diffusion/exercise-01-ddpm-ddim-scheduler-walkthrough/SOLUTION.md)
  and the ControlNet / IP-Adapter composition in
  [mod-106 exercise-03](../../mod-106-generative-vision-and-diffusion/exercise-03-controlnet-ip-adapter-composition/SOLUTION.md).
- Synthetic frames land in the dataset version managed by
  [exercise-05](../exercise-05-dvc-and-fiftyone-dataset-version-and-analysis/SOLUTION.md)
  under a dedicated `split=synthetic` partition so real/synthetic can be
  separated at any time.

Output artifacts:

- `mine_hard_negatives.py` — scores the labelled + validation sets with
  the current model, emits a hard-negative report per class with FP /
  FN / low-confidence buckets.
- `generate_synthetic.py` — the diffusion-augmentation generator
  (ControlNet-conditioned on edges or depth from real hard-negative
  frames, prompt built from ontology + attributes).
- `provenance.py` — the record-every-generation contract.
- `train_eval_compare.py` — trains real-only, real + synthetic, and
  real + weighted-synthetic; reports per-class delta on real val.
- `augmentation_memo.md` — the memo that decides whether, and in what
  proportion, to merge synthetic into the next dataset version.

---

## 2. Worked implementation

### 2.1 Mining hard negatives

Hard negatives in detection are frames where:

- **FN**: the model missed a true object that is clearly visible per
  the ontology rule.
- **FP**: the model asserted an object that is not there (a reflection,
  a texture that looks like class X).
- **Low-confidence TP**: the model got it right but just barely.

```python
# mine_hard_negatives.py
"""Score the labelled + validation corpus with the current detector
and emit per-class hard-negative lists.

Buckets:
  - FN: labelled GT with no matching prediction (IoU < 0.5).
  - FP: prediction with no matching GT.
  - Low-confidence TP: matched GT with score < 0.3.

The output is per-class so we can allocate augmentation budget to the
long tail only.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from torchvision.ops import box_iou


def match_predictions(
    gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
    pred_boxes: torch.Tensor, pred_labels: torch.Tensor, pred_scores: torch.Tensor,
    iou_thresh: float = 0.5,
) -> dict:
    """Greedy IoU matching per class."""
    out = {"fn": [], "fp": [], "low_conf_tp": []}
    if gt_boxes.numel() == 0 and pred_boxes.numel() == 0:
        return out
    if gt_boxes.numel() == 0:
        for i in range(pred_boxes.size(0)):
            out["fp"].append({"label": int(pred_labels[i]), "score": float(pred_scores[i])})
        return out
    if pred_boxes.numel() == 0:
        for i in range(gt_boxes.size(0)):
            out["fn"].append({"label": int(gt_labels[i])})
        return out

    ious = box_iou(gt_boxes, pred_boxes)
    matched_pred = set()
    for g in range(gt_boxes.size(0)):
        same_class = (pred_labels == gt_labels[g]).nonzero(as_tuple=False).flatten().tolist()
        best_iou, best_j = 0.0, -1
        for j in same_class:
            if j in matched_pred:
                continue
            v = float(ious[g, j])
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_thresh:
            matched_pred.add(best_j)
            if float(pred_scores[best_j]) < 0.3:
                out["low_conf_tp"].append({"label": int(gt_labels[g]),
                                           "score": float(pred_scores[best_j])})
        else:
            out["fn"].append({"label": int(gt_labels[g])})

    for j in range(pred_boxes.size(0)):
        if j not in matched_pred:
            out["fp"].append({"label": int(pred_labels[j]),
                              "score": float(pred_scores[j])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ontology-version", required=True)
    ap.add_argument("--out", default="hard_negatives.json")
    args = ap.parse_args()

    model = load_detector(args.model).cuda().eval()
    ds = load_dataset(args.dataset, args.ontology_version)

    per_image = []
    counts = defaultdict(lambda: {"fn": 0, "fp": 0, "low_conf_tp": 0})

    with torch.no_grad():
        for item in ds:
            x = item["image"].unsqueeze(0).cuda()
            preds = model(x)[0]
            matches = match_predictions(
                item["gt_boxes"], item["gt_labels"],
                preds["boxes"].cpu(), preds["labels"].cpu(), preds["scores"].cpu(),
            )
            for bucket, items in matches.items():
                for e in items:
                    counts[e["label"]][bucket] += 1
            if any(matches.values()):
                per_image.append({"id": item["id"], "matches": matches})

    Path(args.out).write_text(json.dumps({
        "ontology_version": args.ontology_version,
        "per_image": per_image,
        "per_class_counts": counts,
    }, indent=2))


if __name__ == "__main__":
    main()
```

What the report is actually used for:

- **Budget allocation.** Per-class FN counts drive how many synthetic
  images per class to generate. Capping at `max(100, 2 × labelled
  count)` per class prevents the synthetic set from dominating.
- **Prompt seeding.** FP frames are sampled to build "near-miss"
  prompts ("the model saw X; synthesise more X-like non-Xs so the
  model learns to reject them"). This is where hard-negative mining
  meets diffusion conditioning.

### 2.2 Diffusion generator (ControlNet-conditioned)

```python
# generate_synthetic.py
"""Generate synthetic images conditioned on real hard-negative frames.

Strategy: pull structure from a real hard-negative frame via a
preprocessor (Canny, depth, or segmentation), then re-render with a
prompt that preserves the geometry but varies appearance. This gives
the detector *more* examples of the hard structure under novel
illumination / texture / clutter without changing the underlying
geometry the label depends on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from diffusers import (
    ControlNetModel, DDIMScheduler, StableDiffusionControlNetPipeline,
)
from PIL import Image

from provenance import write_record


# Ontology-driven prompt templates. These live in the ontology package
# so the ontology_version pin is self-consistent.
PROMPT_TEMPLATES = {
    "person": [
        "a photo of a person standing in a cluttered living room, natural lighting",
        "a photo of a person sitting on a couch, late afternoon light, indoor",
        "photo of a person walking across a hardwood floor, warm indoor light",
    ],
    "dog": [
        "a photo of a dog lying on a carpet, soft overhead light",
        "photo of a dog by a doorway, interior shot, mixed lighting",
    ],
    # ... per-class templates; long-tail classes get more templates.
}

NEGATIVE_PROMPT = (
    "blurry, low quality, cartoon, drawing, painting, watermark, text, "
    "deformed limbs, two heads, extra limbs"
)


def build_pipeline(
    base_id: str, controlnet_id: str, dtype=torch.float16, device: str = "cuda",
):
    cn = ControlNetModel.from_pretrained(controlnet_id, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        base_id, controlnet=cn, torch_dtype=dtype, safety_checker=None,
    ).to(device)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard-negatives", required=True)
    ap.add_argument("--base-model", default="runwayml/stable-diffusion-v1-5")
    ap.add_argument("--controlnet", default="lllyasviel/sd-controlnet-canny")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ontology-version", required=True)
    ap.add_argument("--per-class-cap", type=int, default=100)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe = build_pipeline(args.base_model, args.controlnet)

    report = json.loads(Path(args.hard_negatives).read_text())
    class_fn = {int(k): v["fn"] for k, v in report["per_class_counts"].items()}
    # Allocate generation budget per class: cap × min(1, FN count / 50).
    budget = {c: min(args.per_class_cap, max(0, int(fn))) for c, fn in class_fn.items()}

    for cls_id, k in budget.items():
        cls_name = ONTOLOGY.class_name(cls_id, args.ontology_version)
        templates = PROMPT_TEMPLATES.get(cls_name, [f"a photo of a {cls_name}"])
        source_frames = list(sample_hard_negative_frames(report, cls_id, k))
        for i, (frame_path, template) in enumerate(zip(source_frames, templates * k)):
            control = extract_canny(frame_path)
            seed = stable_seed(cls_name, i)
            g = torch.Generator(device="cuda").manual_seed(seed)
            img = pipe(
                prompt=template,
                negative_prompt=NEGATIVE_PROMPT,
                image=control,
                num_inference_steps=25,
                generator=g,
            ).images[0]
            out_path = out_dir / f"{cls_name}_{i:04d}.png"
            img.save(out_path)
            write_record(out_path, dict(
                ontology_version=args.ontology_version,
                class_id=cls_id, class_name=cls_name,
                base_model=args.base_model,
                controlnet=args.controlnet,
                scheduler="DDIM-25",
                prompt=template, negative_prompt=NEGATIVE_PROMPT,
                seed=seed,
                control_frame=str(frame_path),
                control_mode="canny",
                sha256=hashlib.sha256(out_path.read_bytes()).hexdigest(),
            ))


def stable_seed(class_name: str, i: int) -> int:
    h = hashlib.sha256(f"{class_name}:{i}".encode()).digest()
    return int.from_bytes(h[:4], "big")


if __name__ == "__main__":
    main()
```

Why the specific choices:

- **ControlNet-Canny on a real hard-negative frame** keeps geometry
  consistent with the source frame while varying appearance. The real
  frame's *label* is reusable for the synthetic frame iff the
  geometry-preserving guarantee holds — which Canny-conditioned
  ControlNet gives (Zhang et al. 2023).
- **Stable, derived seeds.** `stable_seed(class, i)` makes the entire
  synthetic set reproducible from the ontology version, the model IDs,
  and the hard-negative report. Reviewers can re-derive any image.
- **Negative prompt** excludes known SD1.5 failure modes (text,
  watermarks, deformed limbs) that would introduce artefacts
  interpretable as objects by a down-stream detector.

### 2.3 Provenance contract

```python
# provenance.py
"""Every generated image writes a JSON sidecar.

Fields are required by the governance plan; the record is the audit
evidence for NIST AI RMF Map 2.3 (dataset content) and OWASP ML Top 10
ML06 (model and data provenance).
"""
from __future__ import annotations

import json
from pathlib import Path


REQUIRED_FIELDS = {
    "ontology_version", "class_id", "class_name",
    "base_model", "controlnet", "scheduler",
    "prompt", "negative_prompt", "seed",
    "control_frame", "control_mode", "sha256",
}


def write_record(image_path: Path, record: dict) -> None:
    missing = REQUIRED_FIELDS - record.keys()
    if missing:
        raise ValueError(f"provenance missing required fields: {missing}")
    sidecar = image_path.with_suffix(image_path.suffix + ".provenance.json")
    sidecar.write_text(json.dumps(record, indent=2, sort_keys=True))
```

The dataset version in exercise-05 stores the sidecar alongside the
image. Without it, the image cannot be admitted to a dataset version.

### 2.4 Train / eval / compare

```python
# train_eval_compare.py
"""Three training runs, one comparison table.

Variants:
  A. Real-only (baseline).
  B. Real + unfiltered synthetic (equal-weight).
  C. Real + synthetic down-weighted by 0.3 on long-tail classes only.

Report per-class and overall mAP on REAL validation.
"""
from __future__ import annotations

# Setup omitted: config loader, reproducibility seeds, DDP, etc.

def train_variant(cfg: dict, synthetic_weight: float, synthetic_scope: set[int]) -> dict:
    """Returns per-class mAP on real val."""
    ...


def main() -> None:
    cfg = load_config("train.yaml")
    long_tail = set(cfg["long_tail_classes"])

    results = {
        "A_real_only":          train_variant(cfg, synthetic_weight=0.0, synthetic_scope=set()),
        "B_real_plus_synth":    train_variant(cfg, synthetic_weight=1.0, synthetic_scope=set(cfg["all_classes"])),
        "C_long_tail_down_0_3": train_variant(cfg, synthetic_weight=0.3, synthetic_scope=long_tail),
    }
    write_comparison_table(results)


if __name__ == "__main__":
    main()
```

The decision rule for `augmentation_memo.md`:

```markdown
# Diffusion-augmentation decision — <run id>

Baseline mAP (real-only): <value>.

Per-class mAP delta vs. baseline:
  class            A     B(Δ)      C(Δ)
  person        0.812  -0.004   +0.002
  dog           0.733  +0.021   +0.028
  ... (long-tail classes dominate)

Decision: ship variant **C** into the next dataset version.
  - Real + synthetic (long-tail only, weight 0.3) improves tail mAP
    by X points without regressing head classes beyond 0.5 absolute.
  - Variant B regresses `person` (head) because unfiltered synthetic
    noise dominates the head-class signal; do not ship.
  - Hold synthetic/real ratio at 1:5 in the merged dataset.
  - Re-run after every ontology MAJOR bump; synthetic is tied to the
    version pinned in the sidecars.
```

If every variant underperforms the baseline, the honest answer is
*don't ship synthetic*. Record that outcome; it is still a valuable
result — it tells the team their bottleneck is elsewhere (labelling
quality, backbone, learning-rate schedule).

### 2.5 Governance / security mapping

| Risk | Where it's addressed |
|---|---|
| NIST AI RMF Map 2.3 — dataset content documented | provenance sidecar per image |
| NIST AI RMF Measure 2.11 — fairness implications | per-class delta, long-tail allocation, no single-population over-sample |
| OWASP ML Top 10 ML02 — poisoning via synthetic data | SHA-256 of image, prompt + seed recorded, synthetic lives in a labelled split so it can be removed |
| OWASP ML Top 10 ML06 — provenance of base checkpoint | `base_model` + `controlnet` IDs captured; checkpoint licence recorded in the datasheet (exercise-06) |
| MITRE ATLAS — model supply chain | base-model checkpoint pulled from a pinned revision hash, not "latest" |
| NIST AI RMF Govern 1.5 — IP and licensing | base-model licence (e.g., CreativeML Open RAIL-M) is captured and flows through to the datasheet |

---

## 3. Validation steps

1. **Round-trip reproducibility.** Given the provenance sidecar alone,
   `generate_synthetic.py` must reproduce a bit-identical image. If
   not, the seed, scheduler, or base-model pin is incomplete.
2. **Control-frame alignment.** For 20 random synthetic / source pairs,
   overlay the real frame's GT boxes on the synthetic image. The
   boxes must still frame the correct instance (geometry preserved).
   If they do not, Canny-ControlNet is too weak for the task — switch
   to depth or segmentation control.
3. **FID is NOT a success criterion.** The harness prints FID for
   reference but the decision gate is per-class real-val mAP.
4. **Baseline must be beatable, not already saturated.** If the
   baseline A is at 0.99 on the long tail, synthetic will not help
   and the exercise is in the wrong place; revisit whether the long
   tail is actually the bottleneck.
5. **Label-leakage check.** The synthetic generator sees no validation
   frames as control inputs. Enforce with a hard assertion that the
   hard-negative report's `per_image.id` set is disjoint from the
   val split.
6. **Provenance CI check.** Every file in `out_dir` has a matching
   `.provenance.json`. CI fails on any orphan image or orphan sidecar.
7. **License posture.** The base-model checkpoint's licence is
   compatible with the use (research vs. commercial). CI checks that
   `base_model` is in an allow-list; a surprise swap to a non-allowed
   checkpoint fails the build.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Hard-negative mining correctness** — FN / FP / low-conf TP buckets per class | missing | FN only | FN + FP | FN + FP + low-conf TP, per class |
| **Geometry-preserving conditioning** — synthetic frames reuse real labels | prompt-only | ControlNet, no source | ControlNet from real hard-negative | ControlNet + overlay verification |
| **Provenance contract** — seed, prompt, scheduler, model IDs, sha | partial | required fields documented | sidecar enforced | sidecar + CI orphan check |
| **Measurement harness** — real-val is the only arbiter | FID only | mAP but synthetic-only val | mAP on real val | mAP on real val + per-class + long-tail allocation |
| **Decision rule** — ship / don't-ship is explicit | ad-hoc | threshold only | threshold + per-class | threshold + per-class + head-regression veto |
| **Fairness consideration** — minority slice protection | missing | named | named + budget cap | named + cap + measured delta |
| **License & supply-chain** — base checkpoint pinned & licensed | ignored | pinned | pinned + licensed | pinned + licensed + allow-list enforced |

Automatic failures:

- Synthetic frames admitted without a provenance sidecar.
- Decision based on FID against the training set rather than real val
  mAP.
- Validation frames used as diffusion control inputs (label leakage).

---

## 5. Common mistakes

1. **"Bigger synthetic set = better model."** Unfiltered scale makes
   head classes worse and the long tail slightly better; net is often
   negative. The decision rule in §2.4 forces measurement per class.
2. **FID as the success metric.** FID measures distributional
   resemblance to the *source* set. The whole point of synthetic
   augmentation is to extend into the failure region; a synthetic set
   that perfectly matches FID is not doing the job.
3. **Prompt-only generation.** "A photo of a dog on a carpet" produces
   images whose ground-truth boxes you'd have to re-label — expensive,
   and the detector's fine-grained geometry sense is exactly what you
   lose vs. ControlNet-conditioned generation. ControlNet keeps the
   geometry, prompts vary appearance.
4. **Letting the diffusion model hallucinate labels.** Generating
   images and then labelling them with the *current* detector's
   predictions is a self-training loop dressed as data augmentation;
   it compounds the model's existing biases.
5. **No provenance.** A synthetic image without a sidecar is a
   governance liability; you cannot revoke it from a dataset version
   if the base model's licence or the prompt template is later found
   objectionable.
6. **Minority-slice over-sampling.** Generating 10× synthetic images
   of a protected class "because the model gets it wrong" without
   checking whether the *real* data has enough diversity in that
   class produces a brittle, surveillance-adjacent model. Minority
   slices get a non-synthetic quota first (see exercise-02 fairness
   slice).
7. **Base-model licence drift.** CreativeML Open RAIL-M (SD1.5) and
   the SDXL community-licence derivatives have different restrictions;
   some third-party fine-tunes are explicitly research-only. Pinning
   a checkpoint without pinning its licence posture is an OWASP ML06
   failure.
8. **Mixing synthetic into the training split without a `split=`
   column.** When later work needs to re-ablate real-vs-synthetic,
   the separation must already exist in the manifest. Adding it
   retroactively is expensive and lossy.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Map 2.3
  (dataset content and limitations), Measure 2.11 (fairness
  implications), and Govern 1.5 (IP and licensing) frame the synthetic
  pipeline's required artifacts.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (Data Poisoning) and ML06 (Model and Data Provenance) are the
  attack surfaces the provenance sidecar defends against.
- MITRE ATLAS. <https://atlas.mitre.org/>. Model-supply-chain
  compromise techniques apply to the pretrained diffusion checkpoints.

Reference implementations and project documentation:

- Hugging Face `diffusers` ControlNet pipeline docs.
  <https://huggingface.co/docs/diffusers/using-diffusers/controlnet>.
- Hugging Face `diffusers` DDIM scheduler docs.
  <https://huggingface.co/docs/diffusers/api/schedulers/ddim>.
- Stable Diffusion v1.5 model card and licence (CreativeML Open RAIL-M).
  <https://huggingface.co/runwayml/stable-diffusion-v1-5>.

Foundational papers:

- Zhang, L., Rao, A., Agrawala, M. *Adding Conditional Control to
  Text-to-Image Diffusion Models.* ICCV 2023. (ControlNet, used for the
  geometry-preserving conditioning here.)
- Rombach, R. et al. *High-Resolution Image Synthesis with Latent
  Diffusion Models.* CVPR 2022. (Latent diffusion architecture behind
  SD1.5 / SDXL.)
- Shrivastava, A., Gupta, A., Girshick, R. *Training Region-based Object
  Detectors with Online Hard Example Mining.* CVPR 2016. (OHEM — the
  classical hard-negative-mining baseline the generator here extends.)
- Trabucco, B. et al. *Effective Data Augmentation With Diffusion
  Models.* ICLR 2024 (and preprint 2023). Methodology precedent for
  diffusion-based data augmentation and the importance of
  distribution-aware evaluation.
