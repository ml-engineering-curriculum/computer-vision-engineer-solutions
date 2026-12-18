# Exercise 02 — MobileSAM and FastSAM: A Segmentation-Distillation Walkthrough

Module: `mod-109-cv-model-compression-and-edge-deployment`
Type: implementation + design exercise (distillation recipe for a mobile
segmentation model, worked training loop, evaluation gate, grading rubric)

---

## 1. Solution overview

The deliverable is a **segmentation-distillation recipe**: a defended
decision between the two canonical mobile-SAM approaches (encoder
distillation à la *MobileSAM* vs. task re-framing à la *FastSAM*), a
worked distillation training loop that any CV engineer can rerun on a
2080 Ti / 4090-class machine, and an acceptance gate that pins the
student's quality to the teacher using a mask-level metric on the
teacher's own prompt distribution.

The exercise is intentionally scoped to produce a **student that is
derivative but auditable**. The input is the official Meta SAM
checkpoint (ViT-H/B teacher) and the public SA-1B imagery for
distillation prompting; the output is a student encoder + lightweight
prompt decoder that runs under the latency budget for the target
device (nominal: NVIDIA Orin Nano edge module, iPhone 15 Pro Neural
Engine). The recipe feeds the quantized INT8 export in
[exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md),
the TensorRT engine in
[exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md),
and the cross-platform port in
[exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).

Output artifacts (all in-repo):

- `DESIGN.md` — the MobileSAM-vs-FastSAM decision and defense.
- `student_encoder.py` — the lightweight image encoder.
- `distill.py` — the distillation training loop.
- `eval_distill.py` — teacher-anchored evaluation.
- `student_prompts.py` — prompt-conditioned decoder adapter.
- `recipes/mobile-sam.yaml` — the training recipe.
- `REPORT.md` — final latency / quality / memory report keyed to a
  checkpoint hash.

---

## 2. Worked implementation

### 2.1 Two canonical paths and why the choice matters

Meta's **Segment Anything Model** (SAM; Kirillov et al. 2023) is a
3-part architecture: a ViT image encoder (the dominant cost), a
lightweight prompt encoder (points / boxes / masks), and a mask
decoder. On high-end GPUs the ViT encoder is where ≈ 95% of the
compute goes; on mobile that cost is **prohibitive**. Two directions
emerged in 2023:

1. **MobileSAM** (Zhang et al. 2023) — keep the exact SAM API; swap
   the ViT-H encoder for a TinyViT-5M (or ViT-Tiny) encoder; train the
   new encoder by **feature distillation** against the ViT-H teacher's
   image embedding on SA-1B imagery; **freeze the prompt encoder and
   mask decoder** from the teacher and re-use them at inference time.
   The result is a drop-in replacement — same prompt format, same
   decoder weights, 50–60× smaller and ≈ 40× faster encoder.
2. **FastSAM** (Zhao et al. 2023) — change the task formulation
   entirely: treat segment-anything as an instance-segmentation
   problem on YOLOv8-seg, pre-generate **all** masks, and route a
   prompt to the right mask with a cheap post-hoc step. The encoder
   and decoder are a single YOLO network; prompt semantics are
   bolted on top.

The two choices have **different accuracy, latency, and
maintainability profiles**:

| Dimension | MobileSAM | FastSAM |
|---|---|---|
| **API compatibility with SAM** | Drop-in; same prompt encoder + mask decoder | New task formulation; prompt routing is bolted on |
| **Encoder cost** | TinyViT-5M (~ 5M params) | YOLOv8-seg backbone (~ 68M for FastSAM-x) |
| **End-to-end mAR on SA-1B-val** | Close to teacher on box/point prompts | Lower on fine-grained prompts; close on simple ones |
| **Where it bites** | Still ViT-shaped; INT8 activations need care (see ex.-01) | YOLO export is clean but pre-generates *all* masks per image — bandwidth-heavy on mobile |
| **Training data requirement** | Only unlabelled images + teacher embeddings; no SA-1B labels needed | Requires SA-1B masks (or equivalent) for YOLO-seg training |
| **Suitable for on-device prompt UX** | Encoder once, decoder many times per interaction | Encode-and-mask-all once; prompt routing is cheap |

**Recommended default: MobileSAM-style encoder distillation.**

Rationale:

1. **Maintenance.** MobileSAM re-uses SAM's prompt encoder and mask
   decoder *as-is*. There is a single point of ownership
   (the student encoder); every bug in prompt handling is a bug
   upstream in SAM, not a bug we have to debug in our fork.
2. **Prompt UX.** Many mobile-SAM applications (click-to-select in a
   photo editor, draw-a-box in a camera app) require **interactive
   prompt latency** at < 50 ms. MobileSAM runs the encoder once per
   image and the decoder per prompt — decoder is ≈ 2 ms and already
   lightweight. FastSAM re-runs the whole YOLO pipeline per frame.
3. **Supervision signal.** Feature distillation needs only images and
   the teacher's embeddings; this does not require SA-1B's label
   license.

**When to choose FastSAM instead.** The YOLO-seg approach wins on
streaming video where the prompt is coarse and known in advance (e.g.,
"segment all boats" on a moving camera feed) because the dense
all-mask prediction is amortised; the per-frame prompt selection is a
cheap IoU lookup. For such applications, pay the one-time YOLO-seg
cost and skip the prompt-encoder re-use.

### 2.2 The distillation objective

With MobileSAM picked, the training loop is simpler than most people
expect because the prompt encoder and mask decoder are not trained.
The student only has to produce an image embedding that is a good
*drop-in substitute* for the teacher's.

Let `E_t(x)` be the teacher image embedding (ViT-H → a 256-channel
64×64 feature map for a 1024×1024 input) and `E_s(x)` be the student
embedding (TinyViT-5M → same shape). Define:

- **Pixel-wise MSE on the embedding grid.** The simplest objective:
  `L_mse = mean((E_s(x) - E_t(x))^2)`. Works, converges, but under-uses
  the structure of SAM: the decoder consumes a projection of this
  embedding, not its raw values.
- **Cosine similarity on the channel axis.** `L_cos = 1 - mean(cos(E_s,
  E_t))`. Scale-invariant and matches how transformer attention
  consumes features.
- **Mask-level consistency loss.** Freeze the SAM prompt encoder and
  mask decoder. For a sampled prompt (point or box), compare the mask
  the teacher decoder produces from `E_t(x)` to the mask it produces
  from `E_s(x)`. Use binary cross-entropy + Dice. This is the
  **functional** loss — it ties the student encoder to actual
  downstream mask quality.

The **MobileSAM paper** uses an MSE-style embedding loss and achieves
strong results with imagery only. The addition that matters in
practice is the **functional mask-consistency loss** on at least a
subset of prompts, because the decoder's eigenaxes amplify some
embedding-space errors and dampen others. In other words: the MSE loss
treats every embedding dimension equally, but the decoder does not.

Recipe (defended default):

```yaml
# recipes/mobile-sam.yaml
name: mobile-sam-distill
teacher: sam_vit_h_4b8939.pth           # official Meta SAM checkpoint
student_encoder: tinyvit_5m
input_size: 1024

losses:
  embedding_mse:
    weight: 1.0
    reduction: mean_per_token
  embedding_cosine:
    weight: 0.1
  mask_consistency:
    weight: 1.0
    prompts_per_image: 4                # mix of 3 points + 1 box
    bce_weight: 0.5
    dice_weight: 0.5

optimizer:
  type: adamw
  lr: 3.0e-4
  weight_decay: 0.05
  schedule: cosine_warmup_1k

training:
  dataset: sa1b_images                  # imagery only, masks only for prompt sampling
  batch_size: 32
  steps: 200_000
  precision: bf16
  gradient_checkpointing: true

prompt_sampler:
  point_from_mask: true                 # sample a positive point from a random teacher mask
  box_jitter_px: 5

acceptance_gate:
  metric: mask_iou_vs_teacher
  n_prompts_per_image: 16
  n_images: 1000
  min_mean_iou: 0.80
```

The `min_mean_iou: 0.80` target is the **student-vs-teacher** mask IoU
on a sampled prompt distribution; it is *not* mIoU vs. SA-1B ground
truth. That is deliberate: the student is a distillation target, so
its contract is defined against the teacher's outputs, not against the
original labels. This also avoids a licensing confound — SA-1B mask
annotations are released under a research-only license that the
production deployment should not depend on; distilling against the
teacher's outputs is a cleaner provenance story
(OWASP ML Top 10 ML06 — Model and Data Provenance).

### 2.3 Student encoder

```python
# student_encoder.py — illustrative
import torch
import torch.nn as nn


class ConvStem(nn.Module):
    """Patch-embedding analogue for TinyViT: 4-layer depthwise-sep conv stem.

    Takes 1024x1024x3 input, emits a (H/16)x(W/16)=64x64 token grid with
    `embed_dim` channels.
    """

    def __init__(self, embed_dim: int = 192) -> None:
        super().__init__()
        c = embed_dim
        self.net = nn.Sequential(
            nn.Conv2d(3, c // 4, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(c // 4, c // 2, 3, stride=2, padding=1, groups=c // 4),
            nn.Conv2d(c // 2, c // 2, 1),
            nn.GELU(),
            nn.Conv2d(c // 2, c, 3, stride=2, padding=1, groups=c // 2),
            nn.Conv2d(c, c, 1),
            nn.GELU(),
            nn.Conv2d(c, c, 3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyViTEncoder(nn.Module):
    """Student encoder: stem + 4 transformer blocks + projector to 256-ch map.

    Shape contract: in = (B, 3, 1024, 1024), out = (B, 256, 64, 64), matching
    the SAM ViT-H embedding grid so the SAM decoder consumes it unchanged.
    """

    def __init__(self, embed_dim: int = 192, depth: int = 4, out_channels: int = 256) -> None:
        super().__init__()
        self.stem = ConvStem(embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=6, dim_feedforward=embed_dim * 4,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.proj = nn.Conv2d(embed_dim, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)                      # (B, C, 64, 64)
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2) # (B, 64*64, C)
        tokens = self.blocks(tokens)
        feat = tokens.transpose(1, 2).reshape(b, c, h, w)
        return self.proj(feat)                   # (B, 256, 64, 64)
```

### 2.4 Training loop

```python
# distill.py — illustrative
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from segment_anything import sam_model_registry   # official Meta SAM
from student_encoder import TinyViTEncoder


def sample_prompt(mask: torch.Tensor) -> dict:
    """Pick a positive point and a jittered box from a teacher mask."""
    ys, xs = torch.nonzero(mask, as_tuple=True)
    if len(ys) == 0:
        return {"skip": True}
    idx = random.randrange(len(ys))
    point = (float(xs[idx]), float(ys[idx]))
    y0, y1 = ys.min().item(), ys.max().item()
    x0, x1 = xs.min().item(), xs.max().item()
    jitter = 5
    box = (
        max(0, x0 - random.randint(0, jitter)),
        max(0, y0 - random.randint(0, jitter)),
        x1 + random.randint(0, jitter),
        y1 + random.randint(0, jitter),
    )
    return {"point": point, "box": box, "mask_gt_teacher": mask}


def distill_step(
    student: TinyViTEncoder,
    teacher_encoder,
    prompt_encoder,
    mask_decoder,
    image: torch.Tensor,
    prompts: list[dict],
    cfg: dict,
) -> torch.Tensor:
    with torch.no_grad():
        e_t = teacher_encoder(image)              # (B, 256, 64, 64)
    e_s = student(image)                          # (B, 256, 64, 64)

    loss_mse = F.mse_loss(e_s, e_t) * cfg["losses"]["embedding_mse"]["weight"]
    loss_cos = (1.0 - F.cosine_similarity(e_s, e_t, dim=1).mean()) \
        * cfg["losses"]["embedding_cosine"]["weight"]

    loss_mask = torch.zeros((), device=image.device)
    for b, prompt in enumerate(prompts):
        if prompt.get("skip"):
            continue
        with torch.no_grad():
            pe_sparse, pe_dense = prompt_encoder(
                points=(torch.tensor([prompt["point"]], device=image.device),
                        torch.tensor([1], device=image.device)),
                boxes=torch.tensor([prompt["box"]], device=image.device),
                masks=None,
            )
            mask_t, _ = mask_decoder(
                image_embeddings=e_t[b : b + 1],
                image_pe=prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=pe_sparse,
                dense_prompt_embeddings=pe_dense,
                multimask_output=False,
            )
        mask_s, _ = mask_decoder(
            image_embeddings=e_s[b : b + 1],
            image_pe=prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=pe_sparse,
            dense_prompt_embeddings=pe_dense,
            multimask_output=False,
        )
        bce = F.binary_cross_entropy_with_logits(mask_s, (mask_t > 0).float())
        probs_s = torch.sigmoid(mask_s)
        probs_t = (mask_t > 0).float()
        dice = 1.0 - (2 * (probs_s * probs_t).sum() + 1) / (probs_s.sum() + probs_t.sum() + 1)
        loss_mask = loss_mask + 0.5 * bce + 0.5 * dice

    loss_mask = loss_mask / max(1, len(prompts)) \
        * cfg["losses"]["mask_consistency"]["weight"]

    return loss_mse + loss_cos + loss_mask


def train(cfg_path: Path, teacher_ckpt: Path, image_root: Path, out_dir: Path) -> None:
    cfg = yaml.safe_load(cfg_path.read_text())
    device = torch.device("cuda")
    teacher = sam_model_registry["vit_h"](checkpoint=str(teacher_ckpt)).to(device).eval()
    for p in teacher.parameters():
        p.requires_grad = False
    student = TinyViTEncoder().to(device)
    opt = torch.optim.AdamW(
        student.parameters(),
        lr=cfg["optimizer"]["lr"],
        weight_decay=cfg["optimizer"]["weight_decay"],
    )
    # ... data loader + prompt sampler per batch + schedule omitted for brevity.
    #    The important properties are:
    #      - teacher.image_encoder is used for E_t and is frozen.
    #      - teacher.prompt_encoder and teacher.mask_decoder are frozen and
    #        reused at inference.
    #      - prompts are sampled from teacher masks on-the-fly.
    #      - loss is the sum of mse + cosine + mask-consistency.
```

### 2.5 Inference and export

At inference time the student encoder replaces `sam.image_encoder`;
the prompt encoder and mask decoder are **the original SAM weights**.
Exporting the student encoder to ONNX is straightforward (the only
dynamic axis is batch) and feeds the INT8 quantization recipe in
[exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md):

```python
# student_prompts.py — illustrative wrapper
import torch

from segment_anything import sam_model_registry

from student_encoder import TinyViTEncoder


def build_mobile_sam(teacher_ckpt: str, student_ckpt: str, device: str = "cuda"):
    sam = sam_model_registry["vit_h"](checkpoint=teacher_ckpt).to(device).eval()
    student = TinyViTEncoder().to(device).eval()
    student.load_state_dict(torch.load(student_ckpt, map_location=device))
    sam.image_encoder = student
    return sam


@torch.no_grad()
def export_student_onnx(student_ckpt: str, out_path: str, input_size: int = 1024) -> None:
    student = TinyViTEncoder().eval()
    student.load_state_dict(torch.load(student_ckpt, map_location="cpu"))
    dummy = torch.zeros(1, 3, input_size, input_size)
    torch.onnx.export(
        student, dummy, out_path,
        input_names=["image"], output_names=["embedding"],
        dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
    )
```

Decoder export (the lightweight prompt encoder + mask decoder) is
handled by the upstream SAM ONNX exporter already shipped in Meta's
repository; we re-use it verbatim.

### 2.6 Evaluation gate (`eval_distill.py`)

Teacher-anchored, prompt-level mask IoU:

```python
# eval_distill.py — illustrative
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F


def mask_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    a_bin, b_bin = a > 0, b > 0
    inter = (a_bin & b_bin).sum().float()
    union = (a_bin | b_bin).sum().float()
    return float(inter / (union + 1e-6))


def evaluate(teacher, student_sam, image_paths: list[Path], cfg: dict) -> dict:
    rng = random.Random(0)
    per_image = []
    for p in image_paths[: cfg["n_images"]]:
        image = load_image(p)
        with torch.no_grad():
            t_emb = teacher.image_encoder(image)
            s_emb = student_sam.image_encoder(image)
        ious = []
        for _ in range(cfg["n_prompts_per_image"]):
            prompt = sample_prompt_from_teacher(teacher, image, t_emb, rng)
            mask_t = decode(teacher, t_emb, prompt)
            mask_s = decode(student_sam, s_emb, prompt)
            ious.append(mask_iou(mask_s, mask_t))
        per_image.append(sum(ious) / len(ious))
    mean_iou = sum(per_image) / len(per_image)
    return {
        "metric": "mask_iou_vs_teacher",
        "mean_iou": mean_iou,
        "min_mean_iou_required": cfg["min_mean_iou"],
        "pass": mean_iou >= cfg["min_mean_iou"],
        "n_images": len(per_image),
        "n_prompts_per_image": cfg["n_prompts_per_image"],
    }
```

The gate is intentionally **teacher-relative**; see the Validation
section for the independent SA-1B-mAR check we still require.

### 2.7 Deployment hooks

The student's downstream chain in this module:

- INT8 PTQ via the recipe in
  [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md)
  using `recipes/segmentation-dense.yaml`. SAM-shape models tolerate
  INT8 encoders cleanly; keep the decoder in FP16.
- TensorRT engine + Triton serving in
  [exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md).
- Cross-runtime port (Core ML for iOS, LiteRT for Android) in
  [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).

### 2.8 Governance mapping

| Governance requirement | Where satisfied |
|---|---|
| OWASP ML Top 10 **ML06** — Model and Data Provenance | Student checkpoint pins teacher checkpoint SHA; evaluation report records SA-1B subset and teacher version |
| OWASP ML Top 10 **ML02** — Data Poisoning | Teacher-anchored gate means a poisoned image subset degrades the teacher and student together, so the gap stays bounded; absolute SA-1B-mAR check provides independent sanity |
| NIST AI RMF **Govern 1.4** — permitted-use | SA-1B mask labels are not consumed for training; only teacher-generated prompts are used, keeping the pipeline free of the SA-1B mask license |
| NIST AI RMF **Measure 2.3** — performance under conditions of use | Acceptance gate is prompt-type-stratified (points, boxes, mixed); latency measured on the actual target |
| MITRE ATLAS **Model Access / Supply Chain** | Teacher checkpoint SHA pinned; training recipe and checkpoint SHA appear in `REPORT.md` |

---

## 3. Validation steps

1. **Shape contract.** Student output must be exactly `(B, 256, 64, 64)`
   for a `(B, 3, 1024, 1024)` input. The SAM mask decoder is weight-rigid
   against this contract; a 32-channel or 128-channel output is a bug,
   not a "channel scaling trick".
2. **Frozen decoder audit.** During training, grads on
   `sam.prompt_encoder` and `sam.mask_decoder` must be `None` or zero.
   Any gradient leaking into those modules means they are being
   updated and the "drop-in with SAM decoder" claim is false.
3. **Teacher-anchored gate.** On the held-out 1000-image set, mean IoU
   between the student's mask and the teacher's mask under identical
   prompts must be ≥ 0.80. Below that, the student is not a drop-in
   replacement — document and continue training, do not relax the gate.
4. **Independent absolute-quality check.** Compute SA-1B-val mAR@1
   (the metric the SAM paper reports) for both teacher and student.
   The student will be lower than the teacher; what you want is that
   the *gap* is tolerable (< 3–5 mAR points) and that the student's
   absolute number is not catastrophic for the task. This catches
   the degenerate case where the teacher-anchored gate passes because
   the student is matching the teacher's *mistakes*.
5. **Latency on target.** Encoder latency on the Orin Nano must meet
   the budget before decoder passes are counted. On iPhone, Core ML
   latency must meet its own budget — different devices, different
   budget (exercise-06).
6. **Rebuild from scratch.** A second run with the same recipe, same
   seed, and same teacher hash must produce a student within noise
   of the first run. Non-determinism in distillation batches is
   acceptable, but the acceptance gate's `mean_iou` should not swing
   by more than ~0.01 across reruns.

---

## 4. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Path decision defended** — MobileSAM vs FastSAM with task fit | choice without rationale | one trade-off cited | 3+ dimensions compared | matrix + prompt-UX + maintenance + licensing all addressed |
| **Distillation loss design** — more than naive MSE | MSE only | MSE + cosine | MSE + mask-consistency | MSE + cosine + mask-consistency with weightings defended |
| **Prompt sampling for mask-consistency** — what counts as a prompt | not specified | points only | points + boxes | mixed points + boxes + jitter + sampling from teacher masks |
| **Teacher freeze audit** — prompt enc + mask dec untouched | not addressed | stated in text | enforced by code | enforced by code AND verified by grad check in CI |
| **Acceptance gate definition** — teacher-anchored, stratified | gate missing | absolute metric only | teacher-anchored only | teacher-anchored + independent SA-1B check + stratified prompts |
| **Export & deployment path wired** — ONNX + INT8 + runtime | export missing | ONNX export only | ONNX + INT8 recipe | ONNX + INT8 + TensorRT path + mobile runtime path |
| **Provenance / reproducibility** — hashes, recipes, reports | absent | checkpoint name only | hashes in report | hashes + report + rebuild-from-scratch test |
| **Governance mapping** — standards mapped | not addressed | one standard | two standards | NIST AI RMF, OWASP ML Top 10, MITRE ATLAS all mapped |

Automatic failures:

- Prompt encoder or mask decoder is fine-tuned, invalidating the
  drop-in-SAM-decoder claim.
- Acceptance gate uses SA-1B labels only without a teacher-anchored
  check (introduces a license dependency + confounds teacher error).
- Student output shape does not match SAM's embedding grid.

---

## 5. Common mistakes

1. **Updating the decoder.** Thawing the SAM mask decoder to recover
   student accuracy makes the result unable to re-use the upstream
   SAM decoder checkpoint; worst of both worlds (harder to ship,
   harder to update).
2. **MSE-only distillation.** Produces a student whose embedding is
   numerically close to the teacher but whose decoder outputs diverge
   on hard prompts because the decoder is nonlinear in the embedding.
3. **Letting the box jitter go to zero.** With no jitter the student
   memorises the teacher's mask boundaries; adding 5–10 px of box
   jitter stabilises the decoder's conditioning on prompt noise.
4. **Training on SA-1B masks directly.** Convenient but introduces a
   license dependency the production deployment should avoid; also
   conflates "match the teacher" with "match the labels" and the
   two objectives have different failure modes.
5. **Benchmarking only on toy images.** SAM's hard cases are small
   instances in cluttered scenes. A student that scores 0.90 mean IoU
   on toy photos and 0.65 on cluttered ones is not shippable; sample
   the evaluation set accordingly.
6. **FastSAM chosen without the streaming-video use case.** The
   YOLOv8-seg path's main win is amortising mask prediction over many
   prompts; if the workload is *interactive single-prompt editing*,
   MobileSAM is strictly better.
7. **Skipping the SA-1B-mAR check.** A student can match a flawed
   teacher's outputs with high IoU on their mutual mistakes. The
   absolute metric is the sanity check against this.
8. **INT8 on the decoder.** The decoder is where mIoU drops concentrate
   (see exercise-01 common mistakes); the fix is FP16 on the decoder
   path, not QAT on it.
9. **Hard-coding `input_size = 1024`.** The teacher is trained at 1024;
   changing the student's input size silently breaks the embedding
   grid shape and the decoder weight re-use.

---

## 6. References

Official reference implementations:

- Kirillov, A. et al. *Segment Anything.* ICCV 2023. Project site:
  <https://segment-anything.com/>. Reference code:
  <https://github.com/facebookresearch/segment-anything>.
- Zhang, C. et al. *Faster Segment Anything: Towards Lightweight SAM
  for Mobile Applications.* 2023. Reference code:
  <https://github.com/ChaoningZhang/MobileSAM>.
- Zhao, X. et al. *Fast Segment Anything.* 2023. Reference code:
  <https://github.com/CASIA-IVA-Lab/FastSAM>.

Governance:

- NIST AI RMF 1.0, Govern 1.4 (permitted use) and Measure 2.3
  (performance under conditions of use).
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP Machine Learning Security Top 10 — ML02 and ML06.
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Related in-module exercises:

- INT8 recipe for dense segmentation:
  [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md).
- Engine + Triton serving:
  [exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md).
- Cross-runtime port (Core ML, LiteRT, OpenVINO):
  [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).
