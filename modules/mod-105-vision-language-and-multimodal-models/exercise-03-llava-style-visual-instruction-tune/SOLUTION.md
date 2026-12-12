# Exercise 03 — LLaVA-Style Visual Instruction Tune

Module: `mod-105-vision-language-and-multimodal-models`
Type: implementation + design exercise (reference training recipe + a
frozen "connector contract" the rest of the module reads)

---

## 1. Solution overview

The deliverable is a **LLaVA-style visual instruction-tuning recipe**:
a two-stage training run that bolts a frozen SigLIP vision tower from
[exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md)
onto an open LLM decoder via a learned projection ("connector"), with
the hyperparameters, data policy, and governance artifacts a reviewer
can audit. The stage split, loss framing, and freezing schedule follow
the published LLaVA / LLaVA-1.5 recipe (Liu *et al.*, 2023).

The exercise is not "retrain a 70B VLM from scratch"; it is "produce a
reproducible, auditable instruction-tuning recipe at a tractable scale
(≈ 7B decoder)". The recipe is the artifact; the resulting checkpoint
is a by-product used by the eval harness in
[exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md).

Reference components used in this solution:

- **Vision tower (frozen):** `google/siglip-so400m-patch14-384` from
  [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md).
  Pre-projection patch tokens are the connector's input.
- **LLM decoder:** an open 7B-class instruction-tuned decoder
  (Llama-3-8B-Instruct or Qwen2-7B-Instruct are typical). Licence
  review follows [exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md).
- **Connector:** a two-layer MLP (GELU) projecting SigLIP's hidden size
  to the LLM's embedding size, as introduced in LLaVA-1.5.
- **Data:** the public LLaVA pre-training (image–caption) and
  instruction-tuning (visual-instruction) datasets. Record the exact
  release and SHA at pull time.

Output artifacts:

- `recipe/connector.py` — the trainable MLP + a thin wrapper that
  packs image patches as LLM input embeddings.
- `recipe/dataset.py` — the two-stage dataset loader.
- `recipe/train_stage1_pretrain.py` — stage-1 (connector-only) training.
- `recipe/train_stage2_instruct.py` — stage-2 (connector + LLM LoRA)
  instruction tuning.
- `recipe/configs/*.yaml` — frozen hyperparameters per stage.
- `recipe/MODEL_CARD.md` — the governance artifact: data provenance,
  licences, eval numbers, red-team notes.

---

## 2. Worked implementation

### 2.1 The connector contract (write this first)

The connector is the only *new* learnable component in stage 1 and
the hottest trainable component in stage 2. Pin exactly, in
`recipe/configs/connector.yaml`:

- **Vision input:** which SigLIP hidden state the connector consumes
  (penultimate layer post-norm is LLaVA-1.5's choice), and whether the
  CLS/MAP-pool token is dropped or included. The default is to use
  patch tokens only (drop CLS) and project each patch independently.
- **Projection shape:** `in_features = vision_hidden`,
  `out_features = llm_hidden`, two-layer MLP with GELU. LLaVA-1.0 used
  a single linear layer; LLaVA-1.5 upgraded to a two-layer MLP, which
  is the current default.
- **Sequence packing:** how image tokens sit in the LLM's token stream.
  LLaVA prepends image tokens to the text prompt wrapped by a pair of
  sentinel strings (`<image>` tag in the system prompt replaced by N
  image embeddings). Document the exact template.
- **Image count semantics:** for multi-image inputs, images are
  concatenated token-wise with a separator token embedding; the LLM
  still sees one flat sequence.

### 2.2 The connector implementation

```python
# recipe/connector.py
"""LLaVA-1.5 style MLP connector: SigLIP patch tokens -> LLM input embeddings.

Stage 1 trains ONLY this module. Stage 2 trains this module plus a LoRA
over the LLM; the vision tower stays frozen in both stages.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MlpConnector(nn.Module):
    def __init__(self, vision_hidden: int, llm_hidden: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(vision_hidden, llm_hidden),
            nn.GELU(),
            nn.Linear(llm_hidden, llm_hidden),
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """(B, N_patches, vision_hidden) -> (B, N_patches, llm_hidden)."""
        return self.proj(patch_tokens)
```

Why this shape:

- Two-layer MLP with GELU is the LLaVA-1.5 upgrade over LLaVA-1.0's
  single linear layer; the paper reports several points of average
  benchmark improvement for the same vision tower. Keeping the same
  shape means downstream eval numbers remain comparable to the
  published baselines.
- No layer-norm here: the vision tower emits already-normed features
  (post-norm penultimate layer) and the LLM's own input RMSNorm
  handles the receiving side. Adding another norm layer in the middle
  is a frequent "cargo-cult" mistake that costs ~1 point.

### 2.3 Dataset loader (stage-partitioned)

```python
# recipe/dataset.py
"""Two-stage dataset for a LLaVA-style tune.

Stage 1 (pre-training): large-scale image-caption pairs (e.g. the LLaVA
LAION/CC/SBU 558K filtered set). The connector learns a coarse mapping
from vision tokens to LLM-shaped embeddings.

Stage 2 (instruction tuning): the LLaVA-1.5 150K-ish visual-instruction
set (GPT-4-generated conversations, detailed descriptions, reasoning
Q&A). The connector + LLM LoRA learn to USE the vision tokens.

Each stage records at load time:
  - dataset release URL
  - commit SHA / file SHA256
  - licence
  - row count
These go into recipe/MODEL_CARD.md verbatim.
"""
```

Record for each dataset, in the model card:

- The release name and URL.
- SHA256 of the JSON/Parquet shard or the HF dataset revision.
- Licence and attribution statement.
- Row count actually consumed (post-filter), not just downloaded.

### 2.4 Stage-1 pre-training (connector-only)

Goal: teach the connector to project SigLIP patch tokens into a
subspace the frozen LLM can "read" as caption-conditioning context.
This is a short, high-LR run; the LLM stays fully frozen.

Frozen hyperparameters, in `recipe/configs/stage1.yaml`:

```yaml
stage: 1
vision_tower: google/siglip-so400m-patch14-384
vision_tower_revision: <pinned>
vision_freeze: true
llm: meta-llama/Meta-Llama-3-8B-Instruct
llm_revision: <pinned>
llm_freeze: true           # fully frozen in stage 1
connector:
  type: mlp2_gelu
  vision_hidden: 1152      # SigLIP SoViT-400M patch-14 hidden
  llm_hidden: 4096         # Llama-3-8B hidden

data:
  dataset: llava-pretrain-558k
  release: <pinned>
  licence: CC-BY-4.0 captions, source-image licences recorded per-row

optim:
  optimizer: adamw
  lr: 1.0e-3               # high; only the small connector is trainable
  weight_decay: 0.0
  betas: [0.9, 0.98]
  lr_schedule: cosine_with_warmup
  warmup_ratio: 0.03
  epochs: 1
  grad_clip: 1.0

batch:
  per_device_micro_batch: 32
  grad_accum_steps: 4
  seq_length: 2048
  dtype: bf16
```

### 2.5 Stage-2 instruction tuning (connector + LLM LoRA)

Goal: teach the LLM to produce the LLaVA-style answers conditioned on
the vision tokens the stage-1 connector produces. The LLM is **not**
fully trainable; LoRA on query/value (or all attention) projections is
the published recipe, and keeps the merged-weights deploy simple.

Frozen hyperparameters, in `recipe/configs/stage2.yaml`:

```yaml
stage: 2
vision_tower: google/siglip-so400m-patch14-384
vision_tower_revision: <pinned>
vision_freeze: true

llm: meta-llama/Meta-Llama-3-8B-Instruct
llm_revision: <pinned>
llm_freeze: lora
lora:
  rank: 128
  alpha: 256
  dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj]

connector:
  type: mlp2_gelu
  load_from: runs/stage1/connector.safetensors
  trainable: true

data:
  dataset: llava-v1.5-instruct-158k
  release: <pinned>
  licence: see model card (per-source attribution)

optim:
  optimizer: adamw
  lr: 2.0e-5                # LLM-safe LR; connector reuses this via a param group
  connector_lr_multiplier: 5.0   # connector was stage-1 size; a higher LR is standard
  weight_decay: 0.0
  betas: [0.9, 0.95]
  lr_schedule: cosine_with_warmup
  warmup_ratio: 0.03
  epochs: 1
  grad_clip: 1.0

batch:
  per_device_micro_batch: 8
  grad_accum_steps: 16
  seq_length: 2048
  dtype: bf16
```

### 2.6 Training loop sketch (stage 2)

```python
# recipe/train_stage2_instruct.py (abridged)
"""LLaVA-style stage-2 training: vision tower frozen; connector + LLM LoRA trainable."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

from recipe.connector import MlpConnector
from recipe.vision_tower import FrozenSiglip  # thin wrapper over SigLIP from exercise-01


def build_model(cfg):
    vision = FrozenSiglip(cfg["vision_tower"], cfg["vision_tower_revision"]).requires_grad_(False)
    llm = AutoModelForCausalLM.from_pretrained(
        cfg["llm"], revision=cfg["llm_revision"], torch_dtype=torch.bfloat16
    )
    lora = LoraConfig(
        r=cfg["lora"]["rank"], lora_alpha=cfg["lora"]["alpha"],
        lora_dropout=cfg["lora"]["dropout"],
        target_modules=cfg["lora"]["target_modules"],
        bias="none", task_type="CAUSAL_LM",
    )
    llm = get_peft_model(llm, lora)
    connector = MlpConnector(cfg["connector"]["vision_hidden"], cfg["connector"]["llm_hidden"])
    connector.load_state_dict(torch.load(cfg["connector"]["load_from"]))
    return vision, connector, llm


def prepare_inputs(tokenizer, batch, vision, connector, device):
    images = batch["images"].to(device)
    patch_tokens = vision(images)                 # (B, N_patch, vision_hidden)
    vision_embeds = connector(patch_tokens)       # (B, N_patch, llm_hidden)

    # Tokenize the text prompt+answer with an <image> placeholder; splice
    # vision_embeds into the input-embeds stream at the placeholder index.
    text_ids = tokenizer(batch["text"], return_tensors="pt", padding=True).to(device)
    return splice_vision_tokens(text_ids, vision_embeds, image_token_id=tokenizer.convert_tokens_to_ids("<image>"))


def step(vision, connector, llm, batch, tokenizer, device):
    inputs = prepare_inputs(tokenizer, batch, vision, connector, device)
    out = llm(inputs_embeds=inputs["inputs_embeds"], attention_mask=inputs["attention_mask"], labels=inputs["labels"])
    return out.loss
```

The `splice_vision_tokens` helper replaces `<image>` with the N patch
embeddings in the input-embeds stream, masks those positions out of
the loss (labels = -100), and produces the attention mask that
accounts for the real number of image tokens per row. That stitching
is the one place where off-by-one bugs silently train "ignore the
image" behaviour; add a unit test that asserts the label at the image
positions equals -100.

### 2.7 Freezing discipline is the governance control

The published recipe freezes the vision tower throughout. Fine-tuning
the vision tower is tempting — it often moves evaluation numbers — but
it (a) invalidates the pinned embedding contract from
[exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md),
(b) breaks compatibility with any shared vector index in production,
and (c) requires re-running the open-vocabulary detector bridge in
[exercise-05](../exercise-05-grounding-dino-owlvit-open-vocab-detection/SOLUTION.md)
end-to-end. The recipe refuses it by default. A variant that tunes the
vision tower is a separate experiment with its own model card, its own
embedding service, and its own merge gate.

---

## 3. Validation steps

1. **Loss shape sanity.** Stage-1 loss should drop from ~5 → ~2 in the
   first few hundred steps and plateau; a flat loss means the
   splicing is wrong (gradients are not reaching the connector). Add
   a warmup-step assertion that the connector's weights change after
   step 100 (`torch.sum((w1 - w0).abs()) > 1e-6`).
2. **Label-mask parity test.** For a batch of known shape, assert
   that every position occupied by an image embedding has `label ==
   -100`. This is the "did the model learn to ignore the image?"
   test and the most common silent correctness bug in LLaVA-style
   tuning.
3. **Vision tower frozen in reality, not just by config.** After each
   stage, assert that `vision.state_dict()` SHA256 matches the
   pre-training hash. Config-level freezing is only a hint; the hash
   is the proof.
4. **Connector dim matches both ends.** Stage-2 load fails if the
   stage-1 connector's `in/out` does not match the tower / LLM
   actually loaded. Add an explicit dimension-mismatch check on load;
   silent reshape or random re-init is the worst failure mode.
5. **Smoke eval on a small POPE subset.** After stage 2, run 200
   POPE prompts; precision on the "No" subset (hallucination test)
   should be > 0.80. Lower numbers mean the instruction set is biased
   toward "Yes" answers (a published LLaVA failure mode). Tune by
   adding balanced-polarity Q&A to the mix.
6. **Supply-chain evidence in the model card.** The card records (a)
   vision tower pinned revision + SHA256 from
   [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md),
   (b) LLM pinned revision + SHA256, (c) dataset release + SHA256 per
   stage, (d) code commit at train time. OWASP ML05 and MITRE ATLAS
   model-supply-chain items both call this out as a minimum control.
7. **Licence crosswalk recorded.** The model card lists each dataset
   licence and the LLM licence; the crosswalk explains why the
   combination permits the intended distribution (internal only vs
   public release). If the combination is incompatible, the recipe
   refuses to export merged weights.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Connector contract** — vision layer, drop/keep CLS, projection shape, prompt template pinned | not addressed | partial | all pinned | all pinned + unit test asserts |
| **Stage split discipline** — stage 1 trains only connector; stage 2 adds LLM LoRA; vision frozen throughout | one stage, mixed | two stages, vision tuned | two stages + vision frozen | above + hash-based freeze assertion |
| **Hyperparameter artifact** — frozen YAML per stage with LR, batch, schedule, LoRA rank | hard-coded in script | YAML present | YAML + stage separation | YAML + stage + versioned |
| **Label masking** — image-token positions excluded from loss | not addressed | asserted on config | unit test | unit test + fuzz with variable image counts |
| **Smoke eval** — small POPE/MMBench subset after stage 2 | none | one benchmark | two or more | two or more + regression gate against the prior checkpoint |
| **Data provenance** — dataset URL, SHA256, licence, row count per stage | not addressed | URL only | URL + SHA256 | URL + SHA256 + licence + per-row attribution where required |
| **Governance** — NIST AI RMF Map/Measure/Manage entries + OWASP ML05 / ATLAS supply-chain pin | not addressed | Map only | Map + Measure | Map + Measure + Manage + crosswalk to OWASP/ATLAS |

---

## 5. Common mistakes

1. **Unfreezing the vision tower "because the numbers go up".** They
   do; they also invalidate every shared index and every downstream
   contract. Vision-tower tuning is a separate experiment with its
   own model card.
2. **Label mask forgotten on image positions.** Loss is computed over
   the entire sequence; the model learns to predict the image
   embeddings as if they were text. Training loss goes down; eval
   numbers go sideways. The unit test in §3 step 2 catches it.
3. **Single linear projection, not two-layer MLP.** The LLaVA-1.0
   single-linear connector is weaker than the LLaVA-1.5 MLP by a
   measurable margin; copying old code from 2023 skips the published
   upgrade.
4. **Stage-1 LR too low.** With the LLM frozen, only the connector
   learns in stage 1; a 2e-5 LR (LLM-safe) is 50× too small. Use 1e-3
   in stage 1 and 2e-5 in stage 2.
5. **Stage-2 LR too high on the connector.** The connector arrives
   stage-1-sized; a small param group means you can afford a higher
   connector LR via a param-group multiplier, but applying stage-1's
   LR to the LLM wrecks it.
6. **Instruction mix missing balanced-polarity Q&A.** POPE
   precision on "No" answers collapses. Mix in explicit negative
   examples; this is the simplest published fix.
7. **Prompt template drift between train and inference.** If the
   training mask uses `<image>` and inference uses `<img>`, the
   connector never attaches to anything. Pin the exact template in
   `connector.yaml` and reload it at inference.
8. **Governance omission.** No hash on datasets, no licence
   crosswalk, no model card. OWASP ML Top 10 (ML05 supply-chain,
   ML03 training-data poisoning) and MITRE ATLAS both call for the
   artifact; the model card is the deliverable.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Map
  (data/model provenance), Measure (POPE/MMBench numbers via
  [exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md)),
  Manage (trip-wire on regression).
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML03 (Training Data Poisoning) and ML05 (Model Supply Chain) are
  the two items the model card addresses directly.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain and
  data-poisoning techniques; the hash + licence crosswalk is the
  recommended control.

Reference implementations and project documentation:

- LLaVA project page. <https://llava-vl.github.io/>. Code, model
  cards, datasets, and the 1.0 → 1.5 → NeXT release notes.
- LLaVA GitHub. <https://github.com/haotian-liu/LLaVA>. Reference
  training code, licences, and dataset manifests.
- Hugging Face PEFT / LoRA. <https://huggingface.co/docs/peft>.
  Reference for the LoRA config used in stage 2.
- Hugging Face Transformers CLIP / SigLIP docs (as consumed in
  [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md)).

Foundational papers:

- Liu, H. *et al.* *Visual Instruction Tuning.* NeurIPS 2023 (LLaVA).
- Liu, H. *et al.* *Improved Baselines with Visual Instruction Tuning.*
  CVPR 2024 (LLaVA-1.5).
- Hu, E. J. *et al.* *LoRA: Low-Rank Adaptation of Large Language
  Models.* ICLR 2022.
