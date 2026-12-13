# Exercise 01 — CLIP and SigLIP Embedder Standardisation

Module: `mod-105-vision-language-and-multimodal-models`
Type: implementation + design exercise (reference embedder service + a frozen
embedding contract the rest of the module reads)

---

## 1. Solution overview

The deliverable is a **vision-language embedder reference service**: one
wrapper that produces image and text embeddings from either a CLIP-family or
a SigLIP-family model, writes the embeddings into a single on-disk layout,
and ships a contract document (`embedding_contract.md`) that every
downstream consumer — the VLM backbone choice in
[exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md),
the open-vocabulary detector in
[exercise-05](../exercise-05-grounding-dino-owlvit-open-vocab-detection/SOLUTION.md),
the eval harness in
[exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md),
and the handoff contracts in
[exercise-07](../exercise-07-vlm-handoff-contracts-to-nlp-and-agentic-peers/SOLUTION.md) —
reads before it trusts a vector.

CLIP (OpenAI, 2021) and SigLIP (Google, 2023) are both dual-encoder
image–text models, but they are **not drop-in interchangeable**: CLIP is
trained with a softmax InfoNCE objective and L2-normalised embeddings scored
by cosine similarity; SigLIP is trained with a pairwise sigmoid objective
and ships a learned logit bias, so SigLIP similarities are **not** directly
comparable to CLIP similarities and threshold-based decisions have to be
re-calibrated per backbone. The embedder service makes the choice explicit,
pins the preprocessing exactly, and refuses to silently mix embeddings from
different backbones in the same index.

Reference backbones used in this solution:

- `openai/clip-vit-large-patch14` (CLIP, 2021 OpenAI release, re-hosted via
  Hugging Face). 224×224 input, 768-D image/text joint space after
  projection.
- `google/siglip-so400m-patch14-384` (SigLIP, 2023 Google release, SoViT-400M
  backbone). 384×384 input, 1152-D image/text joint space.

Output artifacts:

- `embedder/clip_embedder.py` — CLIP wrapper.
- `embedder/siglip_embedder.py` — SigLIP wrapper.
- `embedder/service.py` — the thin HTTP service other exercises call.
- `embedder/contract.yaml` — the frozen model-card-style contract.
- `embedding_contract.md` — the narrative version downstream consumers read.
- `tests/test_embedder_contract.py` — static validation of every contract
  field against the loaded weights.

---

## 2. Worked implementation

### 2.1 The embedding contract (write this first)

An embedding is a vector in a space whose meaning depends on the backbone.
Pin exactly, in `contract.yaml`:

- **Model family and revision.** `clip` vs `siglip`, the Hugging Face repo
  id (`openai/clip-vit-large-patch14`), and the exact commit SHA or
  `revision=` the service pinned. "Latest" is not a revision.
- **Image preprocessing.** Resize method (bicubic for CLIP, bilinear for
  SigLIP's default processor), crop vs pad behaviour, input resolution
  (224 vs 384 vs 512), colour channel order, mean and std for
  normalisation, and whether the processor is `CLIPImageProcessor` or
  `SiglipImageProcessor`. Mismatched preprocessing is the single most
  common silent correctness bug when porting between backbones.
- **Text preprocessing.** Tokeniser (CLIP BPE vs SentencePiece for
  SigLIP), context length (77 tokens for standard CLIP, 64 for
  SigLIP-base), truncation behaviour, and the exact prompt template.
- **Embedding dimension and dtype.** Document fp16 vs fp32 at inference.
  A float16 similarity differs from a float32 similarity by ~1 e-3, which
  is *below* the 5–20 point thresholds downstream consumers use, but has
  to be recorded.
- **L2 normalisation and similarity semantics.** CLIP cosine similarity
  on L2-normalised embeddings is in `[-1, 1]` and scaled by a learned
  temperature at train time (~100). SigLIP uses sigmoid-of-(scale * sim +
  bias); the service must expose the scale **and** the bias so
  consumers do not reconstruct half-wrong decisions.
- **Pooling.** CLIP projects the CLS-token image feature and the
  EOS-token text feature. SigLIP uses a MAP (multi-head attention pooling)
  head on the image side. Consumers that patch into the vision tower
  (e.g. an LLaVA-style connector, see
  [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md))
  need the **pre-projection** patch tokens, not the projected pooled
  vector; document which endpoint returns which.
- **Licence and provenance.** CLIP weights are released under the MIT
  licence by OpenAI. SigLIP weights are released under the Apache 2.0
  licence by Google. Both are commercially usable; record it anyway
  so downstream legal review is not a merge-blocking surprise.

### 2.2 Minimal `contract.yaml`

```yaml
# embedder/contract.yaml
backend: clip                              # one of: clip, siglip
model_id: openai/clip-vit-large-patch14    # HF repo id, pinned
revision: 32bd642                          # pinned commit SHA prefix
image_size: 224
image_mean:  [0.48145466, 0.4578275, 0.40821073]
image_std:   [0.26862954, 0.26130258, 0.27577711]
image_resize: bicubic
image_crop: center
text_tokenizer: clip-bpe
text_context_length: 77
embedding_dim: 768
dtype: fp16
l2_normalize_output: true
similarity: cosine
# CLIP logit scale is learned; dumped from state_dict at load time.
logit_scale: 100.0
# SigLIP-only; left null for CLIP.
logit_bias: null
licence: MIT
provenance_url: https://github.com/openai/CLIP
```

The matching SigLIP contract swaps `backend`, `model_id`, raises
`image_size` to 384, swaps tokeniser and context length, bumps
`embedding_dim` to 1152, and records a non-null `logit_bias`.

### 2.3 The CLIP wrapper

```python
# embedder/clip_embedder.py
"""CLIP image/text embedder with a pinned preprocessing contract.

Returns L2-normalised embeddings in fp16. The logit scale is read from the
loaded model, not hard-coded, so a backbone swap raises on a contract
mismatch rather than silently shifting similarity ranges.
"""
from __future__ import annotations

from pathlib import Path

import torch
import yaml
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class ClipEmbedder:
    def __init__(self, contract_path: Path, device: str = "cuda"):
        self.contract = yaml.safe_load(Path(contract_path).read_text())
        assert self.contract["backend"] == "clip", "contract is not a CLIP contract"
        self.device = device
        self.model = CLIPModel.from_pretrained(
            self.contract["model_id"],
            revision=self.contract["revision"],
            torch_dtype=torch.float16 if self.contract["dtype"] == "fp16" else torch.float32,
        ).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(
            self.contract["model_id"],
            revision=self.contract["revision"],
        )
        loaded_scale = float(self.model.logit_scale.exp().item())
        expected = float(self.contract["logit_scale"])
        if abs(loaded_scale - expected) / expected > 0.05:
            raise ValueError(
                f"logit_scale mismatch: contract={expected:.2f} loaded={loaded_scale:.2f}; "
                "refuse to serve; regenerate contract.yaml from this checkpoint"
            )

    @torch.inference_mode()
    def encode_image(self, images: list[Image.Image]) -> torch.Tensor:
        batch = self.processor(images=images, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**batch)
        if self.contract["l2_normalize_output"]:
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats  # (B, embedding_dim)

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        batch = self.processor(
            text=texts,
            return_tensors="pt",
            padding="max_length",
            max_length=self.contract["text_context_length"],
            truncation=True,
        ).to(self.device)
        feats = self.model.get_text_features(**batch)
        if self.contract["l2_normalize_output"]:
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def similarity(self, image_feats: torch.Tensor, text_feats: torch.Tensor) -> torch.Tensor:
        # Cosine similarity on L2-normalised vectors is a dot product.
        return image_feats @ text_feats.T
```

Why these choices:

- The `logit_scale` check is a load-time contract test. If someone swaps
  a fine-tuned checkpoint whose learned temperature drifted far from
  OpenAI's, downstream thresholds silently invert; refuse to serve.
- The processor is loaded with the same `revision` as the model so
  preprocessing moves in lock-step with weights. Pinning the model but
  not the processor is a subtle version-drift bug on HF updates.
- `get_image_features` / `get_text_features` return the projected
  embeddings. Consumers that need patch-level features (connectors into
  an LLM, see [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md))
  use `self.model.vision_model(..., output_hidden_states=True)` directly;
  the service exposes that under a separate `/patches` endpoint, documented
  in `embedding_contract.md`.

### 2.4 The SigLIP wrapper

```python
# embedder/siglip_embedder.py
"""SigLIP image/text embedder.

Key differences from CLIP:
- Sigmoid pairwise loss -> similarity is `sigmoid(scale * sim + bias)`,
  not softmax-over-batch. Exposes both `scale` and `bias`.
- 384x384 input by default (SoViT-400M patch-14 variant).
- SentencePiece tokeniser, 64-token context.
- Image side pools with a MAP head, not CLS.
"""
from __future__ import annotations

from pathlib import Path

import torch
import yaml
from PIL import Image
from transformers import AutoModel, AutoProcessor


class SiglipEmbedder:
    def __init__(self, contract_path: Path, device: str = "cuda"):
        self.contract = yaml.safe_load(Path(contract_path).read_text())
        assert self.contract["backend"] == "siglip", "contract is not a SigLIP contract"
        self.device = device
        self.model = AutoModel.from_pretrained(
            self.contract["model_id"],
            revision=self.contract["revision"],
            torch_dtype=torch.float16 if self.contract["dtype"] == "fp16" else torch.float32,
        ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(
            self.contract["model_id"],
            revision=self.contract["revision"],
        )
        # SigLIP stores logit_scale and logit_bias as parameters; both are
        # needed to reconstruct the probability head faithfully.
        self.logit_scale = float(self.model.logit_scale.exp().item())
        self.logit_bias = float(self.model.logit_bias.item())
        expected_bias = float(self.contract["logit_bias"])
        if abs(self.logit_bias - expected_bias) > 0.5:
            raise ValueError(
                f"logit_bias mismatch: contract={expected_bias:.2f} loaded={self.logit_bias:.2f}"
            )

    @torch.inference_mode()
    def encode_image(self, images: list[Image.Image]) -> torch.Tensor:
        batch = self.processor(images=images, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**batch)
        if self.contract["l2_normalize_output"]:
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    @torch.inference_mode()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        batch = self.processor(
            text=texts,
            return_tensors="pt",
            padding="max_length",
            max_length=self.contract["text_context_length"],
            truncation=True,
        ).to(self.device)
        feats = self.model.get_text_features(**batch)
        if self.contract["l2_normalize_output"]:
            feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats

    def sigmoid_probability(self, image_feats: torch.Tensor, text_feats: torch.Tensor) -> torch.Tensor:
        """SigLIP's native scoring: per-pair probability, not softmax over batch."""
        sim = image_feats @ text_feats.T
        return torch.sigmoid(self.logit_scale * sim + self.logit_bias)
```

### 2.5 The service wrapper (what downstream consumers call)

```python
# embedder/service.py
"""Thin FastAPI wrapper exposing a uniform embedding API over a pinned backend.

Routes:
  POST /embed/image   -> {"embeddings": [[...]], "backend": "...", "dim": ...}
  POST /embed/text    -> {"embeddings": [[...]], "backend": "...", "dim": ...}
  GET  /contract      -> contract.yaml rendered as JSON
  GET  /health        -> {"backend": "...", "model_id": "...", "ready": true}

The backend is fixed at process boot (an env var chooses clip or siglip).
Consumers that need both run two processes. Do NOT multiplex two backends
behind one route; cross-backend vectors have no shared geometry.
"""
```

The service is deliberately small. The `/contract` endpoint is how
downstream consumers verify, at integration test time, that the embedder
they are talking to matches the dimensions and preprocessing they expect.

### 2.6 Why the service refuses to co-serve two backends

If one HTTP route returned sometimes-CLIP, sometimes-SigLIP vectors, any
vector index or classifier downstream would eventually mix them, and a
dot product between a CLIP vector and a SigLIP vector is noise. The
service enforces one backend per process; an explicit deploy with two
containers is the supported shape. This is the same principle as the
per-camera-model split in the
[mod-104 calibration drill](../../mod-104-3d-vision-nerf-and-gaussian-splatting/exercise-01-multi-view-geometry-and-calibration-drill/SOLUTION.md):
upstream geometry owners pick one convention and refuse to silently blend.

### 2.7 The narrative contract document

`embedding_contract.md` lives next to `contract.yaml` and includes:

- A one-sentence statement: "This service returns L2-normalised 768-D
  float16 embeddings from `openai/clip-vit-large-patch14@32bd642`, scored
  with cosine similarity. Thresholds calibrated against this backbone
  do not transfer to SigLIP."
- The preprocessing recipe in plain English, with the exact mean/std/size
  numbers from the HF processor.
- The similarity semantics: "cosine in `[-1, 1]`; multiply by logit_scale
  = 100 and softmax to reproduce CLIP's training-time probabilities."
  SigLIP's doc adds the `scale`/`bias`/sigmoid construction.
- The two consumer rules: (1) never mix vectors from different backbones
  in the same index; (2) when upgrading to a new revision, re-run the
  calibration in §3 and ship a new `contract.yaml` next to the old one,
  do not overwrite.

---

## 3. Validation steps

1. **Contract loads match loaded weights.** `tests/test_embedder_contract.py`
   loads the model and asserts: embedding dim matches, logit scale within
   5 %, logit bias (SigLIP) within 0.5, processor mean/std matches the
   contract to machine precision. Catches the "someone swapped the
   checkpoint but not the YAML" class of bug.
2. **Round-trip sanity: same image → same embedding bit-for-bit.** With
   `torch.use_deterministic_algorithms(True)` and a fixed input tensor,
   two consecutive `encode_image` calls return identical vectors (fp16
   tolerance 1e-3). Non-determinism in the vision tower almost always
   means a dropout layer was left in training mode.
3. **Preprocessing parity against the reference processor.** Run one
   test image through (a) the service and (b) the raw HF processor +
   model. Max abs diff after L2 normalisation must be < 1e-3 in fp16.
   This is the test that catches silent bicubic-vs-bilinear resize
   swaps; see
   [exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md)
   for a very similar check on Qwen2-VL's variable-resolution preprocessing.
4. **Zero-shot smoke on a tiny gold set.** Ship 20 captioned images
   (public domain, from a public set like the COCO 2017 val licence
   samples or a hand-labelled internal set) and the paired captions.
   Compute top-1 image→text retrieval. CLIP ViT-L/14 scores ~94–96 % on
   this toy set; SigLIP SoViT-400M scores similarly or slightly better.
   An accuracy under 80 % means preprocessing is wrong.
5. **Cross-backend non-comparability test.** Encode the same image with
   both backends; cosine similarity between the two embeddings is near
   zero. This is the expected outcome; the test exists so that a
   reviewer who tries to "unify" the two spaces sees the test fail
   immediately.
6. **Contract diff on upgrade.** When pulling a new revision, the CI
   job does `diff contract.old.yaml contract.new.yaml` and fails the
   build if any field changed without an ADR note. Any change to
   `embedding_dim`, `image_size`, or `similarity` is a breaking change
   for every downstream consumer; the deploy must bump a major version.
7. **Data-supply-chain provenance.** Every pulled weight is recorded
   with its HF repo, revision, and SHA256 of the safetensors file. This
   is the data-supply-chain evidence OWASP ML Top 10 ML05 (Supply-Chain
   Attack) and MITRE ATLAS pre-ATT&CK supply-chain techniques call for;
   store it in the model card.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Contract completeness** — model id, revision, preprocessing, dim, dtype, licence | names model only | model + preprocessing | all fields named | all fields named + versioned alongside old contracts on upgrade |
| **CLIP vs SigLIP semantics** — softmax/cosine vs sigmoid/scale+bias, non-interchangeability | treated as the same | mentions difference | explicitly exposes `logit_scale` (CLIP) and `logit_scale`+`logit_bias` (SigLIP) | exposes both + refuses to mix backends in one index with an explicit test |
| **Preprocessing pin** — resize method, size, mean/std, tokeniser, context length | nominal numbers | matches HF processor | matches + parity test against raw processor | parity test + fails loudly on drift |
| **Service surface** — one backend per process, `/contract` and `/health` endpoints | one route, no contract | `/contract` present | `/contract` + `/health` + revision pinned | above + CI diff on contract upgrade |
| **Patch-feature access** — exposes pre-projection features for LLM connectors | not considered | mentioned | separate `/patches` endpoint | `/patches` + contract documents layer index + consumer linked |
| **Governance** — supply-chain evidence (SHA256, HF revision), licence recorded | nothing | revision pinned | revision + licence | revision + licence + SHA256 + ADR process for upgrade |
| **Downstream linkage** — contract used by exercises 02/03/05/06/07 | mentions one | mentions two | links to all of 02/03/05/06/07 | links + each consumer's integration test green against the fixed contract |

---

## 5. Common mistakes

1. **Treating CLIP and SigLIP as drop-in replacements.** Threshold
   `cos_sim > 0.3` calibrated on CLIP means something totally different
   on SigLIP, where the operative statistic is `sigmoid(scale·sim +
   bias)`. Every threshold is per-backbone.
2. **Pinning the model but not the processor.** HF processor code
   evolves (default interpolation changed between releases for some
   processors). Pin `revision=` on *both* the model and the processor.
3. **Silent fp32→fp16 (or vice versa) at deploy.** The dtype goes in the
   contract. A float16 service that shipped as float32 in CI will still
   "work"; the index will just not be reproducible.
4. **Returning projected vectors to an LLM connector.** LLaVA-style
   connectors take pre-projection patch tokens (layer-2-from-last, say);
   returning the pooled projected vector gives one vector per image and
   the LLM has no spatial information. Expose both and document which
   endpoint returns which; see
   [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md).
5. **Mixing a fine-tuned CLIP with vanilla CLIP in the same index.**
   Fine-tuning drifts the geometry. Record the fine-tuning base + delta
   in the contract so the index can refuse to add mismatched vectors.
6. **Not recording `logit_bias` for SigLIP.** The sigmoid head needs
   both `scale` and `bias`. A consumer that reconstructs only
   `sigmoid(sim·scale)` quietly loses several percent AUC.
7. **Resize-and-center-crop vs resize-and-pad swaps.** CLIP's default
   `CLIPImageProcessor` resizes shorter-side to 224 then center-crops.
   Swapping to resize-and-pad looks harmless and costs 1–3 points of
   zero-shot top-1 across benchmarks.
8. **Governance omission.** Weight pull is an external dependency.
   Under the **Map** function of NIST AI RMF, record the provenance
   (HF repo, revision, SHA256, licence) and the supply-chain route.
   OWASP ML Top 10 and MITRE ATLAS both call out model-supply-chain
   compromise as a top-tier risk; the SHA256 of the safetensors file is
   the minimum control.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. The Map
  function covers operational context and dataset / model provenance,
  which the embedding contract and SHA256 pinning satisfy.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML05 (Model Theft) and the supply-chain items apply directly to
  pulled vision-language weights; the pinned revision + SHA256 is the
  minimum control.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering
  ML-supply-chain compromise apply to CLIP/SigLIP weight distribution;
  record the pull path as part of the model card.

Reference implementations and project documentation:

- Hugging Face Transformers CLIP docs.
  <https://huggingface.co/docs/transformers/model_doc/clip>. Reference
  for `CLIPModel`, `CLIPProcessor`, image/text feature APIs, and the
  learned logit scale.
- Hugging Face Transformers SigLIP docs.
  <https://huggingface.co/docs/transformers/model_doc/siglip>. Reference
  for the sigmoid loss, logit scale and bias, and the SoViT backbone
  variants.
- OpenAI CLIP source. <https://github.com/openai/CLIP>. Licence (MIT),
  original ViT-L/14 weights, training recipe, and the published
  preprocessing constants.
- Google SigLIP (JAX). <https://github.com/google-research/big_vision>.
  SigLIP reference training code and released checkpoints (Apache 2.0).

Foundational papers:

- Radford, A. *et al.* *Learning Transferable Visual Models From Natural
  Language Supervision.* ICML 2021.
- Zhai, X. *et al.* *Sigmoid Loss for Language Image Pre-Training.* ICCV
  2023.
