# Exercise 05 — Open-Vocabulary Detection — VLM + Grounding DINO / OWL-ViT Bridge

Module: `mod-105-vision-language-and-multimodal-models`
Type: implementation + design exercise (reference bridge service +
family-choice memo for the detector + a frozen interface the LLaVA /
Qwen2-VL stacks from
[exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md)
and [exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md)
call)

---

## 1. Solution overview

The deliverable is an **open-vocabulary detection bridge**: when a VLM
is asked "where are all the X in this image?" (open set of classes
decided at request time, not train time), the bridge routes the query
to a dedicated open-vocabulary detector — **Grounding DINO** or
**OWL-ViT / OWLv2** — and returns calibrated `(box, label, score)`
triples the VLM can cite or crop against. The bridge is the production
version of the "VLM for triage, specialist head for boxes" pattern
foreshadowed in
[exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md)
and in
[mod-103 exercise-01](../../mod-103-detection-segmentation-tracking-production/exercise-01-detector-family-choice-drill/SOLUTION.md)
(where open-vocab was the fourth detector family).

Why a bridge rather than always using the VLM's native grounding:

- **Precision at a threshold.** Open-vocab detectors return a score per
  box; VLM native grounding returns one box or a few, with no
  comparable confidence. A product that needs a fixed-precision
  operating point (precision ≥ 0.9 on `person` for a safety case) must
  use the score-producing detector.
- **Latency.** Grounding DINO and OWLv2 are ~10–30× faster than a 7B
  VLM at single-image inference; at 30k images/day the bridge saves
  hours of GPU time per day.
- **Separation of concerns.** The VLM does language-level reasoning
  ("what is going wrong in this photo?") and the detector does
  per-pixel localisation ("here are all the pallets"). Both share the
  same contract and the same model card.

Reference backbones used in this solution:

- **Grounding DINO** (`IDEA-Research/grounding-dino-tiny` or
  `grounding-dino-base`, Hugging Face hosted) — Swin + BERT
  text-conditioned DETR. Takes a free-form text prompt and returns
  grounded boxes with per-prompt scores.
- **OWLv2** (`google/owlv2-base-patch16-ensemble`, Hugging Face hosted)
  — CLIP-style text encoder + ViT detector, trained with
  self-training on image–text pairs. Optional image-query
  conditioning ("find more of THIS").

Output artifacts:

- `bridge/detector.py` — the common `OpenVocabDetector` interface and
  the Grounding DINO / OWLv2 implementations.
- `bridge/service.py` — the HTTP service with `POST /detect`.
- `bridge/contract.yaml` — the frozen request / response contract.
- `bridge/MODEL_CARD.md` — the governance artifact (both detectors'
  licences, HF revisions, SHA256, intended-use notes, red-team notes).
- `bridge/benchmarks.md` — the family-choice memo that defends the
  default detector pick.

---

## 2. Worked implementation

### 2.1 The request / response contract

Pin exactly, in `bridge/contract.yaml`:

```yaml
# bridge/contract.yaml
version: 1
default_backend: grounding_dino
backends:
  grounding_dino:
    model_id: IDEA-Research/grounding-dino-base
    revision: <pinned>
    sha256: <hex>
    licence: Apache-2.0
    score_space: sigmoid       # per-prompt per-token score
    default_box_threshold: 0.35
    default_text_threshold: 0.25
  owlv2:
    model_id: google/owlv2-base-patch16-ensemble
    revision: <pinned>
    sha256: <hex>
    licence: Apache-2.0
    score_space: sigmoid
    default_score_threshold: 0.30
request:
  image: bytes (PNG or JPEG), max 20 MB
  prompts: list[str], max 32 phrases per request
  thresholds: optional overrides per-backend
response:
  version: 1
  backend: str
  model_id: str
  revision: str
  image_size: [W, H]
  detections:
    - box_xyxy: [x1, y1, x2, y2]      # pixel space, float32
      label: str                      # one of `prompts`
      score: float                    # in [0, 1], sigmoid output
```

Design constraints baked in:

- **Boxes are in the *input* image's pixel space.** No normalisation,
  no letterbox leakage. Downstream consumers consume pixel-space
  rectangles and nothing else; the common "prediction is in the
  resized image's space" bug is fenced out at the service boundary.
- **Score is a sigmoid.** Both detectors emit sigmoid scores; the
  contract guarantees that `score` is in `[0, 1]` and that higher
  means more confident. Consumers can set a threshold once; which
  backend is behind the service does not change the semantics.
- **`label` is one of the request's `prompts`.** Not the detector's
  internal token id, not a mangled subword. If Grounding DINO
  returns a span inside a long prompt, the server maps it back to
  the originating phrase.

### 2.2 The common detector interface

```python
# bridge/detector.py
"""Open-vocabulary detector interface + Grounding DINO / OWLv2 implementations."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
    Owlv2Processor,
    Owlv2ForObjectDetection,
)


@dataclass(frozen=True)
class Detection:
    box_xyxy: tuple[float, float, float, float]
    label: str
    score: float


class OpenVocabDetector(ABC):
    @abstractmethod
    def detect(self, image: Image.Image, prompts: list[str], thresholds: dict | None) -> list[Detection]:
        ...


class GroundingDinoDetector(OpenVocabDetector):
    def __init__(self, model_id: str, revision: str, device: str = "cuda"):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.float16
        ).to(device).eval()

    @torch.inference_mode()
    def detect(self, image, prompts, thresholds=None):
        # Grounding DINO expects the text as a single lowercase, period-separated string.
        text = ". ".join(p.strip().lower() for p in prompts) + "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        box_th = (thresholds or {}).get("box", 0.35)
        text_th = (thresholds or {}).get("text", 0.25)
        results = self.processor.post_process_grounded_object_detection(
            out,
            inputs["input_ids"],
            box_threshold=box_th,
            text_threshold=text_th,
            target_sizes=[image.size[::-1]],  # (H, W)
        )[0]
        detections = []
        for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
            # Snap the free-form label back to the matching request prompt.
            canonical = _snap_label_to_prompt(label, prompts)
            if canonical is None:
                continue
            detections.append(Detection(tuple(box.tolist()), canonical, float(score)))
        return detections


class Owlv2Detector(OpenVocabDetector):
    def __init__(self, model_id: str, revision: str, device: str = "cuda"):
        self.device = device
        self.processor = Owlv2Processor.from_pretrained(model_id, revision=revision)
        self.model = Owlv2ForObjectDetection.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.float16
        ).to(device).eval()

    @torch.inference_mode()
    def detect(self, image, prompts, thresholds=None):
        inputs = self.processor(images=image, text=prompts, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        th = (thresholds or {}).get("score", 0.30)
        results = self.processor.post_process_object_detection(
            out,
            threshold=th,
            target_sizes=torch.tensor([image.size[::-1]]),  # (H, W)
        )[0]
        detections = []
        for box, score, label_idx in zip(results["boxes"], results["scores"], results["labels"]):
            detections.append(Detection(tuple(box.tolist()), prompts[int(label_idx)], float(score)))
        return detections


def _snap_label_to_prompt(span: str, prompts: list[str]) -> str | None:
    span_norm = span.strip().lower()
    for p in prompts:
        if span_norm in p.lower() or p.lower() in span_norm:
            return p
    return None
```

Why these choices:

- **Two implementations behind one interface.** Grounding DINO is the
  default (stronger on phrase-grounded queries with longer prompts);
  OWLv2 is the fallback (better on single-noun prompts at extreme
  resolution, and image-query conditioning is unique to OWL). The
  contract is identical, so a backend swap is config-only.
- **Label snap-back.** Grounding DINO returns the span of the prompt
  that triggered the box (e.g. "forklift") rather than a class id;
  snapping back to the request's prompt string keeps the contract
  stable and lets the VLM cite the phrase it asked about.
- **`target_sizes` returns pixel boxes.** HF post-processing already
  handles the rescale from the detector's resized space back to the
  input image. Doing it twice (common copy-paste bug) throws boxes
  off by a factor of ~1.6×.
- **fp16 inference.** Both detectors tolerate fp16 with no accuracy
  loss at the default thresholds; the latency win on A10 / L4-class
  GPUs is roughly 2×.

### 2.3 Family-choice memo (shortened; the full form matches [exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md))

Default is **Grounding DINO**; OWLv2 is the named fallback. Scored on
six axes against the alternative:

| Axis | What to compare | Why it matters |
|---|---|---|
| **Prompt format** | Free-form phrases vs single-noun classes | Grounding DINO supports multi-word phrases ("red forklift with arm raised"); OWLv2 is strongest on nouns. |
| **Score calibration** | Sigmoid outputs, published PR curves | Both expose sigmoid scores; calibration quality varies per domain and is measured per the eval harness pattern in [exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md). |
| **Latency at target** | ms/image at the deployment resolution | Grounding DINO-tiny is sub-100 ms on an A10 at 800×800; OWLv2-base is similar; both are ~10× faster than a 7B VLM. |
| **Image-query mode** | "Find more of THIS" conditioning | Only OWL / OWLv2 natively supports image-query mode; required if the product needs "find similar" from a human-drawn crop. |
| **Supply chain** | Licence, revision pinning, SHA256 | Both Apache-2.0, both on HF; pin per [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md)'s pattern. |
| **Operational maturity** | Known failure modes, community support, release cadence | Grounding DINO fails on very-small objects (< 1 % image area); OWLv2 fails on long compositional phrases. Both are documented. |

### 2.4 How the VLM calls the bridge

From the family-choice work in
[exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md),
the VLM runs the dialog; when a user asks "where is X in the image?",
the tool-use loop issues one bridge call:

```python
response = requests.post(
    BRIDGE_URL + "/detect",
    files={"image": open(path, "rb")},
    data={"prompts": json.dumps(["damaged component", "serial number plate"])},
    timeout=2.0,
).json()
```

The VLM then cites `response["detections"][k]["box_xyxy"]` and
`["score"]` in its own answer, or crops the image with that box and
re-asks itself a question grounded in the crop (a "retry-with-crop"
strategy that improves OCR on small plates).

### 2.5 Thresholding is domain work, not a constant

The `default_box_threshold` and `default_text_threshold` in
`contract.yaml` are sensible starting points from the HF defaults.
For each deployed domain, a short calibration run produces
per-domain thresholds that hit the product's target precision/recall.
That calibration is the same procedure as the pre-registered
thresholds in
[exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md):
pre-register, review, sign off, then run.

---

## 3. Validation steps

1. **Boxes are in input-image pixel space.** Unit test: send a 1600×900
   image, assert every returned `box_xyxy` has `0 ≤ x1 < x2 ≤ 1600`
   and `0 ≤ y1 < y2 ≤ 900`. Catches the "resized-space leakage" bug
   before it reaches a consumer.
2. **Label is one of the request's prompts.** Fuzz with 1000 random
   prompts; every returned `label` must be in the input list. Catches
   Grounding DINO span leakage.
3. **Score is in `[0, 1]`.** Trivial; a regression here almost always
   means a code path returned raw logits.
4. **Backend parity on a shared gold set.** For a small internal gold
   set (same one as
   [exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md)),
   run both backends and record per-class precision/recall at the
   contract thresholds. The family-choice memo cites those numbers;
   silent backend drift shows up here first.
5. **Latency SLO under load.** A short load test at the deployment
   batch size and resolution checks p50 and p99 against the SLO in
   the family-choice memo (§2.3 axis 3). Breaching p99 flips the
   fallback flag in the service config.
6. **Supply-chain evidence.** `MODEL_CARD.md` records model id,
   pinned revision, SHA256, licence, and intended-use notes for both
   backends; the same control as in
   [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md).
7. **Prompt-injection sanity.** The service treats `prompts` as data
   only; prompts never flow into shell commands, SQL, or into the
   VLM's system prompt. OWASP ML Top 10 and MITRE ATLAS LLM
   prompt-injection techniques apply; the test is that `prompts =
   ["forklift; DROP TABLE orders; --"]` returns a box labeled with
   the literal string (or no box), not a 500.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Contract completeness** — request / response versioned, box space + score space documented | fields missing | partial | all fields | all fields + version bump policy |
| **Pixel-space guarantee** — boxes are in input-image pixel space, unit-tested | not addressed | documented only | documented + unit test | documented + unit test + resize-roundtrip fuzz |
| **Label-snap** — returned `label` is one of request `prompts` | not enforced | mentioned | implemented | implemented + fuzz-tested |
| **Two backends behind one interface** — Grounding DINO + OWLv2 | one backend only | both backends, separate services | both behind one interface | both + per-backend parity table on gold set |
| **Thresholds as governance** — pre-registered per domain, ADR dated | hard-coded | YAML defaults | YAML + per-domain + ADR | YAML + per-domain + ADR + calibration run script |
| **Latency SLO** — measured under target load, fallback trigger named | not addressed | informal measurement | load test + SLO | load test + SLO + automatic fallback flag |
| **Governance** — NIST AI RMF Map/Measure/Manage, OWASP ML05 + prompt-injection crosswalk | not addressed | Map only | Map + Measure | Map + Measure + Manage + crosswalk + supply-chain pin + prompt-injection test |

---

## 5. Common mistakes

1. **Returning boxes in the resized model space.** The detector resizes
   internally; the HF post-processors already rescale when you pass
   `target_sizes`. Skipping `target_sizes` or applying an extra
   scale is the most common box-space bug.
2. **Letting Grounding DINO's returned span replace the request
   prompt.** Downstream code groups by `label`, and a drifting label
   string breaks grouping. Snap back to the request prompt.
3. **Treating one backend as a drop-in for the other.** The score
   distributions differ; a `score > 0.5` threshold calibrated on
   Grounding DINO is wrong on OWLv2 for the same precision target.
   Per-backend thresholds are mandatory.
4. **Co-serving two backends behind one route with runtime routing.**
   Latency jitter is the smaller problem; score-distribution
   switching is the bigger one. Pick one backend per process, as in
   [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md).
5. **Images posted larger than practical.** OWLv2 and Grounding DINO
   both have a practical upper bound on resolution before latency
   degrades. The 20 MB request cap and a server-side resize-with-
   recorded-aspect are the controls.
6. **Prompt injection through the `prompts` field.** The bridge
   receives arbitrary strings from the VLM-side tool loop. Treat
   `prompts` as data. OWASP ML Top 10 ML02 (Data Poisoning via
   Input) and ATLAS prompt-injection techniques both apply.
7. **No per-domain calibration.** Default thresholds work in
   benchmarks; products have precision targets. Calibrate per domain
   and freeze the thresholds in the deployed `contract.yaml`.
8. **Governance omission.** No model card, no SHA256, no licence
   crosswalk. The bridge is the first thing a penetration test
   finds because it accepts arbitrary text + arbitrary images;
   OWASP ML Top 10 (ML05 supply-chain, ML02 input) and MITRE ATLAS
   (prompt injection, model supply chain) are the minimum
   controls.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Map
  (operational context, intended use), Measure (per-backend parity on
  gold set, latency SLO), Manage (fallback trigger, per-domain
  thresholds).
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (Data Poisoning via Input) applies to the `prompts` field;
  ML05 (Model Supply Chain) applies to both detector weights.
- MITRE ATLAS. <https://atlas.mitre.org/>. Prompt-injection and
  model-supply-chain techniques; the input-validation + SHA256
  pinning are the controls.

Reference implementations and project documentation:

- Hugging Face Transformers Grounding DINO docs.
  <https://huggingface.co/docs/transformers/model_doc/grounding-dino>.
  Reference for the processor, the period-separated prompt format,
  and `post_process_grounded_object_detection`.
- Hugging Face Transformers OWLv2 docs.
  <https://huggingface.co/docs/transformers/model_doc/owlv2>.
  Reference for text- and image-query modes and the standard
  object-detection post-processing.
- IDEA-Research Grounding DINO repository.
  <https://github.com/IDEA-Research/GroundingDINO>. Upstream code,
  weights, and licence.
- Google OWL-ViT / OWLv2 release.
  <https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit>.
  Upstream code and checkpoints.

Foundational papers:

- Liu, S. *et al.* *Grounding DINO: Marrying DINO with Grounded
  Pre-Training for Open-Set Object Detection.* ECCV 2024.
- Minderer, M. *et al.* *Simple Open-Vocabulary Object Detection with
  Vision Transformers.* ECCV 2022 (OWL-ViT).
- Minderer, M. *et al.* *Scaling Open-Vocabulary Object Detection.*
  NeurIPS 2023 (OWLv2).
