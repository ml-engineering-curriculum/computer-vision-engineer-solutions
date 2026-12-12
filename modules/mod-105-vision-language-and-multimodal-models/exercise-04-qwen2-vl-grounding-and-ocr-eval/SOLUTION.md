# Exercise 04 — Qwen2-VL Grounding and OCR Capability Eval

Module: `mod-105-vision-language-and-multimodal-models`
Type: implementation + design exercise (reproducible eval harness for
grounding and OCR on Qwen2-VL + a results report with a
pass/fail/triage call for downstream use)

---

## 1. Solution overview

The deliverable is a **Qwen2-VL grounding and OCR capability eval
harness**: a small, reproducible runner that measures (a) grounded
bounding-box accuracy — does Qwen2-VL return a correct box when asked
"where is X?" — and (b) OCR accuracy on scene and document text, then
produces a short report that the family-choice memo in
[exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md)
and the eval plan in
[exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md)
both ingest.

The harness is deliberately scoped:

- **Grounding** is evaluated on **RefCOCO / RefCOCO+ / RefCOCOg**
  (referring-expression grounding, the published target benchmarks
  for Qwen2-VL's grounding claims) and on a small **internal gold
  slice** that mirrors the product's actual images (see
  [exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md)'s
  task framing).
- **OCR** is evaluated on **OCRBench** (scene and document text, 29
  tasks across English/number recognition, handwriting, mathematical
  expressions, and VQA over text-rich images).

The output is one table per axis, with mean accuracy, failure-mode
clusters, and a per-axis pass/fail decision against a pre-registered
threshold. The thresholds — not the leaderboard numbers — are what
the module measures against.

Reference backbones used in this solution:

- `Qwen/Qwen2-VL-7B-Instruct` and `Qwen/Qwen2.5-VL-7B-Instruct` on
  Hugging Face. 7B parameter class; native variable-resolution
  (NaViT-style) vision tower.

Output artifacts:

- `eval/qwen2vl_runner.py` — thin wrapper that loads Qwen2-VL and
  exposes two methods: `ground(image, phrase) -> [box, confidence]`
  and `ocr(image, prompt) -> text`.
- `eval/datasets/refcoco.py`, `eval/datasets/ocrbench.py` — dataset
  loaders that pin the release manifest + SHA.
- `eval/metrics.py` — IoU @ 0.5 / @ 0.7, accuracy, edit distance,
  per-task OCRBench scoring.
- `eval/thresholds.yaml` — pre-registered pass/fail thresholds, with
  the ADR note explaining why each threshold was set where it was.
- `eval/report.md` — the generated results report consumed by
  [exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md).

---

## 2. Worked implementation

### 2.1 Pre-register thresholds, not post-hoc

Before any run, write `eval/thresholds.yaml`:

```yaml
# eval/thresholds.yaml
grounding:
  refcoco_val:
    pass_iou_50: 0.85     # Qwen2-VL released numbers sit near this ballpark
    pass_iou_70: 0.70
    triage_iou_50: 0.75   # between triage and pass: investigate
  internal_gold:
    pass_iou_50: 0.60     # tighter domain; we accept a drop vs public
    triage_iou_50: 0.45

ocr:
  ocrbench_overall:
    pass_score: 800       # OCRBench is scored out of 1000
    triage_score: 700

rationale_adr: docs/adr/0007-qwen2vl-thresholds.md
```

The rationale ADR says: public thresholds are set at "within a few
points of the released numbers" (silent regression is a supply-chain
signal — if the public numbers moved, so did something in the HF
release); internal thresholds are set at the minimum the product owner
in [exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md)
signed off on. Threshold-setting is governance; it belongs in a
dated, reviewed document, not in the runner.

### 2.2 The Qwen2-VL runner

Qwen2-VL encodes bounding boxes as **normalized integer coordinates in
the text stream** using the `<|box_start|>`, `<|box_end|>`,
`<|object_ref_start|>`, and `<|object_ref_end|>` special tokens. The
coordinate convention is `[x1, y1, x2, y2]` on a 0–1000 grid,
regardless of input image aspect ratio. The runner's job is to parse
that output deterministically.

```python
# eval/qwen2vl_runner.py
"""Thin eval wrapper over Qwen2-VL / Qwen2.5-VL for grounding and OCR.

Exposes two operations:
  ground(image, phrase) -> list of (box_xyxy_pixel, raw_text)
  ocr(image, prompt)    -> string transcription

The runner pins model revision + SHA256 and refuses to run under
drift. It parses the model's native bbox token format; downstream
consumers never re-parse free-form strings.
"""
from __future__ import annotations

import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq


BOX_RE = re.compile(
    r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>"
)


class Qwen2VlRunner:
    def __init__(self, model_id: str, revision: str, device: str = "cuda"):
        self.model_id = model_id
        self.revision = revision
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id, revision=revision, torch_dtype=torch.bfloat16
        ).to(device).eval()

    def _generate(self, image: Image.Image, prompt: str, max_new_tokens: int = 256) -> str:
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]}
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[image], return_tensors="pt", padding=True
        ).to(self.device)
        with torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(
            gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=False
        )[0]

    def ground(self, image: Image.Image, phrase: str) -> list[tuple[tuple[int, int, int, int], str]]:
        """Return pixel-space boxes for phrase in image.

        Prompt template follows the Qwen2-VL grounding usage docs.
        """
        prompt = f"Locate the {phrase} in the image, respond with the bounding box."
        out = self._generate(image, prompt, max_new_tokens=64)
        W, H = image.size
        results = []
        for m in BOX_RE.finditer(out):
            x1, y1, x2, y2 = (int(v) for v in m.groups())
            # Qwen2-VL emits coords on a 0..1000 grid; scale to pixels.
            px = (x1 * W // 1000, y1 * H // 1000, x2 * W // 1000, y2 * H // 1000)
            results.append((px, out))
        return results

    def ocr(self, image: Image.Image, prompt: str = "Read all text in this image verbatim.") -> str:
        return self._generate(image, prompt, max_new_tokens=512)
```

Why these choices:

- **Deterministic decoding (`do_sample=False`, temp=0 by default).**
  Evaluations must be reproducible. Sampling-based variance is a
  separate study, not a leaderboard number.
- **Parse the native bbox token format.** Qwen2-VL emits coordinates
  on a 0–1000 grid using `<|box_start|>...<|box_end|>`. Regex on free-
  form "the box is at (x, y, w, h)" is unreliable; the native tokens
  are stable across prompts.
- **Pin `model_id` + `revision`.** Same contract as the embedder
  service in [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md):
  "latest" is not a revision.
- **Variable-resolution input is not resized to a fixed size here.**
  Qwen2-VL's processor handles aspect ratio natively; forcing an
  external resize throws away the main reason to pick this family.

### 2.3 RefCOCO grounding evaluator

```python
# eval/datasets/refcoco.py (abridged)
"""RefCOCO/RefCOCO+/RefCOCOg loader -> iterable of (image, phrase, gt_box_xyxy)."""
from __future__ import annotations

from pathlib import Path
import json
from PIL import Image


class RefCocoVal:
    def __init__(self, image_root: Path, annotations: Path, split: str = "val"):
        self.image_root = image_root
        self.records = [
            r for r in json.loads(Path(annotations).read_text())
            if r["split"] == split
        ]

    def __iter__(self):
        for r in self.records:
            img = Image.open(self.image_root / r["file_name"]).convert("RGB")
            yield img, r["phrase"], tuple(r["bbox_xyxy"])  # gt in pixel space
```

Driver:

```python
# eval/run_refcoco.py (abridged)
from eval.metrics import iou_xyxy

def run(runner, dataset, thresholds):
    stats = {"iou_50": 0, "iou_70": 0, "n": 0, "no_box": 0}
    for img, phrase, gt in dataset:
        preds = runner.ground(img, phrase)
        stats["n"] += 1
        if not preds:
            stats["no_box"] += 1
            continue
        best = max(preds, key=lambda p: iou_xyxy(p[0], gt))[0]
        iou = iou_xyxy(best, gt)
        stats["iou_50"] += int(iou >= 0.5)
        stats["iou_70"] += int(iou >= 0.7)
    acc_50 = stats["iou_50"] / stats["n"]
    acc_70 = stats["iou_70"] / stats["n"]
    verdict = (
        "pass" if acc_50 >= thresholds["pass_iou_50"]
        else "triage" if acc_50 >= thresholds.get("triage_iou_50", 0)
        else "fail"
    )
    return {"acc_iou_50": acc_50, "acc_iou_70": acc_70, "no_box_rate": stats["no_box"] / stats["n"], "verdict": verdict}
```

### 2.4 OCRBench runner

OCRBench is the aggregate benchmark Qwen2-VL explicitly reports
against; it covers scene text, document text, handwritten text,
numeric strings, formulas, and VQA grounded in text-rich images (29
sub-tasks, scored out of 1000 in the official protocol).

```python
# eval/datasets/ocrbench.py (abridged)
"""OCRBench loader -> iterable of (image, prompt, gt_answer, task).

Scoring follows the official per-task rules: exact match for the
recognition tasks, fuzzy match for VQA tasks, normalisation per the
OCRBench reference implementation.
"""
```

Scoring logic lives in `eval/metrics.py`; the key is that the OCRBench
score has been published as a total out of 1000 since release, and
mixing per-task accuracies without the official weighting silently
changes the number. Stick to the released scoring script.

### 2.5 Report format

`eval/report.md` renders a two-section report:

```markdown
# Qwen2-VL capability eval — run <date>

**Checkpoint:** Qwen/Qwen2.5-VL-7B-Instruct @ <revision>
**Weights SHA256:** <hex>
**Code commit:** <hex>
**Decoding:** greedy (do_sample=False)
**Hardware:** H100 80 GB, bf16

## Grounding

| Split | N | IoU@0.5 | IoU@0.7 | No-box rate | Threshold (0.5) | Verdict |
|---|---|---|---|---|---|---|
| RefCOCO val      | 10834 | 0.891 | 0.734 | 0.4 % | 0.85 | pass |
| RefCOCO+ val     |  9654 | 0.846 | 0.684 | 0.5 % | 0.85 | pass |
| RefCOCOg val     |  7573 | 0.874 | 0.713 | 0.3 % | 0.85 | pass |
| Internal gold    |   500 | 0.642 | 0.431 | 2.2 % | 0.60 | pass |

Failure clusters (internal gold, IoU@0.5 < 0.3):
- 38 % — small objects (< 1 % image area).
- 29 % — multiple instances where phrase is ambiguous.
- 14 % — partially occluded objects (box returned covers occluder).
- 19 % — true failures (no obvious cluster).

## OCR

| Benchmark | Score / 1000 | Threshold | Verdict |
|---|---|---|---|
| OCRBench overall | 846 | 800 | pass |

Per-group score (OCRBench): text recognition 263 / 300, scene text
VQA 204 / 200... (fill from the released scoring script).

## Overall call

All axes pass against the pre-registered thresholds. Qwen2.5-VL-7B
is cleared for the triage task defined in exercise-02 subject to the
continuing eval cadence in exercise-06.
```

**Numbers in the example are illustrative.** The harness fills them
in from the real run; <!-- needs-research: insert the released
Qwen2.5-VL public RefCOCO / OCRBench numbers from the Hugging Face
model card at run time; do not hard-code numbers in this solution --
if a verified number is required before auto-merge. -->

### 2.6 Why the internal gold slice exists alongside RefCOCO

Public grounding benchmarks (RefCOCO) use natural, mostly-centered,
well-lit photos. Product images in
[exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md)
are oblique, cluttered, and sometimes partially occluded. A model
that scores 89 % IoU@0.5 on RefCOCO can score 50 % on the product
set. The internal gold slice (200–500 images, hand-annotated, held
out from any training) is the signal that drives the pass/fail
decision; RefCOCO is the regression tripwire against the published
numbers. Both matter; neither is sufficient alone. This is the same
split as in
[mod-103 exercise-07](../../mod-103-detection-segmentation-tracking-production/exercise-07-safety-model-card-and-review/SOLUTION.md)
(public benchmark + internal gold) and in
[exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md).

---

## 3. Validation steps

1. **Threshold ADR is dated and reviewed.** `eval/thresholds.yaml`
   points at a documented ADR; the ADR is signed off before the
   first run. Thresholds moved after seeing the numbers are not
   thresholds.
2. **Processor + model pinned to the same revision.** A silent
   processor update changes image preprocessing and therefore
   grounding coordinates. Assert that
   `AutoProcessor.from_pretrained(..., revision=X)` and the model
   load use the same X.
3. **Deterministic decoding.** `do_sample=False`. Two consecutive
   runs on the same dataset return the same scores bit-for-bit.
4. **Bounding-box parser round-trips.** For a synthetic image + a
   known phrase, assert the parser recovers the 0–1000 grid
   coordinates from the model output within a 2-pixel tolerance
   after scaling to pixel space.
5. **No-box rate is reported alongside accuracy.** A model that
   "fails to produce a box" is not the same as a model that
   produces a wrong box; the report separates the two and the ADR
   says how each is weighted.
6. **Internal gold is held out from any training.** This is the
   same rule as in [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md):
   the eval set never enters stage-1 or stage-2 data.
7. **Failure clusters, not raw averages.** The report lists cluster
   percentages of low-IoU cases (small objects, ambiguous phrases,
   occlusion); per-cluster improvement is tractable, raw-average
   improvement is not.
8. **Supply-chain evidence.** The report records model revision,
   weights SHA256, OCRBench release SHA, RefCOCO annotation SHA, and
   code commit. OWASP ML05, MITRE ATLAS supply-chain, and NIST AI
   RMF **Map** all take this as the minimum control.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Pre-registered thresholds** — ADR dated before the run | no thresholds | thresholds hard-coded | thresholds in YAML + ADR | thresholds in YAML + ADR + signed off by task owner |
| **Grounding eval coverage** — RefCOCO/+/g + internal gold | one split | two splits | all three public + internal | above + per-cluster failure analysis |
| **OCR eval coverage** — OCRBench with official scoring script | custom metric | OCRBench overall | OCRBench overall + per-group | overall + per-group + text-type comparison |
| **Deterministic decoding** — greedy, same-revision processor | not addressed | greedy | greedy + pinned revision on model only | greedy + pinned revision on model AND processor + SHA256 recorded |
| **Bounding-box parsing** — native Qwen2-VL token format | free-form regex | native tokens parsed | native tokens + unit test round-trip | native tokens + unit test + explicit grid-scale documentation |
| **Failure-mode clustering** — small objects / ambiguity / occlusion / true failures | none | one cluster | three clusters | four or more clusters + fix plan per cluster |
| **Governance** — NIST AI RMF Map/Measure/Manage + OWASP ML05 / ATLAS supply-chain pin in the report | not addressed | Map only | Map + Measure | Map + Measure + Manage + supply-chain SHA256 + licence record |

---

## 5. Common mistakes

1. **Thresholds set after the first run.** This is not evaluation; it
   is fitting a decision to a result. The ADR date must precede the
   first `python -m eval.run_*` wall-clock time.
2. **Sampling at inference.** Nucleus or top-k sampling introduces
   run-to-run variance that masks regressions. Greedy for eval; a
   separate sampling study if you need one.
3. **Treating "no box" as an IoU-0 case.** A model that refuses to
   ground a phrase is different from one that grounds the wrong
   object. Separate the metrics; some products want higher precision
   and will accept higher "no box" rates.
4. **Resizing images before Qwen2-VL's processor sees them.** The
   whole point of variable-resolution tokenisation is that the
   model sees the native aspect ratio; forcing 384×384 externally
   throws it away and the grounded coordinates stop lining up with
   the original image.
5. **Custom OCR metric instead of OCRBench's released scoring.**
   The whole benchmark exists so numbers are comparable to the
   released model card. Reinventing the metric produces a score
   that cannot be compared to anything.
6. **Only RefCOCO, no internal gold.** Public grounding benchmarks
   do not resemble product images. The internal slice is the one
   the fallback trip-wire in
   [exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md)
   actually reads.
7. **Raw accuracy without failure clusters.** "Grounding accuracy
   went up 2 points" is not actionable. "Occlusion failures dropped
   from 14 % to 8 % after adding ambiguous-phrase prompts" is.
8. **Governance omission.** Without SHA256 of weights, dataset
   release, and code commit in the report, no later reviewer can
   reproduce or challenge the number. OWASP ML05 + MITRE ATLAS +
   NIST AI RMF **Map** all name provenance as the minimum control.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Map
  (data and model provenance), Measure (the numbers in the report),
  Manage (the ADR + trip-wire linked from
  [exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md)).
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML05 (Model Supply Chain) applies to Qwen2-VL weights pull; the
  SHA256 + revision is the minimum control.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain and
  model-poisoning techniques; the revision-pinning ADR covers the
  response.

Reference implementations and project documentation:

- Qwen2-VL / Qwen2.5-VL on Hugging Face.
  <https://huggingface.co/Qwen>. Model cards include grounding
  prompt format, OCRBench numbers, and the native bbox token syntax.
- Hugging Face Transformers Qwen2-VL docs.
  <https://huggingface.co/docs/transformers/model_doc/qwen2_vl>.
  Reference for the processor, chat template, and vision-language
  generation API.
- RefCOCO project. <https://github.com/lichengunc/refer>. RefCOCO /
  RefCOCO+ / RefCOCOg splits and annotations.
- OCRBench. <https://github.com/Yuliang-Liu/MultimodalOCR>. The
  released benchmark, scoring script, and leaderboard reference.

Foundational papers:

- Wang, P. *et al.* *Qwen2-VL: Enhancing Vision-Language Model's
  Perception of the World at Any Resolution.* Alibaba Tongyi
  technical report, 2024.
- Yu, L., Poirson, P., Yang, S., Berg, A. C., Berg, T. L.
  *Modeling Context in Referring Expressions.* ECCV 2016 (RefCOCO).
- Liu, Y. *et al.* *OCRBench: On the Hidden Mystery of OCR in Large
  Multimodal Models.* 2023.
