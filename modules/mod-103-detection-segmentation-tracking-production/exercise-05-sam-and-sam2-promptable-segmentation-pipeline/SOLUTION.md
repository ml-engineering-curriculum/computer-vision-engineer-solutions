# Exercise 05 — SAM and SAM 2 Promptable Segmentation Pipeline

Module: `mod-103-detection-segmentation-tracking-production`
Type: implementation exercise (runnable pipeline + evaluation harness + model card)

---

## 1. Solution overview

The deliverable is a **promptable segmentation pipeline** built around two
Segment Anything checkpoints: **SAM** (Kirillov et al., 2023) for still
images and **SAM 2** (Ravi et al., 2024) for images and video. The
pipeline takes an input image or video plus a prompt (point, box, or mask)
and returns one or more segmentation masks with confidence scores. The
exercise is not about reinventing the model — it is about assembling a
pipeline that treats the prompt as a first-class input, audits the mask
confidences, and feeds the result into the downstream counting / tracking
consumer.

Important framing: SAM and SAM 2 are **promptable**, not labelled. They do
not know what a "pallet" is. A production pipeline either pairs SAM with a
detector that emits boxes as prompts (see
[exercise-02](../exercise-02-yolo-v11-training-and-deployment-walkthrough/SOLUTION.md))
or with an open-vocabulary detector (see
[exercise-07](../exercise-07-open-vocab-detection-with-grounding-dino-owlvit/SOLUTION.md))
or with a human user who clicks a point. Choose one and name it.

> **Licensing gate.** SAM and SAM 2 are released by Meta under **Apache-2**
> for code; the SAM / SAM 2 weights are released under **Apache-2** per the
> official repositories. Verify the LICENSE in the specific repo + release
> tag you pull before ship; third-party ports (e.g. `segment-anything-hq`,
> `fastsam`) may ship under different licenses.

Output artifacts:

- `pipeline.py` — core runtime: load model, accept prompt(s), return masks.
- `evaluate_sam.py` — evaluates mask IoU on a labelled prompt-mask set.
- `video_track.py` — SAM 2 video-tracking driver on a short clip.
- `model_card.md` — required deliverable (see §2.5).

---

## 2. Worked implementation

### 2.1 SAM 1 vs. SAM 2 — when to pick which

| Dimension | SAM 1 | SAM 2 |
|---|---|---|
| Domain | Still images | Images and video |
| Encoder | ViT-H/L/B image encoder, image-only | Hiera image encoder + memory module for temporal context |
| Prompt types | Point, box, mask | Same, plus propagation across frames via memory |
| Checkpoint source | `facebookresearch/segment-anything` | `facebookresearch/sam2` |
| License | Apache-2 (code and weights) | Apache-2 (code and weights) |
| Typical use | Interactive labelling, box-to-mask refinement | Video object segmentation, frame-to-frame mask propagation |

For a still-image task (document parsing, ortho imagery, factory-floor
snapshots), SAM 1 is lighter and has a simpler runtime. For anything that
has to track an instance across frames (robotics, surveillance, sports),
SAM 2 is the right tool — its memory module does the work a separate
tracker would do in SAM 1 (though you can still pair SAM 1 with the
trackers from
[exercise-06](../exercise-06-bytetrack-and-oc-sort-multi-object-tracking/SOLUTION.md)).

### 2.2 Still-image pipeline (SAM 1)

```python
# pipeline.py (SAM 1 path)
"""Promptable segmentation for a single image using SAM 1.

Prompts: list of {type: 'point' | 'box', ...}. The pipeline returns one
mask per prompt by default; multi-mask output can be opted in.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from segment_anything import sam_model_registry, SamPredictor


@dataclass
class PointPrompt:
    xy: tuple[int, int]
    label: int = 1  # 1 = foreground, 0 = background


@dataclass
class BoxPrompt:
    xyxy: tuple[int, int, int, int]


def load_predictor(checkpoint: str, model_type: str = "vit_h",
                   device: str = "cuda") -> SamPredictor:
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    sam.to(device)
    return SamPredictor(sam)


def segment_image(predictor: SamPredictor, image_path: Path,
                  prompts: list[PointPrompt | BoxPrompt],
                  multimask_output: bool = False) -> list[dict]:
    image = np.array(Image.open(image_path).convert("RGB"))
    predictor.set_image(image)   # one expensive encoder pass per image

    results = []
    for prompt in prompts:
        kwargs = {"multimask_output": multimask_output}
        if isinstance(prompt, PointPrompt):
            kwargs["point_coords"] = np.array([prompt.xy], dtype=np.float32)
            kwargs["point_labels"] = np.array([prompt.label], dtype=np.int64)
        elif isinstance(prompt, BoxPrompt):
            kwargs["box"] = np.array(prompt.xyxy, dtype=np.float32)
        else:
            raise TypeError(f"unknown prompt type: {type(prompt)!r}")
        masks, scores, _ = predictor.predict(**kwargs)
        results.append({
            "prompt": prompt,
            "masks": masks,         # (N_mask, H, W) bool
            "scores": scores,       # (N_mask,) float32 — SAM's predicted IoU
        })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True,
                        help="path to sam_vit_h_4b8939.pth or similar")
    parser.add_argument("--model-type", default="vit_h")
    parser.add_argument("--box", type=int, nargs=4,
                        help="xyxy prompt; mutually exclusive with --point")
    parser.add_argument("--point", type=int, nargs=2)
    parser.add_argument("--multimask", action="store_true")
    args = parser.parse_args()

    assert (args.box is None) != (args.point is None), \
        "pass exactly one of --box or --point"

    predictor = load_predictor(args.checkpoint, args.model_type)
    prompts: list = [BoxPrompt(tuple(args.box))] if args.box else \
                    [PointPrompt(tuple(args.point))]
    results = segment_image(predictor, Path(args.image), prompts,
                            multimask_output=args.multimask)
    for r in results:
        print(f"prompt={r['prompt']} scores={r['scores'].tolist()} "
              f"masks={r['masks'].shape}")
```

Rules of thumb:

- `predictor.set_image(...)` runs the image encoder (the expensive step).
  Call it once per image and reuse the predictor for every prompt on that
  image. Serving pipelines that re-encode per prompt waste 90 %+ of the
  compute.
- `multimask_output=True` returns three mask hypotheses (small / medium /
  large). This is the right default for ambiguous point prompts; it is
  usually overkill for box prompts, where the first mask is near-final.
- `scores` is the model's *predicted IoU* of the mask against the (unknown)
  ground truth. It is not a confidence over the segmented class — it is a
  self-estimated quality. Treat it as a filter, not an identity.

### 2.3 Detector + SAM glue (closed-set production)

```python
# detector_to_sam.py
"""Use a closed-set detector's boxes as prompts for SAM 1.

This is the common production shape: the detector names the classes (and
owns the model card), SAM refines the masks.
"""
from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor
import numpy as np
from PIL import Image

det = YOLO("runs/pallet/yolo11m_v1/weights/best.pt")
sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth").cuda()
predictor = SamPredictor(sam)

def run(image_path: str):
    image = np.array(Image.open(image_path).convert("RGB"))
    predictor.set_image(image)
    boxes = det.predict(image_path, imgsz=1280, conf=0.25, iou=0.5, verbose=False)[0].boxes
    out = []
    for xyxy, cls, conf in zip(boxes.xyxy.cpu().numpy(),
                               boxes.cls.cpu().numpy(),
                               boxes.conf.cpu().numpy()):
        masks, scores, _ = predictor.predict(box=xyxy, multimask_output=False)
        out.append({"cls": int(cls), "det_conf": float(conf),
                    "mask": masks[0], "sam_iou": float(scores[0])})
    return out
```

The detector supplies the class label (closed set) and the SAM model
supplies the refined mask. Two confidence surfaces exist — the detector's
classification confidence and SAM's self-estimated IoU — and both belong in
the audit log.

### 2.4 SAM 2 video pipeline

```python
# video_track.py (SAM 2 path)
"""Propagate an initial prompt across a video clip with SAM 2."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sam2.build_sam import build_sam2_video_predictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video-dir", required=True,
                        help="directory of frames (JPG) as expected by SAM 2")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="sam2_hiera_l.yaml")
    parser.add_argument("--init-frame", type=int, default=0)
    parser.add_argument("--box", type=int, nargs=4, required=True,
                        help="xyxy prompt on the init frame")
    parser.add_argument("--obj-id", type=int, default=1)
    args = parser.parse_args()

    predictor = build_sam2_video_predictor(args.config, args.checkpoint, device="cuda")
    state = predictor.init_state(video_path=args.video_dir)

    predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=args.init_frame,
        obj_id=args.obj_id,
        box=np.array(args.box, dtype=np.float32),
    )

    segments: dict[int, dict[int, np.ndarray]] = {}
    for frame_idx, obj_ids, mask_logits in predictor.propagate_in_video(state):
        for oid, logits in zip(obj_ids, mask_logits):
            mask = (logits > 0.0).cpu().numpy()
            segments.setdefault(frame_idx, {})[int(oid)] = mask

    Path("runs/sam2_video_masks.npz")  # downstream serialization goes here
```

Rules of thumb for SAM 2 video:

- The video is passed as a directory of JPEG frames in strict `{frame_idx:06d}.jpg`
  order — follow the layout expected by `init_state`. Deviating silently
  shuffles the memory module and breaks propagation.
- Add additional prompts on later frames via `add_new_points_or_box` to
  correct drift. The memory module will propagate the correction forward
  and (optionally) backward.
- The output is logits per pixel; pick the thresholding convention
  (default `>0.0`) once and record it.

### 2.5 Evaluation

For still-image SAM, evaluate on a labelled prompt-mask pair set. The
canonical metric is per-mask IoU against ground-truth; aggregate by mean
IoU and by the fraction of masks above a target IoU (e.g. 0.75 and 0.9).

```python
# evaluate_sam.py (sketch)
import numpy as np

def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return 0.0 if union == 0 else inter / union

def evaluate(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray]):
    ious = [iou(p, g) for p, g in zip(pred_masks, gt_masks)]
    return {
        "mean_iou": float(np.mean(ious)),
        "iou@0.75": float(np.mean([x >= 0.75 for x in ious])),
        "iou@0.90": float(np.mean([x >= 0.90 for x in ious])),
    }
```

For SAM 2 video, the reference metrics are **J&F** (region-similarity J =
IoU and contour-accuracy F, averaged) on DAVIS and similar VOS benchmarks.
Use the official DAVIS evaluation code when reporting for publication; for
internal validation, mean IoU across all frames is an acceptable proxy if
documented.

### 2.6 Model card (required artifact)

1. Checkpoint URL and SHA-256 hash; license statement.
2. Prompt contract: which prompt types the pipeline accepts, how prompts
   are produced (user click, detector, grounding model), and how
   ambiguity is resolved.
3. Encoder-pass caching policy: one `set_image` per image.
4. Multimask policy: on / off per prompt type, and how the surviving mask
   is chosen (highest predicted IoU, or best match to an external signal).
5. Thresholding convention for SAM 2 logits.
6. Evaluation numbers: mean IoU, IoU@0.75, IoU@0.9, J&F for video.
7. Red-team surface: adversarial-mask attacks on the prompt encoder (MITRE
   ATLAS), prompt-injection via unvalidated user clicks, data-poisoning if
   the prompt source is a fine-tuned detector whose training set is not
   controlled.
8. Licensing attestation for weights and dependent datasets.

---

## 3. Validation steps

A pipeline passes review when all of these hold:

1. `pipeline.py` and `video_track.py` run from a clean checkout against the
   committed checkpoints. No manual edits during the run.
2. The encoder-pass caching rule in §2.2 is explicit in code — `set_image`
   is called once per image, and the predictor is reused for every prompt.
3. SAM scores and (for the detector-glue path) detector confidences are
   both recorded, labelled, and distinct in the output structure. A
   downstream consumer cannot confuse them.
4. For SAM 2, the prompt propagation is replayed on a held-out clip and
   drifts are either (a) corrected by additional prompts logged in the
   model card, or (b) accepted and named as a known limitation.
5. Licensing attestation names Apache-2 for SAM and SAM 2 and records the
   exact checkpoint source and hash.
6. Red-team surface is named in the model card.

---

## 4. Rubric

Scored out of 18. 13+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Prompt contract** — prompt types + source named | missing | one type | all types | all types + source policy (detector / human / open-vocab) |
| **Encoder caching** — one `set_image` per image, documented | re-encoded per prompt | partial | correct | correct + benchmarked wall-clock saving |
| **Multimask policy** — on/off, selection rule named | implicit | mentioned | justified | justified + per-prompt-type override |
| **Score discipline** — SAM IoU vs. detector conf distinguished | merged | one labelled | both labelled | both labelled + both logged for audit |
| **Video propagation** (SAM 2 path) — frame layout, init prompt, correction policy | not run | run only | run + correction | run + correction + J&F or mean-IoU reported |
| **Governance** — license, checkpoint hash, MITRE ATLAS surface | missing | one | two | three+ |

---

## 5. Common mistakes

1. **Re-encoding the image per prompt.** `set_image` is 10–100× more
   expensive than `predict`. Pipelines that call it inside a prompt loop
   waste almost all of their compute.
2. **Reading `scores` as a class confidence.** SAM's `scores` is a
   self-estimated mask IoU. It says nothing about "how pallet-like" the
   segment is. A production log must label the field or downstream
   consumers will misread it.
3. **Treating SAM as a classifier.** SAM has no class head. A pipeline
   that tries to "use SAM to detect pallets" is actually using the
   detector to detect pallets and SAM to refine the mask. Name the
   detector in the model card.
4. **Using an untrusted click as a prompt in a public system.** User
   clicks are external input and must be validated (bounds-checked,
   rate-limited, logged). An adversarial sequence of clicks is a known
   failure mode for interactive segmentation.
5. **Mixing SAM / SAM 2 repositories.** They are different codebases with
   different APIs. Pin the repo + commit + weights file and do not copy
   snippets across.
6. **Ignoring the memory-module reset in SAM 2.** If the video pipeline
   restarts on a new clip, call `predictor.reset_state(state)` or
   re-initialise. Carrying memory across unrelated clips produces
   spurious masks.
7. **Treating `vit_h` as the only option.** SAM ships `vit_b`, `vit_l`,
   `vit_h` with monotonically growing compute. Pick the smallest that
   meets the quality bar on the validation set; log the choice.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques for adversarial
  inputs and prompt injection apply to promptable models.

Official project documentation:

- Meta Research. *Segment Anything (SAM 1).*
  <https://github.com/facebookresearch/segment-anything>. License:
  Apache-2.
- Meta Research. *SAM 2: Segment Anything in Images and Videos.*
  <https://github.com/facebookresearch/sam2>. License: Apache-2. Project
  page: <https://ai.meta.com/sam2/>.
- 🤗 Transformers SAM.
  <https://huggingface.co/docs/transformers/model_doc/sam>.
- 🤗 Transformers SAM 2.
  <https://huggingface.co/docs/transformers/model_doc/sam2>.

Foundational papers:

- Kirillov, A., et al. *Segment Anything.* ICCV 2023 (arXiv:2304.02643).
- Ravi, N., et al. *SAM 2: Segment Anything in Images and Videos.* 2024
  (arXiv:2408.00714).

Cross-references:

- [exercise-02](../exercise-02-yolo-v11-training-and-deployment-walkthrough/SOLUTION.md)
  — closed-set detector whose boxes are the common prompt source.
- [exercise-06](../exercise-06-bytetrack-and-oc-sort-multi-object-tracking/SOLUTION.md)
  — SAM 1 pairs with an external tracker; SAM 2 subsumes some of this
  role via its memory module.
- [exercise-07](../exercise-07-open-vocab-detection-with-grounding-dino-owlvit/SOLUTION.md)
  — open-vocab detector as the prompt source for open-ended tasks.
