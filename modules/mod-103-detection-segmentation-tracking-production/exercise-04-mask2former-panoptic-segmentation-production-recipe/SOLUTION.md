# Exercise 04 — Mask2Former Panoptic Segmentation Production Recipe

Module: `mod-103-detection-segmentation-tracking-production`
Type: implementation exercise (runnable config + evaluation + model card)

---

## 1. Solution overview

The deliverable is a **production recipe for panoptic segmentation using
Mask2Former**: a reference config that trains Mask2Former on a panoptic
dataset, evaluates PQ (panoptic quality), and writes a model card that
records the operational surface panoptic models always drag along —
stuff/thing partition, mask-head confidence calibration, and the mapping
back to downstream consumers.

Mask2Former (Cheng et al., CVPR 2022) is a single architecture that
performs semantic, instance, and panoptic segmentation through a unified
mask-classification formulation. The 2026 production path lives in two
places: the original Facebook Research `Mask2Former` codebase (on top of
Detectron2) and the 🤗 Transformers port
(`transformers.Mask2FormerForUniversalSegmentation`). Both are Apache-2.

Output artifacts:

- `configs/mask2former_R50_panoptic_coco.yaml` (Detectron2) *or*
  `train_panoptic.py` (🤗 Transformers) — one, not both.
- `evaluate_panoptic.py` — runs panoptic evaluation on COCO-panoptic val.
- `postprocess.py` — exports a per-image `{segments_info, panoptic_png}`
  tuple matching the COCO panoptic format.
- `model_card.md` — required deliverable (see §2.5).

---

## 2. Worked implementation

### 2.1 The panoptic contract (read this first)

A panoptic model emits **one** segmentation map per image where every pixel
belongs to exactly one segment, plus a `segments_info` list with the class
id, instance id, area, and the stuff-vs-thing flag for each segment. The
COCO panoptic format is the de-facto reference; the panoptic evaluation
metric is **PQ** = SQ × RQ, decomposed as segmentation quality (mean IoU of
matched segments) times recognition quality (F1 over matched segments).

The partition between **stuff** (amorphous: sky, road, wall) and **thing**
(countable instances: person, car) is a dataset property, not a model
property. The model learns it because the training labels distinguish them.
Check the dataset metadata before training and record the thing/stuff
split in `model_card.md`; downstream consumers (tracking in
[exercise-06](../exercise-06-bytetrack-and-oc-sort-multi-object-tracking/SOLUTION.md),
counting pipelines) depend on which class ids are things.

### 2.2 Reference config (Detectron2 path)

```yaml
# configs/mask2former_R50_panoptic_coco.yaml
# Adapted from the official Facebook Research Mask2Former recipe.
# Start from the published base config so the port inherits default queries,
# matcher, and loss weights — then override only what the production task
# needs.
_BASE_: "Base-COCO-PanopticSegmentation.yaml"

MODEL:
  META_ARCHITECTURE: "MaskFormer"
  BACKBONE:
    NAME: "build_resnet_backbone"
  RESNETS:
    DEPTH: 50
    STEM_TYPE: "basic"
    STRIDE_IN_1X1: false
    OUT_FEATURES: ["res2", "res3", "res4", "res5"]
  WEIGHTS: "detectron2://ImageNetPretrained/torchvision/R-50.pkl"
  MASK_FORMER:
    NUM_OBJECT_QUERIES: 100
    DEEP_SUPERVISION: true
    NO_OBJECT_WEIGHT: 0.1
    CLASS_WEIGHT: 2.0
    DICE_WEIGHT: 5.0
    MASK_WEIGHT: 5.0
    HIDDEN_DIM: 256
    NHEADS: 8
    DIM_FEEDFORWARD: 2048
    DEC_LAYERS: 10
    PRE_NORM: false
    ENFORCE_INPUT_PROJ: false
    SIZE_DIVISIBILITY: 32
    TRAIN_NUM_POINTS: 12544
    OVERSAMPLE_RATIO: 3.0
    IMPORTANCE_SAMPLE_RATIO: 0.75
  SEM_SEG_HEAD:
    IGNORE_VALUE: 255
    NUM_CLASSES: 133
  PANOPTIC_ON: true

DATASETS:
  TRAIN: ("coco_2017_train_panoptic_with_sem_seg",)
  TEST:  ("coco_2017_val_panoptic_with_sem_seg",)

SOLVER:
  IMS_PER_BATCH: 16
  BASE_LR: 0.0001
  MAX_ITER: 368_750         # 50 epochs at bs=16 on COCO-panoptic
  STEPS: (327_778, 355_092) # 0.89, 0.96 of max_iter
  WARMUP_ITERS: 10
  LR_SCHEDULER_NAME: "WarmupPolyLR"
  WEIGHT_DECAY: 0.05
  OPTIMIZER: "ADAMW"
  BACKBONE_MULTIPLIER: 0.1
  CLIP_GRADIENTS:
    ENABLED: true
    CLIP_TYPE: "full_model"
    CLIP_VALUE: 0.01

INPUT:
  MIN_SIZE_TRAIN: (640, 672, 704, 736, 768, 800)
  MIN_SIZE_TRAIN_SAMPLING: "choice"
  MAX_SIZE_TRAIN: 1333
  MIN_SIZE_TEST: 800
  MAX_SIZE_TEST: 1333
  CROP:
    ENABLED: true
    TYPE: "absolute"
    SIZE: (512, 1024)
  IMAGE_SIZE: 1024
  COLOR_AUG_SSD: true

TEST:
  EVAL_PERIOD: 5000
```

Launch:

```bash
python train_net.py \
    --config-file configs/mask2former_R50_panoptic_coco.yaml \
    --num-gpus 8 \
    SOLVER.AMP.ENABLED True
```

All values above come from the published Mask2Former reference recipe for
COCO panoptic on R50; do not invent new numbers for the first run. Changes
to loss weights or query count are second-iteration moves and must be
logged in the model card with their rationale.

### 2.3 🤗 Transformers path (alternative)

Use this path when downstream serving already uses `transformers` or when
you want the HF processor to handle the pre/post-processing contract.

```python
# train_panoptic.py (sketch — the HF `Mask2FormerImageProcessor` owns pre/post)
from datasets import load_dataset
from transformers import (
    Mask2FormerConfig,
    Mask2FormerForUniversalSegmentation,
    Mask2FormerImageProcessor,
    Trainer,
    TrainingArguments,
)

processor = Mask2FormerImageProcessor.from_pretrained(
    "facebook/mask2former-swin-small-coco-panoptic",
    do_resize=True, size={"shortest_edge": 800, "longest_edge": 1333},
    do_rescale=True, do_normalize=True,
)

model = Mask2FormerForUniversalSegmentation.from_pretrained(
    "facebook/mask2former-swin-small-coco-panoptic",
    ignore_mismatched_sizes=True,
    num_labels=processor.num_labels,  # keep COCO's 133-way label set
)

args = TrainingArguments(
    output_dir="runs/m2f_panoptic",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=1,
    num_train_epochs=50,
    learning_rate=1e-4,
    weight_decay=0.05,
    warmup_steps=10,
    lr_scheduler_type="polynomial",
    gradient_clipping=0.01,
    fp16=True,
    seed=0,
    save_strategy="epoch",
    evaluation_strategy="epoch",
    report_to="none",
)
```

Keep the processor settings *exactly* aligned with the config in §2.2 if
the comparison matters. Mismatched resize semantics are the most common
drift between frameworks.

### 2.4 Panoptic evaluation

The reference evaluator is `panopticapi`, which implements the PQ metric
defined by Kirillov et al. (CVPR 2019). Both Detectron2 and the 🤗 pipeline
expose panoptic prediction formats that feed it.

```python
# evaluate_panoptic.py (framework-agnostic driver)
from panopticapi.evaluation import pq_compute

pq = pq_compute(
    gt_json_file="data/coco/annotations/panoptic_val2017.json",
    pred_json_file="runs/m2f_panoptic/predictions/panoptic.json",
    gt_folder="data/coco/annotations/panoptic_val2017",
    pred_folder="runs/m2f_panoptic/predictions/panoptic",
)
print({
    "PQ":       pq["All"]["pq"],
    "SQ":       pq["All"]["sq"],
    "RQ":       pq["All"]["rq"],
    "PQ_things": pq["Things"]["pq"],
    "PQ_stuff":  pq["Stuff"]["pq"],
})
```

Record PQ, PQ_things, PQ_stuff, SQ, and RQ in the model card. Reporting
only the aggregate PQ hides the thing/stuff asymmetry that panoptic
regressions usually surface in.

### 2.5 Model card (required artifact)

The model card records what the run report in
[exercise-02](../exercise-02-yolo-v11-training-and-deployment-walkthrough/SOLUTION.md)
records for a detector, plus the panoptic-specific items:

1. Dataset manifest hash and split sizes **per class and per
   thing/stuff**. Imbalance dominates PQ, and PQ hides imbalance.
2. Query count (`NUM_OBJECT_QUERIES`) and the mapping back to maximum
   instance count per image. 100 queries is enough for COCO; a crowd
   detection task with >100 instances per frame must increase this.
3. Train/eval image-size contract (short side, max long side, pad size
   divisibility). Serve-time resizing drift is the dominant silent bug.
4. Thing vs. stuff class list. Named.
5. Post-processing threshold: `object_mask_threshold` and
   `overlap_mask_area_threshold` used in the merge step. Different
   thresholds move PQ by several points on the same model.
6. PQ / SQ / RQ / PQ_things / PQ_stuff on the public val split and on
   every safety slice.
7. Licensing attestation: Apache-2 for the codebase and for the
   facebook/mask2former-* checkpoints on HF; ImageNet / COCO dataset
   licenses on the training data.
8. Red-team surface: adversarial-patch susceptibility on the thing
   branch, label-flip surface on stuff pixels, prompt / query injection
   is **not** applicable (closed vocabulary).

---

## 3. Validation steps

A panoptic recipe passes review when all of these hold:

1. Training completes end-to-end from a clean checkout at the committed
   config. No manual intervention mid-run.
2. `panopticapi` PQ on COCO-panoptic val is within 1.0 PQ of the
   published reference entry for the same backbone and query count.
   A larger delta is a port bug, not a fine-tuning opportunity.
3. The predictions directory conforms to the COCO panoptic format. Run
   `panopticapi.combine_semantic_and_instance_predictions.combine_to_panoptic`
   as a cross-check if the output was synthesized from a semantic + instance
   head rather than written directly by Mask2Former's post-processor.
4. The model card contains all eight items from §2.5. Missing the
   thing/stuff split or the post-processing thresholds blocks ship.
5. A per-slice PQ report exists for every slice named in the safety case.
6. Serving pre-processing matches training pre-processing (normalization,
   short side, max long side, size divisibility). Any deviation is
   recorded in the model card.
7. Licensing attestation names Apache-2 for Mask2Former and records the
   checkpoint source (Facebook Research release or HF model hub).

---

## 4. Rubric

Scored out of 18. 13+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Panoptic contract** — thing/stuff partition, segment format, PQ decomposition named | missing | partial | complete | complete + mapped to downstream consumer |
| **Config pinning** — config derived from published recipe, overrides justified | ad-hoc | partial | complete | complete + every override has a one-line reason |
| **Evaluation discipline** — PQ, SQ, RQ, PQ_things, PQ_stuff reported | aggregate PQ only | decomposed | decomposed + per-class | decomposed + per-class + safety slices |
| **Post-processing audit** — thresholds named and defended | defaults copied | thresholds named | thresholds justified | thresholds justified + swept |
| **Pre/post parity** — training ↔ serving pre-processing explicit | ignored | one mentioned | both match | both match + processor hash recorded |
| **Governance** — licensing, dataset provenance, MITRE ATLAS surface | missing | partial | complete | complete + mapped to NIST AI RMF Measure + Manage |

---

## 5. Common mistakes

1. **Reporting aggregate PQ only.** PQ_things and PQ_stuff move
   independently; a regression in one can be hidden by a gain in the
   other. Always decompose.
2. **Reusing a semantic-segmentation preprocessing pipeline for
   panoptic.** Semantic heads accept arbitrary sizes; Mask2Former expects
   `SIZE_DIVISIBILITY=32` after padding. Mis-padded inputs produce
   silently degraded masks near the image boundary.
3. **Letting `NUM_OBJECT_QUERIES` cap the task.** 100 queries is a
   dataset-sized number. A crowd-counting task with 200 instances per
   frame will drop detections silently; bump the query count and
   re-train.
4. **Trusting post-processor defaults.** The `object_mask_threshold` and
   `overlap_mask_area_threshold` in the panoptic post-processor change PQ
   by several points. Record and defend the chosen values; do not accept
   the default without naming it.
5. **Swapping the thing/stuff partition without re-training.** Moving a
   class from stuff to thing (or vice versa) reshuffles the loss mix and
   the matcher. Treat the partition as a dataset change, not a config
   edit.
6. **Fine-tuning the published checkpoint on a tiny slice without a
   freeze policy.** Mask2Former's mask head overfits aggressively on
   small panoptic datasets. Freeze the backbone for the first N epochs or
   lower its LR (`BACKBONE_MULTIPLIER=0.1` is a reasonable default,
   as in §2.2).
7. **Ignoring the licensing surface.** Mask2Former is Apache-2; the
   backbones and the panoptic annotations ride on their own licenses.
   The model card must name both.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Measure and
  Manage apply to per-slice PQ reporting and operational thresholds.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>. Adversarial-patch and
  data-poisoning techniques apply.

Official project documentation:

- Facebook Research. *Mask2Former.*
  <https://github.com/facebookresearch/Mask2Former>. License: Apache-2.
- 🤗 Transformers Mask2Former.
  <https://huggingface.co/docs/transformers/model_doc/mask2former>.
  Checkpoint collection at
  <https://huggingface.co/models?other=mask2former>.
- panopticapi (official PQ implementation).
  <https://github.com/cocodataset/panopticapi>.
- COCO Panoptic dataset. <https://cocodataset.org/#panoptic-2020>.

Foundational papers:

- Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., Girdhar, R.
  *Masked-attention Mask Transformer for Universal Image Segmentation.*
  CVPR 2022 (arXiv:2112.01527).
- Kirillov, A., He, K., Girshick, R., Rother, C., Dollár, P.
  *Panoptic Segmentation.* CVPR 2019 (arXiv:1801.00868). Defines PQ.

Cross-references:

- [exercise-01](../exercise-01-detector-family-choice-drill/SOLUTION.md) —
  upstream family-choice drill (panoptic is a dense-prediction family).
- [exercise-03](../exercise-03-detectron2-mmdetection-cross-framework-port/SOLUTION.md)
  — Detectron2 training infrastructure that this recipe sits on top of.
- [exercise-05](../exercise-05-sam-and-sam2-promptable-segmentation-pipeline/SOLUTION.md)
  — promptable alternative for open-ended segmentation tasks.
