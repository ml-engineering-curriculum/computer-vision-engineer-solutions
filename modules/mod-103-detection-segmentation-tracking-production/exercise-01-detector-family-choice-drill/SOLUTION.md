# Exercise 01 — Detector Family Choice Drill

Module: `mod-103-detection-segmentation-tracking-production`
Type: design exercise (written artifact + short rationale, no training required)

---

## 1. Solution overview

The deliverable is a **detector-family memo**: for a given perception task,
pick one of the four 2026-production detector families — **anchor-free single-stage
(YOLO / RT-DETR-style realtime)**, **anchor-based two-stage (Faster R-CNN /
Mask R-CNN)**, **set-prediction transformer (DETR / Deformable DETR / DINO)**, or
**open-vocabulary (Grounding DINO / OWL-ViT / OWLv2)** — and justify the call
against six concrete axes. As in
[mod-102 exercise-01](../../mod-102-deep-cv-architectures-and-pretraining/exercise-01-cnn-vs-vit-backbone-choice-drill/SOLUTION.md),
the drill is not about declaring one family globally best — all four ship in
production in 2026 — but about making the trade-off **legible**.

The output is a one-page memo that:

1. Names the task, inputs, outputs, and the deployment envelope (device,
   latency, batch, throughput target, class count, open-set behavior).
2. Picks a detector family and a specific first-choice reference
   implementation.
3. Scores the choice on six axes (see §2.2) against at least one losing
   family.
4. States the fallback head, the segmentation / tracking downstream path,
   and the "would-change-my-mind" signal.

The family choice is upstream of the training walkthrough in
[exercise-02](../exercise-02-yolo-v11-training-and-deployment-walkthrough/SOLUTION.md)
and the cross-framework port in
[exercise-03](../exercise-03-detectron2-mmdetection-cross-framework-port/SOLUTION.md).

---

## 2. Worked implementation

### 2.1 Problem framing (example)

To make the drill concrete, the memo targets this task:

> **Task:** warehouse-aisle forklift and pedestrian detection. 8 fixed PoE
> cameras per aisle, 1920×1080 at 10 FPS. Class set at ship: `{person,
> forklift, pallet, cone}` (4 fixed classes). Latency budget 60 ms per frame
> on a single NVIDIA A10 shared across 16 cameras. Training set is ~80k
> labeled frames from 11 sites. Strict requirement: **safety-critical
> missed-detection rate on `person` < 0.5 % at a target FP rate on a hold-out
> night-shift slice.** No on-device constraint — inference runs on an edge
> server.

Candidates kept on the short list after reading §2.2:

- **Anchor-free single-stage:** YOLOv11-m (Ultralytics).
- **Anchor-based two-stage:** Faster R-CNN R50-FPN (Detectron2 reference).
- **Set-prediction transformer:** DINO-DETR with Swin-T backbone (MMDetection).
- **Open-vocabulary:** Grounding DINO (held out of the short list for the
  closed-set task, named as the fallback for the next scope expansion).

The memo recommends **YOLOv11-m** as the first-choice detector, with Faster
R-CNN R50-FPN as the fallback and Grounding DINO on the roadmap for the
scope expansion to >10 classes.

### 2.2 The six axes

Score each candidate 1–5 on each axis. Write one sentence of evidence per
cell. Totals are tie-breakers, not decisions.

| Axis | What to compare | Why it matters |
|---|---|---|
| **Task shape** | Closed vs. open vocabulary, number of classes, class imbalance, box density, need for masks, need for tracking continuity. | A closed 4-class task is a different design than a 1000-class product-catalog detector; a dense-crowd task punishes NMS-based heads. |
| **Compute envelope** | Measured latency, batch, memory, and throughput on the target device at the chosen resolution. Published FPS curves rarely match. | Family latency ordering holds in general, but **measured** numbers on your device + framework + input size decide. |
| **Data regime** | Labeled frames, slice balance, label noise, long-tail. Need for pseudo-labeling / self-training / open-vocab prompting. | Two-stage detectors are more sample-efficient per class; DETR variants benefit from more data and longer schedules; open-vocab variants replace labels with text prompts. |
| **Ecosystem fit** | Available reference configs, training recipes, pretrained weights, export paths (ONNX, TensorRT), head reuse for segmentation and tracking. | A family without a clean export path is a research project. Detectron2, MMDetection, Ultralytics, and 🤗 Transformers cover the four families unevenly. |
| **Operational surface** | Post-processing (NMS, matcher thresholds), calibration, confidence semantics, deterministic replay, licensing of weights and code. | Safety-critical missed-detection targets live or die on confidence calibration; NMS is a configuration surface, not a free primitive. |
| **Governance / supply-chain** | Weight provenance, data licensing, red-team surface (adversarial patch, label-flip, prompt injection for open-vocab), auditability. | Pretrained detector weights are a supply-chain surface (OWASP ML Top 10, MITRE ATLAS techniques around model supply chain and evasion at inference). The memo must flag this even if mitigation lives elsewhere. |

### 2.3 Family cheatsheet (keep in the memo appendix)

- **Anchor-free single-stage (YOLOv8/v10/v11, YOLOX, RT-DETR).** Dense-head
  predictors with modern decoupled classification / regression branches.
  Fastest family at inference on GPU and edge accelerators. Weakest on
  overlapping instances compared to two-stage heads. Ultralytics YOLOv11 is
  the 2026 reference; RT-DETR variants ship under the same Ultralytics API
  and under PaddlePaddle. Licensing: **Ultralytics YOLO is AGPL-3.0** —
  commercial use without AGPL compliance requires an Enterprise license;
  this is the single most common governance miss on this family.
- **Anchor-based two-stage (Faster R-CNN, Mask R-CNN, Cascade R-CNN).** RPN
  plus RoIAlign plus per-RoI head. Best per-class sample efficiency, strongest
  for mask prediction out of the box, highest wall-clock cost. Detectron2
  is the reference implementation. Apache-2 license.
- **Set-prediction transformer (DETR, Deformable DETR, DINO-DETR, Co-DETR,
  RT-DETR).** Hungarian-matched queries, no NMS. Strongest accuracy in the
  high-data regime; longer training schedules; no anchor hyperparameters.
  MMDetection and 🤗 Transformers both ship reference DETR variants.
- **Open-vocabulary (Grounding DINO, OWL-ViT, OWLv2, Grounding DINO 1.5).**
  Text-conditioned detection. Replaces class list with prompts. Zero-shot or
  few-shot per class. Weaker than specialised closed-set detectors at any
  fixed class list, but the only reasonable choice when the class list is
  not known at training time or is very large. Covered in detail in
  [exercise-07](../exercise-07-open-vocab-detection-with-grounding-dino-owlvit/SOLUTION.md).

### 2.4 The scoring (illustrative, filled)

| Axis | YOLOv11-m | Faster R-CNN R50-FPN | DINO-DETR Swin-T |
|---|---|---|---|
| Task shape (4 closed classes, dense but not crowded, no masks) | 5 — matches task | 4 — overkill for 4 classes | 3 — long training for marginal gain at 4 classes |
| Compute envelope (60 ms on A10, 1080p) | 5 — fits with headroom | 3 — fits only at reduced resolution | 3 — fits with Swin-T, tight |
| Data regime (80k labels, 11 sites, night-shift slice) | 4 — strong at this scale | 5 — most sample-efficient per class | 3 — benefits from more data and longer schedule |
| Ecosystem fit (export, tracking reuse) | 5 — Ultralytics export + ByteTrack/BoT-SORT hooks | 4 — Detectron2 exports, custom tracking wiring | 3 — MMDet reference, export path less mature |
| Operational surface (calibration, NMS, confidence) | 4 — NMS tunable, Platt / temperature-scaling post-hoc | 4 — mature NMS and score calibration tooling | 5 — no NMS, confidences from matched queries are well-posed |
| Governance / supply-chain | **3** — **AGPL-3.0 license requires compliance** or Enterprise key | 5 — Apache-2, mature model card | 4 — Apache-2 core, backbone licensing varies |
| **Total** | **26** | **25** | **21** |

Numbers above are illustrative — the point of the drill is for the candidate
to produce numbers backed by actual measurements on the target device and
actual license checks, not to match this table.

### 2.5 The recommendation (one paragraph)

> Recommend **YOLOv11-m** as the first-choice detector. It wins on measured
> A10 latency at 1080p with headroom for 16 camera streams, on ecosystem
> fit for the downstream tracker in
> [exercise-06](../exercise-06-bytetrack-and-oc-sort-multi-object-tracking/SOLUTION.md),
> and on export path to TensorRT. **Governance caveat:** Ultralytics YOLO is
> AGPL-3.0; the org must either comply (publish derivative code) or purchase
> an Enterprise license before ship. Fallback is **Faster R-CNN R50-FPN
> (Detectron2, Apache-2)**, selected if (a) AGPL compliance or Enterprise
> procurement is blocked, or (b) the night-shift `person` missed-detection
> target is not met after one round of hard-negative mining. Keep **DINO-DETR
> Swin-T** as a research baseline for the scope expansion past 20 classes;
> keep **Grounding DINO** on the roadmap for the long-tail / zero-shot
> extension, cross-referenced to
> [exercise-07](../exercise-07-open-vocab-detection-with-grounding-dino-owlvit/SOLUTION.md).
> **Would change my mind if:** the AGPL path is blocked, the night-shift
> person-recall gap vs. Faster R-CNN exceeds 1.5 % at a fixed FP budget, or
> the class list grows past 20 before the next iteration.

---

## 3. Validation steps

A memo passes review when all of these hold:

1. **Task envelope is quantitative, not adjectival.** Resolution, FPS,
   latency, batch size, class count, open-vocab requirement, and safety
   threshold are explicit numbers. "Fast" and "accurate" are not acceptable.
2. **At least two families are compared, not just the winner.** The memo
   shows the losing scores, not just the chosen score. A memo that mentions
   only the winner is an opinion, not a trade-off.
3. **At least one axis is backed by a measured number from the target
   device.** Paper FPS is evidence; a measured millisecond number on the
   deployment device is decisive. If no measurement is available yet, say so
   explicitly and name the measurement task as follow-up — do not fabricate.
4. **Licensing is checked per candidate.** Each candidate weight has its
   license named and its commercial-use status recorded. The AGPL-3.0 status
   of Ultralytics YOLO must appear by name in any memo that recommends it;
   this is a governance surface under NIST AI RMF **Govern**.
5. **The fallback is named.** "No fallback" is not a plan. The memo names
   a second-choice family and the specific operational signal that would
   flip the choice.
6. **Change-of-mind trigger.** One sentence that would void the
   recommendation, operational (not aspirational): a measured recall gap,
   an org-wide standard, a license block, a red-team finding.
7. **Downstream path is named.** The memo references the segmentation head
   choice (if any), the tracking family (ByteTrack / OC-SORT / BoT-SORT),
   and the export path.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Task envelope precision** — resolution, FPS, latency, batch, class count, open-set flag named | missing | some axes | all axes | all axes + tolerance ranges and safety threshold |
| **Family coverage** — ≥ 2 compared, ideally 3 across anchor-free / two-stage / DETR | one family | two families | two families with scored table | three+ families with scored table and tie-breaker rationale |
| **Measurement discipline** — target-device latency is measured | paper FPS only | mixed | target-device latency for the winner | measured for all short-listed candidates |
| **Data-regime reasoning** — ties label count + slice to family choice | ignored | mentioned | tied to published finding | tied + names the slice where the loser would overtake the winner |
| **Licensing / governance trace** — checkpoint license named per candidate, AGPL flagged if YOLO is in the short list | missing | one named | all named | all named + mapped to NIST AI RMF Govern and OWASP ML Top 10 supply-chain risk |
| **Fallback and change-of-mind** | neither | fallback only | both, vague | both, with operational trigger |
| **Downstream link** — references training walkthrough, port, tracking, and open-vocab extension | none | one | two | three+, each with a concrete dependency |

---

## 5. Common mistakes

1. **Choosing by COCO AP.** COCO AP at 640 is a screen, not a decision. On
   4 classes at 1080p on an A10, a 2-point COCO AP delta is almost never
   worth doubling training time.
2. **Picking YOLO without checking the license.** Ultralytics YOLOv8 / v11
   ship under **AGPL-3.0**; commercial use without AGPL compliance requires
   an Enterprise license. The memo must flag this by name and name the path
   taken (comply or procure). Picking YOLO and silently shipping proprietary
   code built on it is the single most common governance failure on this
   family.
3. **Picking DETR variants "because they are modern".** DETR-family models
   need longer schedules and more data to beat an anchor-based head at low
   class counts. For a 4-class closed-set task with 80k labels, a DETR-family
   model is a research choice, not a default.
4. **Ignoring NMS as a configuration surface.** NMS thresholds are
   per-class, affect tail behavior, and move the operating point of the
   safety-critical class. A memo that treats NMS as a "set once and forget"
   primitive will fail the safety bar on the night-shift slice.
5. **Picking an open-vocabulary detector for a closed-set task.** Grounding
   DINO / OWLv2 are the right tool when the class list is not known at
   training time or when there are hundreds of classes. On 4 fixed classes
   they underperform a specialised detector at the same compute and add
   prompt-injection surface (MITRE ATLAS).
6. **Treating the choice as independent of the tracker.** ByteTrack,
   OC-SORT, and BoT-SORT consume per-frame detections and benefit from
   stable confidences and consistent box regression. A detector that swaps
   NMS thresholds per batch will destabilise the tracker. The memo must
   name the tracker family it is handing off to — see
   [exercise-06](../exercise-06-bytetrack-and-oc-sort-multi-object-tracking/SOLUTION.md).
7. **Omitting MITRE ATLAS / OWASP ML surface.** Pretrained detector weights
   are a supply-chain surface. Adversarial-patch evasion at inference is a
   known MITRE ATLAS technique. Open-vocabulary detectors add prompt
   injection surface. The memo must flag this even if mitigation lives
   elsewhere.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023. <https://www.nist.gov/itl/ai-risk-management-framework>.
  The Govern function covers checkpoint licensing and supply-chain decisions
  made in this memo.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Pretrained-weight supply chain and transfer-learning risks are explicit
  categories.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering model supply
  chain compromise, evasion at inference (adversarial patches on detectors),
  and prompt injection (for open-vocab detectors) apply to this choice.

Reference implementations and project documentation:

- Ultralytics YOLO (YOLOv8 / v11 / v12). <https://github.com/ultralytics/ultralytics>.
  License: AGPL-3.0; Enterprise license available from Ultralytics. See the
  Ultralytics Docs for model families and export paths:
  <https://docs.ultralytics.com/>.
- Detectron2. <https://github.com/facebookresearch/detectron2>. Facebook AI
  Research reference implementation for Faster R-CNN, Mask R-CNN, Cascade
  R-CNN, Panoptic FPN. License: Apache-2.
- MMDetection. <https://github.com/open-mmlab/mmdetection>. OpenMMLab
  detection toolbox with reference configs for Faster R-CNN, Cascade R-CNN,
  DETR, Deformable DETR, DINO, Co-DETR, Grounding DINO. License: Apache-2.
- 🤗 Transformers detection models.
  <https://huggingface.co/docs/transformers/model_doc/detr> and
  <https://huggingface.co/docs/transformers/model_doc/owlv2>. DETR,
  Deformable DETR, OWL-ViT, OWLv2, Grounding DINO reference weights and
  processor APIs.

Foundational papers (for the cheatsheet):

- Ren, S., He, K., Girshick, R., Sun, J. *Faster R-CNN: Towards Real-Time
  Object Detection with Region Proposal Networks.* NeurIPS 2015
  (arXiv:1506.01497).
- Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., Zagoruyko, S.
  *End-to-End Object Detection with Transformers.* ECCV 2020
  (arXiv:2005.12872).
- Zhang, H., et al. *DINO: DETR with Improved DeNoising Anchor Boxes for
  End-to-End Object Detection.* ICLR 2023 (arXiv:2203.03605).
- Liu, S., et al. *Grounding DINO: Marrying DINO with Grounded Pre-Training
  for Open-Set Object Detection.* ECCV 2024 (arXiv:2303.05499).
