# Exercise 01 — Author a CV Evaluation Plan Spanning mAP, HOTA, FID, and MMMU

Module: `mod-108-cv-evaluation-robustness-and-safety`
Type: design exercise (evaluation-plan document + metric contract +
grading rubric)

---

## 1. Solution overview

The deliverable is a **production evaluation plan** that names the
metrics, datasets, aggregation rules, and release gates used by every
other exercise in this module. A CV system in production is rarely a
single model; it is a pipeline of components with *different*
measurement regimes:

- a **detection / segmentation** stage (precision and recall against
  a class-balanced ground truth),
- a **tracking** stage (identity preservation over time),
- a **generative** stage when the system emits images or augments
  training data (perceptual quality + distributional fidelity),
- and a **multimodal** stage when a vision-language model gates or
  narrates the output (knowledge- and reasoning-benchmarked
  performance).

Each stage has a canonical, peer-reviewed metric that the
community-and-regulator ecosystem actually reports against — mAP for
detection, HOTA for multi-object tracking, FID for generative
quality, MMMU for multimodal reasoning. The exercise forces the
reader to pick one concrete system, map each stage to its metric,
define aggregation and gating rules, and write the plan in a form
the model-card author in
[exercise-06](../exercise-06-cv-model-card-and-dataset-card-template/SOLUTION.md)
can cite verbatim.

Design claims the plan commits to:

1. **One metric owns one decision.** Every release-gate threshold
   points at exactly one metric at one operating point. A gate that
   averages mAP and FID is not a gate.
2. **Stage metrics do not compose.** You cannot add mAP and HOTA.
   The plan reports per-stage dashboards and a cross-stage *policy*,
   not a single number.
3. **Every metric has a worst-case slice.** Headline numbers are
   accompanied by the worst-performing demographic, lighting, or
   corruption slice. This is what the robustness exercises in
   [exercise-02](../exercise-02-imagenet-c-corruption-robustness-sweep/SOLUTION.md),
   [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md),
   [exercise-04](../exercise-04-wilds-distribution-shift-walkthrough/SOLUTION.md),
   and
   [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md)
   produce.
4. **Confidence intervals, not point estimates.** Any metric below
   its gate on a single run with no CI is treated as a non-result.

Output artifacts (all markdown, in-repo):

- `eval_plan.md` — the evaluation plan itself (system in scope,
  metrics per stage, datasets, gates, review cadence).
- `metric_contract.yaml` — a machine-readable contract that CI reads
  to decide whether a model build passes the gates.
- `gate_memo.md` — the one-page summary that accompanies a release
  candidate, filled against the contract.

---

## 2. Worked implementation

### 2.1 System in scope

The running example is a multi-stage CV pipeline that the other
exercises in this module extend:

> **System.** An indoor service-robot perception + narration pipeline.
> **Stage 1 (Detection + Segmentation).** 14-class 2D detection and
> 6-class semantic segmentation from a monocular camera at 10 Hz.
> **Stage 2 (Tracking).** Online multi-object tracking of the 14
> detection classes across frames; identities persist for the
> duration of each sortie.
> **Stage 3 (Generative augmentation).** Diffusion-based synthetic
> data used to pre-train the Stage-1 backbone; synthetic frames are
> never shown to the deployed model at inference.
> **Stage 4 (Multimodal narration).** A VLM answers natural-language
> questions from a remote operator ("is there anyone in the kitchen?")
> conditioned on the Stage-1 frame.

All metric choices below flow from this scope. A different system
(a photo-editing app, a self-driving stack, a medical pipeline) would
replace Stage 1–4 and reuse the same plan skeleton.

### 2.2 Metric per stage

Each metric is paired with its canonical reference and the specific
aggregation this plan uses. The references are listed in Section 6.

#### Stage 1 — Detection + Segmentation: **mAP** (plus mIoU for masks)

- **What the metric measures.** mAP averages the area under the
  precision–recall curve across classes, after matching predictions
  to ground truth by IoU. mIoU measures per-pixel class agreement
  for semantic segmentation.
- **Definition anchored in a public spec.** The COCO definition —
  mAP averaged over IoU thresholds from 0.50 to 0.95 in steps of
  0.05 — is the one this plan uses.
- **Primary number.** `mAP@[0.50:0.95]` on the frozen eval split.
- **Secondary numbers.** `mAP@0.50` (looser localization), `mAR` at
  100 detections per image, and per-class AP for the 14 classes.
- **Worst-slice number.** `min` over per-class AP, and per-lighting
  AP (`day`, `night`, `mixed`) from the dataset-card attributes.
- **Why not F1?** F1 fixes an operating point; mAP evaluates the
  curve. A gated system is tuned post-hoc at a chosen point, but the
  PR curve is the research artefact.

#### Stage 2 — Tracking: **HOTA**

- **What the metric measures.** HOTA (Higher Order Tracking
  Accuracy) decomposes into detection accuracy (DetA) and
  association accuracy (AssA), then combines them as a geometric
  mean. This is the metric MOTChallenge adopted as its primary
  tracking number.
- **Primary number.** `HOTA` on the frozen tracking eval split.
- **Secondary numbers.** `DetA`, `AssA`, `IDF1`, `MOTA` — kept as
  secondary because they fail in known ways (MOTA is dominated by
  detection, IDF1 is dominated by identity switches; HOTA balances
  the two).
- **Worst-slice number.** `HOTA` on crowded scenes (>5 simultaneous
  tracks), where association failures spike.
- **Why HOTA over MOTA.** MOTA under-weights identity switches
  relative to detection errors. For a robot that must remember which
  person asked a question, an identity switch is a product-level bug,
  not a measurement noise term.

#### Stage 3 — Generative augmentation: **FID**

- **What the metric measures.** FID (Fréchet Inception Distance)
  computes the Fréchet distance between the Inception-v3 feature
  distribution of generated images and that of a reference set.
  Lower is better; the metric is sensitive to both quality and
  diversity collapse.
- **Primary number.** `FID` of the diffusion sampler's output
  against the production image corpus from
  [mod-107](../../mod-107-cv-data-engineering-and-synthetic-data/exercise-05-dvc-and-fiftyone-dataset-version-and-analysis/SOLUTION.md),
  measured on 10,000 samples.
- **Secondary numbers.** `KID` (unbiased), `CLIP-FID` (backbone that
  is less ImageNet-biased), precision/recall of the generated
  distribution.
- **Worst-slice number.** FID computed per lighting condition. A
  diffusion model that collapses on `night` frames can still show a
  healthy aggregate FID.
- **Why not pixel-level quality metrics.** PSNR and SSIM measure
  reconstruction, not distributional fidelity. Diffusion outputs are
  samples, not reconstructions, so distributional metrics are the
  right instrument.
- **Caveat the plan commits to.** FID is known to be sensitive to
  sample count, image resolution, and the Inception checkpoint
  used. The contract pins all three.

#### Stage 4 — Multimodal narration: **MMMU**

- **What the metric measures.** MMMU (Massive Multi-discipline
  Multimodal Understanding) is a benchmark of ~11K questions across
  30 subjects, requiring expert-level reasoning over image + text.
  Accuracy is reported overall and per discipline.
- **Primary number.** `MMMU-val` accuracy on the public validation
  split, reported with 95% CIs via bootstrap.
- **Secondary numbers.** Per-discipline accuracy; `MMMU-Pro` scores
  when the harder variant is relevant.
- **Worst-slice number.** `min` over the 30 disciplines, and
  performance on the subset of questions that require counting or
  reading embedded text (known VLM failure modes).
- **Why MMMU over VQA.** VQAv2 saturated against modern VLMs and
  does not probe reasoning. MMMU is a current, actively-maintained
  benchmark whose questions exercise discipline-specific knowledge.
- **Caveat.** Benchmark contamination is a live issue. The plan
  requires a local held-out set of ≥200 adversarially-authored
  questions that mirror the deployment context (indoor-robot
  narration), reported alongside MMMU.

### 2.3 Metric contract (`metric_contract.yaml`)

```yaml
# metric_contract.yaml
plan_version: 2026.12.0
owner: perception-lead
reviewers: [perception-lead, ml-safety-lead, product-lead]
created: 2026-12-01

system:
  id: indoor-service-robot-perception
  stages: [detection, tracking, generation, narration]

stages:
  detection:
    primary_metric: mAP_50_95
    aggregation: coco
    eval_split: eval/v2026.12.3+ont2026.12.0
    sample_count: null   # full split
    thresholds:
      gate: 0.42
      target: 0.48
    worst_slice:
      - dimension: class
        aggregator: min
      - dimension: lighting
        aggregator: min
    reporting:
      confidence_interval: bootstrap_95
      n_bootstrap: 1000
    references:
      - coco_eval

  tracking:
    primary_metric: HOTA
    eval_split: eval/tracking_v2026.12.3
    thresholds:
      gate: 0.58
      target: 0.64
    worst_slice:
      - dimension: crowd_density
        aggregator: min
    reporting:
      confidence_interval: bootstrap_95
    references:
      - trackeval

  generation:
    primary_metric: FID
    sampler_id: diffusion_v3
    inception_backbone: pt_inception-2015-12-05-6726825d.pth
    sample_count: 10000
    reference_set: dataset/v2026.12.3+ont2026.12.0:train
    resolution: 299x299  # pinned to Inception input
    thresholds:
      gate: 28.0  # lower is better
      target: 22.0
    worst_slice:
      - dimension: lighting
        aggregator: max
    secondary_metrics: [KID, CLIP_FID, precision, recall]
    references:
      - fid_original

  narration:
    primary_metric: MMMU_val_accuracy
    split: MMMU-val
    local_holdout: local/indoor_robot_vqa_v1  # ≥200 items
    thresholds:
      gate: 0.40
      target: 0.48
    worst_slice:
      - dimension: discipline
        aggregator: min
      - dimension: embedded_text_subset
        aggregator: identity
    reporting:
      confidence_interval: bootstrap_95
    references:
      - mmmu_bench

# Any threshold change bumps `plan_version` MAJOR.
# Any new secondary metric bumps MINOR.
# Any wording-only update bumps PATCH.
```

Key contract properties:

- **Datasets and samplers are pinned by hash or version.** FID in
  particular is unreproducible without this.
- **Thresholds live outside code.** CI reads `metric_contract.yaml`
  and fails the build if any primary metric is below its gate or any
  worst-slice value is below the per-stage floor.
- **Confidence intervals are mandatory.** A metric value on a frozen
  eval split is not a single number; the bootstrap CI is the metric.

### 2.4 Release gate decision matrix

A model is a release candidate only if *all* of the following hold
on the fixed eval splits:

| Check | Pass condition |
|---|---|
| Detection headline | `mAP_50_95 ≥ 0.42` and `mAP_50_95` 95% CI lower bound within 0.02 of point estimate |
| Detection worst slice | `min` per-class AP ≥ 0.30 and no lighting slice below 0.35 |
| Tracking headline | `HOTA ≥ 0.58` |
| Tracking worst slice | crowded-scene HOTA ≥ 0.50 |
| Generation headline (training data) | `FID ≤ 28` |
| Generation worst slice | no lighting slice FID > 40 |
| Narration headline | `MMMU-val accuracy ≥ 0.40` with CI reported |
| Narration worst slice | no discipline below 0.25 |
| Robustness | mCE from [exercise-02](../exercise-02-imagenet-c-corruption-robustness-sweep/SOLUTION.md) within bounds |
| Adversarial | RobustBench AutoAttack accuracy from [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md) within bounds |
| Shift | WILDS in-vs-out gap from [exercise-04](../exercise-04-wilds-distribution-shift-walkthrough/SOLUTION.md) within bounds |
| Demographic | FRVT-style demographic parity from [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md) within bounds |

A single failure blocks release. "Fix one number and re-run" is
*not* a shortcut; the contract requires the full set to pass on the
same frozen split, so re-running one stage without rerunning
dependents is itself a protocol failure.

### 2.5 Review cadence

| Cadence | What happens |
|---|---|
| Per PR | CI runs the headline metric per stage on a sample subset; reports CIs; no gate blocking |
| Per release candidate | Full eval on frozen splits; all gates evaluated; `gate_memo.md` filled and signed |
| Quarterly | Eval splits are re-audited against production distribution from the dataset version; drift report issued |
| Annually | Metric choices themselves are re-reviewed against the field (e.g., MMMU being superseded by a successor benchmark) |

### 2.6 Governance mapping

| Requirement | How this plan satisfies it |
|---|---|
| NIST AI RMF **Measure 2.1** — identify, evaluate and track metrics | `metric_contract.yaml` names the primary metric per stage; cadence section fixes tracking |
| NIST AI RMF **Measure 2.3** — AI system performance evaluated | Gates + CI enforcement |
| NIST AI RMF **Measure 2.11** — fairness and bias evaluated | Worst-slice requirement per stage + [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md) |
| NIST AI RMF **Govern 1.4** — accountability for measurement choices | Owner + reviewers fields; MAJOR version bump on threshold change |
| OWASP ML Top 10 **ML08** (Model Skewing) — evaluation on drifted data | Quarterly re-audit of eval splits against production distribution |
| OWASP ML Top 10 **ML06** (Model and Data Provenance) | Eval-split hashes pinned in contract |
| MITRE ATLAS — technique: *Evade ML model* | Addressed by [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md) gates referenced in the matrix |

---

## 3. Validation steps

1. **Round-trip the contract.** CI runs the eval against the pinned
   splits, reads `metric_contract.yaml`, and emits pass/fail per
   gate. A green CI on a broken model (e.g., a model stuck predicting
   the majority class) must still fail at least one gate; the sanity
   test is *not* "do the thresholds trip when the model is good" —
   it is "do the thresholds trip when the model is bad."
2. **CI-reproducibility check.** The same model + same split + same
   seed must produce the same metric values across two CI runs. Any
   drift above the bootstrap CI reveals a non-deterministic
   evaluator (unseeded data loader, wrong Inception checkpoint, etc).
3. **Worst-slice coverage.** For each stage, the dataset-card
   attributes referenced for slicing (class, lighting, crowd
   density, discipline) exist in the eval split. If a slice has zero
   instances in the eval split, the worst-slice entry is a lie; the
   plan requires minimum-sample thresholds per slice.
4. **Threshold justification.** Each gate value in the contract has
   a comment or memo justifying it — "this is the best observed
   value on the previous release minus 2 CI widths." A gate without
   a written justification is flagged by the review bot.
5. **Metric-choice review.** The annual re-review runs a formal
   check: is there a newer, actively-maintained benchmark that
   supersedes any of the four primary metrics? If yes, the plan
   either migrates or records why it is not migrating.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **System scope** — plan is written for a concrete system, stages named | not stated | named | named + stage list | named + stages + dataflow |
| **Metric per stage** — canonical metric with an official definition and CI reporting | missing | metric named | metric + aggregation | metric + aggregation + CI + worst-slice |
| **Metrics do not compose** — the plan explicitly refuses a single number | one number given | multiple numbers | per-stage dashboard | per-stage dashboard + cross-stage policy |
| **Thresholds and gates** — gate values exist and are justified | no gates | gates listed | gates listed + CI | gates + CI + justification memo |
| **Worst slice** — every stage has a worst-slice requirement | missing | one stage | two stages | all four stages |
| **Contract machine-readability** — a CI can read and enforce the plan | prose only | YAML partial | YAML complete | YAML complete + CI check |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- A gate that averages two different stage metrics into a single
  score.
- FID reported without pinning the Inception checkpoint, sample
  count, and reference set.
- A "we'll report confidence intervals" statement without naming the
  bootstrap procedure, or without using bootstrap CIs in the
  example.
- A worst-slice column whose dimension does not exist in the
  dataset-card attributes.

---

## 5. Common mistakes

1. **Collapsing the system into one number.** Executives ask for
   "the model's accuracy." The plan's job is to say *this is a
   pipeline*, and to publish per-stage numbers with a policy. A
   single-score dashboard is an anti-pattern for multi-stage CV.
2. **mAP@0.50 as the only detection headline.** `mAP@0.50` is
   easier to get high and is mostly a localization-coarse number.
   `mAP@[0.50:0.95]` is the one the field reports and the one
   downstream tracking consumes.
3. **MOTA as the primary tracking number.** MOTA is dominated by
   detection error; a tracker that never associates still gets a
   respectable MOTA. HOTA's AssA term is what catches identity
   failures.
4. **FID across resolutions.** Comparing an FID computed at 512×512
   against one computed at 256×256, or across different Inception
   checkpoints, is meaningless. Pin all three.
5. **MMMU without a local held-out set.** Public-benchmark
   contamination is realistic. The plan's local held-out set is
   what makes the MMMU number credible for this deployment.
6. **Headline-only reporting.** A system that achieves target
   headline mAP but has one class at AP 0.05 is not a passing
   system. The worst-slice floor is what makes the headline
   honest.
7. **Confidence intervals bolted on.** Reporting CIs after the fact
   does not change the decision procedure; the gate must be
   evaluated against the CI, not against the point estimate.
8. **Thresholds frozen forever.** The product changes, the dataset
   changes, the field changes. An unchanging gate is a sign the
   plan has stopped tracking reality; the annual re-review is a
   first-class part of the plan.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
  Measure 2.1, 2.3, 2.11 and Govern 1.4 are the specific functions
  this plan is written against.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML06 (provenance) and ML08 (model skewing) justify the pinned
  split hashes and the quarterly re-audit.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques for ML model
  evasion motivate the adversarial gate referenced in
  [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md).

Canonical metric references:

- Lin, T.-Y. et al. *Microsoft COCO: Common Objects in Context.*
  ECCV 2014. The COCO evaluation protocol is the definition of
  `mAP@[0.50:0.95]` used here. <https://cocodataset.org/#detection-eval>
- Luiten, J. et al. *HOTA: A Higher Order Metric for Evaluating
  Multi-Object Tracking.* International Journal of Computer Vision,
  2021. Defines HOTA, DetA, AssA. TrackEval is the reference
  implementation: <https://github.com/JonathonLuiten/TrackEval>.
- Heusel, M. et al. *GANs Trained by a Two Time-Scale Update Rule
  Converge to a Local Nash Equilibrium.* NeurIPS 2017. Introduces
  FID. Canonical implementation and Inception checkpoint:
  <https://github.com/mseitzer/pytorch-fid>.
- Yue, X. et al. *MMMU: A Massive Multi-discipline Multimodal
  Understanding and Reasoning Benchmark for Expert AGI.* CVPR 2024.
  <https://mmmu-benchmark.github.io/>. Validation and test splits,
  per-discipline reporting.

Downstream exercises that consume this plan:

- [exercise-02](../exercise-02-imagenet-c-corruption-robustness-sweep/SOLUTION.md)
  computes the corruption-robustness gate referenced here.
- [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md)
  computes the adversarial-robustness gate.
- [exercise-04](../exercise-04-wilds-distribution-shift-walkthrough/SOLUTION.md)
  computes the distribution-shift gate.
- [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md)
  computes the demographic-fairness gate.
- [exercise-06](../exercise-06-cv-model-card-and-dataset-card-template/SOLUTION.md)
  publishes the gate outcomes on the model card.
