# Exercise 06 — CV Model Card and Dataset Card Template

Module: `mod-108-cv-evaluation-robustness-and-safety`
Type: design exercise (filled model card + filled dataset card +
generation procedure + grading rubric)

---

## 1. Solution overview

The deliverable is a **release package** for a CV system that
combines two documents:

- a **model card**, following the structure proposed by Mitchell
  et al. (*Model Cards for Model Reporting*, FAccT 2019); and
- a **dataset card**, following the structure proposed by Gebru
  et al. (*Datasheets for Datasets*, CACM 2021),

both filled against the running indoor service-robot pipeline whose
evaluation plan was authored in
[exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md).
The cards bind the results from the robustness, shift, and
demographic audit exercises
([exercise-02](../exercise-02-imagenet-c-corruption-robustness-sweep/SOLUTION.md),
[exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md),
[exercise-04](../exercise-04-wilds-distribution-shift-walkthrough/SOLUTION.md),
[exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md))
into a form reviewers, legal, and downstream deployers can read.

Design claims the templates commit to:

1. **The model card is *generated* from the evaluation reports**,
   not hand-written from memory. A generator script fills the
   metric fields and cites the JSON reports by hash. The authored
   sections are intended use, out-of-scope use, ethical
   considerations, and recommendations.
2. **"Not evaluated" is a valid answer.** Silently omitting a
   dimension — e.g., no adversarial number — is prohibited;
   explicit "not evaluated, scheduled for v2026.12.1" is accepted.
   Gebru et al. make the same point for dataset cards.
3. **The model card and dataset card are versioned together.** A
   model card without a pinned dataset card version is a floating
   claim; a dataset card is the ground state for every metric
   number on the model card.
4. **The ethical-considerations section cites the demographic
   audit's cohorts and differentials.** It does not editorialise.

Output artifacts:

- `MODEL_CARD.md` — filled model card for `perception_v3.2`.
- `DATASET_CARD.md` — filled dataset card for the eval split that
  produced the metrics.
- `tools/generate_release_cards.py` — fills the auto-fillable
  sections of both cards from the exercise reports.
- `release_memo.md` — the one-page sign-off memo that ties the
  model card version to the dataset card version.

---

## 2. Worked implementation

### 2.1 Model card template (`MODEL_CARD.md`)

The template follows the nine sections proposed by Mitchell et al.
The example shown is the filled card for the running pipeline.

```markdown
# Model card: `perception_v3.2`

Version: `v3.2.0+ont2026.12.0`
Dataset card: `DATASET_CARD.md` v2026.12.3+ont2026.12.0 (hash <...>)
Evaluation plan: [eval_plan.md](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md) v2026.12.0
Owner: perception-lead
Contact: perception@example.com

## 1. Model details
- **Pipeline composition.** Four stages: detection + segmentation
  (Stage 1), multi-object tracking (Stage 2), diffusion
  augmentation used in training (Stage 3, not in deployment path),
  multimodal narration (Stage 4).
- **Stage 1 architecture.** YOLOv8-m detector + Mask2Former-tiny
  segmenter; backbone initialized from ImageNet-1k, fine-tuned on
  `indoor_v2026.12.3`.
- **Stage 2 architecture.** ByteTrack over Stage 1 detections.
- **Stage 3 (training-time only).** Latent diffusion model, used
  to generate pretraining images; never shown at inference.
- **Stage 4 architecture.** `vlm-base-9b` with a vision adapter
  conditioned on Stage 1 frames.
- **Licence.** Apache 2.0.
- **Primary author.** Perception team.

## 2. Intended use
- **Primary users.** Internal operators of the service robot;
  end-user households as the subject population, not as developers.
- **Primary use cases.** Indoor navigation; detection of persons,
  pets, and household hazards; natural-language summarisation of
  the current scene for the remote operator.
- **Out-of-scope use cases.**
  - Outdoor deployment (training distribution is interior only).
  - Facial recognition / person re-identification. The Stage 1
    `person` class is a presence detector; identity is *not*
    inferred. Operators who need to know "is this family member X"
    use the separate, audited face-verification system from
    [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md).
  - Medical, legal, or safety-critical decisions; the VLM
    narration is a summarisation aid, not a diagnostic tool.

## 3. Factors
- **Camera.** Monocular RGB at 10 Hz; model trained on sensor noise
  profile `IMX-A`; performance on other sensors is not reported.
- **Lighting.** `day`, `night`, `mixed` — all three evaluated.
- **Scene composition.** Kitchen, living room, hallway, bedroom.
- **Subject demographics (Stage 4 VLM narration).** Narration
  refers only to generic descriptions ("a person", "two people");
  no inferred identity, age, or race attributes are generated by
  the VLM. See Ethical considerations.

## 4. Metrics
*Numbers below are auto-filled by `tools/generate_release_cards.py`
from the pinned reports.*

### 4.1 Headline (per [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md))
| stage | metric | value | 95% CI | gate | pass |
|---|---|---|---|---|---|
| detection | mAP@[0.50:0.95] | 0.472 | [0.465, 0.479] | ≥ 0.42 | ✅ |
| tracking  | HOTA | 0.617 | [0.610, 0.624] | ≥ 0.58 | ✅ |
| generation | FID | 24.1 | [23.1, 25.2] | ≤ 28.0 | ✅ |
| narration | MMMU-val accuracy | 0.458 | [0.432, 0.484] | ≥ 0.40 | ✅ |

### 4.2 Robustness (per [exercise-02](../exercise-02-imagenet-c-corruption-robustness-sweep/SOLUTION.md) + [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md))
| axis | number | gate | pass |
|---|---|---|---|
| ImageNet-C mCE (Stage 1 backbone) | 0.68 (CI [0.66, 0.70]) | ≤ 0.75 | ✅ |
| ImageNet-C relative mCE | 1.04 | ≤ 1.15 | ✅ |
| AutoAttack robust accuracy (L∞ ε=8/255) | 0.56 | ≥ 0.50 | ✅ |
| Foolbox worst-case robust accuracy | 0.55 | agreement ≤ 0.02 | ✅ |

### 4.3 Distribution shift (per [exercise-04](../exercise-04-wilds-distribution-shift-walkthrough/SOLUTION.md))
Stage 1 backbone is audited on WILDS proxies even though the
deployment distribution is indoor-only, because the proxies are the
best public data for shift behaviour.
| proxy | ID val | OOD test | gap | worst group |
|---|---|---|---|---|
| Camelyon17-WILDS | 0.934 | 0.823 | 0.111 | 0.712 |
| iWildCam-WILDS   | 0.361 F1 | 0.293 F1 | 0.068 | 0.170 |

### 4.4 Demographic audit (per [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md))
*The face-verification system used by Stage 4 operator-identification,
not the public pipeline, is audited.* The public pipeline detects
`person` as a presence class only and is not demographically
audited for identity error rates because it does not perform
identification.
- Primary FMR target: `10⁻⁴`.
- Overall FMR @ gate threshold: 9.6 × 10⁻⁵ (CI [8.4e-5, 1.1e-4]).
- Overall FNMR: 0.034.
- FMR ratios across covariates: sex 1.8, age band 2.2,
  race/ethnicity 2.7.
- Gate `fmr_ratio_max = 3.0`: ✅.
- See `audit_plan.md` for cohorts; some cohorts marked
  "insufficient data".

### 4.5 Worst-slice bookkeeping
| stage | worst dimension | worst slice | slice value | floor | pass |
|---|---|---|---|---|---|
| detection | class | `person_partial` | 0.33 AP | 0.30 | ✅ |
| detection | lighting | `night` | 0.41 mAP | 0.35 | ✅ |
| tracking  | crowded | >5 tracks | 0.52 HOTA | 0.50 | ✅ |
| generation | lighting | `night` | FID 36.7 | ≤ 40 | ✅ |
| narration | discipline | `Chemistry` | 0.29 | 0.25 | ✅ |

## 5. Evaluation data
- Split: `eval/v2026.12.3+ont2026.12.0` (frozen; hash pinned in
  `DATASET_CARD.md`).
- Size: 7 412 images, 10 032 bounding boxes, 7 412 semantic masks.
- Collection window: 2026-09-01 to 2026-11-30.
- Separation from training: zero subject overlap; no image hash
  overlap.
- Notes: see `DATASET_CARD.md` § Composition.

## 6. Training data
- Split: `train/v2026.12.3+ont2026.12.0`.
- Size: 48 219 real images + 32 000 synthetic images from Stage 3.
- See `DATASET_CARD.md` § Collection and § Preprocessing.

## 7. Quantitative analyses
- The headline, worst-slice, and robustness tables above are the
  quantitative analyses. The diffs between the previous release
  (`v3.1.0`) and this one are tracked in `release_memo.md` and are
  non-regressive on every gate.

## 8. Ethical considerations
- **Biometric data.** Only the face-verification subsystem handles
  biometric data; it is subject to the consent + audit regime in
  [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md).
  The main perception pipeline detects `person` as presence only and
  does not retain identifiable crops after frame processing.
- **Children.** The deployment sets a soft threshold: frames
  containing a `person_partial` detection with low height + high
  motion (a child in motion) are *not* narrated by the VLM, per
  product policy.
- **Household privacy.** All model inference is on-device; raw
  frames do not leave the robot except in the remote-operator
  session, which is end-to-end encrypted and the operator session
  is logged.
- **Demographic differentials.** Reported in Section 4.4 for the
  face-verification subsystem. The main pipeline's `person` class
  is deliberately identity-agnostic; demographic parity in the
  presence-detection AP is monitored per the worst-slice row and is
  currently within the gate.
- **Failure modes we know.** The `night` lighting slice has lower
  but still-gate-passing AP; the VLM occasionally hallucinates
  object counts > 3 and "reads" text that is not in the scene (a
  known VLM failure mode). Both are captured in the "Limitations"
  section below.

## 9. Caveats and recommendations
- Do **not** redeploy without rerunning the eval plan after any
  training-data change, ontology change, or VLM swap.
- Do **not** compose per-stage pass/fail into a single score for
  release decisions. The pipeline is released only when every gate
  passes on the same frozen eval split.
- Schedule the quarterly re-audit from [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)'s cadence section.
- For any operator question that ventures outside Intended use,
  defer to the human operator; the VLM narration is not a
  decision-maker.

## 10. References
- Mitchell, M. et al. *Model Cards for Model Reporting.* FAccT 2019.
- Gebru, T. et al. *Datasheets for Datasets.* CACM 2021.
- NIST AI RMF 1.0, Govern & Measure functions.
- OWASP ML Top 10.
- MITRE ATLAS.
```

### 2.2 Dataset card template (`DATASET_CARD.md`)

Follows Gebru et al.'s seven sections. The example is the filled
card for the eval split.

```markdown
# Dataset card: `indoor_v2026.12.3+ont2026.12.0`

## 1. Motivation
Built to evaluate the indoor service-robot perception pipeline. The
collection was commissioned to stress-test the pipeline under the
lighting and composition conditions seen in real homes; existing
public indoor datasets lack the occlusion and PII profile of actual
home use.

## 2. Composition
- **Instances.** Images captured from a service robot in motion.
- **Number of instances.** 48 219 train + 7 412 eval = 55 631 real
  frames. Plus 32 000 synthetic from Stage 3 (training only).
- **Features.** Per-image attributes: timestamp, lighting
  (`day`/`night`/`mixed`), room type, source robot id. Per-instance:
  detection class, bbox, segmentation mask, attributes (`occluded`,
  `truncated`).
- **Target label.** Detection class + semantic-segmentation class.
- **Missing information.** Audio and lidar are not included;
  camera-intrinsic metadata is present for all images.
- **Confidentiality / PII.** Images contain faces of consented
  subjects. A separate PII register maps subject_id → consent
  record; the images themselves do not carry raw demographic
  attributes.
- **Related external resources.** Ontology v2026.12.0 (pinned);
  consent register v3 (private).

## 3. Collection process
- **Collection method.** Robot drive-throughs of consented homes,
  10 Hz capture.
- **Window.** 2026-02-01 to 2026-11-30.
- **Subjects.** 48 consented adult subjects; 6 consented minor
  subjects with guardian co-consent, included only in restricted
  training subsets.
- **Representativeness.** Sampling is biased toward urban,
  single-family homes; this is documented and is a known coverage
  gap; see caveats.
- **Compensation.** Subjects compensated per the household-trial
  agreement.
- **Ethics review.** Collection protocol passed internal ethics
  review before data collection began.

## 4. Preprocessing / Cleaning / Labelling
- **Preprocessing.** Frames down-sampled to 1920×1080; EXIF
  stripped of location metadata.
- **Labelling.** CVAT self-hosted; three annotators + one
  reviewer; ontology v2026.12.0; see [mod-107 exercise-01](../../mod-107-cv-data-engineering-and-synthetic-data/exercise-01-labelling-platform-choice-and-ontology-governance/SOLUTION.md)
  for the labelling platform choice and ontology-governance
  procedure.
- **Quality control.** Jobs move `annotation → validation →
  accepted`; only `accepted` jobs contribute to a dataset version.
- **Synthetic augmentation.** 32 000 diffusion-generated frames
  used for pretraining only; see [mod-107 exercise-03](../../mod-107-cv-data-engineering-and-synthetic-data/exercise-03-diffusion-augmentation-and-hard-negative-mining/SOLUTION.md).

## 5. Uses
- **Primary.** Train and evaluate the indoor perception pipeline.
- **Permitted secondary.** Research within the perception team.
- **Prohibited.** Any identity-inference task; any external
  redistribution; any use that would violate the consent record.
- **Tasks the dataset is NOT suitable for.** Outdoor perception;
  autonomous-driving perception; any recognition task that treats
  `person` as an identity rather than a presence class.

## 6. Distribution
- **Internal only.** Hosted on the team's data lake; access
  requires the consent-aware RBAC role.
- **No third-party redistribution.**

## 7. Maintenance
- **Owner.** Data engineering lead.
- **Versioning.** Dataset version bumps follow ontology versioning
  (see linked exercise); every eval report pins a specific dataset
  version.
- **Updates.** Monthly ingest of new frames; quarterly cleanup
  pass; immediate removal pipeline for any consent withdrawal.
- **Erratum.** Logged in `DATASET_CARD_CHANGELOG.md`.

## 8. Known caveats (specific)
- Over-representation of urban homes.
- `person_partial` is under-represented (3% of detection boxes);
  see detection worst-slice value on the model card.
- `night` lighting is 11% of the data; the pipeline's night
  behaviour is reported in worst-slice.

## 9. References
- Gebru, T. et al. *Datasheets for Datasets.* CACM 2021.
- Linked ontology, labelling, and augmentation exercises in
  `mod-107`.
```

### 2.3 Card generator (`tools/generate_release_cards.py`)

```python
# tools/generate_release_cards.py
"""Fill the auto-fillable sections of the model card from the
pinned evaluation reports.

Reads:
  reports/<model_id>/robustness.json           (exercise-02)
  reports/<model_id>/adversarial.json          (exercise-03)
  reports/<model_id>/wilds_camelyon17.json     (exercise-04)
  reports/<model_id>/wilds_iwildcam.json       (exercise-04)
  reports/<model_id>/frvt_audit.json           (exercise-05, if applicable)
  reports/<model_id>/headline.json             (per-stage metrics for 01)

Writes:
  MODEL_CARD.md with filled § 4 tables and § 8 cohort references.
"""
import argparse
import hashlib
import json
import pathlib
from typing import Dict


def load(path: pathlib.Path) -> dict:
    return json.loads(path.read_text())


def hash_of(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def section_headline(hl: dict, gates: dict) -> str:
    rows = [
        "| stage | metric | value | 95% CI | gate | pass |",
        "|---|---|---|---|---|---|",
    ]
    for stage, entry in hl.items():
        g = gates[stage]
        val = entry["value"]
        ci = entry.get("ci95", [None, None])
        pass_ = (val >= g["gate"]) if g["direction"] == "max" else (val <= g["gate"])
        rows.append(
            f"| {stage} | {entry['metric']} | {val:.3f} | "
            f"[{ci[0]:.3f}, {ci[1]:.3f}] | "
            f"{'≥' if g['direction']=='max' else '≤'} {g['gate']} | "
            f"{'✅' if pass_ else '❌'} |"
        )
    return "\n".join(rows)


def section_robustness(rob: dict, adv: dict, gates: dict) -> str:
    rows = [
        "| axis | number | gate | pass |",
        "|---|---|---|---|",
    ]
    mce = rob["mCE"]
    mce_ci = rob["mCE_ci95"]
    rows.append(
        f"| ImageNet-C mCE | {mce:.3f} "
        f"(CI [{mce_ci[0]:.3f}, {mce_ci[1]:.3f}]) | "
        f"≤ {gates['mCE']} | "
        f"{'✅' if mce_ci[1] <= gates['mCE'] else '❌'} |"
    )
    rows.append(
        f"| ImageNet-C relative mCE | {rob['relative_mCE']:.3f} | "
        f"≤ {gates['relative_mCE']} | "
        f"{'✅' if rob['relative_mCE'] <= gates['relative_mCE'] else '❌'} |"
    )
    aa = adv["robust_accuracy_autoattack"]
    fb_worst = adv["robust_accuracy_foolbox_worst"]
    gap = aa - fb_worst
    rows.append(
        f"| AutoAttack robust accuracy | {aa:.3f} | "
        f"≥ {gates['robust_accuracy']} | "
        f"{'✅' if aa >= gates['robust_accuracy'] else '❌'} |"
    )
    rows.append(
        f"| Foolbox worst-case robust accuracy | {fb_worst:.3f} | "
        f"agreement ≤ {gates['evaluator_agreement']} "
        f"(actual {gap:+.3f}) | "
        f"{'✅' if gap <= gates['evaluator_agreement'] else '❌'} |"
    )
    return "\n".join(rows)


def main(args):
    base = pathlib.Path(args.reports_dir) / args.model_id
    headline = load(base / "headline.json")
    robustness = load(base / "robustness.json")
    adversarial = load(base / "adversarial.json")
    plan = json.loads(pathlib.Path(args.plan_json).read_text())
    gates_headline = plan["gates"]["stages"]
    gates_robustness = plan["gates"]["robustness"]

    hashes = {
        "headline": hash_of(base / "headline.json"),
        "robustness": hash_of(base / "robustness.json"),
        "adversarial": hash_of(base / "adversarial.json"),
    }

    tmpl = pathlib.Path(args.template).read_text()
    filled = tmpl.replace(
        "{{HEADLINE_TABLE}}",
        section_headline(headline, gates_headline),
    ).replace(
        "{{ROBUSTNESS_TABLE}}",
        section_robustness(robustness, adversarial, gates_robustness),
    ).replace(
        "{{REPORT_HASHES}}",
        "\n".join(f"- `{k}`: `{v}`" for k, v in hashes.items()),
    )
    pathlib.Path(args.out).write_text(filled)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--reports-dir", default="reports")
    p.add_argument("--plan-json", required=True)
    p.add_argument("--template", default="templates/MODEL_CARD.md.tmpl")
    p.add_argument("--out", default="MODEL_CARD.md")
    main(p.parse_args())
```

The generator deliberately only fills the **metric** sections.
Intended use, out-of-scope use, ethical considerations, and
recommendations are *authored* — because they encode a product
judgment that a script cannot make honestly.

### 2.4 Release memo (`release_memo.md`)

```markdown
# Release memo — perception_v3.2

Release candidate: `perception_v3.2.0`
Model card: `MODEL_CARD.md` @ commit <hash>
Dataset card: `DATASET_CARD.md` v2026.12.3+ont2026.12.0 @ commit <hash>
Evaluation plan: eval_plan.md v2026.12.0 @ commit <hash>

Reports (hashes pinned):
- headline.json: <hash>
- robustness.json: <hash>
- adversarial.json: <hash>
- wilds_camelyon17.json: <hash>
- wilds_iwildcam.json: <hash>
- frvt_audit.json: <hash>

Gate outcomes (from CI):
- all headline gates: ✅
- all worst-slice floors: ✅
- robustness: ✅ (mCE within bound, AutoAttack passes, Foolbox agrees)
- distribution shift: ✅ (within bound on both proxies)
- demographic audit (face verification subsystem): ✅

Diffs since v3.1.0:
- Stage 1 backbone fine-tuned on 2 400 additional `person_partial`
  samples; worst-slice AP for `person_partial` improved from 0.28
  to 0.33.
- VLM swapped from `vlm-base-9b-r1` to `vlm-base-9b-r2`;
  MMMU-val accuracy +1.6 pp, no regression on the local held-out
  set.

Sign-off:
- perception-lead: ✅
- ml-safety-lead: ✅
- product-lead: ✅
- legal (biometric subsystem): ✅
- release engineer: ✅
```

### 2.5 Governance mapping

| Requirement | How this release package satisfies it |
|---|---|
| NIST AI RMF **Govern 1.1** — accountability for releases | Owner + reviewers on both cards; release memo sign-off |
| NIST AI RMF **Map 2.1 / 2.3** — context and limitations | Intended use + out-of-scope use + known caveats sections |
| NIST AI RMF **Measure 2.1 / 2.3 / 2.7 / 2.11** — all metrics tracked | Model card §§ 4.1–4.4 reference pinned reports |
| NIST AI RMF **Manage 4.1** — risk responses | Caveats + recommendations section |
| OWASP ML Top 10 **ML06** (Model and Data Provenance) | Pinned data + report hashes in release memo |
| OWASP ML Top 10 **ML08** (Model Skewing) | Worst-slice and OOD gaps published |
| MITRE ATLAS — multiple techniques | Robustness + adversarial sections |

---

## 3. Validation steps

1. **Round-trip the generator.** Given the frozen reports, running
   `tools/generate_release_cards.py` must produce a byte-identical
   `MODEL_CARD.md` across runs. Non-determinism (dict order,
   locale-sensitive formatting) is a release-pipeline bug.
2. **Dataset card pinned.** The model card's top matter contains
   the dataset card version and content hash; the CI check confirms
   that `DATASET_CARD.md` on disk matches that hash. A mismatch
   blocks the release.
3. **"Not evaluated" present where applicable.** The template
   requires a value or an explicit "not evaluated" string for every
   metric row; a blank or ellipsis fails the lint.
4. **Auto-filled vs authored separation.** A linter checks that no
   auto-fill marker appears inside the authored sections (intended
   use, out-of-scope use, ethical considerations). A placeholder
   there means the author did not write the section.
5. **Hash-stable report dependency.** The release memo pins each
   report by SHA-256 prefix; replaying the memo with the files on
   disk recomputes the hashes and asserts equality. If any report
   is regenerated, the model card regenerates with it.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Model card + dataset card both produced** | one | both skeletal | both substantial | both substantial + versioned + cross-pinned |
| **Metric sections auto-filled from reports** | hand-typed | pasted | templated | generator + pinned hashes |
| **Intended use + out-of-scope use** — authored | missing | one | both | both + concrete prohibited uses |
| **Ethical considerations cites audit** — not boilerplate | boilerplate | one sentence | demographic numbers | demographic numbers + policy consequences |
| **Caveats and known failure modes** | missing | one | three | three + mitigation + schedule |
| **Release memo + sign-off** — binds everything | missing | names only | names + hashes | names + hashes + diff from previous release |
| **Governance mapping** — NIST AI RMF + OWASP + ATLAS | missing | one | two | all three |

Automatic failures:

- Model card or dataset card without a version string.
- Metric numbers that do not match the pinned report hashes.
- "Not applicable" used as a shortcut in any Mitchell-style section
  without an explanation.
- Ethical considerations that handwave rather than cite
  [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md)'s cohorts.

---

## 5. Common mistakes

1. **Hand-typed metric numbers.** Any gap between the model-card
   table and the report JSON is a red flag; a release pipeline must
   regenerate the table from the JSON every time.
2. **One-size-fits-all intended use.** "This model can be used for
   computer-vision tasks" is not intended use. Name the deployment,
   the user, and the action.
3. **Out-of-scope section as marketing.** "This model is not
   intended for use in autonomous driving" on a classifier for cats
   and dogs is a filler sentence. The out-of-scope section must
   name the specific plausible misuse the deployment context
   invites.
4. **Dataset card with no retention policy.** "We keep the data
   indefinitely" without a consent-withdrawal path violates the
   first principle of a datasheet.
5. **"Ethical considerations: fairness is important to us."** This
   is not an ethical-considerations section; it is an advertising
   sentence. The section must describe *measured* failure modes
   from the demographic audit.
6. **Pipeline card that reports a single number.** A multi-stage
   system is reported per stage; a single accuracy number papers
   over the pipeline's real failure modes (per
   [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)'s
   "metrics do not compose" claim).
7. **Model card without a dataset card.** The dataset card is the
   ground state for every metric; without it, the numbers float.
8. **Release memo signed before the reports are hashed.** Signing
   authority is the *point*; a signature on an unpinned model card
   is worth nothing when the underlying data changes silently.

---

## 6. References

Official standards and governance:

- Mitchell, M. et al. *Model Cards for Model Reporting.* FAccT 2019.
  <https://arxiv.org/abs/1810.03993>. Defines the nine sections
  used by `MODEL_CARD.md`.
- Gebru, T. et al. *Datasheets for Datasets.* Communications of the
  ACM, 2021. <https://arxiv.org/abs/1803.09010>. Defines the seven
  sections used by `DATASET_CARD.md`.
- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern
  1.1, Map 2.1 / 2.3, Measure 2.x, Manage 4.1.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML06 Model and Data Provenance; ML08 Model Skewing.
- MITRE ATLAS. <https://atlas.mitre.org/>. ML threat techniques
  surfaced in the robustness and adversarial sections of the card.

Prior exercises whose outputs this release package binds:

- [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)
  evaluation plan.
- [exercise-02](../exercise-02-imagenet-c-corruption-robustness-sweep/SOLUTION.md)
  corruption robustness.
- [exercise-03](../exercise-03-robustbench-and-foolbox-adversarial-eval/SOLUTION.md)
  adversarial evaluation.
- [exercise-04](../exercise-04-wilds-distribution-shift-walkthrough/SOLUTION.md)
  distribution shift.
- [exercise-05](../exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md)
  demographic audit (for the face-verification subsystem).
- Data governance precursor: [mod-107 exercise-06](../../mod-107-cv-data-engineering-and-synthetic-data/exercise-06-datasheets-for-one-production-dataset/SOLUTION.md)
  datasheet for the production dataset.
