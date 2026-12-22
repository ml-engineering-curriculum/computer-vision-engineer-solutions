# Exercise 02 — FDA SaMD + GMLP + PCCP ML-Engineering Evidence Slice

Module: `mod-111-cv-verticals-medical-geospatial-industrial`
Type: design exercise (regulatory-evidence worksheet + change-
control plan template + grading rubric; no new model code
required)

---

## 1. Solution overview

The deliverable is a **thin ML-engineering evidence slice** for a
U.S. FDA submission covering a Software-as-a-Medical-Device (SaMD)
built on the segmentation baseline from
[exercise-01](../exercise-01-monai-nnunet-medical-segmentation-walkthrough/SOLUTION.md).
The slice is written against three FDA documents an ML engineer
must satisfy simultaneously:

- **FDA SaMD framework** — the FDA's cross-cutting policy on
  software intended for medical purposes, aligned with the
  International Medical Device Regulators Forum (IMDRF)
  definitions.
  <https://www.fda.gov/medical-devices/digital-health-center-excellence/software-medical-device-samd>.
- **Good Machine Learning Practice (GMLP)** — the ten guiding
  principles jointly issued by the FDA, Health Canada, and the
  MHRA for the development of AI/ML-enabled medical devices.
  <https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles>.
- **Predetermined Change Control Plan (PCCP)** — the FDA
  guidance describing how a manufacturer may pre-register the
  set of model modifications that will not require a new
  submission. Final guidance:
  <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/predetermined-change-control-plans-artificial-intelligence-enabled-device-software-functions>.

The exercise's job is *not* to author a full 510(k) or De Novo
submission. The job is to author one **evidence slice** — the
specific worksheet an ML engineer fills in and signs — that the
regulatory affairs lead can incorporate into a submission.

Design claims the slice commits to:

1. **SaMD, GMLP, and PCCP ask different questions.** Keeping the
   three columns separate prevents a team from double-counting
   one piece of evidence toward three different gates.
2. **GMLP's ten principles are *the* checklist.** Every ML-
   engineering activity on the submission has a GMLP principle
   number next to it, so the regulatory lead can trace a claim
   back to the corresponding principle.
3. **A PCCP is an ML-engineering artefact.** The modification
   protocol inside the PCCP is written in the same vocabulary
   the training pipeline uses (dataset version, planner config,
   fold layout, metric gate) because a modification outside that
   vocabulary is a modification that falls outside the PCCP's
   scope and requires a new submission.
4. **Clinical evidence stays with the clinical lead.** The ML
   engineer's slice contains item-level performance evidence
   (per-class Dice, HD95, fold variance, demographic slices); the
   clinical lead maps that evidence into clinical validation.
   The slice is explicit about this hand-off.

> **Important scope note.** This exercise is a *drill* — it
> teaches the ML-engineer slice pattern. A real FDA submission
> involves a regulatory consultant, Quality System (21 CFR Part
> 820) controls, IRB-reviewed clinical data, and formal design
> history. The slice is the ML engineer's input *into* those
> processes and is **not** itself a submission.

Output artifacts (all in-repo markdown + YAML):

- `evidence_slice.md` — the narrative evidence slice, filled
  against the segmentation stack from exercise-01.
- `samd_scope.md` — the IMDRF-aligned SaMD risk-category
  statement for the device.
- `gmlp_checklist.md` — the 10 GMLP principles, each marked
  "evidence | not-applicable | deferred" with a named owner.
- `pccp.yaml` — the predetermined change-control plan, machine-
  readable.
- `intended_use.md` — the device's indications-for-use and
  intended-user statement, scoped to what the ML evidence
  supports.

---

## 2. Worked implementation

### 2.1 Scope: what a slice is and is not

A full FDA submission is a multi-hundred-page, multi-team
artifact. The *ML-engineering slice* is the subset that:

- names the AI/ML model component under review,
- names the frozen eval splits, metrics, and item-level
  performance evidence that constitute the "analytical
  validation" portion,
- names the data-management practices (provenance, splits,
  demographic representation) the submission relies on,
- names the predetermined modifications and their verification
  protocol,
- for each GMLP principle, points at the evidence or marks it
  `not-applicable` or `deferred-to-clinical` with a named owner.

The slice is **not**:

- a replacement for a regulatory consultant;
- a clinical-evaluation report;
- an IEC 62304 software-lifecycle package;
- a 21 CFR Part 820 Quality Management System.

The slice is the ML engineer's input into those documents.

### 2.2 The three columns

| Document | Question it asks | ML-engineer slice |
|---|---|---|
| FDA SaMD framework (IMDRF-aligned) | What is the SaMD, what is its intended use, and what IMDRF risk category does it fall into? | `samd_scope.md` + `intended_use.md` (device identification, risk categorisation) |
| GMLP guiding principles (FDA/HC/MHRA) | Were the ten principles applied during development? | `gmlp_checklist.md` cross-referenced to item-level evidence in `evidence_slice.md` |
| PCCP guidance | Which modifications are pre-authorised, how will each be verified, and how will performance be monitored? | `pccp.yaml` (modification protocol + verification + monitoring) |

A piece of evidence that satisfies GMLP principle 5 (participants
reflect the intended patient population) does **not** by itself
close the PCCP data-representation modification — PCCP asks how
the manufacturer will continue to ensure representation after
deployment. Both are required.

### 2.3 Running example

The running example is the stack from exercise-01:

- **AI/ML component.** `spleen_seg_v1.0.0` — the 3D nnU-Net /
  MONAI spleen-segmentation model trained on MSD task 09 with a
  frozen `configs/msd_task09_spleen.yaml`.
- **Intended use (illustrative, drill-only).** "Assistive
  segmentation of the spleen on contrast-enhanced abdominal CT
  to support radiologist-authored volumetric measurements." The
  radiologist remains the decision-maker. This phrasing follows
  the FDA's "automation-informed" rather than "autonomous"
  pattern.
- **IMDRF SaMD category (illustrative).** Category **II** —
  information provided by the SaMD informs clinical management of
  a non-serious situation. The clinician reviews and may override
  every output.
- **Analytical evidence source.**
  `results/eval_summary.json` from exercise-01, pinned by the
  config hash and model binary hash.

### 2.4 SaMD scope (`samd_scope.md`)

```
Software-as-a-Medical-Device — scope statement
Device: spleen_seg_v1.0.0
Manufacturer: <organization>
IMDRF SaMD risk categorisation:
  state-of-healthcare-situation: non-serious
  significance-of-information: informs clinical management
  category (per IMDRF/SaMD WG N12:2014 Figure 4): II

Modality:          CT (contrast-enhanced abdomen)
Anatomy:           spleen
Patient population: adult (≥ 18), scope-restricted to patients
                   for whom the ordering clinician has prescribed
                   a contrast-enhanced abdominal CT
Clinical workflow: assistive volumetric measurement; a licensed
                   radiologist reviews the segmentation before use
Decision authority: licensed radiologist
Exclusions:        pediatric cases; non-contrast CT; MRI
Hardware:          off-the-shelf GPU workstations meeting the
                   minimum specification published in the
                   installation manual
Software environment: pinned Python environment; MONAI and
                   nnU-Net versions matching the training config
```

The scope is the fence. Every item-level number in the evidence
slice must be reported on data that falls within this fence.
Numbers on pediatric or MRI data are "supporting information" and
are explicitly not evidence for this submission.

### 2.5 GMLP checklist (`gmlp_checklist.md`)

The FDA / Health Canada / MHRA joint principles are:

1. **Multi-disciplinary expertise** is leveraged throughout the
   total product life cycle.
2. **Good software engineering and security practices** are
   implemented.
3. **Clinical study participants and data sets** are
   representative of the intended patient population.
4. **Training data sets are independent of test sets.**
5. **Selected reference datasets are based upon best available
   methods.**
6. **Model design is tailored to the available data and reflects
   the intended use of the device.**
7. **Focus is placed on the performance of the human-AI team.**
8. **Testing demonstrates device performance during clinically
   relevant conditions.**
9. **Users are provided clear, essential information.**
10. **Deployed models are monitored for performance and re-training
    risks are managed.**

Source: *Good Machine Learning Practice for Medical Device
Development: Guiding Principles* (FDA / Health Canada / MHRA,
2021).
<https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles>.

ML-engineer slice entries (representative; the full checklist
leaves a row per principle):

| Principle | ML-engineer evidence | Status |
|---|---|---|
| 1. Multi-disciplinary | Radiologist co-author on the intended-use statement; data scientist, clinical lead, and QA sign the slice | `evidence` |
| 2. Good software + security practices | pyproject.toml pins MONAI / nnU-Net / PyTorch; SBOM published in `sbom.json`; CI runs unit tests from exercise-01 §3; threat-model row for MITRE ATLAS techniques below | `evidence` |
| 3. Representative dataset | Patient demographics table for the MSD task 09 subset actually used, with age, sex, site-of-origin cohort counts and the pre-registered minimum sample size per cohort | `evidence` (drill-grade — the slice flags that MSD metadata is limited and that a production submission requires enriched demographics) |
| 4. Train / test independence | Fold layout from nnU-Net is deterministic; patient-level split verified by a CI check that cross-references `PatientID` across folds | `evidence` |
| 5. Reference datasets | MSD task 09 cited by DOI + dataset version; any augmentation dataset cited by hash; any inferred labels flagged | `evidence` |
| 6. Design tailored to data + intended use | 3D nnU-Net chosen by the planner; architecture is not hand-tuned (see exercise-01 §2.4); rationale in `evidence_slice.md` §3.2 | `evidence` |
| 7. Human-AI team performance | Radiologist-in-the-loop review step is the intended use; measurement of clinician + model combined performance is a deferral row | `deferred-to-clinical` (owner: clinical lead) |
| 8. Clinically-relevant conditions | Per-class Dice + HD95 on the frozen eval split; worst-slice floors on sub-cohorts (body-size, scanner-make) | `evidence` |
| 9. Clear, essential info to users | Labeling draft naming operating range, known failure modes, radiologist-review requirement | `deferred-to-regulatory` (owner: regulatory lead) |
| 10. Deployed monitoring + re-training | PCCP (`pccp.yaml`) names monitoring telemetry, drift gates, and the modification protocol | `evidence` |

Rows marked `deferred-*` must have a named owner outside the ML
engineer's scope. "Deferred" without an owner is rejected by the
review bot.

### 2.6 PCCP (`pccp.yaml`)

The FDA's PCCP guidance describes three components a
manufacturer must author:

1. A **description of the planned modifications** — what may
   change about the device post-market without triggering a new
   submission.
2. A **modification protocol** — the methods that will be used to
   verify each modification, including data management,
   re-training, verification, labelling updates, and
   implementation controls.
3. An **impact assessment** — the benefits and risks of allowing
   the modifications to proceed under the PCCP.

Source: *Marketing Submission Recommendations for a Predetermined
Change Control Plan for Artificial Intelligence-Enabled Device
Software Functions,* FDA guidance (final, 2024).
<https://www.fda.gov/regulatory-information/search-fda-guidance-documents/predetermined-change-control-plans-artificial-intelligence-enabled-device-software-functions>.

A minimum viable modification catalog for the running example:

```yaml
pccp:
  device: spleen_seg_v1.0.0
  authored_by: ml-engineer-lead + regulatory-lead
  modifications:

    - id: MOD-001
      title: Periodic retraining on updated patient data
      description: >
        Re-run nnU-Net plan + 5-fold CV on an enlarged training
        set. Architecture, loss, and the preprocessing pipeline
        are frozen; the only changes are the training data and
        the planner's data-driven choices (patch size, spacing).
      modification_protocol:
        data_management:
          - training-data additions cleared via the data-quality
            SOP; no data overlap with any test/eval split
          - demographic breakdown recomputed for the enlarged set
        retraining:
          - nnU-Net v2 planner re-run with --verify_dataset_integrity
          - 5-fold cross-validation on the new split
        verification:
          - per-class Dice must meet or exceed the frozen floor in
            configs/msd_task09_spleen.yaml (dice_mean_floor: 0.92)
          - HD95 mean ceiling (5.0 mm) must still be satisfied
          - worst-slice floors from evidence_slice.md §4.3 must
            still be satisfied
        labeling:
          - no change to labeling unless performance exceeds
            published range by > 2 Dice points
        implementation:
          - model binary and config hash logged; previous version
            retained for rollback
      impact_assessment:
        benefit: Retraining on enriched population keeps the
          model aligned with the deployed population
        risk: Performance regression on a cohort; mitigated by
          worst-slice floors + rollback

    - id: MOD-002
      title: Site-specific intensity-window adjustment
      description: >
        Adjust the Hounsfield-window used in ScaleIntensityRanged
        for sites whose scanner-make systematically skews HU.
      modification_protocol:
        data_management:
          - calibration phantom scans from the site
          - audit log entry naming the site and the HU shift
        retraining:
          - no retraining; preprocessing-only modification
        verification:
          - re-run eval on the site's validation set; Dice floor
            must still be met
        labeling:
          - site-specific intensity window recorded in the
            installation log
        implementation:
          - deployed as a config override; original window remains
            the default
      impact_assessment:
        benefit: Correct behaviour on sites with scanner-specific
          calibration offsets
        risk: Site-specific overfit; mitigated by cross-site hold-
          out monitoring (see MOD-003)

    - id: MOD-003
      title: Monitoring-based retraining trigger
      description: >
        Post-market performance monitoring on anonymised production
        inputs; retraining is triggered if monthly rolling mean
        Dice on a labeled QA subset falls below the floor.
      modification_protocol:
        monitoring:
          - labeled QA subset refreshed quarterly from new sites
          - rolling 30-day Dice mean reported to the ML-engineer
            team and the clinical lead
        retraining:
          - MOD-001 is the retraining protocol invoked
        verification:
          - MOD-001's verification section applies
      impact_assessment:
        benefit: Earlier detection of drift
        risk: Monitoring data mis-labeling; mitigated by QA audit

  out_of_scope_modifications:
    - architecture change (e.g., switching from nnU-Net to
      transformer segmentation): requires new submission
    - broadening the intended use to pediatric or non-contrast CT:
      requires new submission
    - changing the intended user from radiologist to
      non-radiologist clinician: requires new submission
```

Structural requirements the catalog commits to:

1. Every modification has an **id**, a **description**, a
   **modification protocol** (with the sub-sections the FDA
   guidance names), and an **impact assessment**.
2. `out_of_scope_modifications` is an explicit list, not a silent
   omission. Reviewers want to see what the manufacturer agrees
   requires a new submission.
3. Every verification step is item-level and references the
   frozen gate in exercise-01's config so that "performance was
   verified" is auditable.

### 2.7 Intended use (`intended_use.md`)

```
Indications for use (drill example):
  The spleen_seg_v1.0.0 software is indicated for assistive
  segmentation of the spleen on contrast-enhanced abdominal
  computed tomography (CT) in adult patients, to support a
  licensed radiologist in volumetric measurement. The software
  is not a substitute for radiologist interpretation, is not
  intended for diagnosis, and shall not be used for pediatric
  cases, non-contrast CT, or MRI.

Intended user:
  Board-certified radiologist or radiology resident under
  attending supervision.

Intended environment of use:
  Hospital or imaging-center radiology reading room, using a
  diagnostic-grade display meeting the minimum specifications
  in the installation manual.

Known residual limitations:
  - Performance has not been established on non-contrast CT.
  - Performance has not been established on pediatric patients.
  - Performance has been characterised only on patient populations
    represented in the datasets listed in evidence_slice.md §3.1.
  - The software does not diagnose disease.
```

The intended-use statement is **narrower** than what the model
can technically do. The slice is explicit that performance
claims live inside the stated indications only.

### 2.8 Governance mapping

| Requirement | How this slice satisfies it |
|---|---|
| NIST AI RMF **Govern 1.4** — accountability | Each slice row has a named owner; sign-off is two-signature (ML engineer + regulatory lead) |
| NIST AI RMF **Govern 3.2** — risk management across lifecycle | PCCP is the post-market risk register; GMLP checklist is the development register |
| NIST AI RMF **Measure 2.1 / 2.3** — identify + evaluate performance metrics | Evidence rows point to `results/eval_summary.json` from exercise-01, with per-class Dice + HD95 |
| NIST AI RMF **Measure 2.5** — robustness and shift | Worst-slice floors on scanner-make and body-size cohorts |
| OWASP ML Top 10 **ML06** — model and data provenance | MSD dataset version pinned; nnU-Net plan + trainer names recorded; model + config + eval-split hashes logged |
| OWASP ML Top 10 **ML08** — model skewing / drift | MOD-003 names the drift monitor and the retraining trigger |
| MITRE ATLAS — technique: *ML Supply Chain Compromise* | SBOM committed; dependencies pinned; GMLP principle 2 row enforces it |

---

## 3. Validation steps

1. **Evidence links resolve.** Every evidence path in
   `gmlp_checklist.md` and `pccp.yaml` opens a real file. A CI
   check runs `yq` and markdown link-check over the slice.
2. **SaMD scope consistency.** `samd_scope.md` and
   `intended_use.md` agree on modality, anatomy, intended user,
   and exclusions; a mismatch is a protocol failure.
3. **GMLP coverage.** All ten principles have an entry. A missing
   principle row is rejected.
4. **PCCP out-of-scope list present.** `pccp.yaml` has a non-empty
   `out_of_scope_modifications` list; a PCCP that claims to cover
   all possible modifications is rejected.
5. **Item-level evidence pinning.** Every "evidence" row that
   cites a metric does so by `results/eval_summary.json` path +
   anchor + config hash. A free-text citation ("the model is
   accurate") is rejected.
6. **Train / test independence check.** CI script verifies no
   `PatientID` overlap across folds; a shared ID is a GMLP
   principle 4 failure.
7. **Sign-off trail.** Two-signature rule: ML engineer who filled
   it and regulatory lead who reviewed it. Unsigned slices are
   not admissible.
8. **Diff the slice on every release.** A release candidate's
   slice is diffed against the prior release; any
   previously-`evidence` row that regresses to `deferred` or
   `not-applicable` requires a release-blocker entry.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Three columns separated** — SaMD scope, GMLP, PCCP are not collapsed | collapsed | one | two | three, with per-document files |
| **Intended-use fence** — scope statement is used by every evidence citation | missing | present | present + used by evidence | present + used + referenced from PCCP |
| **GMLP checklist** — all 10 principles, each with evidence or named deferral | missing | partial | all 10 present | all 10 + per-row owner + link checker |
| **Item-level evidence** — perception metrics come from exercise-01's frozen eval | model-level | partial | item-level | item-level + hash + eval-split version |
| **PCCP structure** — description + modification protocol + impact assessment per modification | missing | protocol missing | all three parts present | all three + explicit out-of-scope list |
| **Reproducibility** — slice can be re-assembled from the referenced files | missing | partial | reproducible | reproducible + CI check |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Claiming PCCP covers architecture changes (the FDA guidance is
  explicit that fundamental changes fall outside a PCCP's scope).
- A GMLP principle 4 violation: patient-level data leakage across
  training and test.
- Evidence cited against a data split that falls outside the
  intended-use fence.
- A "deferred" row with no named owner.
- Treating analytical validation (item-level Dice) as clinical
  validation. Clinical validation is a separate deliverable that
  the clinical lead signs.

---

## 5. Common mistakes

1. **Collapsing GMLP and PCCP.** GMLP governs how the model was
   developed; PCCP governs what post-market changes are
   pre-authorised. A single document invariably gets half-credit
   for each.
2. **Overclaiming indications for use.** The intended-use
   statement is a *restriction*, not an aspiration. Writing "may
   be used in any abdominal CT setting" is both outside the
   evidence and a route to a Warning Letter.
3. **Using inferred demographics as if they were self-reported.**
   GMLP principle 3 requires the training and test population to
   be representative; demographics inferred from pixels are not
   representation evidence.
4. **PCCP without an out-of-scope list.** The FDA guidance expects
   the manufacturer to declare what falls outside the PCCP.
   Silence reads as overreach.
5. **PCCP modifications without verification protocols.** "We
   will retrain" is not a modification protocol. "We will retrain
   with the frozen data-management SOP, re-run the planner, and
   verify against `dice_mean_floor: 0.92`" is.
6. **Dropping clinical validation into the ML engineer's slice.**
   Clinical validation (does the device improve clinician
   decision-making) is downstream of analytical validation (is
   the model accurate). The ML engineer provides the latter and
   explicitly hands off the former.
7. **Reporting "accuracy" instead of per-class Dice.** For
   segmentation the clinically meaningful quantity is per-class
   Dice (and HD95); aggregated accuracy is dominated by
   background and misleads reviewers.
8. **Forgetting labelling (principle 9).** The FDA expects
   labelling that tells the clinician what the model does and
   does not do. A slice without a labelling row sends the
   regulatory lead back to engineering for it.

---

## 6. References

Official FDA / joint guidance:

- U.S. FDA. *Software as a Medical Device (SaMD).*
  <https://www.fda.gov/medical-devices/digital-health-center-excellence/software-medical-device-samd>.
- IMDRF. *Software as a Medical Device (SaMD): Key Definitions*
  and *Possible Framework for Risk Categorization and
  Corresponding Considerations* (IMDRF/SaMD WG/N10 and N12).
  <https://www.imdrf.org/documents/software-medical-device-samd>.
- U.S. FDA / Health Canada / MHRA. *Good Machine Learning
  Practice for Medical Device Development: Guiding Principles.*
  2021.
  <https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles>.
- U.S. FDA. *Marketing Submission Recommendations for a
  Predetermined Change Control Plan for Artificial Intelligence-
  Enabled Device Software Functions.* Final guidance.
  <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/predetermined-change-control-plans-artificial-intelligence-enabled-device-software-functions>.

Governance frameworks:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Upstream exercises that feed the slice:

- [exercise-01](../exercise-01-monai-nnunet-medical-segmentation-walkthrough/SOLUTION.md)
  — `results/eval_summary.json`, `configs/msd_task09_spleen.yaml`,
  model binary hash, GMLP principle 4 CV-fold check.
