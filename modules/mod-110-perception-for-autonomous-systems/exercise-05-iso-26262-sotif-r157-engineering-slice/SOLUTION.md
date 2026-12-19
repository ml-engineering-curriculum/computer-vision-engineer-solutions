# Exercise 05 — ISO 26262 + SOTIF + R157 ML-Engineering Evidence Slice

Module: `mod-110-perception-for-autonomous-systems`
Type: design exercise (safety-case evidence worksheet + argument
template + grading rubric; no new model code required)

---

## 1. Solution overview

The deliverable is a **thin evidence slice** of a safety case for
the perception stack built in
[exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md)
to
[exercise-03](../exercise-03-isaac-sim-sim-to-real-recipe/SOLUTION.md),
written against three standards that any production
automotive-perception team must satisfy simultaneously:

- **ISO 26262:2018** — *Road vehicles — Functional safety.* The
  standard for freedom from unreasonable risk due to *malfunctioning*
  electrical / electronic system behaviour. The ML engineer's slice
  lives mostly in Part 6 (software) and Part 8 (supporting
  processes).
  <https://www.iso.org/standard/68383.html>.
- **ISO 21448:2022** — *Road vehicles — Safety of the intended
  functionality (SOTIF).* The standard for hazards that arise *without*
  a malfunction — i.e., when the system is working as designed but
  the design has gaps against the real world. SOTIF is where almost
  every perception-ML hazard lives.
  <https://www.iso.org/standard/77490.html>.
- **UN Regulation No. 157** — *Uniform provisions concerning the
  approval of vehicles with regards to Automated Lane Keeping
  Systems (ALKS)*, UNECE.
  <https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks>.

The exercise's job is *not* to write a full safety case. The job
is to author one **evidence slice** — the specific worksheet an
ML engineer fills in and signs — that a safety case can cite.

Design claims the slice commits to:

1. **ISO 26262, SOTIF, and R157 ask different questions.** Keeping
   the three columns separate prevents a team from double-counting
   one piece of evidence toward three different gates.
2. **Perception-model evidence is item-level, not model-level.**
   An "80% mAP" number by itself is not evidence. Evidence is
   "mAP ≥ 0.42 on the frozen eval split from exercise-01, with
   worst-slice floors satisfied, measured on a release-candidate
   model binary whose hash is logged."
3. **SOTIF triggering conditions are the ML engineer's main
   deliverable.** Section 7 of ISO 21448 describes the
   identification and evaluation of triggering conditions — the
   specific real-world combinations (weather, geometry, agent
   behaviour) that cause the model to fail. The ML engineer owns
   the catalog.
4. **R157 constrains the ODD, which constrains the ML engineer.**
   UN R157 defines the operational-design-domain (ODD) constraints
   under which the ALKS may operate. Any evidence the ML engineer
   produces is scoped to that ODD; metrics computed outside the ODD
   are supporting information, not R157 evidence.

Output artifacts (all in-repo markdown + YAML):

- `evidence_slice.md` — the narrative evidence slice, filled
  against the module's running perception stack.
- `triggering_conditions.yaml` — the SOTIF triggering-condition
  catalog, machine-readable.
- `odd_statement.md` — the R157-aligned ODD scope for the
  evidence.
- `safety_argument.md` — a Goal-Structuring-Notation-style tree
  that ties the evidence back to top-level claims.
- `checklist/iso_26262_part6.md` — the Part-6 software-process
  checklist filled with "evidence | not-applicable | deferred" per
  item.
- `checklist/sotif_section7.md` — the triggering-condition
  worksheet.
- `checklist/r157_odd_items.md` — the ODD scoping items.

---

## 2. Worked implementation

### 2.1 Scope: what a slice is and is not

A full safety case for an automotive ALKS is a multi-year, multi-
team artifact. The *ML-engineering slice* is the subset that:

- names the perception component under argument,
- names the frozen eval splits and metrics that constitute its
  item-level performance evidence,
- names the triggering conditions the ML engineer has catalogued
  and the mitigations in place,
- names the ODD within which the evidence is valid,
- and, for each ISO-26262 Part-6 and ISO-21448 Section-7 item,
  either points at the evidence or marks it `not-applicable` or
  `deferred-to-team` with a named owner.

The slice is *not*:

- a replacement for a certified safety engineer's sign-off;
- a FuSa / SOTIF assessment report for type-approval;
- a complete technical file for R157 approval.

The slice is the ML engineer's input *into* those documents.

### 2.2 The three columns

| Standard | Question it asks | ML-engineer slice |
|---|---|---|
| ISO 26262:2018 Part 6 | Is the software developed under a process that gives confidence it is free from systematic malfunctioning behaviour? | Evidence that training, evaluation, verification, and release went through a traceable process with versioned artefacts |
| ISO 21448:2022 Section 7 | Have we identified and mitigated triggering conditions that cause unsafe behaviour of the intended functionality? | Triggering-condition catalog + per-condition mitigation + evidence of residual risk |
| UN R157 | Does the system operate only within an approved ODD, and does it meet the behaviour requirements within that ODD? | ODD statement + evidence that the perception component's evaluation is bounded to the ODD |

A piece of evidence that "closes" a SOTIF triggering condition
(e.g., "the model was finetuned on fog imagery, and foggy-slice
mAP is now within gate") does **not** close the matching Part-6
item. Part-6 asks about the development process that produced the
fine-tune; SOTIF asks about the residual risk. Both are required.

### 2.3 Running example

The running example is the stack from exercises 01–03:

- **Perception component.** `perception_v3.2`, a BEV fusion
  detector + occupancy predictor.
- **Operating environment.** Highway ALKS at speeds up to the
  R157 regulatory maximum. Daylight and good-weather day-one;
  night and rain in a subsequent release.
- **Interfaces.** The output is the perception contract from
  [exercise-06](../exercise-06-perception-contract-to-autonomy-team/SOLUTION.md).
- **Eval splits.** `nuscenes v1.0 mini_val` (walkthrough),
  `nuscenes v1.0 val` (full).

### 2.4 ODD statement (`odd_statement.md`)

A minimum viable ODD statement for the running example:

```
Operational Design Domain (ODD) — perception_v3.2

Road type:            divided highway, ≥ 2 lanes per direction
Speed range:          0 – 60 km/h (R157 ALKS Level 3 boundary)
Weather:              dry, ≥ 500 m visibility
Lighting:             daylight (sun elevation ≥ 10°)
Road users:           cars, trucks, motorcycles, pedestrians at
                      road edge (no on-roadway pedestrians)
Geography:            countries where R157 is adopted; left/right
                      driving configured per unit
Exclusions:           tunnels longer than 500 m, construction
                      zones, emergency scenes, snow, ice,
                      sensor-obstructing precipitation
Degradation triggers: any sensor's self-diagnostic reports a
                      non-OK state; ego-pose uncertainty exceeds
                      the bound in the perception contract
```

The ODD is the fence. Every metric in the evidence slice is
computed *within* this fence; evidence computed outside is
labelled "supporting" and does not count toward the R157
column.

### 2.5 Triggering conditions (`triggering_conditions.yaml`)

The SOTIF taxonomy distinguishes four cells (safe + unsafe)
×(known + unknown). Section 7 asks the team to move items from
"unsafe unknown" to "unsafe known" through analysis and testing,
then from "unsafe known" to "safe known" through mitigation.

A minimum viable catalog for the running example:

```yaml
triggering_conditions:
  - id: TC-001
    description: >
      Low-contrast shadowed pedestrian near guardrail at dawn /
      dusk; detector confidence drops below usable threshold.
    scenario_source: nuScenes dawn/dusk subset + Isaac-Sim
      synthetic shadow sweep (exercise-03)
    mitigation:
      - added synthetic shadow sweep to training mix (50/50)
      - raised confidence threshold on pedestrian class to
        gate sanity against LiDAR occupancy evidence
    residual_risk: medium
    evidence:
      - results/eval_summary.json#dawn_slice
      - results/sim_to_real_report.json
    owner: perception-lead
    status: mitigated

  - id: TC-002
    description: >
      Heavy specular reflection on wet road at dusk; camera lane-
      line visibility collapses; fusion must fall back to LiDAR +
      map.
    scenario_source: nuScenes rain subset (out of ODD day-one,
      documented for future ODD expansion)
    mitigation: scenario placed OUTSIDE the ODD for v3.2;
      degradation trigger on rain-sensor engages planner
      fallback
    residual_risk: accepted-via-ODD-exclusion
    evidence:
      - odd_statement.md#weather
    owner: perception-lead
    status: scoped-out

  - id: TC-003
    description: >
      Cut-in vehicle at <10 m with partial LiDAR occlusion; BEV
      occupancy must flag the voxel column even without complete
      detection.
    scenario_source: nuScenes cut-in scenes + Isaac-Sim
      cut-in sweep
    mitigation:
      - joint training with occupancy head (exercise-02)
      - planner contract requires both detection AND occupancy
        to be clear before executing lateral manoeuvre
        (exercise-06)
    residual_risk: medium
    evidence:
      - results/occ_summary.json#cut_in_slice
    owner: perception-lead + autonomy-lead
    status: mitigated

  - id: TC-004
    description: >
      Rare class (motorcycle with trailer) at mid-range.
    scenario_source: nuScenes class-imbalance analysis;
      synthetic sweep plans in next release
    mitigation: known gap; raised ODD exclusion is not acceptable
      because motorcycles are in-ODD
    residual_risk: high
    evidence: null
    owner: perception-lead
    status: open
```

Three structural requirements the catalog commits to:

1. Every triggering condition has an **owner** and a **status**.
   "Open" with a named owner is better than silently ignored.
2. Every mitigated condition cites **evidence** by file + anchor.
   A mitigation claim without a linked evidence file is caught
   by the review bot.
3. `scoped-out` is an allowed status only if the condition is
   placed **outside** the ODD and a degradation trigger engages a
   fallback.

### 2.6 ISO 26262 Part 6 slice (`checklist/iso_26262_part6.md`)

Part 6 is the software-process standard. The ML-engineer slice
does not own every clause; it owns the clauses that change when
the "software" is a trained model.

Representative items the slice fills in:

| Clause (abbrev.) | ML-engineer evidence or note |
|---|---|
| **6.5.4 Software architectural design** | Backbone + heads from exercises 01–02; interface to planner from exercise-06. |
| **6.6 Unit design and implementation** | Model-training code under version control with hashed training-data references (from exercise-03) and a pinned framework version. |
| **6.7 Software unit verification** | Unit tests on the loader, calibration round-trip, overfit-one-batch (from exercise-01 §3). |
| **6.8 Software integration and verification** | Joint-training ablation table (exercise-02 §3), sim-to-real report (exercise-03 §2.5). |
| **6.9 Verification of software safety requirements** | Release-gate decision matrix for mAP / NDS / occupancy mIoU on the frozen eval split, with worst-slice floors. |
| **8.10 Management of safety-related items** | Perception contract versioning (exercise-06); model binary hash + eval-split hash logged at release. |

> **Pin-before-merge note.** The ML engineer's slice does not
> replace the canonical ASIL-decomposition arguments owned by the
> functional-safety team. The clause names and numbers above are
> from the ISO 26262:2018 structure; the exact wording and
> sub-clauses should be read against the organisation's licensed
> copy of the standard before publishing the full safety case.

For items where the slice does not contribute, the checklist
entry is `not-applicable` or `deferred-to-functional-safety-team`,
with a named owner.

### 2.7 R157 ODD items (`checklist/r157_odd_items.md`)

UN R157 is specific about what must be demonstrated within the
ODD. The ML-engineer slice contributes to a subset:

- **R157 § 5.1 Operating conditions.** Match the ODD statement.
- **R157 § 5.2 System behaviour.** The perception contract names
  degradation triggers; the metric gates evaluate behaviour under
  normal operation.
- **R157 § Annex 4 Audit of validation.** The slice contributes
  the release-time evaluation report and the reproducibility
  evidence from exercise-01 §3.4.

> **Pin-before-merge note.** UN R157 is a living regulation —
> the version cited in the ODD statement must match the version
> in force at the time of type approval. The 2021 release and
> subsequent amendments (e.g., the 2022 amendment expanding to
> higher-speed scenarios) are in play; pin the amendment in the
> ODD statement before using this evidence slice in a real
> approval.

### 2.8 Safety argument template (`safety_argument.md`)

The slice uses a Goal-Structuring-Notation (GSN)-style tree. GSN
is the format most referenced in UK / European safety-case
practice; it is not mandated by ISO 26262, but is widely used in
practice to make arguments traceable.

```
G1: perception_v3.2 is acceptably safe within its stated ODD.
├── S1: argument over functional, SOTIF, and regulatory concerns
│   ├── G2: software is developed under an ISO-26262-compatible
│   │       process
│   │   └── Sn1: ISO 26262 Part-6 checklist (evidence_slice §2.6)
│   ├── G3: known triggering conditions are mitigated or scoped
│   │       out (SOTIF)
│   │   └── Sn2: triggering_conditions.yaml, every row either
│   │           `mitigated` or `scoped-out`
│   └── G4: perception operates within the R157 ODD and meets
│           in-ODD performance
│       ├── Sn3: odd_statement.md
│       └── Sn4: release-gate report on in-ODD eval split
└── A1: assumption — downstream autonomy consumes the perception
        contract (exercise-06) without violating its behaviour
        contract
```

Every leaf is an evidence file or a named checklist item. An open
`status` in `triggering_conditions.yaml` propagates up and makes
G3 "unsatisfied"; the slice is not signed until G3 is satisfied
or the open item is formally accepted with a named risk owner
outside the ML engineer's scope.

### 2.9 Governance mapping

| Requirement | How this slice satisfies it |
|---|---|
| NIST AI RMF **Govern 1.4** — accountability for measurement | Each triggering condition has a named owner |
| NIST AI RMF **Govern 3.2** — risk management across lifecycle | SOTIF catalog is the long-tail risk register; ISO 26262 checklist is the process register |
| NIST AI RMF **Measure 2.5** — evaluation of robustness and shift | In-ODD eval + sim-to-real delta are the evidence for TC-001 / TC-003 |
| NIST AI RMF **Measure 2.7** — validation of AI system security | MITRE ATLAS techniques below are explicitly addressed |
| OWASP ML Top 10 **ML08** — Model skewing | Quarterly re-audit of eval split against production (same as mod-108 exercise-01) |
| OWASP ML Top 10 **ML06** — model and data provenance | Evidence files cite artefact hashes |
| MITRE ATLAS — *Sensor spoofing* / *Evade ML model* | Explicit triggering conditions + degradation triggers in the perception contract |

---

## 3. Validation steps

1. **Evidence links resolve.** Every evidence path in
   `triggering_conditions.yaml` and the GSN tree opens a real
   file with a real anchor. A CI check runs `yq` over the YAML
   and asserts each path + anchor exists in the repo.
2. **ODD statement consistency.** Every `scoped-out` triggering
   condition is justified by a corresponding exclusion in
   `odd_statement.md`. A `scoped-out` row with no matching ODD
   exclusion is a protocol failure.
3. **Metric-in-ODD check.** The release-gate report cited for G4
   is computed on a split filtered to the ODD. A gate computed on
   data outside the ODD is caught by a label-based audit of the
   split.
4. **Residual-risk completeness.** Every triggering condition has
   a `residual_risk` field with a value from a fixed enum (`low`,
   `medium`, `high`, `accepted-via-ODD-exclusion`). A missing or
   free-text value is rejected.
5. **Argument coverage.** Every ISO 26262 Part-6 clause the slice
   claims to address resolves to at least one evidence item or
   an explicit `not-applicable` with a named owner.
6. **Sign-off trail.** The slice has a two-signature rule: the ML
   engineer who filled it and the functional-safety representative
   who reviewed it. Unsigned slices are not admissible evidence.
7. **Diff the slice on every release.** A release candidate's
   slice is diffed against the previous release's slice; any
   previously-`mitigated` row that regresses to `open` requires
   an entry in the release-blocker log.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Three columns separated** — ISO 26262, SOTIF, R157 are not collapsed | collapsed | one | two | three, with per-standard checklists |
| **ODD statement** — scope is named + referenced from evidence | missing | present | present + used by evidence | present + used + referenced from GSN |
| **Triggering-condition catalog** — structured, owner, status, mitigation, evidence | missing | partial | catalog present | catalog + residual-risk enum + CI link check |
| **Item-level evidence** — perception metrics come from the frozen eval runs | model-level | partial | item-level | item-level + hash + eval-split version |
| **GSN tree** — explicit argument, leaves are evidence | missing | prose only | tree present | tree + leaf links + G3-blocks-sign-off rule |
| **Reproducibility** — slice can be re-assembled from the referenced files | missing | partial | reproducible | reproducible + CI check |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Citing a safety-case claim backed by evidence from outside the
  ODD.
- `scoped-out` status without a matching ODD exclusion.
- A triggering condition with no owner.
- An ISO 26262 clause closed by SOTIF evidence (or vice versa).
- An "evidence" link that resolves to a draft or an uncommitted
  file.

---

## 5. Common mistakes

1. **Writing one safety argument for all three standards.** ISO
   26262, SOTIF, and R157 are three regulators with three
   questions. A single collapsed document invariably gets
   half-credit from each and full-credit from none.
2. **"The model is 95% accurate" as evidence.** Model-level
   numbers are supporting; item-level evidence (specific split,
   specific hash, specific worst-slice floor) is what the safety
   case cites.
3. **SOTIF triggering conditions written as marketing.** "The
   system handles complex scenes" is not a triggering condition.
   TC-001 above (low-contrast shadowed pedestrian near guardrail
   at dawn/dusk) is — it is specific, falsifiable, and ownable.
4. **ODD stated after the fact.** A fenced ODD is half the
   argument; a team that writes the ODD *after* all evaluations
   are run is almost always fitting the fence to the evidence.
   Write the ODD first; evaluate against the fence.
5. **Deferring everything.** `deferred-to-functional-safety-team`
   on every clause is not a slice. The slice is evidence the ML
   engineer *owns* and *can produce today*; genuine deferrals are
   allowed, but they have named owners.
6. **R157 cited without the amendment.** The regulation is
   amended frequently; citing "R157" without the amendment leaves
   reviewers unable to verify. Pin the amendment.
7. **Evidence links to files that get overwritten.** A triggering
   condition citing `results/eval_summary.json` without a release
   tag will break when the next release writes over the file.
   Pin by release tag or by hash.
8. **Confusing performance evidence with safety evidence.** A
   model that is 99% accurate can still have an unmitigated
   triggering condition that produces a catastrophic failure in
   one-in-ten-thousand frames. Headline metrics + triggering
   conditions are complementary, not substitutable.

---

## 6. References

Official standards:

- ISO 26262:2018. *Road vehicles — Functional safety.*
  <https://www.iso.org/standard/68383.html>. The ML-engineer
  slice touches Part 6 (software) and Part 8 (supporting
  processes).
- ISO 21448:2022. *Road vehicles — Safety of the intended
  functionality (SOTIF).*
  <https://www.iso.org/standard/77490.html>. Section 7 defines
  the triggering-condition process the slice fills in.
- United Nations Economic Commission for Europe. *UN Regulation
  No. 157 — Uniform provisions concerning the approval of
  vehicles with regards to Automated Lane Keeping Systems (ALKS).*
  <https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks>.

Governance frameworks:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Argument / notation:

- Goal Structuring Notation Community Standard, Version 3.
  <https://scsc.uk/r141C:1>. GSN is the de-facto argument
  notation used in the slice's `safety_argument.md`.

Upstream exercises that feed the slice:

- [exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md)
  — frozen `fusion_mini.yaml` and `results/eval_summary.json`.
- [exercise-02](../exercise-02-bev-and-occupancy-prediction-recipe/SOLUTION.md)
  — `results/occ_summary.json`, joint-training ablation.
- [exercise-03](../exercise-03-isaac-sim-sim-to-real-recipe/SOLUTION.md)
  — `results/sim_to_real_report.json` for triggering conditions
  informed by synthetic sweeps.
- [exercise-06](../exercise-06-perception-contract-to-autonomy-team/SOLUTION.md)
  — the contract's degradation-trigger and ODD fields are the
  runtime enforcement of the slice's claims.
