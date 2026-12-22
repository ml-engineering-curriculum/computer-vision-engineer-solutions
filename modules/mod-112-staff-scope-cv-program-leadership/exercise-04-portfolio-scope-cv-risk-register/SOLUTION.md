# Exercise 04 — Portfolio-Scope CV Risk Register

Module: `mod-112-staff-scope-cv-program-leadership`
Type: design exercise (filled risk register + authoring procedure + grading rubric; no new model code required)

---

## 1. Solution overview

The deliverable is a **portfolio-scope CV risk register** for the
set of production CV systems a staff engineer is accountable for.
"Portfolio-scope" means the register is **not** per-model; one
row names a risk and the systems it touches, so that cross-system
patterns (shared dependencies, shared vendors, shared datasets)
are legible in one place.

The register is authored against three canonical frameworks:

- **OWASP Machine Learning Security Top 10** — ML-specific
  adversary-driven risks.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — the technique catalogue describing
  adversary behaviours against ML systems.
  <https://atlas.mitre.org/>
- **NIST AI Risk Management Framework (AI RMF 1.0)** — the
  lifecycle-wide governance frame (Govern / Map / Measure /
  Manage).
  <https://www.nist.gov/itl/ai-risk-management-framework>

The register sits upstream of the [roadmap](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md)
and the [briefing pack](../exercise-03-cross-audience-briefing-pack/SOLUTION.md);
roadmap bets reference register row ids, and L1/L2 of the
briefing pack project severity-H rows into the executive
narrative. The [paper-reading cadence](../exercise-02-monthly-paper-reading-cadence-template/SOLUTION.md)
is one of the register's input channels.

Design claims the register commits to:

1. **One row per risk, not one row per system.** A risk that
   touches three systems appears once and lists the three. The
   alternative (per-system registers) hides shared exposure.
2. **Every risk carries a framework triple-map.** Each row
   lists its mapping to OWASP ML Top 10, MITRE ATLAS, and NIST
   AI RMF categories (in that order). A row with no mappings
   is either out-of-scope or mis-classified.
3. **Severity has an ordinal scale with named thresholds.** H
   / M / L are defined by observable criteria, not by
   intuition, so cross-reviewer severity agrees.
4. **Every risk has a mitigation owner *and* a monitoring
   signal.** A risk whose mitigation is "vigilance" is not a
   managed risk. The monitoring signal has an owner who sees
   it on a defined cadence.
5. **Risks can be closed — explicitly.** A closed row has a
   dated close-reason and a monitoring signal that confirms
   the closure. Closed rows are not deleted; they are retained
   for audit and for the pattern of "closed → re-opened".
6. **The register is diffable.** The register is a markdown +
   YAML file in the repo. Changes are reviewed; the diff is
   the audit trail.

Output artifacts:

- `register.yaml` — the machine-readable register (the source
  of truth).
- `register.md` — the human-readable rendering (regenerated
  from `register.yaml`).
- `severity_scale.md` — the published H/M/L thresholds.
- `mitigation_playbooks/` — one file per mitigation named in
  the register.
- `monitoring_signals.md` — the monitoring signals index
  (owner, cadence, dashboard / query link).
- `authoring_procedure.md` — the procedure for adding,
  reclassifying, and closing rows.
- `framework_crosswalk.md` — a one-page table showing
  OWASP ML Top 10 ↔ MITRE ATLAS ↔ NIST AI RMF coverage, so a
  reviewer can see the gaps.

---

## 2. Worked implementation

### 2.1 Scoping decisions

Three decisions precede the first row:

- **What is in portfolio scope?** The register covers models
  the staff engineer is accountable for. Vendor-hosted
  third-party services that we *consume* are in scope only
  for the risks we can affect: our prompt, our input
  validation, our output routing. The vendor's own training
  risks are out-of-scope and flagged in `framework_crosswalk.md`
  as such.
- **What time horizon?** The register covers risks live now,
  and risks whose preconditions are expected inside 12 months.
  Hypothetical far-future risks ("a nation-state attacker
  fine-tunes our model against us") are documented in a
  separate "watch list," not the register, so the register
  stays actionable.
- **What is a "risk" vs. an "issue"?** An **issue** is already
  observed in production and is being worked. The register
  tracks **risks** (not-yet-observed); open issues are tracked
  in the engineering ticket system and link into the register.

### 2.2 Severity scale (`severity_scale.md`)

Severity is ordinal (H / M / L). Each level has observable
thresholds so two staff engineers rate the same risk the same way.

```markdown
# CV Risk Register — severity scale

Severity combines likelihood and impact *as currently monitored*.
If a mitigation is planned but not yet implemented, the
severity is the *un-mitigated* rating.

## High (H)
Triggers at least one of:
- A safety-sensitive, regulated, or high-dollar decision is
  informed by the system, and the risk could cause the system
  to produce a demonstrably wrong output without being caught
  by current monitoring.
- A security-sensitive adversary action (data poisoning, model
  extraction, model inversion revealing PII) is documented as
  feasible on the current deployment configuration, with no
  compensating control in place.
- A governance obligation is unmet (missing NIST AI RMF
  Govern/Measure evidence that a reviewer could reasonably
  require).

## Medium (M)
Triggers at least one of:
- The risk is real and has a workable mitigation plan whose
  landing date is ≤ 2 quarters away, and compensating controls
  reduce the current exposure window.
- Monitoring is in place and the current signal has not
  triggered.

## Low (L)
Triggers all of:
- Mitigation is live.
- Monitoring is live, with a known alert threshold and a named
  on-call rotation.
- Any residual exposure is documented in the labeling or model
  card of the affected system(s).
```

A severity rating without a line pointer into this document is
rejected.

### 2.3 Row schema (`register.yaml`)

The register is YAML to keep it machine-checkable. The schema:

```yaml
risks:
  - id: R-<zero-padded integer>
    title: <one-line, specific>
    description: >
      Several sentences. What the risk is; what would cause it
      to materialise; what the first observable consequence
      would be.
    systems_affected:
      - <system id — e.g., yard_mgmt_v2>
    severity:
      current: H | M | L
      rationale: <1–2 sentences, pointing at severity_scale.md>
      last_reviewed: <YYYY-MM-DD>
    framework_mapping:
      owasp_ml_top10:
        - <e.g., ML06 — Model and Data Provenance>
      mitre_atlas:
        - <tactic or technique>
      nist_rmf:
        govern: <category id(s) or none>
        map:    <category id(s) or none>
        measure:<category id(s) or none>
        manage: <category id(s) or none>
    mitigations:
      - id: MIT-<id>
        state: planned | in-progress | live | retired
        owner: <role>
        playbook: mitigation_playbooks/<file>.md
        landing_date: <YYYY-MM-DD or null>
    monitoring:
      - signal_id: MON-<id>
        description: <what is monitored>
        source: <dashboard, query, log stream>
        owner: <role>
        cadence: real-time | hourly | daily | weekly | monthly
        alert_threshold: <value or rule>
    linked:
      bets:       [ <bet id> ]
      issues:     [ <ticket id> ]
      governance: [ <evidence path> ]
    status: open | closed
    close:
      date: <YYYY-MM-DD or null>
      reason: <text or null>
      confirming_signal: <MON-id or null>
    history:
      - date: <YYYY-MM-DD>
        change: created | reclassified | mitigation-added | closed | re-opened
        note: <text>
```

Invariants on the schema:

- `framework_mapping` must have at least one non-empty entry
  across the three frameworks.
- `mitigations` must include at least one entry whose `state`
  is `planned` or later.
- `monitoring` must include at least one signal with a named
  owner.
- A row with `severity.current: H` must have at least one
  `linked.bets` entry *or* a `mitigations` row in `planned`
  state with a `landing_date` ≤ 90 days away.
- Closed rows retain all fields plus `close` block with a
  `confirming_signal`.

### 2.4 Representative rows

The rows below are drill-grade illustrations for the
NorthStar Freight running example. Numbers and system names
are from the exercise set, not from any real operator. The
illustrative sample shown here is a subset of the full
register; the running example's register additionally
includes `R-05` (robustness-floor staleness, closed by
exercise-02's paper-cadence refresh), `R-07` (demographic-
audit methodology gap, resolving via B2), `R-17` (vendor-VLM
hallucination on container-damage narration, open and gated
by B3), and `R-22` (adjudicator-annotation drift on the B3
narration training set, open), which is why those ids appear
in the roadmap (exercise-01), the paper-cadence template
(exercise-02), and the executive briefing (exercise-03) even
though their full rows are not reproduced in the sample
below. All four share this register's schema and governance.

```yaml
risks:

  # Data-provenance / supply-chain risk ---------------------
  - id: R-06
    title: Unsigned dependency in the yard_mgmt serving image
    description: >
      A third-party post-processing library in the yard_mgmt
      serving container is pinned by version but not by hash
      and not covered by the SBOM. A compromised upstream
      release could be pulled during a rebuild without
      detection.
    systems_affected: [yard_mgmt_v2, yard_mgmt_v3_spike]
    severity:
      current: M
      rationale: >
        Feasible attack vector documented in MITRE ATLAS as
        ML Supply Chain Compromise. Current exposure is
        limited because serving images are rebuilt on a
        quarterly cadence and compared against the last known
        SBOM, but the detection is manual.
      last_reviewed: 2026-12-10
    framework_mapping:
      owasp_ml_top10:
        - ML06 — Model and Data Provenance
      mitre_atlas:
        - ML Supply Chain Compromise
      nist_rmf:
        govern:  [1.4, 2.1]
        map:     []
        measure: [2.6]
        manage:  [2.1]
    mitigations:
      - id: MIT-06A
        state: planned
        owner: ml-platform-lead
        playbook: mitigation_playbooks/sbom_and_pin_by_hash.md
        landing_date: 2027-02-15
    monitoring:
      - signal_id: MON-06A
        description: >
          CI check that verifies every runtime dependency in
          the serving image is present in the committed SBOM
          and pinned by hash.
        source: ci/sbom_check pipeline
        owner: ml-platform-lead
        cadence: real-time
        alert_threshold: any dependency missing from SBOM
    linked:
      bets:       [B3, B5]
      issues:     []
      governance: [governance/sbom_policy.md]
    status: open
    close:
      date: null
      reason: null
      confirming_signal: null
    history:
      - date: 2026-10-01
        change: created
        note: identified during the B3 spike kick-off review.

  # Data-poisoning / drift risk ----------------------------
  - id: R-08
    title: Labelling drift in dock-safety near-miss adjudicator
    description: >
      Near-miss labels for dock_safety_v1 are produced by
      rotating adjudicators. A pattern of inter-adjudicator
      disagreement on a specific class (forklift proximity)
      could skew the training set before it is detected.
    systems_affected: [dock_safety_v1]
    severity:
      current: M
      rationale: >
        Pre-registered inter-adjudicator-agreement signal
        exists but the alert threshold is not yet tuned; a
        drift episode could last up to two weeks before being
        detected.
      last_reviewed: 2026-12-05
    framework_mapping:
      owasp_ml_top10:
        - ML02 — Data Poisoning (unintentional)
        - ML08 — Model Skewing / Drift
      mitre_atlas:
        - Poison Training Data (adjacent — unintentional
          drift rather than adversary-driven)
      nist_rmf:
        govern:  []
        map:     [1.1]
        measure: [2.11]
        manage:  [4.1]
    mitigations:
      - id: MIT-08A
        state: in-progress
        owner: safety-perception-tl
        playbook: mitigation_playbooks/adjudicator_agreement_gate.md
        landing_date: 2027-01-15
    monitoring:
      - signal_id: MON-08A
        description: >
          Cohen's kappa on a double-adjudicated 5% sample of
          weekly near-miss labels, surfaced on the safety
          dashboard.
        source: dashboards/dock_safety/adjudicator_agreement
        owner: safety-perception-tl
        cadence: weekly
        alert_threshold: kappa < 0.70 for any two consecutive weeks
    linked:
      bets:       [B2]
      issues:     []
      governance: [governance/dock_safety/labelling_sop.md]
    status: open

  # Adversarial-input risk ---------------------------------
  - id: R-11
    title: Adversarial perturbation of dock PPE classification
    description: >
      PPE-compliance classification on dock_safety_v1 is a
      binary gate whose output could influence an operator
      alert. A worker (or a bad-faith third party) could use
      clothing with an adversarial print to suppress alerts.
    systems_affected: [dock_safety_v1]
    severity:
      current: H
      rationale: >
        Safety-sensitive alert, no current adversarial
        robustness evaluation, and the risk is operationally
        plausible.
      last_reviewed: 2026-12-10
    framework_mapping:
      owasp_ml_top10:
        - ML01 — Input Manipulation Attack
      mitre_atlas:
        - Craft Adversarial Data
        - Evade ML Model
      nist_rmf:
        govern:  []
        map:     [2.3]
        measure: [2.7]
        manage:  [2.2]
    mitigations:
      - id: MIT-11A
        state: planned
        owner: safety-perception-tl
        playbook: mitigation_playbooks/adversarial_robustness_eval.md
        landing_date: 2027-01-30
      - id: MIT-11B
        state: planned
        owner: safety-dir
        playbook: mitigation_playbooks/operator_review_rate.md
        landing_date: 2027-01-15
    monitoring:
      - signal_id: MON-11A
        description: >
          Random-sample operator review of PPE-negative
          alerts; audits a fraction of negatives until the
          robustness eval lands.
        source: dashboards/dock_safety/review_rate
        owner: safety-dir
        cadence: daily
        alert_threshold: review rate < 10% of negatives
    linked:
      bets:       [B2]
      issues:     []
      governance: [governance/dock_safety/model_card.md]
    status: open

  # Model-inversion / privacy risk -------------------------
  - id: R-14
    title: Face-adjacent features leaking from doc_capture_v3
    description: >
      doc_capture_v3 runs OCR on bills-of-lading. Operators
      sometimes capture frames containing their own faces at
      the edge of the scanner's FOV. Even though the model
      does not perform face recognition, cached intermediate
      features could in principle be inverted by an attacker
      with model access.
    systems_affected: [doc_capture_v3]
    severity:
      current: M
      rationale: >
        Exposure requires model access we currently prevent at
        the edge-device level; the risk is Medium because the
        access control is strong but the model itself has no
        inversion-resistance property.
      last_reviewed: 2026-11-18
    framework_mapping:
      owasp_ml_top10:
        - ML03 — Model Inversion
        - ML06 — Model and Data Provenance
      mitre_atlas:
        - Exfiltration via ML Inference API
      nist_rmf:
        govern:  [1.5]
        map:     [2.3]
        measure: [2.9]
        manage:  [2.3]
    mitigations:
      - id: MIT-14A
        state: live
        owner: edge-platform-lead
        playbook: mitigation_playbooks/edge_model_signing_and_access.md
        landing_date: 2026-09-01
      - id: MIT-14B
        state: planned
        owner: doc-perception-tl
        playbook: mitigation_playbooks/fov_cropping_at_capture.md
        landing_date: 2027-03-01
    monitoring:
      - signal_id: MON-14A
        description: >
          Signed-model attestation at edge start-up; any
          unsigned model binary is logged and alerts
          edge-platform on-call.
        source: edge_platform/attestation_logs
        owner: edge-platform-lead
        cadence: real-time
        alert_threshold: any unsigned-binary log
    linked:
      bets:       []
      issues:     []
      governance: [governance/doc_capture/model_card.md]
    status: open

  # Example of a closed risk -------------------------------
  - id: R-02
    title: Train/eval patient overlap in medical-imaging prototype
    description: >
      Early prototype used a subject-level split that was
      implemented at the image level rather than the patient
      level, creating potential train/eval leakage.
    systems_affected: [medical_imaging_prototype_v0]
    severity:
      current: L
      rationale: >
        Mitigation live and confirmed by two independent
        auditors.
      last_reviewed: 2026-10-30
    framework_mapping:
      owasp_ml_top10:
        - ML06 — Model and Data Provenance
      mitre_atlas: []
      nist_rmf:
        govern:  []
        map:     []
        measure: [2.3]
        manage:  []
    mitigations:
      - id: MIT-02A
        state: live
        owner: med-perception-tl
        playbook: mitigation_playbooks/patient_level_split_check.md
        landing_date: 2026-09-15
    monitoring:
      - signal_id: MON-02A
        description: >
          CI check verifying that no PatientID crosses
          training and evaluation folds.
        source: ci/patient_level_split_check
        owner: med-perception-tl
        cadence: real-time
        alert_threshold: any overlap
    linked:
      bets: []
      issues: []
      governance: [governance/medical_imaging/split_policy.md]
    status: closed
    close:
      date: 2026-10-30
      reason: >
        Mitigation implemented, verified in CI, and audited
        by two reviewers.
      confirming_signal: MON-02A
    history:
      - date: 2026-08-01
        change: created
        note: identified during initial eval review.
      - date: 2026-09-15
        change: mitigation-added
        note: MIT-02A implemented and merged.
      - date: 2026-10-30
        change: closed
        note: confirmed by MON-02A after 6 weeks of clean runs.
```

Noteworthy structural points in the examples above:

- **Multi-framework mappings are the default.** R-11
  (adversarial) maps to OWASP ML01, two MITRE ATLAS
  techniques, and three NIST AI RMF categories at once; no
  single frame is sufficient.
- **Closed rows are kept.** R-02 is `status: closed` but
  retained with its full history, so a future reviewer can see
  the arc.
- **Unintentional data poisoning is modelled as adjacent to
  MITRE's adversary-driven poisoning.** The row is explicit
  about the adjacency — "unintentional drift rather than
  adversary-driven" — so a reader does not treat it as an
  adversary scenario.
- **Mitigations without playbooks are prohibited.** Every
  mitigation points at a playbook file; an abstract "we will
  harden it" is not accepted.

### 2.5 Framework crosswalk (`framework_crosswalk.md`)

A one-page table lets a reviewer see portfolio-wide coverage
at a glance. The table is **inverted**: columns are the
framework entries, rows are the risks that touch them.

```
                 OWASP        MITRE ATLAS       NIST RMF
                 ML01 ML02 ML03 ML05 ML06 ML08 | Supply | Craft Adv | Evade | Inv   | Govern 1.4 | Map 1.1 | Measure 2.X
R-06                        x              x    x
R-08              x    x              x                                       x          x         x        2.11
R-11       x                                        x        x        x
R-14            x               x                                       x        1.5     2.3       2.9
R-02                     x                                                                         2.3
...
```

Empty columns are not always bugs — not every portfolio needs
every category — but a review pass asks "why is this column
empty on a program of this size?" and gets a documented
answer or a new row.

### 2.6 Mitigation playbooks (`mitigation_playbooks/`)

Each named mitigation has a one-file playbook. Minimal
template:

```markdown
# <mitigation id> — <short title>

- Owner: <role>
- State: planned | in-progress | live | retired
- Risks addressed: R-<id>, R-<id>, ...

## 1. Pre-conditions
What must be true for this playbook to apply.

## 2. Steps
Numbered. Each step has an owner and an observable
"complete when" criterion.

## 3. Verification
How we know the playbook *landed* (not "ran"). References the
monitoring signal that confirms the mitigation is live.

## 4. Rollback
What we do if the mitigation causes a regression.

## 5. Cost + dependencies
Headcount, data, infra, budget. If a playbook has unmet
dependencies, the register is updated to reflect the
dependency-side owner.
```

Playbooks are the authoritative implementation artefact; the
register's `mitigations[].state` field mirrors their state.

### 2.7 Monitoring signals (`monitoring_signals.md`)

A register row can have multiple signals; signals can be
shared across rows. The signals file is the index.

```
| signal_id | watches risks | source | owner | cadence | alert threshold |
|-----------|---------------|--------|-------|---------|-----------------|
| MON-02A   | R-02          | ci/patient_level_split_check | med-perception-tl | real-time | any overlap |
| MON-06A   | R-06          | ci/sbom_check | ml-platform-lead | real-time | dep missing from SBOM |
| MON-08A   | R-08          | dashboards/dock_safety/adjudicator_agreement | safety-perception-tl | weekly | kappa < 0.70 (two consecutive weeks) |
| MON-11A   | R-11          | dashboards/dock_safety/review_rate | safety-dir | daily | review rate < 10% of negatives |
| MON-14A   | R-14          | edge_platform/attestation_logs | edge-platform-lead | real-time | any unsigned-binary log |
```

The index exists so the staff engineer can answer "who gets
paged if R-11 moves?" in one lookup.

### 2.8 Authoring procedure (`authoring_procedure.md`)

The procedure is short so the register is actually used, not
only reviewed.

```
Add a row
1. Draft in register.yaml with status: open, severity rated
   against severity_scale.md.
2. Fill at least one entry in framework_mapping across the
   three frameworks.
3. Attach at least one planned (or further-along) mitigation
   with a playbook stub.
4. Attach at least one monitoring signal (even if the signal
   is "manual periodic review until MIT-xxx lands").
5. Open a PR; ask for review from (a) one staff peer and
   (b) the named mitigation owner.

Reclassify a row
- Severity changes require a new history entry and an updated
  "last_reviewed" date. If severity rises, the briefing pack
  L1/L2 is updated within 24 h.

Close a row
- Requires:
    a. mitigation state == live for the key mitigation,
    b. monitoring signal with ≥ 4 weeks clean (for recurring
       signals) or an auditor sign-off (for one-shot signals),
    c. a dated close reason citing the confirming signal.

Re-open a row
- Allowed. A closed row is never deleted; re-open adds a
  history entry and resets severity based on current
  conditions.

Quarterly review
- The staff engineer walks the register row-by-row with the
  CV engineering leads.
- Every H row is pressure-tested: is the landing_date still
  real? Is the owner still correct?
- Severity is refreshed on every row.
- The framework crosswalk is re-rendered; empty-column
  explanations are refreshed.
```

### 2.9 Governance mapping (register → NIST AI RMF functions)

The register is, in NIST terms, an implementation of the
**Manage** function supported by **Govern** (accountability
for the register itself), **Map** (the context statements in
each risk description), and **Measure** (the monitoring
signals).

| NIST AI RMF | How the register satisfies it |
|---|---|
| **Govern 1.4** — accountability | Each row has an owner for mitigation and for monitoring |
| **Govern 2.1** — roles and responsibilities | `authoring_procedure.md` names the roles at each lifecycle event |
| **Map 1.1** — context | Each row's description names the system(s) and conditions |
| **Measure 2.X** — metrics | Monitoring signals ground the register in observable quantities |
| **Manage 1.x / 2.x / 4.x** — mitigation, decommissioning, continuous monitoring | Mitigations, closed-row discipline, and monitoring index |

---

## 3. Validation steps

1. **Every row has at least one mapping across the three
   frameworks.** No single-framework rows.
2. **Severity rationale resolves to a line in
   `severity_scale.md`.** Free-text "high because it feels
   high" is rejected.
3. **Every mitigation has a playbook file.** Mitigation-
   without-playbook rows are rejected.
4. **Every row has at least one monitoring signal with an
   owner and a cadence.** "Monitor via vigilance" is rejected.
5. **Closed rows retain history.** A row flipped to `status:
   closed` without a `close.confirming_signal` fails review.
6. **Portfolio-level coverage view is current.** The framework
   crosswalk is regenerated from `register.yaml` on every
   commit; a stale crosswalk is a merge blocker.
7. **H-severity rows appear in the briefing pack.** The L1/L2
   layers of the [briefing pack](../exercise-03-cross-audience-briefing-pack/SOLUTION.md)
   list every H row; a divergence is a documented bug.
8. **Quarterly review happens on the calendar.** The repo
   history shows four `last_reviewed` refreshes per year per
   row.

---

## 4. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **One row per risk** — portfolio-scope, not per-system | per-system | partial | portfolio-scope | portfolio-scope + explicit systems_affected |
| **Framework triple-map** — OWASP, ATLAS, NIST per row | none | one | two | all three |
| **Severity scale** — published, line-referenceable | missing | H/M/L only | with thresholds | with thresholds + referenced by every row |
| **Mitigation playbooks** — one file per named mitigation | none | some | all live mitigations | all mitigations incl. planned |
| **Monitoring signals** — owner + cadence + alert threshold | missing | partial | all three fields | three + index file |
| **Closed-row discipline** — close reason + confirming signal + retained history | delete on close | close without signal | close with reason | close + signal + history |
| **Authoring procedure** — defined, with per-event owners | missing | ad hoc | defined | defined + observed in repo |
| **Framework crosswalk** — portfolio coverage view | missing | per-system | portfolio table | portfolio table + empty-column rationales |

Automatic failures:

- Any open H row with no mitigation in `planned` state or
  later.
- Any row with no mapping to any of the three frameworks.
- A row whose severity rationale does not reference
  `severity_scale.md`.
- A "closed" row without a `confirming_signal`.
- Mitigations without playbook files.

---

## 5. Common mistakes

1. **Per-system risk registers.** Scope drift. The same
   vendor-dependency risk appears in three per-system
   registers with three different owners, and no one can see
   that the overall exposure is portfolio-scale. The
   portfolio-scope register is one row, one owner.
2. **Mapping to only one framework.** OWASP ML Top 10 is
   adversary-oriented; MITRE ATLAS is technique-oriented;
   NIST AI RMF is lifecycle-oriented. A risk that maps to
   only one of the three is usually misunderstood on the
   other two axes.
3. **Severity-by-feel.** H/M/L without a published scale
   drifts in six months as reviewers change. The scale +
   per-row rationale lock severity down.
4. **Mitigation as vigilance.** "The team will watch for
   this" is not a mitigation. A mitigation has a playbook,
   an owner, a landing date, and a verification step.
5. **Monitoring signals without owners.** A signal that
   nobody is paged on is a signal that will not be noticed.
   Every signal has a role, not a team, as owner.
6. **Deleting closed rows.** Closed rows are evidence; a
   re-opened risk is a signal in itself. Retention is
   non-negotiable.
7. **Confusing issues with risks.** An issue in production
   is tracked in the engineering ticket system; the register
   tracks not-yet-observed risks. Collapsing the two inflates
   the register and buries the signal.
8. **Treating "model inversion" as hypothetical.** Operators
   capturing incidental PII at the edge of the camera FOV is
   a routine real-world scenario; declaring model inversion
   risks out-of-scope because "no attacker will go to that
   trouble" misses the point.
9. **Framework crosswalk by hand.** Rendering the crosswalk
   from `register.yaml` ensures it stays current. A
   hand-maintained crosswalk is stale within a quarter.
10. **No "close observable".** Closing a row because "we
    believe it's fixed" is not evidence; the confirming
    signal is.

---

## 6. References

Official frameworks:

- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE. *ATLAS — Adversarial Threat Landscape for
  Artificial-Intelligence Systems.* <https://atlas.mitre.org/>.
- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.

Sibling exercises in this module:

- [exercise-01 — CV roadmap for one organisation](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md)
- [exercise-02 — monthly paper-reading cadence template](../exercise-02-monthly-paper-reading-cadence-template/SOLUTION.md)
- [exercise-03 — cross-audience briefing pack](../exercise-03-cross-audience-briefing-pack/SOLUTION.md)

Related solutions in other modules:

- [mod-108 exercise-06 — CV model card and dataset card template](../../mod-108-cv-evaluation-robustness-and-safety/exercise-06-cv-model-card-and-dataset-card-template/SOLUTION.md)
  — a closed risk's mitigation often lands in the model card.

Local context:

- System names (`yard_mgmt_v2`, `dock_safety_v1`,
  `doc_capture_v3`, etc.) come from the NorthStar Freight
  running example in
  [exercise-01](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md);
  all numbers are drill-only.
- OWASP category numbering follows the OWASP ML Top 10
  project page as the authoritative source; where numbering
  evolves across OWASP revisions, treat the project page as
  the current index of record.
