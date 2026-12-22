# Exercise 01 — CV Roadmap for One Organisation

Module: `mod-112-staff-scope-cv-program-leadership`
Type: design exercise (worked roadmap + decision rationale + grading rubric; no new model code required)

---

## 1. Solution overview

The deliverable is a **12-month, portfolio-scope CV roadmap** for a
single named organisation. The roadmap is written at *staff
altitude*: the unit of planning is the **bet** (a defended body of
work worth a half to a full engineer-year), not the sprint ticket.
The roadmap is wrapped in the vocabulary a staff-scope ML
engineer is accountable for — risk, stakeholder commitments,
governance evidence — rather than pure feature lists.

The running example is a mid-sized logistics operator,
**NorthStar Freight (fictional)**, whose portfolio already
contains three production CV systems:

- `yard_mgmt_v2` — a container-yard detection + OCR system
  deployed at four hubs.
- `dock_safety_v1` — a dock-door workplace-safety monitor (PPE +
  near-miss alerting) in pilot at one hub.
- `doc_capture_v3` — an edge-OCR system running on handheld
  scanners for bill-of-lading capture.

Design claims the roadmap commits to:

1. **One organisation, one roadmap.** The roadmap is scoped to
   NorthStar's portfolio. Industry-wide "trends" are inputs,
   not deliverables.
2. **Bets, not features.** Each row is a 2-6 month bet with an
   owner, a decision gate, and a kill criterion. A roadmap
   without kill criteria is a wish-list.
3. **Every bet names its risk register link.** Risks live in the
   portfolio-scope risk register from
   [exercise-04](../exercise-04-portfolio-scope-cv-risk-register/SOLUTION.md);
   the roadmap points at it rather than restating risks.
4. **The roadmap is a two-way contract.** It commits engineering
   to what it will build *and* commits leadership to the
   headcount, data, and governance support each bet depends on.
   Missing dependencies are not "stretch" — they are gating.
5. **Governance evidence is scheduled, not retrofitted.** Every
   bet that touches a high-risk use case has a line item for
   the NIST AI RMF `Govern/Map/Measure/Manage` evidence the
   program will produce, scheduled before launch.

Output artifacts (all in-repo markdown + YAML):

- `roadmap.md` — the 12-month narrative roadmap.
- `bets.yaml` — one YAML block per bet (machine-readable).
- `dependencies.md` — the leadership-side commitments the
  roadmap depends on.
- `decision_log.md` — the "why this and not that" record for
  every bet that was considered and rejected.
- `governance_schedule.md` — per-bet AI RMF evidence schedule.

---

## 2. Worked implementation

### 2.1 Framing: what a staff-scope CV roadmap is

A staff-scope roadmap is **not**:

- a Gantt chart of tickets (that is the engineering-manager's
  delivery plan, downstream of this document);
- a vision statement (that is the director's artefact, upstream
  of this document);
- a technology scouting report (that is an input, not an output).

A staff-scope roadmap **is**:

- a defended list of **bets** the organisation will make with
  its CV engineering capacity over the planning window;
- a **decision log** explaining why each bet was chosen over
  alternatives;
- a **dependency contract** stating what the rest of the
  organisation must deliver for the bets to land;
- a **governance schedule** stating what AI-risk-management
  evidence will be produced per bet, aligned with the NIST AI
  RMF categories.

### 2.2 Portfolio inventory

Before authoring any new bet, the roadmap starts with the
*current state* of the portfolio. Without this, new bets are
authored in a vacuum.

| System | Deployment state | Business owner | SLO freshness | Last governance review |
|---|---|---|---|---|
| `yard_mgmt_v2` | GA at 4 hubs | yard-ops-dir | 2026-11 | 2026-Q3 |
| `dock_safety_v1` | Pilot at 1 hub | safety-dir | 2026-10 | not-yet-reviewed |
| `doc_capture_v3` | GA on 1,800 handhelds | doc-ops-dir | 2026-09 | 2026-Q2 |

This inventory is the *baseline*. Every proposed bet is either
**maintenance** of a baseline system, an **extension** of one, a
**new system**, or a **retirement**.

### 2.3 Decision frame

For each candidate bet the staff engineer scores four
dimensions before admitting it to the roadmap:

1. **Business case strength.** What decision does the sponsor
   make differently if this bet succeeds, and is the sponsor
   on record requesting it?
2. **Technical risk.** Is there a reference system (from an
   adjacent industry, a published benchmark, a prior internal
   prototype) that de-risks the core CV component?
3. **Governance risk.** Does the bet touch a regulated or
   safety-critical use case? If yes, which NIST AI RMF
   categories are in scope and what evidence is required?
4. **Dependency risk.** Can the bet be delivered with current
   data, labelling, infra, and headcount, or does it require
   leadership-side investment?

A bet that scores "high" on business case and "medium or lower"
on all three risk dimensions is a strong candidate. A bet with
high business case but high governance *or* dependency risk
either (a) gets a de-risking spike bet scheduled first, or
(b) is deferred.

### 2.4 The 12-month plan (`roadmap.md`)

The plan is organised in two halves. H1 is biased to maintenance
and de-risking; H2 is biased to new capability.

#### H1 (months 1–6)

| Bet | Type | Owner (eng lead) | Business sponsor | Gate at month | Governance scope |
|---|---|---|---|---|---|
| **B1. `yard_mgmt_v2.1` corruption-robustness hardening** | maintenance | yard-perception-tl | yard-ops-dir | M3 — ImageNet-C–style corruption sweep passes v2 floor | NIST `Measure 2.5` (robustness) |
| **B2. `dock_safety_v1` demographic audit + remediation** | maintenance + governance | safety-perception-tl | safety-dir | M4 — audit report + mitigation plan sign-off | NIST `Measure 2.11` (bias), OWASP ML05 |
| **B3. `yard_mgmt_v3` spike: multimodal VLM for container-damage narration** | de-risking | vlm-tl | yard-ops-dir | M6 — go / no-go on full build | NIST `Map 1.1` (context) |
| **B4. `doc_capture_v3.1` edge-latency regression kill** | maintenance | edge-perf-tl | doc-ops-dir | M3 — P95 latency regression resolved | NIST `Measure 2.3` (perf) |

#### H2 (months 7–12)

| Bet | Type | Owner (eng lead) | Business sponsor | Gate at month | Governance scope |
|---|---|---|---|---|---|
| **B5. `yard_mgmt_v3` full build (conditional on B3 go)** | new | yard-perception-tl | yard-ops-dir | M11 — pilot at 1 hub | NIST `Map/Measure/Manage` full |
| **B6. `dock_safety_v2` multi-hub rollout** | extension | safety-perception-tl | safety-dir | M12 — GA at 3 additional hubs | NIST `Manage 4.1` (monitoring) |
| **B7. Promotion-rubric + paper-reading program** (this module's own exercises 02 + 05) | program leadership | staff-eng | eng-director | M9 — program adopted | NIST `Govern 1.4` |
| **B8. Retirement: legacy `yard_mgmt_v1` decommission** | retirement | yard-perception-tl | yard-ops-dir | M8 — v1 off | NIST `Manage 2.4` (decommission) |

#### Kill criteria (sample; the full table is per-bet)

| Bet | Kill if … |
|---|---|
| B1 | Corruption floor cannot be reached without > 3-point mAP regression on clean eval |
| B3 | VLM narration false-positive rate on damage adjudication exceeds operator tolerance by M6 |
| B5 | Pilot hub rejects system (safety, latency, or UX blocker unresolved at M10) |
| B6 | Multi-hub monitoring reveals a cohort regression that cannot be remediated in 30 days |

Kill criteria are *pre-registered*. A staff engineer who cannot
state what would cause them to kill a bet has not understood
the bet.

### 2.5 Bet schema (`bets.yaml`)

Every bet in `roadmap.md` has a machine-readable record:

```yaml
bets:
  - id: B3
    title: yard_mgmt_v3 spike — multimodal VLM for container-damage narration
    type: de-risking                   # maintenance | extension | new | retirement | de-risking | program
    scope: yard_mgmt
    sponsor:
      role: yard-ops-dir
      ask: >
        Reduce manual container-damage report writing time at
        intake. Pre-registered success metric: 50% median
        reduction in adjudicator minutes-per-container, measured
        on a 200-container labelled sample.
    engineering_lead: vlm-tl
    team_size_fte: 2.0
    duration_months: 4
    gate:
      month: 6
      criterion: >
        Prototype narration is accurate enough (≥ 0.85 agreement
        with adjudicator on a 200-container labelled sample) and
        hallucination rate on held-out imagery is ≤ 2%.
      decision: go / no-go for full build (B5)
    kill_criteria:
      - Narration disagreement with adjudicator > 25% on the 200-container sample
      - Operator-side latency ask (< 2 s per container) unachievable on current edge class
    dependencies:
      data:
        - 2,000 adjudicated container-damage images with free-text narrations
          (owner: yard-ops-data-steward)
      infra:
        - VLM serving stack in the staging environment (owner: ml-platform)
      governance:
        - NIST Map 1.1 context statement authored before spike start
      headcount:
        - 1 adjudicator-SME embedded 10% time for 4 months
    risk_register_links:
      - R-14 (vendor-VLM hallucination on damage class)
      - R-22 (data-labelling drift in adjudicator annotations)
    governance:
      nist_rmf:
        map: Map 1.1, Map 2.3
        measure: Measure 2.6
        manage: not-yet-in-scope
      owasp_ml_top10:
        - ML06 (model and data provenance)
      mitre_atlas:
        - deferred to full build (B5)
    status: proposed
```

The schema is the contract. A proposed bet that omits a
required section is rejected by the review bot.

### 2.6 Dependencies (`dependencies.md`)

The dependency contract names what leadership — not engineering
— must deliver. Omissions make the roadmap theatre.

Representative entries:

| Dependency | Owner | Needed by | Bets blocked | Status |
|---|---|---|---|---|
| 2,000 adjudicated damage images | yard-ops-data-steward | M2 | B3 | at-risk (1,100 so far) |
| Dedicated labelling budget ($55k) | eng-director | M2 | B2, B3 | approved |
| ML-platform VLM serving slot | ml-platform-lead | M5 | B3, B5 | committed |
| Safety-director sign-off on multi-hub rollout criteria | safety-dir | M6 | B6 | pending |
| Legal review of damage-narration liability wording | legal-partner | M10 | B5 | pending |

The dependency list has an **"at-risk"** column that is read
weekly. A dependency that stays at-risk for two consecutive
reporting cycles becomes a kill-criterion trigger.

### 2.7 Decision log (`decision_log.md`)

Every bet admitted to the roadmap has a sibling decision in the
log. Bets considered and **rejected** are also logged.

```
Decision: Admit B3 (yard_mgmt_v3 VLM spike) as a de-risking bet.
Date: 2026-11-15
Options considered:
  A. Full build now           -> Rejected. Vendor-VLM hallucination
                                 rate on damage class is unknown.
                                 High risk of a $400k build landing
                                 on an unbudgetable accuracy floor.
  B. Spike + conditional build (chosen). De-risks the narration-
     accuracy question in ~4 months at 2 FTE; the go/no-go gate is
     the only commitment made in H1.
  C. Defer entirely           -> Rejected. Sponsor has pre-recorded
                                 the automation case; no other bet
                                 serves yard-ops in H1.
Why B:
  - Spending 2 FTE × 4 months on the uncertainty is cheaper than
    ~ 6 FTE × 6 months on an unbudgeted build.
  - The go/no-go gate gives the sponsor a defensible stop point
    and gives engineering a pre-registered kill criterion.
Signed: staff-eng (roadmap author), eng-director (approver).
```

A roadmap without a decision log drifts: within a quarter, no one
remembers why the retired option was retired, and the discussion
re-opens monthly.

### 2.8 Governance schedule (`governance_schedule.md`)

Per bet, a schedule of AI-RMF evidence with named owners. The
schedule is a *schedule*, not a checklist: every evidence row
has a due month and a sign-off role.

```
B3. yard_mgmt_v3 VLM spike
  Map 1.1 (context & intended use)       -> M1  — staff-eng
  Map 2.3 (risk tolerances)              -> M2  — eng-director + safety-dir
  Measure 2.6 (safety)                   -> M4  — safety-perception-tl
  (Manage evidence deferred to B5 build.)

B5. yard_mgmt_v3 full build (conditional on B3)
  Manage 2.1 (deployment plan)           -> M8  — ml-platform-lead
  Manage 2.4 (model retirement plan)     -> M8  — vlm-tl
  Manage 4.1 (post-deploy monitoring)    -> M10 — vlm-tl
```

This schedule is the artefact a staff-scope engineer uses to
answer the "where is the AI RMF evidence for this program?"
question from legal or executive stakeholders.

### 2.9 How the roadmap reads at the three audiences

The *same* roadmap is read differently by each stakeholder:

- **Engineers** read `bets.yaml`: dependencies, kill criteria,
  schema.
- **Engineering leadership** reads `roadmap.md` + `dependencies.md`:
  what is committed, what leadership owes.
- **Non-engineering leadership** reads the top of `roadmap.md`
  (the portfolio inventory and the two-column H1/H2 tables),
  plus `decision_log.md` for "why".

Writing one artefact three times for three audiences is the
mistake [exercise-03](../exercise-03-cross-audience-briefing-pack/SOLUTION.md)
addresses with a layered briefing pack. The roadmap is the
*source of truth* the briefing pack projects from.

---

## 3. Validation steps

1. **Portfolio inventory present and current.** Every deployed
   CV system in the organisation appears in the inventory table
   with its last governance-review date; omission is a blocker.
2. **Every bet has an owner, a gate, and a kill criterion.** A
   bet missing any of the three is not a bet; it is a wish.
3. **Every bet has a sponsor.** The sponsor is a named role
   outside engineering who has pre-recorded the ask.
4. **Every bet with governance scope has a schedule row.** A bet
   marked `governance.nist_rmf: Map 1.1` in `bets.yaml` must
   appear in `governance_schedule.md` with a due month.
5. **Dependency contract has an at-risk column that is actually
   used.** A dependency table with all "approved" entries at
   roadmap kickoff is almost always a dependency table that has
   not been reviewed.
6. **Decision log covers rejected options.** A log that only
   records accepted bets is a memory of good news; the rejected
   options are where the value lives.
7. **Bets fit the capacity envelope.** Sum of `team_size_fte ×
   duration_months` across all bets in a quarter must not exceed
   the engineering headcount × utilisation assumption documented
   at the top of `roadmap.md`.
8. **Kill criteria are testable.** "Model is bad" fails. "mAP at
   IoU=0.5 drops more than 3 points vs. v2 baseline on the
   frozen eval split" passes.
9. **Diff on every quarterly review.** A roadmap that has not
   changed in six months is not a working roadmap; it is wall
   art. Every deletion (retired bet) should have a decision-log
   entry.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Portfolio inventory** — current state is baseline-visible | missing | listed | listed + governance review dates | listed + review dates + SLO freshness |
| **Bets are bets, not features** — scope, duration, FTE, gate | missing structure | partial | all four fields | all four + kill criterion |
| **Sponsor + engineering-lead per bet** — both named | neither | one | both | both + sponsor ask pre-recorded |
| **Kill criteria** — pre-registered and testable | absent | vague | testable | testable + tied to monitored metric |
| **Dependencies as a contract** — leadership-side commitments named with owner | missing | listed | with owner | with owner + at-risk column + weekly read |
| **Decision log** — admitted *and* rejected options recorded with reasons | missing | accepted only | accepted + rejected | accepted + rejected + sign-off |
| **Governance schedule** — NIST AI RMF evidence scheduled per bet | missing | mentioned | per-bet | per-bet + per-row owner + due month |

Automatic failures:

- Any bet without a sponsor.
- Any bet without a kill criterion.
- Any bet that depends on leadership deliverables that are not
  enumerated in `dependencies.md`.
- Total bet effort exceeds documented engineering capacity.
- Governance schedule missing for any bet whose scope touches a
  high-risk use case (per NIST AI RMF `Map 1.1` categories
  identified for the bet).

---

## 5. Common mistakes

1. **Writing a vision, not a roadmap.** A roadmap whose top line
   is "we will be the industry leader in container-damage
   automation" tells engineering nothing. The bet, the owner,
   the gate, and the kill criterion are the roadmap.
2. **Features instead of bets.** A row labelled "ship v2 of the
   yard model" is not a bet. A row labelled "B1 — reach
   corruption floor X with Y FTE by M3, kill if …" is.
3. **No kill criteria.** The staff-scope test: can you name the
   observation that would cause you to shut the bet down? If
   not, you cannot name success either.
4. **Treating dependencies as engineering's problem.** Data
   availability, labelling capacity, legal review — these are
   leadership deliverables that engineering *consumes*. A
   roadmap that silently absorbs them is a roadmap that will
   quietly slip.
5. **Governance retrofit.** Authoring NIST AI RMF `Map/Measure`
   evidence the week before launch is a bad plan; scheduling it
   in parallel with engineering is a workable one.
6. **Capacity math by hope.** Summing FTE × months and finding
   the sum within the envelope by rounding down — or by not
   summing at all — is how roadmaps slip. The envelope is a
   constraint, not a guideline.
7. **One document for three audiences.** Engineers need
   `bets.yaml`, leadership needs `roadmap.md` + `dependencies.md`,
   executives need the top of `roadmap.md`. Collapsing all three
   into a slide deck loses the dependency contract — the part
   leadership actually owes back.
8. **Decision amnesia.** Six months later, someone asks "why
   didn't we just build it in H1?" If the decision log doesn't
   answer, the conversation re-opens and burns another week.

---

## 6. References

Governance frameworks (official sources):

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE. *ATLAS — Adversarial Threat Landscape for
  Artificial-Intelligence Systems.* <https://atlas.mitre.org/>.

Sibling exercises in this module:

- [exercise-03 — cross-audience briefing pack](../exercise-03-cross-audience-briefing-pack/SOLUTION.md)
- [exercise-04 — portfolio-scope CV risk register](../exercise-04-portfolio-scope-cv-risk-register/SOLUTION.md)
- [exercise-05 — CV-engineer promotion rubric authoring](../exercise-05-cv-engineer-promotion-rubric-authoring/SOLUTION.md)

Local context:

- NorthStar Freight is an illustrative organisation used only
  inside this exercise set. Any resemblance to a real operator
  is coincidental, and every number in the worked plan is
  drill-only.
