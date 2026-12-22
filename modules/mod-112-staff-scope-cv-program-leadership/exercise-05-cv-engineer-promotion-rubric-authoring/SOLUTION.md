# Exercise 05 — CV-Engineer Promotion Rubric Authoring

Module: `mod-112-staff-scope-cv-program-leadership`
Type: design exercise (filled promotion rubric + authoring procedure + grading rubric for the rubric; no new model code required)

---

## 1. Solution overview

The deliverable is a **CV-engineer promotion rubric** for a
single organisation, authored by a staff-scope CV engineer.
The rubric is the written artefact that calibrates what
"ready for the next level" means for a computer-vision
engineer in that organisation.

Rubric authoring at staff altitude is **not** a copy-edit of
a generic ML-engineering ladder. It is three decisions:

1. **Which dimensions matter for *this* CV program.** A team
   whose CV systems inform safety-sensitive decisions
   weights robustness, governance evidence, and
   human-in-the-loop design differently from a team
   producing creative image generation tooling.
2. **How "staff-scope" is observable.** The step from senior
   to staff is the hardest to rubric. The exercise's job is
   to turn "staff is one of those," "staff multiplies the
   team," and other folklore into observable artefacts the
   candidate produces.
3. **How bias is minimised in calibration.** The rubric is
   worthless if two calibration reviewers read the same
   packet and arrive at different levels. The procedure for
   calibration is as important as the rubric itself.

The running example assumes an organisation whose CV
portfolio is the NorthStar Freight one established in
[exercise-01](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md):
safety-adjacent (`dock_safety`), operations-critical
(`yard_mgmt`), and edge-deployed (`doc_capture`). That mix
implies the rubric emphasises robustness, governance
evidence, latency / edge discipline, and partner coordination.

Design claims the rubric commits to:

1. **Dimensions are explicit and portfolio-driven.** Eight
   dimensions, chosen for the program; each with four levels
   (Junior / Mid / Senior / Staff). A ninth "Principal"
   level is drafted as a *stretch* but is not required for
   promotion to Staff.
2. **Levels are described by observable artefacts, not
   adjectives.** "Can own a CV pipeline" is replaced by "has
   shipped at least one CV pipeline from spec to production,
   with model card and monitoring in place; the spec, the
   pipeline, and the monitoring are linked by paths."
3. **Promotion to Staff requires *cross-program* evidence.**
   A promotion from Senior to Staff cannot be justified
   solely by in-program depth. Evidence from at least one
   adjacent program is required, and the exercise says what
   counts.
4. **The rubric is paired with a *packet template*.** The
   candidate's packet is the evidence; the rubric is the
   evaluation. Rubric without packet template is
   unauditable.
5. **Calibration is part of the artefact.** The rubric
   includes the procedure for calibration meetings so two
   reviewers produce the same level on the same packet.
6. **The rubric is diffable and reviewed annually.** The
   rubric itself has a changelog; changes affect future
   cycles, not retroactive ones.

Output artifacts:

- `rubric.md` — the eight-dimension × four-level rubric.
- `packet_template.md` — the evidence packet the candidate
  submits.
- `calibration_procedure.md` — the meeting protocol that
  turns packet + rubric into a level decision.
- `authoring_procedure.md` — the procedure for revising the
  rubric and the packet template.
- `biases_and_controls.md` — the known promotion-review
  biases and the structural controls in place to reduce
  them.
- `changelog.md` — versioning for the rubric itself.

---

## 2. Worked implementation

### 2.1 Why program-specific rubric

A generic ML-engineering ladder tells the organisation
whether a candidate can be an ML engineer *somewhere*. It
does not tell the organisation whether a candidate can be a
staff CV engineer *here*. "Here" matters because:

- the **artefacts** that justify "staff" vary (a research
  org's staff candidate produces different artefacts than an
  operations-critical org's);
- the **risks** the candidate must be able to lead on vary
  (safety-adjacent programs need governance-evidence leadership;
  pure-tooling programs need platform-coupling leadership);
- the **stakeholders** vary (a staff CV engineer at NorthStar
  coordinates with safety, legal, and operations directors; at
  a product-focused org they coordinate with design and
  product).

The rubric embeds the program by choosing which dimensions
are rated and by writing level descriptions against the
program's artefact vocabulary.

### 2.2 Dimensions (why these eight)

The eight dimensions are chosen so every bet on the
portfolio-level [roadmap](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md)
exercises at least one dimension, and every category on the
[risk register](../exercise-04-portfolio-scope-cv-risk-register/SOLUTION.md)
touches at least one. The dimensions are:

1. **Problem framing** — ability to turn a sponsor's
   business ask into a CV problem statement with a
   defendable acceptance criterion.
2. **CV technical depth** — ability to design, implement,
   and debug CV pipelines across modelling, data, and
   evaluation.
3. **Evaluation and robustness** — ability to specify and
   run a frozen-split evaluation plan, robustness sweep, and
   worst-slice analysis.
4. **Production, latency, and edge** — ability to make the
   CV system work on the target serving envelope (edge or
   cloud), including cost and latency.
5. **Data engineering and governance** — ability to shape
   data pipelines, labelling, provenance, and demographic
   representation.
6. **AI risk and safety** — ability to author and operate
   against the OWASP ML Top 10 / MITRE ATLAS / NIST AI RMF
   evidence an engineering lead owns.
7. **Program leadership and communication** — ability to run
   the roadmap, briefing pack, paper-reading cadence, and
   partner coordination at staff altitude.
8. **Mentorship and multiplier effect** — ability to make
   the engineers around them better; measurable via mentee
   packets, document authorship, and review influence.

Dimensions 1–5 are **craft**; 6–7 are **coupling**; 8 is
**multiplier**. Staff-scope promotion requires strong
evidence in *all three* groups. A candidate who is excellent
on craft but has no evidence on multiplier is a Senior; a
candidate who is excellent on multiplier but weak on craft
is miscast as a CV engineer and should be evaluated against
a different ladder.

### 2.3 Level descriptions (`rubric.md`)

Levels are described with observable evidence. Representative
content for each dimension at each level follows. Each cell
tells the reader "what the candidate has shipped or written,"
not "how they feel."

#### Dimension 1 — Problem framing

| Level | Observable evidence |
|---|---|
| **Junior** | Participates in scoping discussions; translates a scoped problem into a concrete modelling task; writes down acceptance criteria that reflect what the mentor said. |
| **Mid** | Scopes a bounded CV sub-problem independently. Produces a problem statement with a *frozen* evaluation set, baseline metric, and go/no-go criterion. Negotiates scope with the sponsor's delegate. |
| **Senior** | Scopes an end-to-end CV problem. Writes an eval plan, kill criterion, and operating envelope that leadership signs off. Identifies the one or two sub-problems that are actually load-bearing and prioritises accordingly. |
| **Staff** | Scopes a *portfolio* of related CV problems (multiple bets across one or more programs). Authors the roadmap row (bet schema, gate, kill criterion, dependencies, governance scope). Rejects or defers candidate bets with a written decision log entry. |

#### Dimension 2 — CV technical depth

| Level | Observable evidence |
|---|---|
| **Junior** | Can modify training and eval code; has shipped a feature inside a senior-owned pipeline. Can describe the model family in use. |
| **Mid** | Owns a CV sub-system from design through production. Can explain and defend architecture choices (detection head family, loss, augmentation). Has debugged at least one non-trivial failure to root cause (not surface patch). |
| **Senior** | Owns an end-to-end CV pipeline in production. Has shipped a non-obvious architectural decision (e.g., swapping a planner-chosen architecture for one with a specific robustness profile) with a written rationale and A/B evidence. |
| **Staff** | Reviews CV architecture decisions *across* pipelines in the portfolio. Has authored at least one position paper or ADR-style record that other CV engineers now cite when making similar decisions. Owns the technical "North Star" for a program. |

#### Dimension 3 — Evaluation and robustness

| Level | Observable evidence |
|---|---|
| **Junior** | Can run an eval harness; reports headline metrics; understands what a train/eval split is. |
| **Mid** | Specifies eval plans at the sub-system level. Owns worst-slice reporting on at least one model. Has executed a corruption-robustness sweep (ImageNet-C-style) or an adversarial robustness baseline and interpreted the result. |
| **Senior** | Owns an evaluation plan at the pipeline level, including robustness, shift, and governance-mandated audits (e.g., demographic). Has, at least once, blocked a release on a frozen gate. |
| **Staff** | Owns the evaluation standard across the portfolio. Has authored or materially influenced the model-card / dataset-card templates the team uses. Reviews eval plans from other CV leads and signs off on release readiness in a documented review. |

#### Dimension 4 — Production, latency, and edge

| Level | Observable evidence |
|---|---|
| **Junior** | Can reproduce a training/eval run inside the serving-stack conventions. Participates in incident response. |
| **Mid** | Has moved at least one model from research to production with pinned environment, SBOM-aware dependency management, and a monitoring dashboard. Has debugged a latency or memory regression to root cause. |
| **Senior** | Owns the production envelope for an end-to-end CV pipeline (latency, cost, hardware). For an edge candidate, has shipped at least one distilled / quantised model to an edge target with measured accuracy / latency tradeoff. Has authored or tightened the monitoring SLOs. |
| **Staff** | Owns the production standard across the portfolio: serving conventions, monitoring protocol, release gate. Has authored a program-level RFC that changed serving practice across more than one pipeline. Represents the CV program in platform / infra decisions. |

#### Dimension 5 — Data engineering and governance

| Level | Observable evidence |
|---|---|
| **Junior** | Understands the labelling conventions in use. Can run a dataset audit script; understands what a patient-level (or similar) split means in the program's domain. |
| **Mid** | Owns the labelling SOP for a sub-system. Can author a dataset card for an in-scope dataset. Has detected and remediated at least one data quality issue (drift, contamination, imbalance). |
| **Senior** | Owns data strategy for a pipeline — provenance, splits, demographic representation, retention. Has authored dataset cards that are cited by the model card and the risk register. |
| **Staff** | Owns data strategy at portfolio scope. Has authored or materially contributed to the cross-program dataset governance policy, including demographic-representation targets, labelling vendor controls, and retention. |

#### Dimension 6 — AI risk and safety

| Level | Observable evidence |
|---|---|
| **Junior** | Can name the frameworks in use (OWASP ML Top 10, MITRE ATLAS, NIST AI RMF). Has filled a model-card ethical-considerations row against an existing template. |
| **Mid** | Has owned at least one mitigation playbook in the [risk register](../exercise-04-portfolio-scope-cv-risk-register/SOLUTION.md) and taken it to `live` state. Understands which of the OWASP ML Top 10 touches the sub-system they own. |
| **Senior** | Owns multiple register rows for their pipeline, including at least one that maps across all three frameworks (OWASP + ATLAS + NIST). Has blocked a release on a governance gate at least once, with a written rationale. |
| **Staff** | Owns the AI risk posture for a program or portfolio. Has authored a register row structure or a mitigation playbook family that is adopted by other CV engineers. Represents the CV program in legal / safety / audit conversations. |

#### Dimension 7 — Program leadership and communication

| Level | Observable evidence |
|---|---|
| **Junior** | Can follow a well-scoped ticket; writes clear change descriptions; attends partner syncs. |
| **Mid** | Has authored a user-facing doc (runbook, dashboard explainer, model-card section). Communicates risk and progress clearly in writing. |
| **Senior** | Owns a workstream's communication: writes the per-bet status, runs the per-bet partner meetings, drafts the L3 engineering section of the briefing pack. |
| **Staff** | Owns a portfolio's communication surfaces: the [roadmap](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md), the [paper-reading cadence](../exercise-02-monthly-paper-reading-cadence-template/SOLUTION.md), and the three-layer [briefing pack](../exercise-03-cross-audience-briefing-pack/SOLUTION.md). Has shipped at least one disagree-&-commit log entry that visibly shaped a leadership decision. |

#### Dimension 8 — Mentorship and multiplier effect

| Level | Observable evidence |
|---|---|
| **Junior** | Reviews teammates' CRs; asks grounded questions in reviews. |
| **Mid** | Has mentored a Junior through a shipped sub-system. Has authored a non-trivial piece of internal documentation that other engineers now cite. |
| **Senior** | Has mentored a Mid through a Senior-grade shipped project, with evidence that the mentee's work stands on its own. Has authored a review protocol or runbook that is adopted by the team. |
| **Staff** | Has mentored at least one engineer across the Mid → Senior transition, verified by the mentee's packet. Has shaped the team's technical review practice. Named (by multiple peers) as the engineer whose review comments improved their design the most in the past year. |

Each dimension's level descriptions share two features:

- **Verb anchoring.** "Scopes," "owns," "authors," "has
  shipped," "has blocked," "has mentored" — all observable.
- **Evidence anchoring.** Every level references an artefact
  (bet, playbook, register row, mentor packet) the candidate
  can point to.

### 2.4 Packet template (`packet_template.md`)

The candidate's packet is the evidence surface for the
rubric. Without a packet template, each promotion case is
assembled differently and the rubric cannot be applied
consistently.

```markdown
# Promotion packet — <candidate name>

Current level: <Junior | Mid | Senior>
Candidate level: <Mid | Senior | Staff>
Submission date: <YYYY-MM-DD>
Primary partner lead: <role>
Submitted by: <manager>

## 1. Summary (≤ 1 page)
2–3 paragraphs: the case, in the candidate's and manager's
voice. Does *not* describe every project; names the
dimensions where the packet is strongest.

## 2. Evidence by dimension
For each of the eight dimensions:
  - Target level
  - Supporting artefacts (3–5 links max per dimension)
      - For each artefact: path, 1-sentence summary, the
        candidate's specific contribution
  - Peer attribution (up to 2 peers describe the
    candidate's contribution on that dimension, in their
    own words, quoted)
  - Open gap (if any) and plan to close

## 3. Cross-program evidence (required for Staff candidates)
At least one artefact from a program the candidate does not
own. Examples: a review on another team's eval plan that
visibly changed the outcome; a mitigation playbook adopted
by a second pipeline; a mentor packet of an engineer in a
different sub-team.

## 4. Known rough edges
Named by the manager, in the manager's voice. A packet
without a "rough edges" section is a packet that will be
rewritten by the calibration meeting; a packet with a
thoughtful one is calibrated.

## 5. Stretch signals (optional — do not substitute for
   the required evidence above)
Early signals of the next level, if any. Not graded; used
by calibration to decide whether the candidate is early-in-
level or mid-in-level after promotion.

## 6. Provenance
Paths to every cited artefact. Every peer quote has an
attributed author.
```

Three invariants:

- **The candidate's specific contribution** is spelled out for
  each artefact. "Led the work" is not evidence; "designed
  the eval plan at `eval/plan.md`, ran the robustness sweep
  recorded at `results/robustness.json`, authored the
  release-blocking memo at `release/v3.2.md`" is.
- **Peer attribution is quoted.** Paraphrasing peer
  descriptions converts them into the manager's voice and
  removes their evidentiary value.
- **Cross-program evidence is required for Staff.** This is
  the single hardest-to-fake signal for Staff promotion.

### 2.5 Calibration procedure (`calibration_procedure.md`)

A rubric without a calibration procedure drifts within two
cycles. The procedure is:

```
Pre-meeting (1 week before)
  - Each reviewer reads the packet independently.
  - Each reviewer rates the candidate per dimension to a
    4-level target and records their rating + 1-sentence
    justification in a private rubric sheet.

Meeting (90 min)
  1. Chair reads the summary section aloud (3 min).
  2. For each dimension, in order:
     - Reviewers reveal their rating simultaneously.
     - If all reviewers agree, next dimension.
     - If reviewers disagree, chair asks the lowest rater to
       state the gap in the evidence. The candidate's
       manager is allowed to offer evidence not in the
       packet only if (a) the evidence existed before
       submission and (b) it is added to the packet as an
       addendum before the decision is finalised.
     - Converge or hold.
  3. Cross-program evidence (Staff only): walked separately
     even if the dimensions agreed.
  4. Decision: promote / don't promote / promote-with-plan
     (named gap, named closure criteria, review date ≤ 6
     months).
  5. Written outcome:
     - rubric sheet with final levels per dimension,
     - one-paragraph decision rationale,
     - any gaps and closure criteria,
     - minority opinion if the decision was not unanimous
       (quoted, not paraphrased).

Post-meeting
  - Decision + rubric sheet delivered to candidate and
    manager within 3 business days.
  - If "promote-with-plan," the plan is reviewed on the
    review date; outcome recorded.
```

Design notes:

- **Private pre-rating.** Simultaneous reveal reduces anchor
  bias; a reviewer who waits to hear others first
  systematically echoes the first voice.
- **Evidence-only disagreement.** Reviewers disagree about
  evidence, not about the candidate. If a reviewer cannot
  cite a dimension's evidence gap, the gap is not
  calibration-grade.
- **Minority opinion is quoted, not summarised.** Preserved
  for the next cycle; a candidate re-reviewed after
  "promote-with-plan" sees what the holdout reviewer
  originally wrote.

### 2.6 Biases and controls (`biases_and_controls.md`)

Promotion reviews are known to drift on several axes. The
rubric cannot eliminate bias, but the procedure can take the
easy fixes. Catalogue:

| Bias | Shape it takes | Structural control |
|---|---|---|
| Recency bias | Last quarter's work dominates evidence | Packets require evidence across the whole level duration, not just the most recent cycle |
| Visibility bias | Loud candidates look staff-ier than quiet ones | Peer attribution quoted directly; multiplier dimension explicitly asks who the candidate's review comments shaped |
| Proximity bias | Reviewers over-weight candidates on their own team | Mixed-team calibration panels; ≥ 1 reviewer not in the candidate's reporting line |
| In-group bias | Candidates from backgrounds similar to reviewers are rated higher | Pre-meeting ratings are private; packets have the candidate's name but the chair can read them pseudonymously if requested |
| Halo effect | One strong dimension lifts weaker dimensions | Dimensions rated independently; low-dim evidence gaps must be named |
| Anchoring | First-stated rating anchors others | Simultaneous reveal |
| Leveling-up drift | Over cycles, the bar quietly rises | Rubric changelog + annual bar re-grounding on known-level anchor packets |
| Staff "feels right" | Staff promotions decided by feel rather than evidence | Cross-program evidence required and reviewed separately |

Controls are not perfect; the catalogue is kept so reviewers
can argue about what was triggered in a specific meeting and
retire a review step that stops working.

### 2.7 Authoring procedure (`authoring_procedure.md`)

The rubric is revised on a schedule, not on an incident.

```
Annual rubric review (Q4)
  - Convene: staff engineers across the CV program, one
    engineering director, one HR partner (if applicable).
  - Walk the dimensions: are they still the right eight?
  - Walk the level descriptions: are they still observable
    in current artefact vocabulary (register, roadmap,
    briefing pack)?
  - Walk the bias catalogue: anything new to add; anything
    we have retired as "no longer triggered"?
  - Update the changelog with versioned diffs.
  - Rubric version N+1 applies to the *next* cycle only.
  - Candidates mid-cycle are evaluated against the rubric
    version in force when their cycle began.

Minor revisions mid-year
  - Allowed only for clarifications that do not change the
    bar (fixing broken artefact references, updating
    framework URLs).
  - Any wording change that could change a level decision
    is deferred to the annual review.
```

### 2.8 Governance mapping

| NIST AI RMF | How the rubric supports it |
|---|---|
| **Govern 2.1** — roles and responsibilities | The rubric names which role owns which artefact (register, roadmap, briefing pack) at each level |
| **Govern 1.4** — accountability | Dimension 6 (AI risk and safety) names concrete accountability artefacts |
| **Govern 1.5** — risk culture | Dimensions 6 and 7 together make risk-and-safety leadership a promotion signal |
| **Measure 4.1** — human-AI configuration | Dimension 8 (mentorship/multiplier) treats developer uplift as a measurable outcome |

Program-level governance texts the rubric references:

- NIST. *AI RMF 1.0.* <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *ML Top 10.* <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE. *ATLAS.* <https://atlas.mitre.org/>.

---

## 3. Validation steps

1. **Dimensions enumerated and weighted by the program.** The
   eight dimensions must map 1-to-1 to the program's
   artefacts (roadmap, risk register, briefing pack,
   paper-reading cadence, model/dataset cards).
2. **Level descriptions use observable evidence.** No cell
   consists of adjectives alone; each cell names an artefact
   class the candidate has shipped.
3. **Packet template matches the rubric.** Every rubric
   dimension has a packet section; every packet section has
   rubric cells to compare against.
4. **Calibration procedure specified.** The pre-meeting
   private rating, simultaneous reveal, evidence-anchored
   disagreement, and minority-opinion preservation steps are
   all present.
5. **Bias catalogue present with structural controls.** A
   bias listed without a control is incomplete.
6. **Changelog present and used.** The rubric file is
   versioned; a candidate in a current cycle knows which
   rubric version applies to them.
7. **Cross-program evidence required for Staff.** A rubric
   that makes Staff promotable on in-program depth alone has
   a known failure mode (strong IC, no portfolio influence).
8. **Dry-run on known packets.** The rubric is validated by
   calibrating against 2–3 recent promotion packets whose
   outcome is already known; a rubric that gives a
   materially different answer on those anchors is
   mis-calibrated and goes back for revision.

---

## 4. Rubric (for the rubric)

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Program-anchored dimensions** — dimensions trace to program artefacts | missing | partially | eight dimensions | eight + rationale in text |
| **Level descriptions are observable** — evidence anchors, not adjectives | adjectives | mixed | observable | observable + artefact classes named |
| **Packet template** — 1-to-1 with rubric | missing | partial | complete | complete + peer quoting + rough-edges section |
| **Calibration procedure** — pre-rating, simultaneous reveal, evidence-anchored disagreement | missing | partial | present | present + minority-opinion preservation |
| **Bias catalogue** — enumerated with controls | missing | list only | list + controls | list + controls + retirement path |
| **Changelog + versioning** — rubric is diffable; mid-cycle rule stated | missing | present | versioned + applies-to | versioned + applies-to + annual-review process |
| **Staff requires cross-program evidence** — explicitly | not stated | stated | stated + example | stated + example + walked separately in calibration |
| **Dry-run validation** — the rubric is tested on anchor packets | not done | informal | formal | formal + documented recalibration if anchors disagree |

Automatic failures:

- Any level cell is adjectives-only ("shows initiative").
- Packet template has a section with no rubric dimension or
  vice versa.
- Calibration procedure has no simultaneous-reveal step.
- Staff promotion is possible without cross-program evidence.
- No changelog on the rubric file.

---

## 5. Common mistakes

1. **Copying a generic ML ladder.** A generic ladder lets the
   candidate claim level evidence in ML in general, not in CV
   in this program. The staff-scope decision needs
   program-anchored evidence.
2. **Adjective rubrics.** "Shows ownership" is not an
   observation; "has shipped a pipeline with an end-to-end
   evaluation plan, monitoring dashboard, and risk-register
   entry" is. Adjective rubrics drift to politeness in year
   two.
3. **No packet template.** Rubric without packet is a
   ceremony. Every promotion case will be shaped
   differently, and the rubric will be applied unevenly.
4. **Collapsing dimensions 6, 7, 8 into "leadership."** The
   three groups — AI risk, program comms, and multiplier —
   are different skills. Collapsing them lets a strong
   communicator pass as a strong risk lead.
5. **Staff promotion without cross-program evidence.** The
   single most-common staff-promotion mistake is promoting
   the best IC in the pipeline. Cross-program evidence
   reveals whether the candidate moves the organisation or
   the sub-team.
6. **Private calibration, then public rubber-stamp.** If the
   actual decision is made in a one-on-one before the
   meeting, the rubric is theatre. The calibration meeting
   is the decision.
7. **Rubric changes applied retroactively.** A revised rubric
   that re-grades last cycle's borderline cases erodes
   candidate trust in a quarter. Changes apply to the next
   cycle.
8. **Treating the bias catalogue as optional.** The catalogue
   is often the single most load-bearing part of the rubric.
   Omitting it does not eliminate the biases; it only
   removes the structural fixes.
9. **No dry-run against known-level packets.** A rubric that
   has not been applied to 2–3 anchor packets is a draft.
10. **Forgetting the humans.** The rubric's job is to help
    experienced reviewers make fairer decisions, not to turn
    promotion into a scoring system. "Promote-with-plan" and
    minority-opinion preservation preserve the humans in the
    loop.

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

- [exercise-01 — CV roadmap for one organisation](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md)
- [exercise-02 — monthly paper-reading cadence template](../exercise-02-monthly-paper-reading-cadence-template/SOLUTION.md)
- [exercise-03 — cross-audience briefing pack](../exercise-03-cross-audience-briefing-pack/SOLUTION.md)
- [exercise-04 — portfolio-scope CV risk register](../exercise-04-portfolio-scope-cv-risk-register/SOLUTION.md)

Related solutions in other modules:

- [mod-108 exercise-06 — CV model card and dataset card template](../../mod-108-cv-evaluation-robustness-and-safety/exercise-06-cv-model-card-and-dataset-card-template/SOLUTION.md)
  — model/dataset cards are first-class artefacts the rubric
  references.

Local context:

- All artefacts referenced in the rubric (bets, register
  rows, briefing layers, mentee packets) inherit their
  vocabulary from the other exercises in this module. No
  numbers or peer quotes in the worked rubric are from real
  promotions.
