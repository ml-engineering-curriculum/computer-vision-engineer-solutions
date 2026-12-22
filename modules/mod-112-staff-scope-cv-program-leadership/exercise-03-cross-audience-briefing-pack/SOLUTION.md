# Exercise 03 — Cross-Audience Briefing Pack

Module: `mod-112-staff-scope-cv-program-leadership`
Type: design exercise (layered briefing pack + authoring procedure + grading rubric; no new model code required)

---

## 1. Solution overview

The deliverable is a **three-layer briefing pack** that a staff
CV engineer uses to communicate the same program to three
different audiences from a *single source of truth*. The three
layers are:

- **L1 — Executive layer (one page).** For a non-engineering
  executive sponsor who makes bet-size funding decisions.
- **L2 — Leadership + partner layer (five pages).** For
  engineering leadership and non-engineering partner teams
  (safety, legal, data-governance, product).
- **L3 — Engineering deep-dive layer (up to twenty pages).**
  For the engineering team that implements the program and
  the reviewers who audit it.

The pack is authored from the roadmap in
[exercise-01](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md)
and the risk register in
[exercise-04](../exercise-04-portfolio-scope-cv-risk-register/SOLUTION.md).
Those two artefacts are **upstream**; the briefing pack is a
*projection*, not a re-authoring.

Design claims the pack commits to:

1. **One source of truth.** The roadmap (bets, kill criteria,
   dependencies, governance schedule) and the risk register are
   the sources. The three layers are different *projections* of
   the same facts, not three separately authored narratives.
   Contradictions between the layers are a bug.
2. **The executive layer is one page because of a hard cap, not
   because of taste.** A one-page cap forces choices. Two pages
   is the default-and-dead state.
3. **Each layer answers a different question.** L1 answers
   "should we keep funding this?"; L2 answers "what do partner
   teams need to do and when?"; L3 answers "how, specifically,
   is this built and audited?"
4. **The pack includes a disagree-&-commit path.** A partner
   who disagrees with a decision has a named place to record
   the disagreement before the decision ships. This is the
   mechanism that makes "one source of truth" durable; without
   it, dissent surfaces late and as blockers.
5. **Facts carry provenance.** Every number on L1 or L2 traces
   back to a specific result file, a specific risk-register row,
   or a specific NIST AI RMF category evidence entry. Numbers
   without provenance are rejected by the review bot.
6. **The pack is diffable.** Each layer is markdown, versioned
   in-repo; every meeting that discusses it starts from a
   committed version.

Output artifacts:

- `briefing_L1_executive.md` — one page, executive layer.
- `briefing_L2_leadership_partner.md` — five pages, leadership
  and partner layer.
- `briefing_L3_engineering.md` — up to twenty pages,
  engineering layer.
- `briefing_pack_index.md` — the index with versioning,
  owners, and the disagree-&-commit log reference.
- `disagree_and_commit_log.md` — the structured record of
  dissenting positions that nevertheless shipped.
- `authoring_procedure.md` — how to update the pack from a
  roadmap/risk-register change in ≤ 60 minutes.

---

## 2. Worked implementation

### 2.1 Why layering (and why *these* layers)

Executives, partner teams, and engineers consume context on
different clocks:

- an **executive** has 3–5 minutes to decide whether to
  continue funding and needs the *bet*, the *gate*, the
  *risk category*, and the *ask* — not the architecture;
- a **partner team** needs the *touch-points* with their own
  work: what sign-offs they owe, what data or evidence they
  will be asked for, and when;
- an **engineering team** needs the *mechanics*: which models,
  evaluations, systems, dependencies, and governance evidence
  are in scope.

Attempting to satisfy all three with one document fails on
both ends: the executive is buried in detail, and the engineer
is starved of it. Layering **publishes the same program three
times with three different levels of detail**, with the
invariant that the facts across layers never contradict.

The three-layer breakdown is also a mechanism: L1 is the
*pitch*; L2 is the *coordination surface*; L3 is the
*implementation record*. Teams tend to blur L1 and L2
("sponsor update" decks that read like leadership-partner
decks), or L2 and L3 ("deep dive" decks that are secretly for
engineering). The pack enforces the separation by committing
to all three files up front.

### 2.2 The L1 executive briefing (`briefing_L1_executive.md`)

One page. The structure is fixed; the content changes with
the program.

```markdown
# <Program name> — Executive briefing (L1)
Version: v<N>.<M>  |  Date: <YYYY-MM-DD>  |  Owner: <staff-eng>
Upstream: roadmap v<X>.<Y>, risk register v<A>.<B>

**TL;DR.** <2 sentences — the bet, the current gate, the ask>

**What we are doing.** <1 sentence>

**Why now.** <1 sentence>

**The bets this quarter.**
- B<id>  <one-line title>  — gate at M<n>: <criterion>
- B<id>  <one-line title>  — gate at M<n>: <criterion>
- B<id>  <one-line title>  — gate at M<n>: <criterion>

**The risk we are managing.**
- R<id>  <one-line>  — current severity <L/M/H>
- R<id>  <one-line>  — current severity <L/M/H>

**What we need from you.** <bullet list — ≤ 3 items>

**Decisions open.** <bullet list — ≤ 2 items, each with the
decision the executive is being asked to make and the date by
which it is needed>

**Not a surprise.** <bullet list — ≤ 3 items of the form
"you will see <X> in the next month; here is why that is
expected">

**Provenance.** roadmap v<X>.<Y> §<section>, risk register
v<A>.<B> §<section>.
```

Design notes on L1:

- **"Not a surprise"** is the single most-valuable section.
  Executives are allergic to being surprised. Pre-announcing
  observable events — a planned metric regression during a
  migration, a known delay, a scheduled partner review — turns
  future escalations into expected updates.
- **"Decisions open"** is the only section where the executive
  has a verb. Everything else is briefing; this section is the
  *ask*.
- **No architecture diagrams** on L1. The diagrams belong on L3.
- **No metrics without provenance.** If L1 says "detection
  recall is 92%", the trailing provenance line must point at
  the specific eval-report file.

Worked example (drill-only; running example from
[exercise-01](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md)):

```markdown
# Yard-Management Platform — Executive briefing (L1)
Version: v2026.12.0  |  Date: 2026-12-15  |  Owner: staff-eng
Upstream: roadmap v2026.12.0, risk register v2026.12.0

**TL;DR.** Yard-management CV program is on-plan for Q1 2027
go/no-go on the VLM damage-narration bet; the biggest open
dependency is 2,000 adjudicated damage images from yard-ops.

**What we are doing.** Expanding the yard-management perception
stack with container-damage narration, delivered as a
de-risking spike followed by a conditional full build.

**Why now.** The 2026 adjudicator-time study put manual damage
reports at 7.4 minutes per container; a 50% median reduction
is the sponsor's pre-registered success target.

**The bets this quarter.**
- B1  Yard-mgmt corruption-robustness v2.1  — gate at M3: floor
      metric reached.
- B2  Dock-safety demographic audit         — gate at M4: audit
      and mitigation plan signed.
- B3  Container-damage VLM spike             — gate at M6:
      narration accuracy ≥ 0.85 on 200-container sample.

**The risk we are managing.**
- R-17  Vendor-VLM hallucination on damage class — current M.
- R-07  Demographic-audit methodology gap       — current H
        (resolving via B2).

**What we need from you.**
- 2,000 adjudicated damage images from yard-ops by end-M2
  (dependency gating B3).
- Legal partner for liability-wording review in M10
  (dependency gating B5).

**Decisions open.**
- Approve 10% adjudicator-SME embed for 4 months (needed by M1).

**Not a surprise.**
- In M2, B1 will report a short-term increase in false positives
  as we migrate the eval harness to the 2026 robustness baseline;
  the floor metric is still the gate.
- In M4, B2's audit will publish demographic differentials. We
  expect to disclose at least one differential exceeding the
  tolerance threshold; the mitigation plan is the deliverable.

**Provenance.** roadmap v2026.12.0 §H1 bets; risk register
v2026.12.0 §R-07, §R-17.
```

Observe: there are no numbers that are not grounded, there is
no architecture content, and the executive could decide on the
one open decision inside 5 minutes.

### 2.3 The L2 leadership + partner briefing (`briefing_L2_leadership_partner.md`)

Five pages (hard cap). Audience is engineering leadership plus
partner teams who have sign-off or input responsibilities.

Fixed structure:

```markdown
# <Program> — Leadership + partner briefing (L2)
Version: v<N>.<M>  |  Date: <YYYY-MM-DD>  |  Owner: <staff-eng>
Upstream: roadmap v<X>.<Y>, risk register v<A>.<B>

## 1. Program status
- Health per bet: on-plan / at-risk / off-plan, with reasons.
- Open dependencies table from the roadmap (unfiltered).

## 2. Partner touch-points
A table with one row per partner team. Columns:
  partner team | what they owe us | when | what we owe them | when

## 3. Sign-offs
A table with one row per sign-off milestone. Columns:
  milestone | required sign-off roles | due date | status

## 4. Governance evidence schedule
The NIST AI RMF evidence rows that leadership-side partners are
on the hook for. Rows that belong to engineering alone are
summarised but not enumerated here.

## 5. Decisions pending leadership input
A numbered list of decisions. Each decision has:
  - the options considered,
  - the recommended option,
  - the deadline,
  - the owner.

## 6. Disagree-&-commit log reference
One-line pointer to disagree_and_commit_log.md for any dissent
already recorded. Dissent is a structured output, not a
political signal.

## 7. Provenance appendix
Links to the upstream roadmap and risk-register sections.
```

Design notes on L2:

- **Partner-touch-point tables are two-directional.** What a
  partner owes the program *and* what the program owes the
  partner. One-direction tables make partners feel used.
- **Sign-off status is a column, not prose.** "Pending" vs.
  "committed" vs. "signed" is a status with a date; a
  paragraph about it is not.
- **Governance evidence here is leadership-coupled only.**
  Engineering-only evidence rows belong on L3.
- **Decisions have a deadline and an owner.** A "decision
  pending" without a date is a decision that will not be made.

### 2.4 The L3 engineering deep-dive (`briefing_L3_engineering.md`)

Up to twenty pages. Audience: the engineering team doing the
work, plus any reviewers (security, model-risk, SRE, auditors).

Fixed sections:

1. Program context (recap from L2 §1, abbreviated).
2. Per-bet technical narrative. For each bet, in detail:
   - problem statement and acceptance criteria;
   - architecture / model choices and the rationale;
   - datasets, splits, and evaluation harness;
   - governance evidence (NIST AI RMF categories + owners);
   - security considerations (OWASP ML Top 10, MITRE ATLAS
     technique coverage);
   - dependencies, kill criteria, and gates.
3. Cross-bet shared infrastructure.
4. Review protocol (who reviews what, when, how).
5. Provenance appendix (upstream artefacts, pinned hashes).

Design notes on L3:

- **This is the only layer that contains architecture.** L1
  and L2 point at L3 for architecture.
- **Per-bet sections share a schema** so a reader can diff
  across bets. Free-form sections are a code smell.
- **OWASP ML Top 10 and MITRE ATLAS coverage is explicit per
  bet.** This is the layer where the review bot checks the
  mappings exist.
- **Every number has a file path + anchor.** Not "detection
  recall is 92%"; "detection recall is 92% per
  `results/yard_mgmt_v2.1/eval_summary.json#recall_frozen`."

### 2.5 Disagree-&-commit log (`disagree_and_commit_log.md`)

The disagree-&-commit log is the mechanism that makes "one
source of truth" durable in the presence of real disagreement.
The log records dissenting positions that nevertheless
proceeded to ship.

Record schema:

```markdown
## D-<id> — <one-line decision>

- Date: <YYYY-MM-DD>
- Decision owner: <role>
- Dissenting role: <role>
- Nature of dissent: <1–3 sentences in the dissenting role's
  own words; quoted, not paraphrased>
- Why the program proceeded anyway: <2–3 sentences, in the
  staff engineer's voice>
- Observable that would re-open the decision: <1–2 sentences;
  the dissenter and the decision owner agree on it>
- Review date: <YYYY-MM-DD; usually ≤ 90 days out>
- Status: open | reviewed-and-confirmed | reviewed-and-reversed
```

Design notes:

- **Dissent is quoted, not paraphrased.** The dissenter owns
  their words; paraphrasing them causes further disagreement.
- **A re-opening observable is required.** This prevents
  "disagree and commit" from being a one-way street. The
  dissenter and the decision owner must agree on what would
  reverse the decision.
- **Review date is pre-scheduled.** The staff engineer's
  calendar has a reminder for each open record.

### 2.6 Authoring procedure (`authoring_procedure.md`)

A briefing pack that takes two days to update is a briefing
pack that will not be updated. The authoring procedure caps
the staff engineer's time to ≤ 60 minutes per update cycle.

```
Cadence
- L3 is updated weekly (owner: staff-eng + per-bet TLs).
- L2 is updated every two weeks (owner: staff-eng).
- L1 is updated monthly, before the standing executive slot
  (owner: staff-eng).

Trigger-driven updates
- Any kill-criterion met -> update L1 and L2 within 24 h.
- Any new risk at severity H -> update L1 and L2 within 24 h.
- Any new dependency becoming "at-risk" twice in a row
  -> update L2 within 24 h.

Workflow
1. Open the upstream roadmap + risk register.
2. For each bet, diff the status against the pack's most recent
   version.
3. Propagate diffs top-down: L3 first, then L2, then L1.
4. Run the provenance checker (every number in L1 and L2 must
   have a provenance pointer that resolves to a line in a
   committed file).
5. File the updated pack with a short changelog entry.
```

### 2.7 How contradictions are prevented

The pack commits to a *projection invariant*: every claim on
L1 is expressible from L2, every claim on L2 is expressible
from L3, and every claim on L3 is expressible from the
upstream roadmap and risk register. The review bot enforces
this by:

- parsing the `**Provenance.**` lines in L1 and L2;
- resolving each pointer against the committed version;
- rejecting the pack if any pointer fails to resolve.

Contradictions at the pack level — e.g., L1 says the gate
date is M6 while L3 says M7 — are automatically detected by
the same mechanism; a date claim in L1 that does not resolve
to a line in L2/L3 or in the roadmap is a protocol failure.

### 2.8 Governance mapping

| Requirement | How the pack satisfies it |
|---|---|
| NIST AI RMF **Govern 2.1** — roles and responsibilities | L2 partner-touch-point table enumerates them |
| NIST AI RMF **Govern 1.4** — accountability | Per-decision owner + disagree-&-commit log |
| NIST AI RMF **Map 1.1** — context | L1 "what we are doing / why now" + L3 per-bet context |
| NIST AI RMF **Measure 4.1** — monitoring | L1 "not a surprise" section pre-announces expected observable movements |
| OWASP ML Top 10 **ML06** — model and data provenance | L3 per-bet provenance appendix; numbers carry evidence pointers |
| MITRE ATLAS — technique coverage | L3 per-bet threat-model section |

---

## 3. Validation steps

1. **Layer cap discipline.** L1 ≤ 1 page, L2 ≤ 5 pages, L3 ≤
   20 pages. Violations fail the pack.
2. **Provenance resolution.** Every number in L1 and L2 resolves
   to a file path + anchor in L3 or in the upstream roadmap /
   risk register.
3. **No architecture on L1.** L1 containing diagrams,
   framework names, or model identifiers is rejected.
4. **Partner touch-points are two-directional.** L2's partner
   table has both "what they owe us" *and* "what we owe them."
5. **Decisions have dates and owners.** Every row in the "L2 §5
   decisions pending" table has a deadline and a named owner.
6. **"Not a surprise" exists.** L1 has a non-empty "not a
   surprise" section, or the field is explicitly marked "no
   anticipated near-term surprises" with the staff engineer's
   initials.
7. **Disagree-&-commit log is present and non-silent.** The
   presence of zero dissents across a long program is a
   warning, not a success — real programs generate
   disagreements. An all-empty log on a mature program fails
   review.
8. **Authoring procedure is observed.** The repo shows regular
   weekly L3 edits, biweekly L2, and monthly L1 commits.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Layering** — three separate layers with discrete audiences | missing | two layers | three layers | three + strict page caps |
| **Projection invariant** — L1/L2 facts resolve to L3 or upstream | missing | partial | passes | passes + automated checker |
| **Executive-layer discipline** — no architecture, has "ask" and "not a surprise" | violates | partial | passes | passes + decisions-open deadlines |
| **Partner touch-points** — two-directional table on L2 | missing | one direction | two directions | two + status dates |
| **Decision schema** — options, recommendation, owner, deadline | missing | partial | complete | complete + in log |
| **Disagree-&-commit log** — quoted dissent + re-opening observable | missing | summary only | quoted | quoted + re-open observable + review date |
| **Authoring procedure** — update budget ≤ 60 min with trigger-driven updates | missing | ad hoc | scheduled | scheduled + triggers + observed in repo |

Automatic failures:

- L1 exceeds one page.
- Any L1 or L2 number has no provenance pointer.
- Disagree-&-commit log is missing entirely.
- Any "decision pending" has no deadline *or* no owner.
- Architecture or framework names leak into L1.

---

## 5. Common mistakes

1. **Writing one deck for everyone.** The director reads it as
   too long; the engineer reads it as too shallow. The pack is
   layered because the audiences are layered.
2. **"TL;DR + appendix" as a substitute for layering.** A TL;DR
   does not satisfy an executive who needs to say yes or no to
   a specific ask; an appendix does not satisfy an engineer
   who needs to know which eval harness is in scope.
3. **Ungrounded numbers on L1.** A metric on L1 without a
   provenance pointer is the single easiest way to lose
   executive trust after one wrong number.
4. **Omitting the "not a surprise" section.** This is the
   section that turns observable program events from
   escalations into expected updates. Teams that skip it will
   have monthly fires.
5. **Partner touch-points as a one-way list.** Writing "we
   need audit by M4 from legal" without writing "we will
   give legal X by M3" trains partners to show up as late as
   possible.
6. **Treating "disagree and commit" as a politeness.**
   Paraphrasing dissent, or writing it without a re-opening
   observable, converts dissent into a slow-ticking escalation
   rather than a tracked commitment.
7. **Pack-is-authoritative, not projection.** Editing L1
   without editing the upstream roadmap means the two drift;
   the briefing stops being evidence and becomes narrative.
   The authoring procedure prevents this — update the
   upstream first, then project.
8. **Writing three decks and not comparing them.** The
   invariant checker is optional in theory and necessary in
   practice. The first time L1 and L3 contradict is the first
   time an executive and an engineer will quote different
   numbers in the same meeting.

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
- [exercise-04 — portfolio-scope CV risk register](../exercise-04-portfolio-scope-cv-risk-register/SOLUTION.md)

Local context:

- All names, numbers, and partner-team identities in the
  worked L1 example are drill-only; they inherit from the
  NorthStar Freight running example defined in
  [exercise-01](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md).
