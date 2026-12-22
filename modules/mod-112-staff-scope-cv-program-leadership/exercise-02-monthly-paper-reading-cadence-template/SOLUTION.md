# Exercise 02 — Monthly Paper-Reading Cadence Template

Module: `mod-112-staff-scope-cv-program-leadership`
Type: design exercise (reading-cadence template + worked month + grading rubric; no new model code required)

---

## 1. Solution overview

The deliverable is a **monthly paper-reading cadence** for a CV
engineering team of 6–15 people, together with the templates
the staff engineer runs it with. The goal is not "a journal
club." The goal is a **repeatable, time-boxed mechanism** that
turns new research into one of three concrete artefacts each
month:

- a **reading note** (we read it, here is what it does, here
  is why it does or does not apply to us);
- a **spike proposal** (we should prototype X next quarter —
  input to the [roadmap](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md));
- a **governance update** (a new risk, mitigation, or source
  was discovered — input to the
  [risk register](../exercise-04-portfolio-scope-cv-risk-register/SOLUTION.md)).

Design claims the cadence commits to:

1. **One hour per engineer per month, pre-committed on the
   calendar.** Any reading program that depends on heroic
   out-of-hours effort will survive 90 days and die. The
   staff engineer's job is to protect the slot.
2. **Shortlist first, then read.** The shortlist is authored
   by the staff engineer in the first week; it names 3–6
   candidate papers chosen for *roadmap relevance*, not
   novelty. Novelty papers can still make it — but only when
   they move a specific bet or a specific risk.
3. **Every paper read produces a one-page note.** The one-page
   constraint is load-bearing: it forces a verdict (applicable,
   not applicable, applicable later) rather than endless
   summary.
4. **Verdicts, not summaries.** A paper that cannot be tied to
   a bet or a risk gets an explicit "no action" verdict. "No
   action" is a valid outcome and is easier to maintain than a
   backlog of "interesting" papers.
5. **The cadence feeds, and is fed by, the roadmap and the
   risk register.** The paper-reading program is not a
   separate stream; it is the input funnel to two other
   staff-scope artefacts.

Output artifacts:

- `cadence.md` — the published monthly rhythm (calendar,
  roles, artefacts).
- `shortlist_template.md` — the template for the staff-engineer-
  authored shortlist.
- `reading_note_template.md` — the one-page note template every
  participant fills.
- `month_11_2026_worked_example.md` — a worked run-through of
  one month, with representative paper slots filled in.
- `metrics.md` — the (minimal) metrics the staff engineer tracks
  so the cadence itself can be killed if it is not useful.

---

## 2. Worked implementation

### 2.1 Why a *cadence*, not a *journal club*

Journal clubs fail predictably:

- the presenter does all the work;
- the papers are chosen by whoever volunteers;
- the group's attention wanders because nothing on the slide is
  about the team's roadmap;
- there is no artefact at the end, so three months later nobody
  can point to the output.

A cadence fixes those failure modes by design:

- the staff engineer curates the shortlist, so papers are chosen
  for *relevance*, not availability;
- every participant reads one paper, not the presenter;
- the output is a short written note per paper, not a slide;
- the note either produces a verdict or triggers a spike/risk
  update.

### 2.2 The monthly rhythm (`cadence.md`)

The cadence is a four-week cycle. The calendar is published
once; recurring events own the slots.

```
Week 1 (shortlist authored)
  Mon: staff engineer publishes shortlist (3–6 papers).
       Each entry: title, link, 1-sentence why.
  Tue: team selects papers by a lightweight claim-the-slot
       mechanism (each engineer claims one paper or opts out
       with reason).
  By Fri: assignments frozen.

Week 2–3 (independent reading + note draft)
  Each assignee reads their paper and fills reading_note.md.
  No meetings in this window.

Week 4 (synthesis meeting)
  Mon: notes posted 24 h before the meeting.
  Tue: 60-minute synthesis meeting.
       Each assignee gives a 4-minute verdict (not a summary):
       applicable / not applicable / applicable later, + why.
       Staff engineer records any resulting
         - spike proposal (feeds the roadmap)
         - risk update (feeds the risk register)
         - no-op (archived, linked for discoverability).
  Wed: staff engineer files the month's artefacts and
       publishes the next month's shortlist draft.
```

The cadence has four invariants:

- **One paper per engineer per month.** No multi-paper weeks.
- **One synthesis meeting per month.** No weekly "let's
  check in."
- **Time-boxed verdicts in the meeting.** A verdict that cannot
  be given in 4 minutes is a verdict the reader has not
  reached yet; the paper gets a one-week extension or is
  marked "applicable later, revisit in month N+3."
- **Notes are public to the engineering org.** Siloed notes do
  not pay for the hour they cost.

### 2.3 Shortlist template (`shortlist_template.md`)

Shortlists are the staff engineer's **leverage tool**. The
template keeps them cheap to author:

```
Monthly shortlist — <YYYY-MM>
Author: staff-eng
Pub date: <week-1 Monday>

For each candidate (3–6 total), one block:

- paper_id:        <kebab-case slug>
  title:           <title>
  link:            <arxiv/openreview/venue>
  venue+year:      <e.g. CVPR 2026 / tech report / official docs>
  author_short:    <e.g. "Chen et al., Stanford + Google">
  topic_tag:       <detection | segmentation | multimodal | nerf |
                   edge | safety | eval | governance | other>
  why_it_is_here:  <one sentence — which bet, risk, or capability
                    gap does this paper touch?>
  claimed_by:      <filled during week 1 Tue>
  opt_out_reason:  <filled only if nobody claims it>

Aggregate quota (soft):
  - ≥ 1 paper with a governance / safety / eval angle
  - ≥ 1 paper that touches an active roadmap bet
  - ≤ 2 papers in the same topic_tag (prevent monoculture)
```

Shortlists that fail the aggregate quota are rewritten. The
staff engineer should spend ≤ 90 minutes authoring a shortlist;
if it is costing more, the roadmap and risk register are not
providing enough signal.

### 2.4 Reading note template (`reading_note_template.md`)

The one-page constraint is the key design choice. Longer notes
drift into summary; shorter notes do not survive a verdict
challenge in the synthesis meeting.

```
Reading note — <paper_id>
Reader: <engineer handle>
Date: <YYYY-MM>

## 1. One-paragraph description (4–6 sentences)
What the paper claims it does, in the reader's own words.
No LaTeX, no quotes longer than one sentence.

## 2. Setting and data
- Task:        <e.g. open-vocabulary segmentation>
- Benchmark:   <dataset + split>
- Baseline:    <what it is compared to>
- Compute:     <GPUs × days / cluster-class, if reported>

## 3. Headline numbers
3–5 bullets. The *claimed* improvement vs. the baseline, with
the metric name spelled out. If the paper reports only a mean,
say so; if it reports per-class or per-cohort, note that.

## 4. What the paper does NOT establish
Required field. Examples:
- robustness to <X>
- performance under <Y shift>
- latency on <Z target hardware>
- evaluation on <our in-house benchmark>

## 5. Verdict
Choose exactly one, with 1–2 sentences of justification:
  [ ] applicable now       — triggers a spike proposal
  [ ] applicable later     — note the condition that would
                             promote it (dataset, hardware,
                             team capacity, upstream dep)
  [ ] not applicable       — note the mismatch (domain,
                             regulation, cost, constraint)
  [ ] follow-up needed     — one concrete question + an owner
                             to answer it before next month

## 6. Risk-register impact (if any)
- new risk id / existing risk id touched
- proposed change: <added / tightened / closed>

## 7. Reproducibility cues
- Code link
- License
- Licensed for commercial use? (yes / no / unclear)
- Model / dataset provenance clear? (yes / no)
```

A reading note missing section 4 ("what the paper does NOT
establish") is rejected. Novel work is rarely exciting because
of what it demonstrates; it is exciting because of what it
plausibly enables and *dangerous* because of what readers
assume it did when it did not.

### 2.5 A worked month (`month_11_2026_worked_example.md`)

Illustrative run-through of November 2026 at the fictional
NorthStar Freight team from
[exercise-01](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md).
Topics and claims below are drill-only illustrations, not
summaries of real papers.

```
Shortlist (published Mon 2026-11-02 by staff-eng):

- paper_id: open-vocab-segmentation-2026
  topic_tag: segmentation
  why_it_is_here: B1 corruption-robustness work could benefit
    from a prompt-based segmentation head.

- paper_id: edge-vlm-distillation-2026
  topic_tag: multimodal
  why_it_is_here: B3 spike — if distillation makes a 1-2 GB VLM
    feasible on the handheld class, the go/no-go gate opens.

- paper_id: cv-bias-audit-methodology-2026
  topic_tag: governance
  why_it_is_here: B2 (dock-safety demographic audit) needs a
    canonical methodology to cite.

- paper_id: container-damage-vlm-report-2026
  topic_tag: multimodal
  why_it_is_here: direct bet relevance (B3).

- paper_id: cv-robustness-leaderboard-refresh-2026
  topic_tag: eval
  why_it_is_here: our robustness floor currently cites a 2024
    leaderboard; the 2026 refresh may update expectations.

Assignments (frozen Fri 2026-11-06):
  open-vocab-segmentation-2026        -> eng-A
  edge-vlm-distillation-2026          -> eng-B (B3 lead)
  cv-bias-audit-methodology-2026      -> eng-C (B2 lead)
  container-damage-vlm-report-2026    -> eng-D (B3 lead #2)
  cv-robustness-leaderboard-refresh-2026 -> eng-E (B1 lead)

Reading week: no meetings.

Synthesis meeting (Tue 2026-11-24, 60 min):

  open-vocab-segmentation-2026  -> applicable later
    - Condition to promote: once a 2,000-container labelled
      set exists; promote in month 03/2027 if condition met.
    - No spike proposal.
    - No risk register update.

  edge-vlm-distillation-2026    -> applicable now
    - Spike proposal: 2-week feasibility probe on 1 handheld
      SKU; owner eng-B, gate by 2026-12-05.
    - Feeds roadmap bet B3.

  cv-bias-audit-methodology-2026 -> applicable now
    - Risk-register impact: R-07 (demographic-audit
      methodology gap) proposed to be tightened; methodology
      adopted as the B2 report's citation; ownership eng-C.

  container-damage-vlm-report-2026 -> applicable later
    - Verdict: the paper's narration-accuracy claim does not
      translate to the vendor VLM we would use. Follow-up:
      eng-D to replicate the paper's held-out evaluation on
      the vendor model; answer by month 01/2027.

  cv-robustness-leaderboard-refresh-2026 -> applicable now
    - No new spike; the current B1 floor is updated from the
      2024 to the 2026 reference.
    - Risk-register impact: R-11 (robustness floor
      staleness) closed.

Filed artefacts:
  spikes/        edge_vlm_distillation.md
  risk_updates/  R-07.updated.md, R-11.closed.md
  notes/         <one per paper>
  archive/       <paper links, hashes, retrieved timestamps>
```

Two things to notice:

- Two of five papers produce "applicable later" verdicts. That
  is a healthy ratio. A shortlist that produces five "applicable
  now" verdicts is a shortlist that was curated too close to the
  roadmap to introduce new ideas; a shortlist that produces five
  "not applicable" verdicts was curated too far from it.
- The month's primary outputs are *written artefacts* —
  one spike proposal, two risk-register updates, five
  one-page notes. The meeting is a 60-minute coordination
  slot that *ratifies* written work.

### 2.6 Minimal metrics (`metrics.md`)

Metrics should be few enough to audit in five minutes. Suggested
set:

| Metric | Target | Why |
|---|---|---|
| Papers read per engineer per quarter | ≥ 2 | Sanity floor; below this, the cadence is not running |
| Spike proposals emitted per quarter | ≥ 1 | The cadence has to influence the roadmap or it is overhead |
| Risk-register updates emitted per quarter | ≥ 1 | Same, for the risk register |
| Shortlist author-time per month | ≤ 90 min | If this grows, the roadmap and risk register are not giving the staff engineer enough signal |
| "Applicable now" verdict ratio | 20–60% | Outside this range → shortlist bias (too conservative or too optimistic) |

Metrics that are **not** on the list, for a reason:

- *Number of papers published summaries for.* Encourages
  summarising, not deciding.
- *Attendance.* The commitment is reading, not attending.
- *Citation count / h-index of chosen papers.* Discovery of
  the one recent, useful preprint is more valuable than
  canonising a popular survey.

### 2.7 Governance mapping

| Requirement | How the cadence satisfies it |
|---|---|
| NIST AI RMF **Govern 1.1** — AI risk management culture | A monthly rhythm with written outputs institutionalises the practice |
| NIST AI RMF **Map 1.1** — context and risk identification | New papers that reveal context or risks feed the risk register |
| NIST AI RMF **Measure 2.5** — robustness | "Applicable now" verdicts tied to robustness regularly refresh evaluation floors |
| OWASP ML Top 10 **ML06** — model and data provenance | Reading-note section 7 (reproducibility cues, license, provenance) forces readers to assess provenance before adopting |

---

## 3. Validation steps

1. **Calendar invariants hold for a full quarter.** Three
   consecutive months of on-calendar runs with no "we skipped
   this month" entry is the first validation.
2. **Note template is used verbatim.** Freeform notes tend to
   drift into summary; the template prevents it.
3. **Shortlists hit the aggregate quota.** ≥ 1 governance paper
   and ≥ 1 roadmap-bet paper per shortlist.
4. **Each paper has a verdict.** No paper is "pending" by the
   next month's synthesis meeting.
5. **Verdicts are backed by section-4 content.** "Not
   applicable" without stating the mismatch is rejected.
6. **Cross-link audit.** Each spike proposal has a link back
   to the reading note; each risk update has a link back to
   the reading note.
7. **Quarterly review.** If, after a quarter, the "applicable
   now" ratio is outside 20–60%, the staff engineer revises
   the shortlisting policy. If spike or risk-update count is
   zero, the cadence is on notice.
8. **Twelve-month kill criterion.** If the cadence has
   produced zero spikes and zero risk updates for a full year,
   the cadence is killed. Programs without outputs lose
   credibility with the leadership that funds the engineer-
   hours they cost.

---

## 4. Rubric

Scored out of 18. 13+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Calendar + role contract** — the four-week rhythm published with owners | missing | published | published + owners | published + owners + protected calendar slot |
| **Shortlist template** — staff-engineer curated, with per-paper "why" | missing | list only | list + why | list + why + aggregate quota |
| **Reading note template** — one page, with section-4 "did NOT establish" | missing | summary template | summary + verdict | one page + mandatory section 4 |
| **Verdicts, not summaries** — four-option verdict scheme | missing | one option | three options | four options + justification + follow-up owner |
| **Cross-link** — notes → spike proposals / risk-register updates | none | one direction | both directions | both + archived no-op notes |
| **Metrics** — minimal, actionable, auditable | missing | too many | correct count | correct + kill criterion specified |

Automatic failures:

- No calendar is published.
- Reading notes are longer than one page in practice (median > 400 words of body).
- No cross-link from reading notes to spike proposals or risk register.
- No archived no-op notes — the discoverability of previously-read work is lost each month.
- Kill criterion for the cadence itself is not stated.

---

## 5. Common mistakes

1. **Journal-club by another name.** If the output is a
   40-slide presentation and no written note, the cadence is
   a journal club with extra steps. Written output is the
   artefact.
2. **Volunteer-chosen papers.** Assigning paper selection to
   whoever speaks first biases the program toward topics the
   loudest engineer already works on. The staff engineer owns
   the shortlist.
3. **Summary instead of verdict.** A note that ends with
   "interesting work; worth revisiting" is a note that will
   not be revisited. The four-option verdict is required.
4. **Omitting section 4.** "What the paper did not establish"
   is the single most important section; it is the one that
   prevents "paper said it works, therefore it works for us"
   mistakes.
5. **Treating the cadence as separate from the roadmap.** A
   cadence disconnected from the roadmap and risk register
   trains the team to respect a rhythm but not to produce
   outcomes. Both links must be in place.
6. **No kill criterion for the cadence itself.** Programs that
   cannot be killed also cannot be defended; the staff engineer
   should be prepared to name the observation that would end
   the cadence.
7. **Shortlist by trend instead of by bet.** Papers chosen by
   arxiv-trending rather than bet-relevance regularly produce
   zero spike proposals and zero risk updates. The leading
   indicator is the "why" line in the shortlist entry — if
   two or more entries repeat the same "why", the shortlist
   has drifted.
8. **Over-metricing.** Measuring attendance, summary length,
   or citation count teaches the team to game those numbers
   rather than produce decisions.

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

- "NorthStar Freight" is the illustrative organisation defined
  in [exercise-01](../exercise-01-cv-roadmap-for-one-org/SOLUTION.md);
  all authors, paper titles, and claims in the worked month
  are drill-only placeholders, not references to real
  publications.
