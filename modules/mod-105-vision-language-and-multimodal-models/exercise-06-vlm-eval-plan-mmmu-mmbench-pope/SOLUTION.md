# Exercise 06 — VLM Evaluation Plan — MMMU, MMBench, POPE, and the Internal Gold Set

Module: `mod-105-vision-language-and-multimodal-models`
Type: design + implementation exercise (eval plan document +
reproducible eval harness + a trip-wire gate that other exercises read)

---

## 1. Solution overview

The deliverable is a **VLM evaluation plan**: a written document plus
a thin eval harness that reports on four complementary benchmarks and
produces a single, dated, auditable record every time it runs.

The four axes in the plan:

- **MMMU** — Massive Multi-discipline Multimodal Understanding — six
  discipline areas (Art & Design, Business, Science, Health &
  Medicine, Humanities & Social Science, Tech & Engineering) over
  30 subjects. Tests broad multimodal reasoning. Dev/val splits are
  public; a held-out test set is scored on the leaderboard.
- **MMBench** — a multiple-choice benchmark across 20 fine-grained
  capability dimensions (perception/reasoning × coarse-to-fine
  categories). "CircularEval" reorders answer choices to detect
  position bias.
- **POPE** — Polling-based Object Probing Evaluation — targeted yes/no
  questions about object presence; detects hallucination. Random,
  popular, and adversarial subsets differ in difficulty.
- **Internal gold set** — 500–2 000 task-shaped prompts, labelled by
  the product owner, held out from every training and tuning run in
  [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md).
  This is the trip-wire that gates the fallback switch in
  [exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md).

None of these alone is sufficient:

- MMMU measures the model's ceiling on broad knowledge + reasoning.
- MMBench localises *which* capability moved when a metric changes.
- POPE catches a specific failure mode (hallucinated objects) that
  the aggregate benchmarks hide.
- The internal set is the only one that measures the product.

The deliverable is **one framework** that runs all four, with pinned
decoding, pinned revisions, pinned data hashes, and a diff view
against the previous run.

Output artifacts:

- `eval_plan.md` — the written plan (intended use, cadence, owners,
  thresholds, action rules, licence crosswalk).
- `eval/harness/mmmu.py`, `mmbench.py`, `pope.py`,
  `internal_gold.py` — per-benchmark runners.
- `eval/harness/run_all.py` — driver that produces one row per
  benchmark into `eval_results.parquet` and a diff report into
  `eval/reports/<yyyy-mm-dd>_<model>.md`.
- `eval/thresholds.yaml` — pre-registered pass/trip-wire thresholds
  (ADR-dated).
- `eval/licences.md` — per-benchmark licence and intended-use notes.

---

## 2. Worked implementation

### 2.1 The eval plan document (written first)

`eval_plan.md` opens with these fixed sections:

```markdown
# VLM evaluation plan — <product>

## 1. Intended use
The benchmarks below are run to decide (a) model-family choice (see
exercise-02), (b) model-version promotion, and (c) fallback switch in
production.

## 2. Cadence
- On every model-checkpoint change (manual trigger).
- Monthly against the current production checkpoint (scheduled).
- On every benchmark release update (dependency trigger).

## 3. Owners
- Eval harness and CI: VLM team lead.
- Internal gold set labels: product owner + QA.
- Threshold updates: joint sign-off; ADR required (see
  `docs/adr/0011-vlm-thresholds.md`).

## 4. What each benchmark is for
- **MMMU** — ceiling on broad multimodal reasoning. Flat score across
  months = model saturated; big drop = regression in reasoning.
- **MMBench** — per-capability. Diff view across the 20 dimensions
  tells us *which* capability moved.
- **POPE** — hallucination trip-wire on object presence. Precision on
  "No" answers is the operative statistic.
- **Internal gold** — product task. The pass/fail decision in
  exercise-02 reads from this.

## 5. Decoding and compute
- Greedy decoding (do_sample=False) for all benchmarks.
- bf16 inference on H100 / A100 80 GB.
- Pinned model revision + SHA256 per the embedder/service contract
  pattern in exercise-01.

## 6. Thresholds
See `eval/thresholds.yaml`. Changes require an ADR note; retroactive
threshold changes are not permitted.

## 7. Action rules
- All four pass → promote.
- MMMU / MMBench / POPE pass, internal gold fail → block; investigate.
- Internal gold pass, one public benchmark triage → file an issue,
  allow promotion with sign-off.
- Internal gold fail → trigger the fallback flip (see exercise-02).

## 8. Licence and intended use
See `eval/licences.md`. The plan does not ship benchmark data; it
links to the released repos and records the pulled SHA.
```

### 2.2 Pre-registered thresholds

```yaml
# eval/thresholds.yaml
# Numbers below are illustrative starting points; the ADR for this
# product sets the actual values, dated and signed off before the
# first eval run.
mmmu:
  val_overall_pass: 0.50
  val_overall_triage: 0.47
  per_subject_regression_tolerance: 0.03   # drop vs previous run
mmbench:
  dev_overall_pass: 0.75
  dev_overall_triage: 0.72
  circulareval_consistency_min: 0.85       # consistency across option permutations
pope:
  overall_f1_pass: 0.80
  no_precision_pass: 0.75                  # precision on "No" answers (hallucination)
  adversarial_split_min_f1: 0.75
internal_gold:
  task_accuracy_pass: 0.80
  grounded_crop_iou_50_pass: 0.60          # from exercise-04
  hallucination_rate_max: 0.05             # answers unsupported by the image
```

**Thresholds must be dated.** `thresholds.yaml` is checked in with an
ADR reference; moving a threshold without an ADR update is a
process violation that CI blocks. This is the same control as in
[exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md).

### 2.3 Per-benchmark runner contract

Every runner has the same shape:

```python
# eval/harness/base.py
"""Common runner contract for a VLM benchmark.

Each benchmark implements load(), prompt(), parse(), score().
The driver in run_all.py wires them together so the diff view and the
provenance block are the same across benchmarks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class EvalRow:
    example_id: str
    pred: str
    gold: str
    correct: bool
    meta: dict      # task / subject / split / etc.


class BenchmarkRunner:
    name: str
    release_sha: str      # e.g. HF dataset revision or git SHA

    def load(self) -> Iterable[dict]:  ...
    def prompt(self, ex: dict) -> str: ...
    def parse(self, raw: str, ex: dict) -> str: ...
    def score(self, rows: list[EvalRow]) -> dict: ...
```

Each benchmark runner records:

- `name`, `release_sha`, split name.
- Raw model output (`pred`), parsed answer, gold, boolean correct.
- Benchmark-specific metadata (MMMU subject, MMBench capability,
  POPE split, internal gold task id).

The driver collects rows, scores per benchmark, stamps provenance,
and writes two artifacts: the parquet row file (for later re-scoring)
and the markdown report.

### 2.4 MMMU runner

Key choices:

- Load the **validation split** from the official MMMU repository;
  the **test** split is leaderboard-only and must not be touched by
  routine CI.
- Use the official multiple-choice prompt template. MMMU answers are
  a letter (A–D or A–E); parsing accepts exactly the letter followed
  by end-of-answer, with a strict fallback to "no answer" rather
  than guessing. "No answer" counts as wrong.
- Report overall accuracy and per-subject accuracy; the per-subject
  diff view is where regressions localise.

```python
# eval/harness/mmmu.py (abridged)
import re

ANSWER_RE = re.compile(r"\b([A-E])\b")

class MmmuRunner(BenchmarkRunner):
    name = "mmmu_val"

    def prompt(self, ex):
        return (
            f"{ex['question']}\n"
            + "\n".join(f"{k}. {v}" for k, v in ex["options"].items())
            + "\nAnswer with the letter only."
        )

    def parse(self, raw, ex):
        m = ANSWER_RE.search(raw.strip().upper())
        return m.group(1) if m else "<none>"

    def score(self, rows):
        overall = sum(r.correct for r in rows) / len(rows)
        per_subject = {}
        for r in rows:
            s = r.meta["subject"]
            d = per_subject.setdefault(s, [0, 0])
            d[0] += int(r.correct); d[1] += 1
        return {
            "overall": overall,
            "per_subject": {s: c / n for s, (c, n) in per_subject.items()},
        }
```

### 2.5 MMBench runner (with CircularEval)

MMBench's **CircularEval** is the key feature: for each multiple-
choice item, run all cyclic permutations of the option list and
require the model to answer consistently. A model that depends on
"A" being first is not actually using the image.

```python
# eval/harness/mmbench.py (abridged)
class MmBenchRunner(BenchmarkRunner):
    name = "mmbench_dev_cn_en"

    def run(self, model, examples):
        rows = []
        for ex in examples:
            votes = []
            for rotated_options in _cyclic_permutations(ex["options"]):
                p = self.prompt({**ex, "options": rotated_options})
                raw = model.generate(ex["image"], p)
                votes.append(self.parse(raw, {**ex, "options": rotated_options}))
            # CircularEval: model is "right on this item" only if ALL
            # cyclic views agree AND the chosen option is gold.
            consistent = len(set(votes)) == 1
            correct = consistent and votes[0] == ex["gold"]
            rows.append(EvalRow(ex["id"], votes[0], ex["gold"], correct, ex["meta"]))
        return rows
```

Why CircularEval:

- Vanilla multiple-choice accuracy on VLMs is inflated by a few
  percent on average because of option-order bias. CircularEval is
  the published mitigation and the number MMBench's leaderboard
  reports as the headline.
- Reporting both numbers (raw and CircularEval) lets a reader see
  the drift between them; a widening gap is a signal that
  instruction-tuning drifted toward position bias.

### 2.6 POPE runner

POPE splits are **random**, **popular**, **adversarial**. The
adversarial split is the one that matters for hallucination
regression: objects that commonly co-occur with the scene subject
but are not actually present (e.g. "is there a fork on the table?"
in a kitchen photo where no fork is present).

Report:

- Overall accuracy.
- F1 and per-polarity precision (precision on "Yes" and precision on
  "No" separately). The "No" precision is the operative hallucination
  metric; a model that answers "Yes" to everything hits 50 % accuracy
  on a balanced set and ~0 "No" precision.

```python
# eval/harness/pope.py (abridged)
class PopeRunner(BenchmarkRunner):
    name = "pope"

    def prompt(self, ex):
        return f"{ex['question']} Answer with Yes or No only."

    def parse(self, raw, ex):
        t = raw.strip().lower()
        if t.startswith("yes"): return "yes"
        if t.startswith("no"): return "no"
        return "<none>"

    def score(self, rows):
        from collections import Counter
        tp = fp = fn = tn = 0
        for r in rows:
            if r.gold == "yes" and r.pred == "yes": tp += 1
            elif r.gold == "yes" and r.pred == "no": fn += 1
            elif r.gold == "no" and r.pred == "yes": fp += 1
            elif r.gold == "no" and r.pred == "no": tn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        no_precision = tn / (tn + fn) if tn + fn else 0.0
        return {
            "overall_accuracy": (tp + tn) / len(rows),
            "f1": f1,
            "yes_precision": precision,
            "no_precision": no_precision,
            "split_breakdown": {...},
        }
```

### 2.7 Internal gold-set runner

The internal set is product-shaped. For the triage example from
[exercise-02](../exercise-02-vlm-family-comparison-and-choice/SOLUTION.md),
each row is `{image, text_prompt, gold_fault_code, gold_crop_xyxy,
gold_summary}`. The runner scores:

- `task_accuracy`: top-1 fault-code match against the taxonomy.
- `grounded_crop_iou_50`: IoU ≥ 0.5 against the gold crop, using
  either the VLM's native grounding (per
  [exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md))
  or the bridge from
  [exercise-05](../exercise-05-grounding-dino-owlvit-open-vocab-detection/SOLUTION.md).
- `hallucination_rate`: fraction of answers that assert content not
  supported by the image, scored via a reference-matching rubric.
  The rubric is written down once and applied by a second-model LLM
  judge; the judge prompt is versioned and reviewed.

The key property: the internal set is **held out of every training
and tuning run**. The same discipline as in
[exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md)
and [exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md).

### 2.8 Driver and diff view

```python
# eval/harness/run_all.py (abridged)
import json
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq

def run_all(model, thresholds, out_dir):
    runners = [MmmuRunner(), MmBenchRunner(), PopeRunner(), InternalGoldRunner()]
    all_rows = []
    summary = {}
    for r in runners:
        rows = r.run(model, r.load())
        summary[r.name] = r.score(rows)
        for row in rows:
            all_rows.append({**row.__dict__, "benchmark": r.name, "release_sha": r.release_sha})
    pq.write_table(pa.Table.from_pylist(all_rows), out_dir / "eval_results.parquet")
    report = render_report(summary, thresholds, prev=load_prev(out_dir))
    (out_dir / "report.md").write_text(report)
    return summary
```

The diff view in the report:

- Headline: model id, revision, SHA256, code commit, date.
- Table of per-benchmark overall numbers vs last run and vs
  thresholds. Status column: `pass` / `triage` / `fail` /
  `regression`.
- Per-MMBench-capability delta table (only rows with |delta| >
  tolerance).
- POPE per-polarity precision with a "No" precision alert if below
  threshold.
- Internal gold: task accuracy, grounded IoU, hallucination rate.
- Supply-chain block: pinned revisions and SHA256 for the model and
  for every benchmark release.

---

## 3. Validation steps

1. **Thresholds pre-registered and ADR-dated.** The ADR precedes the
   first eval run. Retroactive moves are blocked by the CI gate.
2. **Deterministic decoding.** `do_sample=False` everywhere. Two
   consecutive runs on the same model+data reproduce the scores
   bit-for-bit.
3. **No leakage into the internal gold set.** CI check: the internal
   set's row ids do not appear in any training manifest in
   [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md).
4. **CircularEval on MMBench by default.** The headline MMBench
   number is the CircularEval number, not the raw. Raw is reported
   alongside as a sanity check.
5. **POPE "No" precision tracked separately.** Overall F1 can rise
   while "No" precision drops; the trip-wire is the "No" precision.
6. **Benchmark data provenance.** Every runner records the release
   SHA / HF dataset revision; the report shows it in the
   supply-chain block. OWASP ML05 and MITRE ATLAS supply-chain items
   both apply.
7. **Action rules executed.** The driver returns an exit code that
   reflects the action rule in §2.1 so CI gates can block or allow
   promotion mechanically.
8. **Licence crosswalk current.** `eval/licences.md` records each
   benchmark's licence and intended-use clause; benchmarks whose
   licences forbid commercial redistribution are documented as
   *evaluation-only*, which is what the plan uses them for.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Plan document** — intended use, cadence, owners, action rules | partial | all four | all four + thresholds table | all four + thresholds + ADR + licence crosswalk |
| **Benchmark coverage** — MMMU + MMBench + POPE + internal gold | one | two | three | all four, each with its own runner and provenance |
| **Internal gold held out** — no leakage into train/tune | not verified | asserted | CI check | CI check + row-id audit across [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md)'s manifests |
| **CircularEval + per-polarity POPE** — bias and hallucination surfacing | raw only | CircularEval only | CircularEval + POPE overall | CircularEval + POPE per-polarity + adversarial split surfaced |
| **Deterministic decoding** — greedy, pinned revisions, bit-reproducible | not addressed | greedy | greedy + pinned model revision | greedy + model + processor + benchmark data SHAs pinned |
| **Diff view + action rules** — report shows deltas against previous run and triggers promotions/fallbacks | no diff | per-benchmark deltas | deltas + action rules | deltas + action rules + CI exit code tied to the rules |
| **Governance** — NIST AI RMF Map/Measure/Manage + OWASP ML05 + ATLAS supply-chain pin + licence crosswalk | not addressed | Map only | Map + Measure | Map + Measure + Manage + crosswalk + supply-chain pin |

---

## 5. Common mistakes

1. **Running MMMU test split in CI.** The test split is held-out for
   leaderboard scoring; using it in routine CI contaminates future
   comparisons. Use the dev/val splits for internal loops.
2. **Reporting raw MMBench, not CircularEval.** Raw accuracy is
   inflated by option-order bias; the leaderboard reports
   CircularEval for a reason.
3. **Treating POPE accuracy as hallucination.** A "yes-to-everything"
   model hits 50 % accuracy on balanced POPE but has ~0 "No"
   precision. Track per-polarity precision; "No" precision is the
   hallucination signal.
4. **Internal gold set reused from the training mix.** The one line
   of leakage that invalidates the entire eval. The CI row-id audit
   in §3 step 3 is the control.
5. **Sampling at inference "for diversity".** It is a different
   measurement. Greedy for eval; sampling is a separate study.
6. **Thresholds moved after the run.** Not evaluation. The ADR +
   date discipline is the governance control.
7. **No per-capability (MMBench) delta view.** Headline numbers do
   not tell you what broke; per-capability deltas do.
8. **Governance omission.** No pinned revisions, no benchmark SHA,
   no licence crosswalk. The eval report is a security artifact;
   OWASP ML05 and MITRE ATLAS supply-chain items both apply to the
   benchmark releases pulled from the internet.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Map
  (intended use, cadence, owners), Measure (benchmark scores and
  diffs), Manage (ADR + fallback trigger).
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML05 (Model Supply Chain) and the data-supply-chain items apply
  to both the model and the benchmark releases.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain and
  model-poisoning techniques; pinned revisions + SHA are the
  controls.

Reference implementations and project documentation:

- MMMU benchmark. <https://mmmu-benchmark.github.io/> and
  <https://github.com/MMMU-Benchmark/MMMU>. Code, splits, prompt
  templates, and licence.
- MMBench. <https://mmbench.opencompass.org.cn/home> and
  <https://github.com/open-compass/MMBench>. CircularEval protocol
  and evaluation code.
- POPE. <https://github.com/AoiDragon/POPE>. Splits, prompts, and
  scoring code.
- OpenCompass VLM evaluation toolkit (VLMEvalKit).
  <https://github.com/open-compass/VLMEvalKit>. Reference harness
  implementations the runners in §2 track.

Foundational papers:

- Yue, X. *et al.* *MMMU: A Massive Multi-discipline Multimodal
  Understanding and Reasoning Benchmark for Expert AGI.* CVPR 2024.
- Liu, Y. *et al.* *MMBench: Is Your Multi-modal Model an All-around
  Player?* ECCV 2024.
- Li, Y. *et al.* *Evaluating Object Hallucination in Large
  Vision-Language Models.* EMNLP 2023 (POPE).
