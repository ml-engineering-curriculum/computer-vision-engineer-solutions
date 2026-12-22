# Exercise 05 — Face-Recognition NIST-FRVT Reporting Recipe

Module: `mod-111-cv-verticals-medical-geospatial-industrial`
Type: implementation recipe (reporting bundle + driver + report
template + grading rubric)

---

## 1. Solution overview

The deliverable is a **NIST-FRVT-structured reporting bundle** for
a 1:1 face-verification system. The bundle:

- adopts the measurement vocabulary NIST uses in the Face
  Recognition Vendor Test (FRVT, continued as the Face Recognition
  Technology Evaluation, FRTE) and Face Analysis Technology
  Evaluation (FATE),
- fixes operating points, cohort definitions, and sample-size
  rules *before* numbers are computed,
- produces a `frvt_style_report.md` whose section structure
  mirrors public NIST FRTE / FATE reports,
- emits a `frvt_report.json` so the numbers can be compared
  across releases.

This exercise is the **reporting** sibling of
[exercise-05 in mod-108](../../mod-108-cv-evaluation-robustness-and-safety/exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md),
which is the **audit-plan** drill. The audit drill is about
scoping the measurement; this recipe is about producing a
NIST-style report once the measurement has been scoped. Teams
that need both artefacts for the same system should run the
audit drill first (to fix cohorts and operating points) and
then run this recipe to produce the report.

Design claims the recipe commits to:

1. **FMR and FNMR are the primary quantities.** Every other
   number in the report is derived from these two or is
   supporting information.
2. **Operating points are pre-registered.** Thresholds are set on
   the development set *before* reporting; per-cohort re-tuning
   on the test set is a protocol error.
3. **Demographic differentials are the point of the report.** A
   model with a uniformly acceptable FMR on the pooled
   population can still have a 10× FMR differential across
   demographic cohorts, which is exactly the finding NIST
   reports catch.
4. **Sample-size rules are reported alongside the number.** FMR
   at `10⁻⁴` reported on 1,000 impostor pairs is a point
   estimate on a sample of 1,000 — the report says so.

> **Important scope note.** This recipe is a *reporting drill*
> — it teaches the FRTE / FATE reporting pattern. It is not a
> NIST submission. The project pages below are the controlling
> references for terminology and reporting conventions.

Output artifacts (all in-repo):

- `src/run_frvt_eval.py` — driver that reads a pair file, runs
  the model under test, writes raw scores, and produces the
  structured report.
- `src/metrics.py` — FMR, FNMR, DET curve, bootstrapped CI,
  cohort breakdown.
- `templates/frvt_style_report.md` — the report template
  modelled on NIST FRTE / FATE reports.
- `configs/frvt_1to1_v2026.yaml` — frozen reporting config:
  operating points, cohorts, sample thresholds, pair-file hash.
- `reports/<model_id>/frvt_report.json` — structured output.

---

## 2. Worked implementation

### 2.1 Primary references

- NIST Information Technology Laboratory. *Face Recognition
  Technology Evaluation (FRTE), formerly FRVT.*
  <https://pages.nist.gov/frvt/>. Active NIST project page with
  the current FRTE / FATE test suite.
- NIST. *Face Analysis Technology Evaluation (FATE)
  Demographics.*
  <https://pages.nist.gov/frvt/html/frvt_demographics.html>.
  Reports FMR / FNMR demographic differentials; this recipe's
  report template mirrors its headings.
- Grother, P., Ngan, M., Hanaoka, K. *Face Recognition Vendor
  Test (FRVT) Part 3: Demographic Effects.* NIST Interagency
  Report (NISTIR) 8280. December 2019.
  <https://nvlpubs.nist.gov/nistpubs/ir/2019/NIST.IR.8280.pdf>.
  The landmark public report on cohort differentials; its
  per-cohort FMR / FNMR table structure is the model for the
  report template below.

### 2.2 Task and vocabulary

The recipe covers **1:1 face verification** only. 1:N face
identification is a sibling task with its own reporting (FPIR /
FNIR rank-1 and rank-k) and is covered by a separate FRTE
section; its recipe is left as a dedicated extension in
`mod-105` because the pair-generation and reporting differ.

Vocabulary used throughout:

- **FMR — False Match Rate.** `P(model(a, b) matches | a ≠ b)`.
  Security error. Lower is safer.
- **FNMR — False Non-Match Rate.** `P(model(a, b) differs |
  a = b)`. Usability error. Lower is more convenient.
- **Operating point.** A fixed threshold on the model's
  similarity score. Reports fix operating points on the
  development set and report measurements against them on the
  test set.
- **DET curve.** Detection Error Trade-off — FNMR vs FMR on
  log–log axes. The DET curve is the canonical face-recognition
  trade-off plot; ROC is a less-common alternative.
- **Demographic differential.** The ratio or difference in a
  given metric across demographic cohorts. NISTIR 8280 reports
  differentials across sex, age, and race/ethnicity.
- **Impostor pair.** Two samples of *different* subjects used to
  estimate FMR.
- **Genuine pair.** Two samples of the *same* subject used to
  estimate FNMR.

### 2.3 Driver (`run_frvt_eval.py`)

```python
# src/run_frvt_eval.py
"""
FRVT-style evaluation driver.

Inputs:
  pairs.csv   -- subject_a, image_a, subject_b, image_b, label (gen/imp)
  cohorts.csv -- subject, sex, age_band, race_ethnicity (self-reported)
  model_id    -- pinned hash of the model binary

Outputs:
  raw_scores.parquet -- one row per pair with similarity + cohort flags
  frvt_report.json   -- the aggregated numbers
  report.md          -- rendered from templates/frvt_style_report.md
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_pairs(pairs_path, cohorts_path):
    pairs = pd.read_csv(pairs_path)
    cohorts = pd.read_csv(cohorts_path).set_index("subject")
    for side in ("a", "b"):
        for col in ("sex", "age_band", "race_ethnicity"):
            pairs[f"{side}_{col}"] = pairs[f"subject_{side}"] \
                .map(cohorts[col])
    return pairs


def compute_scores(pairs, score_fn):
    pairs = pairs.copy()
    pairs["score"] = [score_fn(a, b)
                      for a, b in zip(pairs.image_a, pairs.image_b)]
    return pairs


def thresholds_at_fmr(scores, target_fmr):
    impostor = np.sort(scores["impostor"])[::-1]
    idx = int(np.ceil(target_fmr * len(impostor))) - 1
    return float(impostor[max(idx, 0)])


def fnmr_at_threshold(scores, thr):
    genuine = scores["genuine"]
    return float((genuine < thr).sum() / max(len(genuine), 1))
```

Conventions the driver commits to:

1. **`pairs.csv` is the test-time input, not the model.** The
   pair file is versioned and hashed; swapping pairs changes the
   result and is tracked separately from model changes.
2. **Cohort labels are self-reported.** `cohorts.csv` carries
   self-reported values; inferred labels are not acceptable for
   the demographic table and are refused by the driver.
3. **Scores are preserved as raw floats.** The report is
   derived from `raw_scores.parquet`; re-deriving the report
   with a different threshold or a different cohort grouping
   does not require re-running the model.

### 2.4 Metrics (`metrics.py`)

```python
# src/metrics.py
import numpy as np


def bootstrap_ci(values, n=1000, alpha=0.05, rng=None):
    rng = rng or np.random.default_rng(0)
    samples = rng.choice(values, size=(n, len(values)), replace=True)
    estimates = samples.mean(axis=1)
    lo, hi = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return float(estimates.mean()), float(lo), float(hi)


def det_curve(genuine, impostor, points=200):
    thresholds = np.linspace(min(impostor.min(), genuine.min()),
                             max(impostor.max(), genuine.max()),
                             points)
    fmrs = [(impostor >= t).mean() for t in thresholds]
    fnmrs = [(genuine < t).mean() for t in thresholds]
    return np.array(fmrs), np.array(fnmrs), thresholds
```

Reporting rules:

- **Report FMR and FNMR together.** Reporting FNMR without FMR
  (or vice versa) is meaningless — the threshold is a free
  parameter.
- **Report confidence intervals.** NIST reports cite 95% CI via
  bootstrap or via asymptotic approximations; this recipe
  defaults to bootstrap with 1000 resamples.
- **Report at pre-registered operating points.** The default is
  `FMR ∈ {10⁻³, 10⁻⁴, 10⁻⁵}`; the config can override.

### 2.5 Report template (`frvt_style_report.md`)

```markdown
# Face Recognition Verification (1:1) — Report
Model: {{model_id}}
Report date: {{report_date}}
Config hash: {{config_sha256}}

## 1. Executive summary
- Pooled FMR at primary operating point ({{fmr_target_primary}}):
  **{{fnmr_pooled_primary}}** (95% CI {{fnmr_ci_primary}}).
- Worst-cohort FNMR at primary operating point:
  **{{fnmr_worst_cohort_primary}}** on cohort
  **{{fnmr_worst_cohort_name}}** (95% CI {{fnmr_worst_cohort_ci}}).
- Worst-cohort FMR at primary operating point:
  **{{fmr_worst_cohort_primary}}** on cohort
  **{{fmr_worst_cohort_name}}** (95% CI {{fmr_worst_cohort_ci}}).

## 2. Data and operating points
- Pair file: `{{pairs_file}}` ({{num_genuine}} genuine,
  {{num_impostor}} impostor pairs).
- Cohort file: `{{cohorts_file}}`; labels are self-reported.
- Primary operating point: `FMR = {{fmr_target_primary}}`.
- Secondary operating points: `FMR ∈ {{fmr_target_secondary}}`.
- Thresholds were set on `{{dev_set_name}}` on {{dev_set_date}};
  this report evaluates at those thresholds.
- Minimum cohort size for a reported FMR at `10⁻⁴`:
  **{{min_impostor_pairs_per_cohort}}** (pairs); smaller cohorts
  are reported as **insufficient data**.

## 3. Pooled results
| Operating point | FMR (target) | FNMR observed | 95% CI |
|---|---|---|---|
| Primary   | {{fmr_target_primary}}   | {{fnmr_pooled_primary}}   | {{fnmr_ci_primary}}   |
| Secondary | {{fmr_target_secondary}} | {{fnmr_pooled_secondary}} | {{fnmr_ci_secondary}} |

## 4. Demographic differentials — sex
| Cohort (sex) | Pair count | FMR observed | FNMR observed | Differential vs pooled |
|---|---|---|---|---|

## 5. Demographic differentials — age band
| Cohort (age band) | Pair count | FMR observed | FNMR observed | Differential vs pooled |
|---|---|---|---|---|

## 6. Demographic differentials — race / ethnicity
| Cohort (race / ethnicity) | Pair count | FMR observed | FNMR observed | Differential vs pooled |
|---|---|---|---|---|

## 7. DET curve
See `figures/det_curve.png`. Axes are log–log. Overlays: pooled
(black) and per-cohort (coloured).

## 8. Sample-size caveats
Cohorts below the minimum reportable sample sizes:
{{under_reportable_table}}.

## 9. Known limitations
- Cohort labels are self-reported and may not match the
  model's inferred perception of demographic traits.
- {{additional_dataset_limitations}}.

## 10. Reproducibility
- Model hash: `{{model_sha256}}`.
- Config hash: `{{config_sha256}}`.
- Pair file hash: `{{pairs_sha256}}`.
- Cohort file hash: `{{cohorts_sha256}}`.
- Driver + metrics code commit: `{{commit}}`.
```

The template is filled by `run_frvt_eval.py` — fields in `{{...}}`
are either direct metric values or short computed phrases. The
rubric requires every section to be present in the rendered
report even if its result is "insufficient data"; silently
dropping a section is a reporting failure.

### 2.6 Config (`configs/frvt_1to1_v2026.yaml`)

```yaml
report_profile: frvt_1to1

model:
  id: face_verify_v2026.12.0
  checkpoint_sha256: <pinned>
  framework: pytorch
  framework_version: "2.4.0"

data:
  pairs_file: data/frvt/pairs_v2026.12.0.csv
  pairs_sha256: <pinned>
  cohorts_file: data/frvt/cohorts_v2026.12.0.csv
  cohorts_sha256: <pinned>
  dev_set_name: dev_v2026.11
  dev_set_date: 2026-11-10

operating_points:
  target_fmr_primary: 1.0e-4
  target_fmr_secondary: [1.0e-3, 1.0e-5]

cohorts:
  sex:   [male, female, self_describe]
  age_band:
    - [0, 18]
    - [18, 35]
    - [35, 65]
    - [65, 200]
  race_ethnicity:
    - american_indian_or_alaska_native
    - asian
    - black_or_african_american
    - hispanic_or_latino
    - native_hawaiian_or_other_pacific_islander
    - white
    - two_or_more_races
    - self_describe

sample_size:
  min_impostor_pairs_per_cohort: 100000   # 10 / target_fmr_primary
  min_genuine_pairs_per_cohort: 1000

reporting:
  bootstrap_resamples: 1000
  ci_alpha: 0.05
  differential_vs: pooled

ethical_prereqs:
  consent_documented: true
  irb_or_equivalent_review: true
  biometric_data_governance: true
  notes: >
    All biometric data in `pairs_file` and `cohorts_file` was
    collected with documented consent. Demographic labels are
    self-reported by the enrolled subjects; inferred labels are
    disallowed by this config.
```

### 2.7 Comparison to the audit-plan drill

[mod-108 exercise-05](../../mod-108-cv-evaluation-robustness-and-safety/exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md)
authors the audit plan — it fixes cohorts, operating points, and
sample sizes. This exercise is the downstream report producer:
given those decisions, it generates the structured bundle that a
release gate consumes.

| Concern | Audit drill (mod-108 ex-05) | This recipe (mod-111 ex-05) |
|---|---|---|
| Choosing operating points | yes | consumes the decision |
| Choosing cohorts | yes | consumes the decision |
| Sample-size thresholds | yes | enforces them in reporting |
| Producing the pair file | upstream | consumes it |
| Producing the structured report | sketch | full implementation |
| Rendering to the FRVT-style markdown | template only | driver fills template |

A production deployment runs both: the audit plan is the
reviewable commitment, and the report is the deliverable.

### 2.8 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Measure 2.1 / 2.3** — identify + evaluate performance metrics | FMR / FNMR at pre-registered operating points, with CIs and cohort breakdowns |
| NIST AI RMF **Measure 2.11** — fairness and bias | Demographic differential tables (sex, age band, race/ethnicity) are first-class report sections |
| NIST AI RMF **Govern 1.4** — accountability | Model, pair, cohort, and config hashes are reported in Section 10 |
| OWASP ML Top 10 **ML04** — membership-inference risk | Pair file is a sensitive artefact; config asserts biometric-data governance |
| OWASP ML Top 10 **ML06** — model and data provenance | Model and data hashes pinned; driver refuses to run if hashes are unset |
| MITRE ATLAS — technique: *Evade ML Model* | FMR reporting at tight operating points (`10⁻⁵`) stresses the security error directly |

---

## 3. Validation steps

1. **Install smoke test.** `python -c "import numpy, pandas; print(pd.__version__)"`
   prints. The driver does not depend on any face-recognition
   framework — it works with any `score_fn(image_a, image_b) ->
   float` callable.
2. **Ethical prerequisites check.** Driver refuses to run unless
   `ethical_prereqs.{consent_documented, irb_or_equivalent_review,
   biometric_data_governance}` are all `true`. A missing
   prerequisite is a hard stop.
3. **Hash check.** Model, pair, cohort, and config hashes in the
   config are compared against the files on disk before any
   score is computed.
4. **Threshold-on-dev check.** The report must declare a
   `dev_set_name` and `dev_set_date`; a threshold computed on
   the test pair file is caught by the driver, which maintains
   a separate dev split hash.
5. **Sample-size enforcement.** Cohorts below the configured
   minimum are explicitly tagged "insufficient data" in Section
   8, with the actual pair count, rather than silently omitted.
6. **DET curve emission.** `figures/det_curve.png` is generated
   on every run; absence is a reporting failure.
7. **Differential-vs-pooled correctness.** Per-cohort FMR / FNMR
   are divided by the pooled FMR / FNMR at the same target
   operating point, not at the cohort-specific threshold.
8. **Reproducibility.** Two runs over the same pair file and the
   same model hash produce identical `frvt_report.json` modulo
   the bootstrap seed, which is fixed.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **FMR + FNMR reported together** at pre-registered operating points | one metric only | both at one operating point | both at three operating points | both + 95% CI + DET curve |
| **Demographic differentials** for sex, age band, race / ethnicity | none | one dimension | two dimensions | all three with insufficient-data flagging |
| **Sample-size rules** named in config and enforced in report | not enforced | named but not enforced | enforced | enforced + under-reportable table in report |
| **Operating-point pre-registration** — thresholds set on dev, not re-tuned on test | silent re-tuning | thresholds declared | declared + dev-split hash pinned | declared + hash + CI check that blocks test-tuning |
| **Ethical prerequisites** — consent, IRB, biometric data governance | absent | mentioned | required by config | required + driver refuses to run if missing |
| **Reproducibility** — model, data, config hashes in report | missing | one | two | all three + commit sha of driver |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Reporting FNMR without FMR (or vice versa).
- Re-tuning the threshold on the test pair file to improve a
  worst-cohort number.
- Using inferred demographic labels in the demographic table
  while describing them as "cohorts."
- Dropping cohorts below sample-size threshold silently instead
  of flagging them as insufficient data.
- Running the driver without the `ethical_prereqs.*` gates set
  to `true`.

---

## 5. Common mistakes

1. **Headline accuracy, no breakdown.** "99.5% accurate" is the
   number marketing wants; it hides the specific demographic
   differential the FRTE / FATE reports catch. The report
   structure forces the breakdown.
2. **Per-cohort threshold tuning on the test set.** If each
   cohort gets its own threshold selected to minimise its own
   FNMR, FMR will quietly rise in a way the pooled number
   doesn't catch. Thresholds are set once on dev.
3. **Confusing 1:1 verification and 1:N identification.** They
   have different metrics (FMR / FNMR vs FPIR / FNIR) and
   different pair constructions. A 1:1 report does not cover a
   1:N deployment.
4. **Using inferred labels.** A model that labels cohorts from
   pixels and then reports differentials across its own labels
   is measuring itself. NIST's reports use self-reported labels.
5. **Reporting FMR = 0 at a tight operating point on a small
   sample.** FMR = 0 with 500 impostor pairs tells you only that
   the model made zero mistakes on 500 pairs. The report flags
   this explicitly via the sample-size rule.
6. **Omitting cohorts with too-few pairs.** Silently omitting an
   under-sampled cohort reads as "no issue there." The report
   requires the row to be present with a visible "insufficient
   data" flag.
7. **Shipping a report without the DET curve.** The DET is the
   canonical face-recognition visualisation; its absence is the
   single easiest tell that a report was not patterned on NIST's
   output.
8. **Treating biometric pair files as if they were ordinary
   datasets.** Pair files encode identity; the governance
   section of this recipe is as important as the metric section.

---

## 6. References

Primary (official NIST pages):

- NIST Information Technology Laboratory. *Face Recognition
  Technology Evaluation (FRTE), formerly FRVT.*
  <https://pages.nist.gov/frvt/>.
- NIST. *Face Analysis Technology Evaluation (FATE)
  Demographics.*
  <https://pages.nist.gov/frvt/html/frvt_demographics.html>.
- Grother, P., Ngan, M., Hanaoka, K. *Face Recognition Vendor
  Test (FRVT) Part 3: Demographic Effects.* NIST IR 8280.
  <https://nvlpubs.nist.gov/nistpubs/ir/2019/NIST.IR.8280.pdf>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Related exercises:

- Upstream audit-plan drill:
  [mod-108 exercise-05](../../mod-108-cv-evaluation-robustness-and-safety/exercise-05-nist-frvt-demographic-audit-drill/SOLUTION.md).
  Fixes cohorts, operating points, sample-size rules; this
  recipe consumes those decisions.
