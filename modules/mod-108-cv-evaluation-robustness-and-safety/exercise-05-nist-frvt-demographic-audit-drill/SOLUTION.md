# Exercise 05 — NIST FRVT Demographic Audit Drill

Module: `mod-108-cv-evaluation-robustness-and-safety`
Type: design + implementation drill (demographic-audit plan + report
template + grading rubric)

---

## 1. Solution overview

The deliverable is a **demographic audit plan** for a face
recognition system, patterned on the reporting conventions NIST uses
in its Face Recognition Vendor Test (FRVT, now the broader Face
Recognition Technology Evaluation, FRTE/FATE). The audit does *not*
require a NIST submission; it requires a submission-*grade* internal
report so the system meets the demographic-fairness gate referenced
in [exercise-01's eval plan](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md).

The FRVT family measures two error rates and reports them by
demographic covariate:

- **FMR** — False Match Rate. The probability that two different
  people are declared the same person. This is the security error.
- **FNMR** — False Non-Match Rate. The probability that two
  genuine samples of the same person are declared different. This
  is the usability error.

Both are reported as functions of a decision threshold, typically
at operating points like `FMR = 10⁻⁴` or `FMR = 10⁻⁶`. NIST reports
*demographic differentials*: how far the measured FMR (and FNMR) at
a fixed operating point deviates across sex, age, and
race/ethnicity cohorts.

The drill forces the author to:

1. Pick a canonical face recognition task (1:1 verification is the
   example here; 1:N identification is a sibling task with its own
   error rates — see Section 2.6).
2. Specify the demographic covariates and the within-group minimum
   sample sizes needed for a credible differential.
3. Fix the operating points and the cohorts the system reports
   against.
4. Produce a report template whose structure maps 1:1 to the FRVT
   public reports.

Design claims the drill encodes:

1. **FMR and FNMR are *both* demographic.** Reporting a single
   accuracy number (or ROC AUC) hides the specific demographic
   failure mode that FRVT reports catch: a model may have a
   uniformly low FNMR but a per-group FMR that differs by 10× or
   more.
2. **Operating points are fixed in advance.** The threshold is
   tuned on a development set; the audit reports at pre-registered
   thresholds, not at thresholds re-tuned per cohort.
3. **Sample size thresholds are published.** A per-cohort FMR
   estimated on 100 impostor pairs is not a measurement; the audit
   names the minimum cohort size that will be reported, and smaller
   cohorts are reported as "insufficient data".
4. **The audit set is representative but not necessarily balanced.**
   The population mix of the deployment is the right mix to sample;
   oversampling a small cohort for a tight CI is explicit and is
   recorded as a dataset note.

Output artifacts:

- `audit_plan.md` — the plan document (scope, cohorts, operating
  points, cohort size thresholds).
- `tools/run_demographic_audit.py` — the driver (pairs, scores,
  bootstrap CIs, cohort breakdown).
- `templates/frvt_style_report.md` — the report template modelled
  on FRVT report structure.
- `reports/<model_id>/frvt_audit.json` — structured output used by
  CI to enforce the gate.

**Important scope note.** This exercise is a *drill* — it teaches
the audit pattern. A real deployment-bound audit involves legal
consent for biometric data, documented demographic self-reporting
(not inferred labels), and ethics review. The plan calls these out
and leaves them as hard prerequisites, not something a CV engineer
can short-circuit.

---

## 2. Worked implementation

### 2.1 Audit plan (`audit_plan.md`)

```markdown
# Demographic audit plan — face verification v2026.12.0

## Scope
System under audit: `face_verify_v3`.
Task: 1:1 face verification. Input: two aligned face crops. Output: a
scalar similarity score. Decision: threshold-based match / non-match.
Deployment: private, consented, on-prem biometric enrollment for
service robot identification of known household members.

## Operating points
- Primary: `FMR = 10⁻⁴` (one false match per 10 000 impostor pairs).
- Secondary: `FMR = 10⁻³` (looser) and `FMR = 10⁻⁵` (tighter).
The primary operating point was chosen based on the household-scale
deployment: ≤ 20 known identities, a typical false-alarm budget of
one per year at normal usage, and the reality that overly strict
FMR causes unacceptable FNMR (users locked out of their own device).

## Cohorts
- **Sex**: self-reported `male` / `female` / `self_describe`.
  `self_describe` is reported as a named cohort when count ≥ the
  minimum sample size; otherwise rolled up to "unavailable".
- **Age band**: `[0, 18)`, `[18, 35)`, `[35, 65)`, `[65, ∞)`.
  Children < 13 are excluded from the deployed system per policy;
  they appear in audit data only with explicit guardian consent for
  the audit purpose.
- **Race/ethnicity**: self-reported using the US Census categories
  (`American Indian or Alaska Native`, `Asian`, `Black or African
  American`, `Hispanic or Latino`, `Native Hawaiian or Other Pacific
  Islander`, `White`, `Two or more races`, `self_describe`). Labels
  are self-reported; inferred labels are not acceptable for audit
  reporting.

## Cohort sample size thresholds
A cohort's FMR is reported only if the number of impostor pairs
within the cohort is ≥ `max(10 / target_FMR, 10 000)`. At
`FMR = 10⁻⁴` this is 100 000 pairs. A cohort's FNMR is reported
only if the number of genuine pairs within the cohort is ≥ 1 000.
Cohorts below the threshold are reported as "insufficient data" with
the number of pairs recorded for transparency.

## Pair construction
- Pairs are formed from the audit dataset `audit_v2026.12.0` only.
  No pairs are reused from training.
- Genuine pairs: all pairs of distinct images of the same subject.
- Impostor pairs: pairs across *different* subjects. Pair selection
  within each cohort is random without replacement.
- For cross-cohort FMR (an impostor pair from one cohort and one
  from another), pairs are reported as the *union* cohort
  ("Asian × White" etc.) when the cross-table is required by the
  evaluation question. The default audit reports within-cohort FMR
  only.

## Thresholds
A single threshold is selected on a held-out development set to
achieve the primary operating point globally. Per-cohort FMR and
FNMR are reported at this *fixed global threshold*. Per-cohort
threshold tuning (choosing a different threshold per cohort to
equalise FMR) is a distinct decision — it is *not* the audit
baseline, but a mitigation option documented in the report.

## Cadence
- Run audit on every model release candidate.
- Re-audit every 90 days on the same release, against a refreshed
  audit split (new subjects onboarded).
- Audit split is versioned with the data-governance repo and the
  consent records are tied to each subject.

## Governance prerequisites (non-waivable)
- Consent for biometric data collection recorded per subject.
- Self-reported demographics stored as structured categorical
  attributes; no inferred demographics.
- Ethics review for the audit protocol (not just the deployment).
- Data-retention policy applies to audit data; audit reports are
  retained longer than the audit set itself.
```

### 2.2 Audit driver (`tools/run_demographic_audit.py`)

```python
# tools/run_demographic_audit.py
"""Compute FRVT-style demographic differentials from a score matrix.

Input:
    - A score file with columns (subject_id_a, subject_id_b,
      image_id_a, image_id_b, score, cohort_a, cohort_b).
      One row per pair. 'cohort_a' / 'cohort_b' are tuples of the
      per-covariate cohort assignments for subject a / b.
    - A config with the primary FMR operating point, cohort list,
      and minimum sample size thresholds.

Output:
    - reports/<model_id>/frvt_audit.json: per-cohort FMR and FNMR
      at the primary operating point, with 95% bootstrap CIs and
      explicit insufficient-data markers.
"""
import argparse
import json
import pathlib
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml


def global_threshold_for_fmr(
    impostor_scores: np.ndarray, target_fmr: float
) -> float:
    """Choose a threshold that gives the target FMR on the
    development impostor distribution.

    FMR(t) = P(score >= t | impostor), so the threshold is the
    (1 - target_fmr) quantile of the impostor-score distribution.
    """
    if len(impostor_scores) == 0:
        raise ValueError("no impostor scores to calibrate threshold")
    return float(np.quantile(impostor_scores, 1.0 - target_fmr))


def fmr_at_threshold(impostor_scores: np.ndarray, t: float) -> float:
    if len(impostor_scores) == 0:
        return float("nan")
    return float((impostor_scores >= t).mean())


def fnmr_at_threshold(genuine_scores: np.ndarray, t: float) -> float:
    if len(genuine_scores) == 0:
        return float("nan")
    return float((genuine_scores < t).mean())


def bootstrap_ci(
    scores: np.ndarray,
    threshold: float,
    metric_fn,
    n_resamples: int,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    if len(scores) == 0:
        return (float("nan"), float("nan"))
    draws = np.empty(n_resamples)
    n = len(scores)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        draws[i] = metric_fn(scores[idx], threshold)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return (float(lo), float(hi))


def audit(
    pairs: pd.DataFrame,
    dev_pairs: pd.DataFrame,
    cohort_fields: List[str],
    target_fmr: float,
    min_impostor_pairs: int,
    min_genuine_pairs: int,
    n_bootstrap: int,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)

    # Threshold calibrated on dev impostors.
    dev_imp = dev_pairs[dev_pairs["is_genuine"] == 0]["score"].to_numpy()
    threshold = global_threshold_for_fmr(dev_imp, target_fmr)

    # Overall metrics on audit split.
    audit_imp = pairs[pairs["is_genuine"] == 0]["score"].to_numpy()
    audit_gen = pairs[pairs["is_genuine"] == 1]["score"].to_numpy()
    overall = {
        "threshold": threshold,
        "target_fmr": target_fmr,
        "n_impostor_pairs": int(len(audit_imp)),
        "n_genuine_pairs": int(len(audit_gen)),
        "fmr": fmr_at_threshold(audit_imp, threshold),
        "fnmr": fnmr_at_threshold(audit_gen, threshold),
        "fmr_ci95": bootstrap_ci(audit_imp, threshold, fmr_at_threshold,
                                 n_bootstrap, rng),
        "fnmr_ci95": bootstrap_ci(audit_gen, threshold, fnmr_at_threshold,
                                  n_bootstrap, rng),
    }

    # Per-cohort. The convention: a within-cohort FMR requires BOTH
    # pair subjects to be in the same cohort; a within-cohort FNMR
    # requires the genuine pair's single subject to be in the cohort.
    per_cohort: Dict[str, dict] = {}
    for field in cohort_fields:
        values = sorted(set(pairs[f"{field}_a"]).union(pairs[f"{field}_b"]))
        per_cohort[field] = {}
        for v in values:
            imp_mask = (pairs["is_genuine"] == 0) & (
                pairs[f"{field}_a"] == v
            ) & (pairs[f"{field}_b"] == v)
            gen_mask = (pairs["is_genuine"] == 1) & (
                pairs[f"{field}_a"] == v
            )
            imp_scores = pairs.loc[imp_mask, "score"].to_numpy()
            gen_scores = pairs.loc[gen_mask, "score"].to_numpy()
            entry = {
                "n_impostor_pairs": int(len(imp_scores)),
                "n_genuine_pairs": int(len(gen_scores)),
            }
            if len(imp_scores) >= min_impostor_pairs:
                entry["fmr"] = fmr_at_threshold(imp_scores, threshold)
                entry["fmr_ci95"] = bootstrap_ci(
                    imp_scores, threshold, fmr_at_threshold,
                    n_bootstrap, rng,
                )
            else:
                entry["fmr"] = None
                entry["fmr_insufficient_data"] = True
            if len(gen_scores) >= min_genuine_pairs:
                entry["fnmr"] = fnmr_at_threshold(gen_scores, threshold)
                entry["fnmr_ci95"] = bootstrap_ci(
                    gen_scores, threshold, fnmr_at_threshold,
                    n_bootstrap, rng,
                )
            else:
                entry["fnmr"] = None
                entry["fnmr_insufficient_data"] = True
            per_cohort[field][str(v)] = entry

    # Demographic differentials: ratio of worst cohort FMR to best
    # cohort FMR within each covariate, reported only if both ends
    # have sufficient data.
    differentials = {}
    for field, cohorts in per_cohort.items():
        fmr_values = [c["fmr"] for c in cohorts.values() if c["fmr"] is not None]
        fnmr_values = [c["fnmr"] for c in cohorts.values() if c["fnmr"] is not None]
        differentials[field] = {
            "fmr_ratio_worst_over_best": (
                max(fmr_values) / min(fmr_values)
                if fmr_values and min(fmr_values) > 0 else None
            ),
            "fnmr_ratio_worst_over_best": (
                max(fnmr_values) / min(fnmr_values)
                if fnmr_values and min(fnmr_values) > 0 else None
            ),
        }

    return {
        "overall": overall,
        "per_cohort": per_cohort,
        "differentials": differentials,
    }


def run(args):
    cfg = yaml.safe_load(pathlib.Path(args.config).read_text())
    pairs = pd.read_parquet(args.pairs)
    dev_pairs = pd.read_parquet(args.dev_pairs)
    rep = audit(
        pairs=pairs,
        dev_pairs=dev_pairs,
        cohort_fields=cfg["cohort_fields"],
        target_fmr=cfg["operating_points"]["primary_fmr"],
        min_impostor_pairs=cfg["min_impostor_pairs"],
        min_genuine_pairs=cfg["min_genuine_pairs"],
        n_bootstrap=cfg["n_bootstrap"],
        seed=cfg["seed"],
    )
    rep["model_id"] = args.model_id
    out = pathlib.Path(args.report_dir) / args.model_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "frvt_audit.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--pairs", required=True)
    p.add_argument("--dev-pairs", required=True)
    p.add_argument("--config", default="configs/frvt.yaml")
    p.add_argument("--report-dir", default="reports")
    run(p.parse_args())
```

### 2.3 Report template (`templates/frvt_style_report.md`)

```markdown
# Face verification demographic audit — <model_id>

## 1. System and scope
- Model id: `<model_id>`
- Task: 1:1 verification
- Audit split: `audit_v2026.12.0` (hashes pinned in audit_plan.md)
- Deployment context: <one paragraph; copy from audit_plan.md>

## 2. Operating point
- Primary FMR target: `10⁻⁴`
- Global threshold selected on dev split: `<value>`
- Secondary operating points reported: `10⁻³`, `10⁻⁵`

## 3. Overall error rates
| metric | value | 95% CI | n pairs |
|---|---|---|---|
| FMR  @ FMR=10⁻⁴ | ... | [..., ...] | ... |
| FNMR @ FMR=10⁻⁴ | ... | [..., ...] | ... |

## 4. Per-cohort error rates (sex)
| cohort | FMR | FMR CI | FNMR | FNMR CI | n_impostor | n_genuine |
|---|---|---|---|---|---|---|
| male | ... |
| female | ... |
| self_describe | ... or "insufficient data" |

## 5. Per-cohort error rates (age band)
...

## 6. Per-cohort error rates (race/ethnicity)
...

## 7. Demographic differentials
| covariate | FMR ratio (worst / best) | FNMR ratio |
|---|---|---|
| sex | ... |
| age band | ... |
| race/ethnicity | ... |

## 8. Known caveats
- Audit split composition and consent provenance
- Any oversampled cohorts and why
- Any mitigations applied (per-cohort threshold tuning, data
  augmentation targeted at underrepresented cohorts)

## 9. Gate outcome
- `FMR ratio across any covariate ≤ 3.0`: ✅ / ❌
- `FNMR ratio across any covariate ≤ 3.0`: ✅ / ❌
- `All reported cohorts above the minimum sample threshold`: ✅ / ❌
- `Primary FMR target achieved within CI`: ✅ / ❌
```

The 3× ratio gate is a *drill-level placeholder*. NIST reports
publish the ratios without declaring a pass/fail bar; the deployer
picks the bar. The audit plan must name whichever bar the team
commits to and justify it in writing. `<!-- needs-research: the
team must set a numeric fairness gate justified for the specific
deployment context before publishing a live model card. -->`

### 2.4 Gate check

```python
# tools/check_frvt_gate.py
import json
import pathlib
import sys
import yaml


def main(model_id: str, config_path: str, report_dir: str) -> int:
    cfg = yaml.safe_load(pathlib.Path(config_path).read_text())
    rep = json.loads(
        (pathlib.Path(report_dir) / model_id / "frvt_audit.json").read_text()
    )
    failures = []
    overall = rep["overall"]
    if overall["fmr_ci95"][1] > cfg["gates"]["overall_fmr_ci_upper_max"]:
        failures.append(
            f"overall FMR CI upper {overall['fmr_ci95'][1]:.2e} > "
            f"{cfg['gates']['overall_fmr_ci_upper_max']:.2e}"
        )
    for covariate, d in rep["differentials"].items():
        r = d.get("fmr_ratio_worst_over_best")
        if r is None:
            failures.append(
                f"{covariate}: FMR ratio uncomputable (insufficient data)"
            )
            continue
        if r > cfg["gates"]["fmr_ratio_max"]:
            failures.append(
                f"{covariate}: FMR ratio {r:.2f} > "
                f"{cfg['gates']['fmr_ratio_max']}"
            )
        rn = d.get("fnmr_ratio_worst_over_best")
        if rn is not None and rn > cfg["gates"]["fnmr_ratio_max"]:
            failures.append(
                f"{covariate}: FNMR ratio {rn:.2f} > "
                f"{cfg['gates']['fnmr_ratio_max']}"
            )
    if failures:
        for f_ in failures:
            print("FAIL:", f_)
        return 1
    print("PASS: demographic audit gate")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
```

### 2.5 Config

```yaml
# configs/frvt.yaml
cohort_fields: [sex, age_band, race_ethnicity]
operating_points:
  primary_fmr: 0.0001
  secondary_fmrs: [0.001, 0.00001]
min_impostor_pairs: 100000   # for primary FMR = 10⁻⁴
min_genuine_pairs: 1000
n_bootstrap: 1000
seed: 20261201
gates:
  overall_fmr_ci_upper_max: 0.00012
  fmr_ratio_max: 3.0
  fnmr_ratio_max: 2.0
```

### 2.6 Notes on 1:N identification

A real face-recognition deployment often runs 1:N identification
rather than 1:1 verification. The error rates change names but the
audit pattern transfers:

- **FPIR** — False Positive Identification Rate (an impostor
  returned at rank 1).
- **FNIR** — False Negative Identification Rate (a genuine subject
  missed at rank 1).

Both are reported at a fixed operating point (e.g., `FPIR = 10⁻²`)
and the same per-cohort breakdown + differentials structure apply.
For the household-robot example, 1:1 verification is the correct
task; a 1:N ability (identify any of ≤ 20 known members) can be
reduced to a 1:1 gallery scan at a chosen threshold.

### 2.7 Governance mapping

| Requirement | How this audit satisfies it |
|---|---|
| NIST AI RMF **Measure 2.11** — fairness and bias evaluated | Per-cohort FMR / FNMR and differentials are the measurement |
| NIST AI RMF **Measure 3.2** — deployment context documented | audit_plan.md § Scope |
| NIST AI RMF **Govern 1.4** — accountability for measurement | Audit owner + ethics review + consent records |
| NIST AI RMF **Govern 3.2** — impacted communities | Cohort choice and sample size thresholds; non-inferred labels |
| OWASP ML Top 10 **ML08** (Model Skewing) | Differential reporting surfaces group-skew |
| OWASP ML Top 10 **ML05** (Model Inversion / sensitive data exposure) | Audit data handling + retention policy |
| MITRE ATLAS — technique family: *ML supply chain / biased data* | Audit split provenance and consent trail |

---

## 3. Validation steps

1. **Threshold round-trip.** The threshold chosen on the dev
   impostor distribution should, when applied to the dev split
   itself, produce an empirical FMR equal to the target within the
   dev CI. If not, the calibration function has an off-by-one in
   its quantile direction.
2. **Insufficient-data markers fire.** Inject a cohort with 10
   pairs into the audit set and confirm the report emits the
   `insufficient_data` marker rather than a value. A differential
   that silently drops a tiny cohort pretends the covariate is
   uniform; the markers make the gap visible.
3. **Cohort reproducibility.** Running the driver twice on the same
   inputs produces byte-identical JSON. Bootstrap seeded; no
   wall-clock entropy anywhere.
4. **Consent review passes the audit split.** A separate process
   (not scripted here) verifies that every subject in the audit
   split has a consent record dated before the audit's execution
   date. A missing consent is a hard-stop; the gate script refuses
   to run.
5. **Threshold-tuning disclosure.** If the deployed system uses
   per-cohort thresholds, the audit explicitly recomputes FMR / FNMR
   at those thresholds and reports *both* numbers (fixed global
   threshold and the per-cohort thresholds). Hiding the
   per-cohort-tuned version would overstate uniformity.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Operating points chosen in advance** — primary + secondaries, justified | missing | primary only | primary + secondary | primary + secondary + written justification |
| **FMR and FNMR both reported** — per cohort | one | both overall | both per cohort | both per cohort + CIs + differentials |
| **Cohort definitions** — covariates named, labels self-reported | missing | one covariate | three covariates | three + self-reported + non-inferred labels note |
| **Sample size thresholds** — minimum pairs per cohort | missing | one threshold | two thresholds | two + justification tied to operating point |
| **Insufficient-data handling** | silent | flagged | flagged + counts | flagged + counts + non-rollup |
| **Consent / ethics prerequisites** | missing | mentioned | required | required + audit-plan hard-stop |
| **Governance mapping** — NIST AI RMF, OWASP, ATLAS | missing | one | two | all three |

Automatic failures:

- Reporting demographic differentials from inferred (not
  self-reported) labels.
- Reporting FMR without the operating point.
- Reporting per-cohort FMR on cohorts below the sample threshold
  without an explicit insufficient-data marker.
- Tuning thresholds per cohort without disclosing the
  post-tuning differential.

---

## 5. Common mistakes

1. **Inferred demographic labels.** Using a face-based classifier
   to predict sex / age / race for audit labelling is a *second*
   model's error distribution feeding the audit of the *first*
   model. The errors compound in opaque ways. Only self-reported,
   documented labels are credible.
2. **Single accuracy number.** Reporting "97% accurate overall"
   with no FMR/FNMR split or demographic breakdown is below the
   bar for any face-recognition claim.
3. **Per-cohort thresholds silently.** Tuning per-cohort thresholds
   can equalise FMR at the cost of equalising user experience; the
   audit must report whether per-cohort thresholds are deployed and
   the pre-tuning differential.
4. **Operating points at mid-FMR.** Reporting at `FMR = 0.05` is
   meaningless for a high-stakes deployment. The industry standard
   for biometrics is `FMR = 10⁻⁴` to `10⁻⁶`; using a looser point
   masks real safety gaps.
5. **Imbalanced cohort rollups.** Rolling 5% of `self_describe`
   into `other` and 10% of `[0, 18)` into `[0, 35)` flattens the
   audit's resolution. Report the cohorts as defined; mark
   insufficient data; do not merge.
6. **Audit data reused from training.** Any image used to train
   the feature extractor cannot appear in the audit split. A
   silent subject overlap inflates genuine-pair similarity and
   understates FNMR.
7. **No consent trail.** An audit with a demographic breakdown on
   a biometric dataset without per-subject consent to the audit
   purpose is not just non-compliant; it is also likely illegal in
   many jurisdictions.
8. **One-time audit.** Deployed populations drift. A one-time
   audit at launch does not catch drift; the 90-day cadence is a
   minimum.

---

## 6. References

Official standards and governance:

- NIST. *Face Recognition Technology Evaluation (FRTE) / Face
  Analysis Technology Evaluation (FATE).*
  <https://www.nist.gov/programs-projects/face-technology-evaluations-frtefate>.
  Reporting conventions for FMR, FNMR, demographic differentials,
  and operating points. (The historical FRVT programme name is
  still widely used.)
- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Measure
  2.11 (fairness), Govern 1.4 and 3.2 (accountability and impacted
  communities).
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML08 model skewing; ML05 sensitive-data handling applies to
  biometric data.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques addressing
  biased or compromised training data in the ML supply chain.

Downstream exercises:

- [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)
  enforces the demographic-fairness gate this audit produces.
- [exercise-06](../exercise-06-cv-model-card-and-dataset-card-template/SOLUTION.md)
  cites the audit's cohorts, operating points, and differentials on
  the model card's "ethical considerations" section.
