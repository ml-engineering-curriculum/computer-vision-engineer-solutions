# Exercise 02 — Active Learning Loop with BALD and CORESET

Module: `mod-107-cv-data-engineering-and-synthetic-data`
Type: implementation + design exercise (runnable active-learning harness
with BALD and CORESET acquisition, labelling-budget memo, grading rubric)

---

## 1. Solution overview

The deliverable is a **closed-loop active-learning harness**: given a
seed labelled set, an unlabelled pool, and a labelling budget per round,
the loop selects the next-to-label frames using one of two acquisition
functions — **BALD** (Bayesian Active Learning by Disagreement, Houlsby
et al. 2011; Gal et al. 2017 for deep nets with MC-Dropout) and
**CORESET** (Sener & Savarese 2018, "Active Learning for Convolutional
Neural Networks: A Core-Set Approach") — then triggers labelling in the
platform chosen in
[exercise-01](../exercise-01-labelling-platform-choice-and-ontology-governance/SOLUTION.md)
and retrains. The exercise is about picking the *right* acquisition for
the *right* phase of a project, not about reinventing either algorithm.

Key design claim the loop encodes:

> BALD finds the *informative* frames (high epistemic uncertainty);
> CORESET finds the *representative* frames (geometric coverage of the
> feature space). A real labelling programme uses both, in different
> phases and often blended. Using only BALD on a small seed set
> produces a biased, clustered acquisition; using only CORESET on a
> mature dataset over-samples boring diversity.

The hybrid policy implemented here:

- **Cold-start / small seed phase** (≤ 2× seed size): CORESET-only.
  Covers the feature space before uncertainty is trustworthy.
- **Steady-state** (bulk of the budget): BALD-dominant with CORESET
  reserved for the top-k redundancy filter inside each batch, to avoid
  acquiring near-duplicate informative frames (the classic BALD failure
  mode).
- **Hard-example focus** (near project-end): switch to pure BALD after
  CORESET coverage saturates.

The harness is model-agnostic for the CV head — the example used is a
2D detector with MC-Dropout — and plugs into the ontology and the
labelling platform from exercise-01.

Output artifacts:

- `al_loop.py` — the orchestrator (seed → train → score pool → select →
  export → wait for labels → retrain).
- `acquisitions.py` — BALD, CORESET, and the hybrid policy, as pure
  functions that take features/predictions and return indices.
- `mc_dropout.py` — MC-Dropout wrapper that keeps dropout active at
  inference and samples `T` forward passes.
- `platform_bridge.py` — pushes selected frame IDs to CVAT as a
  pre-created job, polls for "accepted" state, pulls back labels.
- `budget_memo.md` — the one-page memo that commits to the hybrid
  schedule, budget, and stopping rule for a specific project.

---

## 2. Worked implementation

### 2.1 What BALD and CORESET actually optimise

**BALD** approximates the mutual information between the prediction `y`
and the model weights `θ`:

```
I[y; θ | x, D] = H[y | x, D] − E_{p(θ|D)}[H[y | x, θ]]
```

The first term is the predictive entropy (how uncertain are we about
`y`?); the second is the expected entropy of a prediction under a single
sampled weight set (how uncertain are we given a weight sample?). The
difference isolates the **epistemic** component: uncertainty the model
could reduce by seeing more data, not uncertainty that is inherent to
the input (aleatoric).

Operationally with deep nets, we approximate the posterior over weights
via MC-Dropout (Gal & Ghahramani 2016): keep dropout active at inference,
run `T` forward passes, treat them as `T` samples from `p(θ | D)`.

**CORESET** picks a subset `S` of size `k` from the unlabelled pool that
minimises the max distance from any pool point to its nearest point in
`S ∪ labelled-set`. It is the k-centre problem: solved greedily (choose
the pool point whose nearest-neighbour distance to the current `S` is
largest, add it to `S`, repeat). The distances are computed in an
embedding space — typically the penultimate layer of the model being
trained, which is what makes CORESET *model-aware*.

Why both matter:

- BALD's known failure mode: picks visually near-identical frames
  because they all land near the model's current decision boundary. The
  batch has `k` frames but only a handful of distinct scenes.
- CORESET's known failure mode: picks visually diverse but *easy*
  frames once coverage is established; the model already predicts them
  correctly, so labelling them wastes budget.

### 2.2 MC-Dropout wrapper

```python
# mc_dropout.py
"""Enable dropout at inference and collect T stochastic forward passes.

The detector has to have dropout layers in the head. If not, add them
(p=0.1 in the shared head is the standard starting point) and re-train
briefly — the loss landscape barely moves at p=0.1 on a pretrained
backbone, and the uncertainty signal is only meaningful if dropout was
in the training graph.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn


def _dropout_layers(module: nn.Module) -> list[nn.Module]:
    return [m for m in module.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d))]


@contextmanager
def mc_dropout_mode(model: nn.Module):
    """Set eval() but force dropout layers to train() so they sample."""
    was_training = model.training
    model.eval()
    drops = _dropout_layers(model)
    prior = [m.training for m in drops]
    for m in drops:
        m.train()
    try:
        yield
    finally:
        for m, p in zip(drops, prior):
            m.train(p)
        model.train(was_training)


@torch.no_grad()
def mc_predict(model: nn.Module, x: torch.Tensor, T: int = 20) -> torch.Tensor:
    """Return stacked softmax probs of shape (T, B, ..., C)."""
    out = []
    with mc_dropout_mode(model):
        for _ in range(T):
            logits = model(x)  # task-specific; detector returns per-anchor logits
            out.append(torch.softmax(logits, dim=-1))
    return torch.stack(out, dim=0)
```

The invariant:

- Training with dropout, no-dropout at inference → MC-Dropout gives
  sharp, over-confident uncertainty (the samples barely vary).
- No dropout in training, dropout forced at inference → the model was
  never trained to be robust to the sampled mask; predictions are
  garbage on most passes.

Verify both ends of this before trusting BALD numbers.

### 2.3 BALD and CORESET acquisitions

```python
# acquisitions.py
"""Pure-function acquisition heuristics.

Every acquisition takes feature/prediction tensors and returns the
indices of the k frames to label from the pool. No I/O here; the
orchestrator deals with disk and the labelling platform.
"""
from __future__ import annotations

import numpy as np
import torch


EPS = 1e-10


def bald_scores(mc_probs: torch.Tensor) -> torch.Tensor:
    """BALD per pool point.

    mc_probs: (T, N, C). Returns (N,) with higher = more informative.
    """
    mean_p = mc_probs.mean(dim=0)                     # (N, C)
    H_mean = -(mean_p * (mean_p + EPS).log()).sum(-1)  # predictive entropy
    H_cond = -(mc_probs * (mc_probs + EPS).log()).sum(-1).mean(0)  # expected entropy
    return H_mean - H_cond


def bald_select(mc_probs: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k by BALD score. Returns long tensor of indices into pool."""
    scores = bald_scores(mc_probs)
    return torch.topk(scores, k=k, largest=True).indices


def coreset_select(
    pool_feats: torch.Tensor,     # (N, D) penultimate features for pool
    labelled_feats: torch.Tensor, # (M, D) penultimate features for labelled set
    k: int,
) -> torch.Tensor:
    """Greedy k-centre over Euclidean distance.

    Follows Sener & Savarese 2018: at each step, pick the pool point
    farthest from the current cover, add it to the cover, update
    min-distances.
    """
    device = pool_feats.device
    N = pool_feats.size(0)

    # Current min-distance from each pool point to the cover.
    def pairwise_min_dist(P, C):
        # Chunk to keep memory bounded for large N × M.
        chunk = 1024
        mins = torch.full((P.size(0),), float("inf"), device=device)
        for s in range(0, C.size(0), chunk):
            d = torch.cdist(P, C[s:s + chunk])
            mins = torch.minimum(mins, d.min(dim=1).values)
        return mins

    min_d = pairwise_min_dist(pool_feats, labelled_feats)

    picked = torch.empty(k, dtype=torch.long, device=device)
    for i in range(k):
        idx = torch.argmax(min_d)
        picked[i] = idx
        # Update distances with the newly picked point.
        new_d = torch.cdist(pool_feats, pool_feats[idx].unsqueeze(0)).squeeze(1)
        min_d = torch.minimum(min_d, new_d)
        min_d[idx] = -1  # never re-pick
    return picked


def bald_coreset_hybrid(
    mc_probs: torch.Tensor,
    pool_feats: torch.Tensor,
    labelled_feats: torch.Tensor,
    k: int,
    bald_pool_mult: int = 4,
) -> torch.Tensor:
    """Hybrid: take top (bald_pool_mult * k) by BALD, then CORESET-dedup
    down to k.

    This is the operationally dominant choice for mid-project:
    informative *and* non-redundant. bald_pool_mult=4 is the common
    starting point from the BatchBALD-era literature; tune to 2..8.
    """
    bald_top = bald_scores(mc_probs).topk(k=bald_pool_mult * k, largest=True).indices
    sub_feats = pool_feats[bald_top]
    chosen_local = coreset_select(sub_feats, labelled_feats, k)
    return bald_top[chosen_local]
```

Notes on correctness:

- **BatchBALD (Kirsch et al. 2019)** is the principled fix for BALD's
  within-batch redundancy, but it is `O(k × 2^T)` expensive in practice;
  the hybrid (BALD pre-filter → CORESET dedup) is the pragmatic
  substitute almost every production AL system actually uses.
- **CORESET distances are feature-space, not pixel-space.** Doing
  CORESET in pixel space picks visually diverse frames that the model
  already handles fine. Always use a learned embedding.
- **Labelled features must come from the *same* model checkpoint** that
  produced pool features. Mixing an older labelled embedding with a
  newer pool embedding silently shifts the cover and breaks coverage
  guarantees.

### 2.4 The loop

```python
# al_loop.py
"""Active-learning orchestrator.

Rounds:
  1. Train the model on the current labelled set.
  2. Score the unlabelled pool (MC-Dropout + penultimate features).
  3. Select k frames via the hybrid policy (or phase-appropriate).
  4. Submit a labelling job to CVAT.
  5. Block on acceptance; pull back labels on completion.
  6. Add to labelled set. Stop if budget exhausted or validation-set
     metric has plateaued for N rounds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from acquisitions import bald_coreset_hybrid, coreset_select, bald_select
from mc_dropout import mc_predict
from platform_bridge import (
    submit_labelling_job, wait_for_acceptance, pull_labels,
)


def phase_policy(round_idx: int, labelled_count: int, seed_count: int) -> str:
    if labelled_count < 2 * seed_count:
        return "coreset"
    # Steady state until validation plateau is detected by the loop.
    return "hybrid"


def run_round(
    model, pool_loader, labelled_feats, k: int, policy: str,
    T: int = 20,
) -> list[int]:
    mc_all = []
    pool_feats = []
    with torch.no_grad():
        for batch in pool_loader:
            x = batch["image"].cuda()
            mc_all.append(mc_predict(model, x, T=T).cpu())  # (T, B, ..., C)
            # Penultimate features come from a registered forward hook.
            pool_feats.append(model.last_penultimate.cpu())
    mc_probs = torch.cat(mc_all, dim=1)
    pool_feats = torch.cat(pool_feats, dim=0)

    if policy == "coreset":
        return coreset_select(pool_feats, labelled_feats, k=k).tolist()
    if policy == "bald":
        return bald_select(mc_probs, k=k).tolist()
    return bald_coreset_hybrid(mc_probs, pool_feats, labelled_feats, k).tolist()


def plateaued(val_history: list[float], patience: int, tol: float) -> bool:
    if len(val_history) < patience + 1:
        return False
    recent = val_history[-patience:]
    return (max(recent) - min(recent)) < tol


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())

    seed_count = cfg["seed_count"]
    per_round = cfg["frames_per_round"]
    total_budget = cfg["total_budget"]
    labelled = seed_count
    val_hist: list[float] = []
    round_idx = 0

    while labelled < seed_count + total_budget:
        # 1. Train from scratch each round on the current labelled set.
        model, val_metric = train_from_scratch(
            dataset=cfg["dataset"], ontology_version=cfg["ontology_version"]
        )
        val_hist.append(val_metric)
        if plateaued(val_hist, patience=cfg.get("patience", 3),
                     tol=cfg.get("plateau_tol", 0.002)):
            print(f"stopping: validation plateaued at {val_metric:.4f}")
            break

        # 2 & 3. Select next batch.
        policy = phase_policy(round_idx, labelled, seed_count)
        # pool_loader and labelled_feats are loaded against the frozen
        # ontology version from exercise-01. Mismatch is a hard error.
        idxs = run_round(model, cfg["pool_loader"], cfg["labelled_feats"],
                         k=per_round, policy=policy)

        # 4. Submit to the labelling platform.
        job_id = submit_labelling_job(
            frame_ids=idxs, ontology_version=cfg["ontology_version"],
            due_in_days=cfg.get("due_in_days", 3),
            notes=f"AL round {round_idx} policy={policy}",
        )

        # 5. Block until reviewer accepts.
        wait_for_acceptance(job_id)
        new_labels = pull_labels(job_id)

        # 6. Append labels to the labelled set; bookkeeping in exercise-05.
        append_to_dataset(new_labels, round=round_idx, policy=policy,
                          ontology_version=cfg["ontology_version"])
        labelled += len(new_labels)
        round_idx += 1

    print(f"done: labelled {labelled} after {round_idx} rounds")


if __name__ == "__main__":
    main()
```

Design points:

- **Retrain from scratch each round** at the loop's teaching stage. At
  large scale, "cold start every round" is replaced by warm-start from
  the previous checkpoint *and* a periodic cold-start smoke check (every
  N rounds) to detect confirmation-bias drift from warm-starting on
  biased acquisitions. The smoke check is cheap insurance against the
  textbook failure mode.
- **Ontology version is pinned on every submission.** The platform
  bridge refuses to submit against a stale ontology version — labels
  that come back under a bumped ontology would silently mix schemas.
- **Validation plateau is the stopping rule.** Not "we hit the budget",
  "we stopped learning". Combined with the budget cap for cost control.

### 2.5 Budget memo (`budget_memo.md`)

The memo commits a specific project to a specific schedule. Example:

```markdown
# AL budget memo — indoor robot perception v2026.12

Model: 2D detector (14 classes), initialised from COCO-pretrained
backbone with dropout p=0.1 added to the head.
Starting labelled set: 2 000 frames (seed).
Total budget: 20 000 additional frames over 10 rounds, 2 000 per round.
Platform: CVAT, 3 annotators, 1 reviewer, 3 d SLA per round (see
exercise-01).

Acquisition schedule:
- Rounds 1–2 (seed → 6 000 labelled): CORESET-only. Reason: BALD is
  untrustworthy on a 2 000-frame seed; cover the feature space first.
- Rounds 3–8 (6 000 → 18 000 labelled): Hybrid, bald_pool_mult=4. This
  is the workhorse phase; almost all of the budget lives here.
- Rounds 9–10 (18 000 → 22 000): Pure BALD. Coverage is saturated; we
  specifically want the hardest remaining frames.

Stopping rules (whichever fires first):
- Validation mAP plateaus for 3 consecutive rounds within 0.2 absolute.
- Round-level marginal mAP gain drops below 0.3 per 2 000 labels.
- Hit 22 000 labelled frames.

Governance (NIST AI RMF Measure 2.6):
- Every round emits a report: policy used, 2 000 picked IDs, per-round
  mAP delta, annotator agreement rate, reviewer pass rate.
- The dataset version in exercise-05 bumps once per round (minor).
- Acquisition logs are retained for 2 years for post-hoc fairness and
  distribution-shift audit.
```

### 2.6 Governance / security considerations

Active learning is not neutral:

- **MITRE ATLAS — data manipulation.** An attacker with pool access can
  craft frames that *the acquisition function will preferentially
  label* (high BALD score). These frames become the model's attention
  surface. Defence: pool admission requires the same provenance checks
  as any training data; AL does not bypass data governance.
- **OWASP ML Top 10 — ML02 Data Poisoning / ML05 Model Theft.** Querying
  logs leak model decision-boundary information if exposed. Treat
  per-round acquisition picks as sensitive.
- **Bias feedback loop.** If the seed set is biased, BALD disagreements
  concentrate at the model's current blind spots; CORESET coverage on
  the seed inherits that bias. The memo should name *which populations
  are under-represented in the seed* and allocate a non-AL "fairness
  slice" budget.

---

## 3. Validation steps

1. **Oracle sanity.** On CIFAR-10 or a toy detection set with labels
   available, run the AL loop against the pool with labels *hidden
   except from the oracle*. BALD + CORESET hybrid must beat uniform
   random sampling at matched budget. If it does not, the embedding
   space is degenerate (feature collapse) or MC-Dropout is not
   sampling.
2. **BatchBALD-equivalence at k=1.** For a batch of 1, hybrid, pure
   BALD, and BatchBALD all pick the *same* frame. If they diverge, the
   BALD implementation is wrong.
3. **MC-Dropout sanity.** Sample `T = 20` passes on one frame. The
   per-pass softmax for high-confidence classes must have std > 0.01.
   If the std is ~0, dropout is not active (common bug: `model.eval()`
   turned it off).
4. **Feature-space sanity.** Run t-SNE on 500 pool features. The
   labelled-set points should be embedded in the pool cloud; if they
   sit as an outlier cluster, the training data is distributionally
   detached from the pool and the AL assumption is violated.
5. **Ontology version check.** Set `ontology_version` in the submission
   payload to a stale version; the platform bridge must refuse.
6. **Deterministic replay.** With fixed seeds (torch, numpy, CUDA
   determinism flags), two runs of a single round on the same pool
   produce the same picks. Determinism is the only way to debug "why
   did we label this frame?" after the fact.
7. **Governance report present.** Each round writes the required
   governance JSON (see memo). CI fails if a round completes without
   it.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **BALD correctness** — predictive-entropy minus expected-entropy, MC samples at inference | wrong formula | right formula, no MC | right + MC-Dropout | right + MC + BatchBALD-equivalence check |
| **CORESET correctness** — greedy k-centre in model feature space | pixel-space or random | feature-space, no label-set cover | feature-space with label-set cover | feature-space + cover + chunked distance |
| **Hybrid policy** — BALD pre-filter → CORESET dedup inside batch | one of two only | both but separate rounds | hybrid implemented | hybrid + phase-aware schedule |
| **Stopping rule** — plateau detection, not just budget | budget only | plateau only | plateau + budget | plateau + budget + marginal gain |
| **Platform integration** — ontology-version-pinned submissions | manual export | scripted submission | version-checked submission | version-checked + blocking review wait |
| **Governance evidence** — per-round reports with the required fields | none | partial | full report | full report + fairness-slice allocation |
| **Validation suite** — the steps in §3 are runnable, not just prose | prose only | scripted sanity | full suite | full suite + replay determinism |

Automatic failures:

- MC-Dropout sanity check does not pass (uncertainty is fake).
- Hybrid implementation picks k near-duplicate frames (CORESET dedup
  not actually applied).
- Loop submits labels against a stale or implicit ontology version.

---

## 5. Common mistakes

1. **BALD on a model with no training-time dropout.** Numerically the
   formula still returns something, but the "epistemic uncertainty"
   has no connection to how the model actually fails. Add dropout in
   the head, retrain briefly, *then* measure.
2. **BatchBALD / independence violated.** Taking the top-k BALD scores
   as an independent batch picks `k` near-duplicates clustered on the
   same hard case. The hybrid (BALD pre-filter → CORESET dedup) or
   BatchBALD proper are the fix; plain top-k is not.
3. **CORESET in input space.** "CORESET on 1080p images" using raw
   pixel distances picks visually diverse but *easy* frames. Always
   use the trained model's penultimate features.
4. **Warm-starting into a confirmation-bias spiral.** Continuously
   fine-tuning from the prior-round checkpoint on AL-selected data
   makes the model more and more over-confident outside the acquired
   region, which makes BALD miss the next failure mode. Periodic
   cold-start retraining is a required smoke check.
5. **Pool contamination.** Leaving validation frames in the pool means
   the loop will acquire them, train on them, and the validation
   metric will leak. Pool vs. val/test split must be enforced at the
   data layer, not left to the loop author.
6. **No fairness-slice carve-out.** AL maximises information per
   labelled frame for the *current* loss. If performance on a
   minority slice is a constraint (say, dark-skinned infants in
   low-light), that slice must be labelled under a non-AL quota.
   Otherwise AL will systematically underweight it.
7. **"Just use pseudo-labels."** Replacing the acceptance step with
   model-generated pseudo-labels for high-confidence frames is NOT
   active learning; it is self-training. It is a valid technique with
   different failure modes (confidence miscalibration cascades) and
   must not be mixed into the AL budget accounting.
8. **Submitting labelling jobs without a reviewer step.** Pulling
   "annotated" (not "accepted") labels bypasses the SOP from
   exercise-01 and leaks unvalidated data into the training set.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Measure 2.3
  (performance over operationally relevant conditions) and Measure 2.6
  (ongoing monitoring) frame the per-round governance report.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (Data Poisoning) and ML05 (Model Theft via querying) are the
  active-learning-specific concerns.
- MITRE ATLAS. <https://atlas.mitre.org/>. Training-data manipulation
  techniques are the adversarial model behind pool admission control.

Foundational papers and reference implementations:

- Houlsby, N., Huszár, F., Ghahramani, Z., Lengyel, M. *Bayesian
  Active Learning for Classification and Preference Learning.*
  arXiv:1112.5745, 2011. Original BALD formulation.
- Gal, Y., Ghahramani, Z. *Dropout as a Bayesian Approximation.*
  ICML 2016. MC-Dropout as a posterior sampler.
- Gal, Y., Islam, R., Ghahramani, Z. *Deep Bayesian Active Learning
  with Image Data.* ICML 2017. BALD + MC-Dropout in CNNs.
- Kirsch, A., van Amersfoort, J., Gal, Y. *BatchBALD.* NeurIPS 2019.
  Within-batch redundancy and the principled fix.
- Sener, O., Savarese, S. *Active Learning for Convolutional Neural
  Networks: A Core-Set Approach.* ICLR 2018. The CORESET formulation
  used here.
- Hugging Face `transformers` + PyTorch dropout documentation.
  <https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html>.
