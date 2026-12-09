# Exercise 05 — Transfer-Learning Standard Authoring

Module: `mod-102-deep-cv-architectures-and-pretraining`
Type: design exercise (written org-wide standard, no code)

---

## 1. Solution overview

The deliverable is a **transfer-learning standard** — an org-wide document
that every CV project is expected to follow when it uses a pretrained
model. The standard answers the questions that every project is otherwise
forced to re-answer, badly and inconsistently: *which pretrained backbones
are allowed, under what license, with what provenance, with what
preprocessing, in which regime (frozen / adapter / full fine-tune), with
which evaluation surface, and under what governance trace*.

A transfer-learning standard is a governance artifact, not a recipe.
Recipes are per-project (exercises 02–04). The standard exists so that
when a design review asks "why did you use that pretrained model?", the
answer is "because the standard lists it with an approved provenance and
license tier, and this is the regime it authorises." Without a standard,
every project improvises its own supply-chain security.

The document is short on purpose. It must fit on two pages after the
preamble. If it grows to ten, it will stop being read and projects will
drift.

---

## 2. Worked implementation

The following is a reference standard. Candidates adapt the content to
their org but keep the shape — the shape is what makes it enforceable.

---

### Standard: Transfer Learning for Computer Vision Models

**Version:** 1.0
**Owner:** CV Engineering Guild
**Governance trace:** NIST AI RMF (AI 100-1) — Govern, Map, Measure, Manage.
Threat trace: OWASP ML Top 10, MITRE ATLAS.

#### 1. Scope

Applies to every CV model shipped by the organisation that is initialised
from pretrained weights (which is nearly all of them). Covers
classification, detection, segmentation, tracking, retrieval, and
multimodal encoders. Explicit non-scope: weights trained from scratch on
internal data only (covered by the training-pipeline standard —
[exercise-06](../exercise-06-training-job-contract-to-training-pipeline-engineer/SOLUTION.md)).

#### 2. Approved pretrained backbones

A project may only initialise from a backbone that appears in the
**approved backbone register** maintained by the CV Engineering Guild. The
register names: identifier, pretraining corpus, license, weight hash,
and governance tier (see §3). To add a backbone, submit a one-page
request with:

- Upstream source URL and weight hash.
- Pretraining corpus and license.
- Intended use case(s) that justify the addition.
- Known red-team findings (pass through MITRE ATLAS techniques).

**Default tier-1 approved sources (as of this version):**

- `torchvision.models` — Apache-2 / BSD-3 weights. First-class.
- `timm` (Hugging Face `pytorch-image-models`) — per-weight license, must
  be verified on addition. First-class.
- `facebookresearch/dinov2` — DINOv2 license, verify commercial use with
  Legal before shipping.
- `facebookresearch/mae` — MAE license; typically used as an
  initialisation recipe, not a hosted weight.

Any other source — including third-party model zoos, forum uploads, or
one-off research repos — requires a §2 request before use.

#### 3. Governance tiers

Each approved backbone carries a governance tier that constrains how it
may be used.

| Tier | Example | Allowed regimes | Review cadence | Notes |
|---|---|---|---|---|
| **G1 — first-class** | `torchvision.resnet50`, `timm.convnext_tiny.fb_in22k_ft_in1k` | frozen, adapter, full fine-tune | annual | Apache-2 / BSD-3 weights, large pretraining corpus, well-studied failure modes |
| **G2 — approved, constrained** | `dinov2_vits14` | frozen preferred; adapter requires guild review; full fine-tune requires architectural review | annual | Non-standard license; strong features but reuse costs if retrained |
| **G3 — experimental** | project-specific MAE pretrain, custom SSL | all regimes allowed within the project only | re-approved per quarter | Must not be published or shared across projects without promotion to G1/G2 |
| **G4 — disallowed** | research-only licenses incompatible with commercial use; weights from unverified sources | none | — | Must not be deployed; document the rejection |

#### 4. Preprocessing contract

Every project must publish an **inference preprocessing contract** that
matches the pretrained weight's documented preprocessing. Required
fields:

- Input tensor shape and dtype.
- Resize policy (shortest-side / longest-side, interpolation).
- Centre-crop / padding policy.
- Normalisation mean/std (verbatim from the backbone card).
- Colour space (RGB vs. BGR — this is the single most common silent bug).

The contract is a file in the model repo and is referenced from the
model card. It is reviewed at the gating step of the production
perception stack (see `mod-101` exercise-02).

#### 5. Fine-tuning regime policy

The default regime is **frozen**. Moving to adapter or full fine-tune
requires a written justification in the model card. Criteria below mirror
the §2.6 of [exercise-03](../exercise-03-dinov2-feature-extractor-fine-tune/SOLUTION.md).

| Regime | When to use | LR policy | Reporting requirement |
|---|---|---|---|
| **Frozen** | default; low-label or adapter-friendly tasks | head LR only | Linear-probe baseline on declared slices |
| **Adapter (LoRA on q/k/v)** | frozen plateaued below ship threshold on ≥2 slices | adapter LR ~2–5× head LR | frozen → adapter delta on slices |
| **Full fine-tune with LLRD** | adapter did not close the gap OR task requires novel features | layer-wise LR decay (0.65/layer), backbone LR 10× smaller than head | adapter → full delta on slices, plus overfit check |
| **From-scratch on pretrained init** | explicitly discouraged | — | — |

Each escalation step must beat the previous on the worst slice by a
margin outside seed noise, or it rolls back.

#### 6. Evaluation surface

Every project using a pretrained backbone must report:

- Overall top-1 / mAP / mIoU as appropriate.
- **Per-slice metrics** for at least two declared slices (long-tail,
  domain-shift, hard cases).
- Variance across ≥3 seeds.
- Latency on the deployment device, at the deployment batch size.
- A **comparison row** against a frozen tier-1 default (ResNet-50 or
  ConvNeXt-Tiny). A project that cannot beat the tier-1 default has not
  justified the more complex backbone.

#### 7. Supply-chain and red-team surface

- Record the weight file hash and the download URL. Pin by hash in the
  training job config.
- Include the checkpoint provenance in the model card.
- Flag any backbone that has ever been retrieved from a repository that
  does not publish signed releases.
- Treat pretrained weights as a supply-chain surface under MITRE ATLAS
  (`AML.T0010 ML Supply Chain Compromise`) and OWASP ML Top 10. Any CVE
  or finding against a backbone requires an assessment within 7 days.

#### 8. Model card and audit log

Every production model has a model card that includes:

- Backbone identifier, hash, and governance tier.
- Fine-tuning regime and justification.
- Preprocessing contract reference.
- Slice metrics and ship threshold.
- Date of last red-team / drift review.

The card is a required gating artifact in the registry; no card, no
release. This is the explicit governance surface that NIST AI RMF
Measure and Manage attach to.

#### 9. Deviations

A project may deviate from this standard only by:

1. Filing a written exception in the model card.
2. Getting sign-off from the CV Engineering Guild lead and from the
   on-call governance reviewer.
3. Naming a review date on which the exception expires.

Un-expired, unreviewed exceptions become findings during audit.

---

## 3. Validation steps

The standard is complete when all of these hold:

1. **It fits in two pages after the preamble.** Standards longer than
   two pages are not read.
2. **Approved-source list is explicit.** Names repositories, not vibes.
3. **Governance tiers are concrete.** Each tier names allowed regimes,
   review cadence, and at least one example backbone.
4. **Preprocessing contract is a required artifact.** Not "SHOULD" —
   "MUST".
5. **Fine-tuning regime defaults to frozen.** Escalation requires
   explicit measured deltas, not rhetoric.
6. **Comparison-row rule is stated.** A project using a non-tier-1
   backbone must show the delta against the tier-1 default.
7. **Supply-chain controls are named.** Hash pinning, provenance, CVE
   handling cadence.
8. **At least one row maps to NIST AI RMF and one to MITRE ATLAS /
   OWASP ML Top 10.** The standard is a governance artifact, not a
   research guideline; without the governance trace, it will fail audit.
9. **Deviation path exists.** Standards without an exception path get
   silently violated.

---

## 4. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Scope clarity** — in-scope / out-of-scope stated | missing | partial | complete | complete + links to the training-pipeline standard (exercise-06) |
| **Approved source list** — named repositories with license per entry | missing | one source | ≥3 sources | ≥3 sources + weight-hash pinning rule |
| **Governance tiers** — tiers with allowed regimes and review cadence | missing | one tier | three tiers | four tiers (G1–G4) with examples |
| **Preprocessing contract requirement** — MUST, with required fields | missing | mentioned | required with fields | required with fields + referenced in the model card |
| **Fine-tuning regime policy** — frozen default + escalation criteria with LR policy | missing | mentioned | default + escalation | default + escalation + per-slice reporting requirement |
| **Evaluation requirements** — per-slice, seed variance, device-correct latency, tier-1 comparison row | missing | one | two or three | all four |
| **Governance / security trace** — NIST AI RMF function + MITRE ATLAS / OWASP ML Top 10 citation | missing | one | both | both + mapped to specific rows of the standard |
| **Deviation path** — exception format + expiry + reviewer | missing | mentioned | required | required + audit trigger when expired |

---

## 5. Common mistakes

1. **Standards that are vibes rather than rules.** "Teams SHOULD prefer
   permissively-licensed weights" is not enforceable. "Teams MUST use a
   backbone from the approved register" is.
2. **No preprocessing contract.** Train-serve preprocessing skew is the
   single most common root cause of production regressions on
   pretrained-backbone deployments. The standard must mandate the
   contract.
3. **No tier-1 comparison requirement.** Without it, projects adopt
   exotic backbones because they are new rather than because they beat
   the boring default.
4. **No weight hash pinning.** The upstream file can change silently.
   Without a pinned hash, a supply-chain compromise is a quiet
   regression, not an incident.
5. **Writing the standard alone.** A standard that has not been read by
   Training Pipeline, Platform, Security, and Legal is a draft. Walk it
   through each group and collect their veto criteria before publishing.
6. **No deviation path.** Without an exception path, deviations happen
   anyway — just undocumented.
7. **Treating the standard as immutable.** Review on the cadence named
   in each tier. Backbones get deprecated, licenses change, and new
   families appear. An un-reviewed standard rots.

---

## 6. References

- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1,
  January 2023 — <https://www.nist.gov/itl/ai-risk-management-framework>.
  The Govern function anchors §7 and §8 (supply chain, model card). The
  Measure and Manage functions anchor §6 (per-slice evaluation).
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Pretrained-weight supply-chain risks are explicit.
- MITRE ATLAS — <https://atlas.mitre.org/>. Techniques `AML.T0010
  ML Supply Chain Compromise`, `AML.T0019 Publish Poisoned Datasets`,
  and related IDs apply to the backbone register in §2.
- `torchvision.models` and `timm` documentation — approved sources for
  tier-1 backbones.
- Oquab, M., et al. (DINOv2, 2023) and He, K., et al. (MAE, 2022) —
  the primary tier-2 / tier-3 examples the standard calls out.
  See [exercise-03](../exercise-03-dinov2-feature-extractor-fine-tune/SOLUTION.md)
  and [exercise-04](../exercise-04-mae-pretraining-on-a-small-domain-corpus/SOLUTION.md)
  for full citations.
