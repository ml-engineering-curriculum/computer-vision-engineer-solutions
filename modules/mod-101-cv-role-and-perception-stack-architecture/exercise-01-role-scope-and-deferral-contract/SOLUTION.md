# Exercise 01 — Role Scope and Deferral Contract

Module: `mod-101-cv-role-and-perception-stack-architecture`
Type: design exercise (written artifact, no code)

---

## 1. Solution overview

The deliverable is a one-page **role scope and deferral contract** for a Computer
Vision Engineer at staff altitude. It answers three questions explicitly:

1. **In scope** — perception problems the CV Engineer owns end-to-end.
2. **Shared** — problems the CV Engineer co-owns with a named adjacent role, with
   an explicit interface (artifact, contract, or hand-off cadence).
3. **Deferred** — problems the CV Engineer refuses and routes to a specific owner
   (ML Platform, Training Pipeline, MLOps, Safety, Product, Legal/Compliance).

The contract is a boundary artifact: it exists to stop scope creep, to make
deferrals legible to leadership, and to give downstream roles a stable interface
to design against. It is a prerequisite for the perception-stack block diagram
in [exercise-02](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md)
because every arrow that crosses a role boundary in that diagram must land on
somebody named in this contract.

---

## 2. Worked answer

Below is a reference contract. Candidates are expected to produce something of
comparable shape and specificity; organisation-specific role titles may differ.

### 2.1 In scope (CV Engineer owns)

| Area | What that means in practice |
|---|---|
| Problem framing | Translate a product or operational outcome ("count pallets on the dock") into a well-posed CV task (detection + tracking + ID reconciliation) with a measurable target metric and a documented failure taxonomy. |
| Dataset design | Define the label schema, taxonomy, sampling strategy, and acceptance criteria for a training/eval dataset. Co-own labeling quality with the data vendor or in-house annotation lead. |
| Model selection & training recipe | Choose architecture family (CNN / ViT / detection head / segmentation head / tracker), loss, augmentations, and the training recipe. Justify against a measured baseline, not against a benchmark leaderboard. |
| Evaluation design | Author the offline evaluation suite — slices, hard-case sets, calibration, failure-mode counts — and the "ship / no-ship" threshold. |
| Inference-time behavior | Define post-processing, confidence thresholds, NMS policy, class-merging rules, and the outputs consumed by downstream systems. |
| Drift and regression monitoring spec | Specify what counts as drift and what counts as a regression, including the evaluation cadence. Operation of the monitors is shared (see §2.2). |
| Model card and limitations statement | Produce and maintain the per-model documentation (intended use, known failure modes, safe-operating envelope). This maps directly to the **Govern / Map** functions of the NIST AI RMF (NIST AI 100-1, 2023). |

### 2.2 Shared (co-owned with a named role)

| Area | Co-owner | Interface / artifact |
|---|---|---|
| Training infrastructure and distributed training | Training Pipeline Engineer | CV Engineer delivers a training *recipe* (config, dataset reference, expected epoch cost). Training Pipeline owns the cluster, the launcher, checkpoint storage, and reproducibility. |
| Serving and latency SLOs | ML Platform / Inference Engineer | CV Engineer delivers a *model artifact* plus pre/post-processing code and target batch/latency profile. Platform owns runtime, autoscaling, and the SLO itself. |
| Dataset ingestion and labeling ops | Data Engineer / Annotation Lead | CV Engineer owns the schema and acceptance QA; Data owns pipelines, storage, retention, and PII handling. |
| Online evaluation and A/B testing | Product + Data Science | CV Engineer supplies the metric definition and the slices; Product owns the experiment design and the go/no-go call. |
| Red-teaming and adversarial robustness | Security / ML Red Team | CV Engineer owns threat-model inputs for the model (what inputs matter, what failures are costly); Security owns the attack campaign. Reference: MITRE ATLAS (mitigations and techniques catalog) and OWASP ML Top 10. |

### 2.3 Deferred (CV Engineer does NOT own)

| Area | Deferred to | Reason |
|---|---|---|
| Cluster, GPU scheduling, Kubernetes, storage tiering | ML Platform / Infra | Specialist platform work; CV Engineer consumes the interface. |
| CI/CD, canary release mechanics, rollback plumbing | MLOps / Release Engineering | Delivery mechanics are not perception. |
| Business decision to ship a camera-driven feature at all | Product + Legal | Product/legal risk acceptance, not a model-quality call. |
| Regulatory classification (e.g. medical device class, EU AI Act risk tier) | Regulatory Affairs / Legal | CV Engineer supplies technical inputs; the classification is a legal determination. Specific EU AI Act and FDA classification rubrics are out of scope for this contract; cite them from the organisation's compliance playbook. |
| Labeling workforce management, labor contracts, vendor SLAs | Annotation Program Manager | Operations, not perception. |
| Generic LLM / retrieval system design (text-only) | AI Engineer / Applied Scientist (non-CV) | Different role; CV Engineer collaborates only when a multimodal interface is in play. |
| Incident response and on-call paging policy | SRE / On-call lead | CV Engineer is a responder for perception-caused incidents but does not own paging policy. |

### 2.4 Hand-off artifacts (the "contract" part)

For each shared row in §2.2, the deliverable includes **one concrete artifact**
that crosses the boundary. Examples:

- **Training recipe handoff** → `recipe.yaml` with dataset ref, model config,
  target epoch cost, expected convergence curves, and a known-good checkpoint
  hash for regression comparison.
- **Model handoff to Platform** → a `model_card.md` + an
  `inference_contract.md` listing input tensor shape/dtype, preprocessing
  (deterministic), postprocessing (deterministic), output schema, latency
  budget, and the list of monitored slices.
- **Monitoring spec handoff** → a `monitoring.yaml` naming each metric, slice,
  alert threshold, and the owner of the pager for each alert.

A contract without named artifacts is aspirational; auditors (and incident
responders at 2am) will find the gap.

---

## 3. Implementation

Produce the contract as follows:

1. **Draft in a shared doc, not in your head.** Use the three-bucket table
   structure from §2.1–§2.3 verbatim; the shape itself is part of the
   deliverable because it forces the "in / shared / deferred" decision for
   every area.
2. **Walk each shared row until an artifact exists.** For every row in §2.2,
   draft the matching hand-off artifact listed in §2.4 (even if just as a
   one-paragraph schema). If you cannot name the artifact, the row is
   actually "in scope" or "deferred" — move it.
3. **Review with each named co-owner.** Send the contract to every role
   mentioned in §2.2 and §2.3 and get explicit acknowledgement. A contract
   that has not been read by its named co-owners is a draft, not a contract.
4. **Attach governance and security tags.** Add a parenthetical linking at
   least one row to a NIST AI RMF function (Govern / Map / Measure / Manage)
   and at least one row to OWASP ML Top 10 or MITRE ATLAS. These tags are
   the handles that compliance and security use to audit the contract.
5. **Store it next to the perception stack it governs.** Commit the contract
   to the same repository as the diagram from
   [exercise-02](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md)
   so that every role boundary in the diagram has a line in this contract
   that defines it. Treat the two artifacts as co-maintained.
6. **Revisit on org change.** Whenever a named role is created, retired, or
   renamed, re-walk the three buckets. A stale role name silently converts
   a "deferred" row into an "unowned" row, which is the most common way
   contracts rot.

---

## 4. Validation steps

Before submitting, the candidate should be able to answer "yes" to each:

1. **Named owners, not teams.** Every deferred row and every shared row names a
   *role* (not "the team"). If a role does not exist in your org, note it and
   name the temporary owner.
2. **No orphan arrows.** Every shared row has at least one artifact listed in
   §2.4. If there's no artifact, the row is actually "in scope" or "deferred".
3. **Testable boundary.** For each shared row, state the symptom that would
   cause a paging escalation — and whether CV or the co-owner takes the page.
4. **Governance trace.** At least one row explicitly references a function from
   the NIST AI RMF (Govern / Map / Measure / Manage). If none do, the contract
   is missing the governance surface.
5. **Threat surface trace.** At least one row explicitly references OWASP ML
   Top 10 or MITRE ATLAS. A perception stack with no adversarial surface in the
   contract is almost certainly incomplete.

---

## 5. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Scope clarity** — "in / shared / deferred" each have ≥3 entries and no overlap | missing a bucket | populated but overlaps | populated, no overlap | populated, no overlap, examples explain *why* that bucket |
| **Named co-owners** — every shared/deferred row names a role | none named | some named | all named | all named + fallback when role doesn't exist |
| **Hand-off artifacts** — §2.4 has a concrete artifact per shared row | none | some | all | all, with schema/fields listed |
| **Governance link** — NIST AI RMF function referenced | absent | mentioned | mapped to a row | mapped to ≥2 rows with reasoning |
| **Security link** — OWASP ML Top 10 or MITRE ATLAS referenced | absent | mentioned | mapped to a row | mapped with the specific technique/risk ID |
| **Deferral discipline** — refusals are stated as refusals, with routing | vague | some routed | all routed | all routed + escalation path when the owner pushes back |
| **Realism** — the contract could survive contact with a real org chart | obviously performative | partially credible | credible | credible + explicitly names the organisational anti-patterns that would break it |

---

## 6. Common mistakes

1. **"Shared" used as a synonym for "I'll help".** If both parties can't name an
   artifact they exchange, it's not shared — it's unowned.
2. **Deferring to "the platform team" without specifying which platform.** ML
   Platform, Data Platform, and Infra Platform are usually three different
   groups with three different roadmaps.
3. **Treating red-teaming / adversarial robustness as deferred.** Attack
   surface is a perception input (what inputs matter), and the CV Engineer has
   to co-own it. Full deferral is a red flag — see MITRE ATLAS case studies.
4. **Omitting governance.** A contract that mentions no NIST AI RMF function is
   a technical document, not a role contract. Leadership and compliance will
   not sign it.
5. **Confusing a contract with an org chart.** The contract describes
   *interfaces*, not reporting lines. Two roles reporting to the same manager
   still need a hand-off artifact between them.
6. **Over-claiming on regulated verticals.** Writing "CV Engineer owns FDA
   submission" or "CV Engineer owns EU AI Act conformity" without Regulatory
   Affairs in the loop is a career-limiting move. Keep the role boundaries
   honest; defer and name the owner.
7. **No fallback for missing roles.** In smaller orgs some co-owners don't
   exist. A credible contract names the *acting* owner (often the CV Engineer
   themselves, temporarily) and the trigger for creating the role for real.

---

## 7. References

- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, January 2023 —
  <https://www.nist.gov/itl/ai-risk-management-framework>. Used here for the
  Govern / Map / Measure / Manage functions that the contract must trace to.
- MITRE ATLAS, *Adversarial Threat Landscape for AI Systems* —
  <https://atlas.mitre.org/>. Referenced for the adversarial-robustness
  co-ownership row.
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>. Referenced
  for the security surface in §2.2 and §5.

Note: the vertical-specific regulatory classifications (EU AI Act risk tiers, FDA SaMD class) are deliberately deferred in §2.3; if the authoring org has an internal compliance playbook, link it here before publishing the contract.
