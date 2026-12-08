# Exercise 04 — Vertical Breadth and Regulatory Shape Map

Module: `mod-101-cv-role-and-perception-stack-architecture`
Type: design exercise (comparison table + rationale, no code required)

---

## 1. Solution overview

The deliverable is a **vertical shape map**: a table that takes the generic
perception stack from
[exercise-02](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md)
and shows how five representative verticals bend its shape — in data, in
latency budget, in evaluation axes, and in governance surface — along with
the regulatory shape each one has to fit.

The purpose is not to memorise regulations. It is to make the staff-altitude
CV Engineer *vertical-literate*: able to walk into a conversation about any
of these domains and name the three or four axes along which it diverges
from the generic stack. Full regulatory analysis is deferred to Regulatory
Affairs and Legal (see
[exercise-01 §2.3](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md)).

The NIST AI Risk Management Framework (NIST AI 100-1, 2023) is used as the
common lens: every vertical names which of the **Govern / Map / Measure /
Manage** functions it stresses hardest, so that a candidate can translate
between verticals without re-learning the governance vocabulary.

---

## 2. Worked answer

### 2.1 The five reference verticals

Pick these five because they span the useful axes:

- **Automotive / ADAS & autonomous driving** — safety-critical, real-time,
  multi-sensor fusion, heavy standards regime.
- **Medical imaging** — safety-critical, slow latency, deep privacy
  regime, device-regulated.
- **Geospatial / earth observation** — non-real-time, large-area
  sampling, export-control and dual-use concerns.
- **Industrial inspection / manufacturing QC** — real-time, high
  precision on narrow domains, customer SLAs rather than public
  regulation.
- **Retail / public-space analytics (people-counting, loss prevention)**
  — low latency, heavy privacy regime, high reputational risk.

### 2.2 Shape map

Columns: **Data shape**, **Latency budget**, **Evaluation axes**,
**Governance stress**, **Regulatory shape**.

| Vertical | Data shape | Latency budget | Evaluation axes | Governance stress (NIST AI RMF) | Regulatory shape |
|---|---|---|---|---|---|
| **Automotive / ADAS** | Multi-camera + lidar + radar, time-synchronised, highly imbalanced long-tail (rare hazards), heavy use of simulation and synthetic data. | Hard real-time (tens of ms, per frame). | Per-class AP, long-tail / rare-event recall, worst-case latency, ODD (operational design domain) coverage, scenario-level pass-rate. | **Measure** and **Manage** dominate (safety cases, continuous evaluation, rollback). | ISO 26262 (functional safety) and ISO 21448 "SOTIF" (safety of the intended functionality) are the industry-standard references for safety-critical automotive systems. UNECE WP.29 regulations govern type approval in participating markets. Verify specific ISO 26262 and ISO 21448 clause numbers against the current edition before quoting them, and check UNECE R155/R156 applicability to the specific market via Regulatory Affairs. |
| **Medical imaging** | DICOM volumes (CT / MR / X-ray) and whole-slide pathology, small labeled corpora, strong site effects (scanner model, protocol). | Soft real-time to minutes (clinician workflow, not frame rate). | Sensitivity / specificity at a clinician-relevant operating point, subgroup performance (age, sex, scanner vendor, site), reader-study agreement. | **Govern** and **Map** dominate (intended use, indications, clinical workflow fit) alongside **Measure**. | Medical-device regulation (US FDA for software as a medical device; EU MDR in the EU). HIPAA governs US patient-data handling. Specific FDA guidance (e.g. "Clinical Decision Support Software", "Predetermined Change Control Plan for AI/ML-Enabled Device Software Functions") and EU MDR Annex references must be cited from the regulator's live page, not from memory. |
| **Geospatial / EO** | Satellite / aerial imagery, massive area but sparse labels, heavy class imbalance, strong seasonality and sensor-type effects. | Batch (minutes to hours); some near-real-time use cases (disaster response). | Per-biome / per-season performance, geographic-fairness slices, cross-sensor generalisation (optical vs. SAR), tile-boundary artifacts. | **Map** dominates (defining what the task even *means* across biomes); **Measure** on geographic slices. | Export control (dual-use imagery), national-security data classifications, data-sovereignty rules per jurisdiction. Specific export-control regimes (US ITAR/EAR, EU Dual-Use Regulation) and resolution thresholds should be cited from the controlling authority, not from prior experience alone. |
| **Industrial inspection** | Narrow-domain images (one product line, one lighting rig), small positive class ("defect"), easy to collect negatives. | Real-time (line rate), typically tens to hundreds of ms. | Per-defect recall at fixed false-alarm rate, cost-weighted escape rate, drift under shift changes (lighting, raw-material lot). | **Measure** and **Manage** dominate (SPC-style continuous evaluation). | Primarily *contractual* — ISO 9001 quality-management obligations and customer SLAs, rather than public ML regulation. Still subject to general workplace-safety law for any interaction with operators. |
| **Retail / public-space analytics** | Multi-camera overhead or eye-level, heavy demographic variability, ground-truth available only via sampling. | Real-time (seconds). | Count accuracy per area, demographic-fairness slices, re-identification robustness over time, false-positive rate on sensitive events. | **Govern** dominates (privacy framing, consent, retention, signage); **Measure** on fairness slices. | GDPR (EU) and state-level privacy regimes (e.g. California, Illinois BIPA for biometrics in the US). Biometric-identifier laws vary dramatically by jurisdiction. BIPA applicability turns on whether the pipeline stores a "biometric identifier" or a transient embedding; cite the current statute text before advising. |

### 2.3 How the generic stack bends per vertical

For each vertical, exactly one or two boxes in the
[exercise-02 diagram](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md)
grow or sprout new neighbours. Those bends are the whole point of the map.

- **Automotive.** Preprocess box absorbs time-synchronisation across
  cameras / lidar / radar. Postprocess box fans into sensor fusion.
  Offline-eval harness fans into a *scenario catalog* and a *simulator*
  that the generic diagram does not need. The gating box is where the
  safety case lives.
- **Medical imaging.** Ingest box is a DICOM / PACS adapter, not a
  frame grabber. Dataset curation is multi-site and site-stratified.
  The model card grows into an "Instructions for Use" document for the
  regulator. The HITL loop is the *primary* consumer, not a secondary
  one.
- **Geospatial.** Ingest box fans into tile pyramids and reprojection.
  Preprocess normalises atmospheric correction and sensor response.
  The dataset-curation box must sample by biome and season, not by
  random split. Model card includes an export-control classification.
- **Industrial.** The sensor sub-stack grows calibration and
  illumination control as part of the rig design. Drift monitors key
  off of SPC-style run charts, and the "incident capture" box is
  effectively the production line's scrap bin.
- **Retail / public-space.** The ingest / cold-store boxes grow strict
  retention windows and PII suppression. The gating box must include a
  privacy-impact assessment and a consent / signage check.

### 2.4 Required deliverable format

Submit a single markdown file with:

1. The table from §2.2 reproduced and (optionally) extended with the
   candidate's own vertical.
2. For each vertical, a 3-sentence paragraph on which boxes in the
   generic diagram bend, and how.
3. Explicit mapping of each vertical to one or two NIST AI RMF
   functions as its "governance stress".
4. Explicit deferrals: at least one regulatory determination per
   vertical that the CV Engineer *does not* make themselves,
   consistent with
   [exercise-01 §2.3](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md).

---

## 3. Implementation

Produce the shape map as follows:

1. **Start from the generic stack, not from the regulations.** Open the
   [exercise-02 diagram](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md)
   beside the empty table. For each vertical, walk the diagram left-to-right
   and ask which boxes would bend. The bends drive the rows of the table;
   the regulatory column comes last.
2. **Fill the table one column at a time, not one vertical at a time.** Do
   the Data shape column for all five verticals, then Latency, then
   Evaluation axes, then Governance stress, then Regulatory shape. This
   keeps the comparison honest because you are writing the same kind of
   claim five times in a row and can spot inconsistency.
3. **For the regulatory column, cite the regime by name only.** Name the
   regime (ISO 26262, EU MDR, GDPR, ITAR/EAR, BIPA, etc.) and leave the
   specific clause as "verify with Regulatory Affairs". Do not paste
   article numbers from memory; the common mistakes list in §6 exists
   because this fails in review every time it is attempted.
4. **Write the §2.3 bend paragraphs after the table is complete.** Each
   paragraph should explicitly name the box(es) in the exercise-02
   diagram that grow or sprout new neighbours for that vertical. A
   paragraph that does not name a box is a marketing claim, not a bend.
5. **Attach a NIST AI RMF function to every vertical.** Use the exact
   vocabulary (Govern / Map / Measure / Manage). For verticals where two
   functions dominate (automotive, medical), name both and explain the
   split in one sentence.
6. **Close the loop with the role contract.** For every "Regulatory
   shape" cell, open
   [exercise-01 §2.3](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md)
   and confirm the deferral row exists. If the shape map names a regime
   that the role contract does not defer anywhere, update one of the two
   artifacts so they stay consistent.
7. **Have a Regulatory Affairs or Legal partner sanity-check the
   regulatory column.** This is a one-hour conversation, not a legal
   review; the goal is to catch invented clause numbers and
   mis-classifications before the shape map is published.

---

## 4. Validation steps

1. **Five verticals covered**, each with all five columns filled.
2. **Every "Regulatory shape" cell either names an official regime or
   defers the specific clause to Regulatory Affairs.** No invented citations.
3. **Every vertical maps to a NIST AI RMF function.** The function
   name should match the NIST AI 100-1 (2023) vocabulary exactly
   (Govern / Map / Measure / Manage).
4. **Every vertical names at least one box in the generic diagram
   that bends.** A vertical analysis that doesn't touch the diagram
   is handwaving.
5. **MITRE ATLAS or OWASP ML Top 10 appears at least once.** At
   minimum, data-poisoning risk on the medical and automotive
   training corpora, or model-extraction risk on retail / public-space
   vision APIs, should surface.
6. **Deferrals are named.** For every vertical, name the role (not
   just "Legal") the CV Engineer defers to for the regulatory call.

---

## 5. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Vertical coverage** — five reference verticals, all columns | ≤ 3 verticals | 4 verticals | 5 verticals | 5 + one candidate-chosen vertical |
| **Data-shape accuracy** — the data column reflects reality | wrong | partial | credible | credible + names at least one failure mode specific to that shape |
| **Latency column** — distinguishes hard real-time / soft real-time / batch | missing | collapsed | distinguished | distinguished + named in units |
| **Evaluation-axes column** — names slices and operating points, not just "accuracy" | "accuracy" | one real axis | multiple real axes | multiple axes + ties each to a slice in [exercise-02](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md) |
| **Governance mapping** — each vertical mapped to a NIST AI RMF function | absent | mentioned | mapped | mapped + reasoning for the choice |
| **Regulatory discipline** — real regimes named with deferral to Regulatory Affairs for specifics | invented citations | vague | named regimes | named regimes + deferral owner |
| **Stack bends** — §2.3-style paragraph on how the generic diagram changes | absent | one vertical | all verticals | all verticals + each bend tagged to a specific box |

---

## 6. Common mistakes

1. **Writing regulations from memory.** Citing a specific FDA guidance
   number, EU AI Act article, or BIPA subsection without checking is the
   most common failure. The correct move is to name the regime, then
   defer the specific clause to Regulatory Affairs. This exercise is
   about literacy, not legal counsel.
2. **Collapsing "safety" and "accuracy".** Automotive does not want a
   higher AP — it wants a bounded worst-case latency and an ODD it can
   defend. These are different quantities and different NIST AI RMF
   functions.
3. **Treating industrial inspection as "unregulated".** It is not. ISO
   9001 and customer-contract SLAs are a different *shape* of regulation
   but still constrain the stack's gating box and audit log.
4. **Forgetting that retail / public-space is a biometric question even
   when you think it isn't.** Face embeddings, gait, and even body-shape
   embeddings can trigger biometric statutes depending on jurisdiction.
   Defer the call to Legal; do not make it yourself.
5. **Ignoring data-sovereignty for geospatial.** High-resolution EO
   imagery crosses borders by default; export-control regimes apply even
   to the *model*, not just the imagery.
6. **No deferrals.** If the shape map does not name a role the CV
   Engineer defers to for every regulatory determination, the map is not
   usable — the first compliance review will unravel it. Consistency
   with [exercise-01 §2.3](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md)
   is a hard requirement.
7. **One-size-fits-all evaluation.** A "test set" is not a credible
   measurement for any of these verticals. Each requires its own slice
   taxonomy — geographic, demographic, device, biome, product line,
   scanner vendor — and the shape map must name it.

---

## 7. References

- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, January
  2023 — <https://www.nist.gov/itl/ai-risk-management-framework>. Primary
  source for the Govern / Map / Measure / Manage vocabulary used as the
  common governance lens across verticals.
- MITRE ATLAS — <https://atlas.mitre.org/>. Threat techniques cited in
  §3.5 as the adversarial surface common to all verticals (data
  poisoning on labeled corpora, model extraction on public APIs,
  evasion at inference).
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Used alongside ATLAS for the security column of the shape map.

Note: specific regulatory clauses in the shape table (ISO 26262 / ISO 21448 clauses, UNECE R155/R156, FDA SaMD and PCCP guidances, EU MDR annexes, GDPR articles, BIPA sections, ITAR/EAR categories) are intentionally left unpinned. The authoring org's Regulatory Affairs owner should supply the current citations from the primary regulator pages; do not infer from secondary summaries.
