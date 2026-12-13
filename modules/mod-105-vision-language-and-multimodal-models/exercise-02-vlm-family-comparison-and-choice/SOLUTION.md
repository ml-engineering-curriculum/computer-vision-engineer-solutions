# Exercise 02 — VLM Family Comparison and Backbone Choice

Module: `mod-105-vision-language-and-multimodal-models`
Type: design exercise (written memo with scored comparison across VLM
families + first-choice backbone + fallback plan + change-of-mind trigger)

---

## 1. Solution overview

The deliverable is a **VLM backbone choice memo**: pick one specific
vision-language model as the first-choice backbone for a concrete product
task, defend the pick against the three alternative families on seven
axes, and state the trigger that would reverse the decision. As in
[mod-104 exercise-07](../../mod-104-3d-vision-nerf-and-gaussian-splatting/exercise-07-nerf-vs-3dgs-choice-defence/SOLUTION.md)
and
[mod-103 exercise-01](../../mod-103-detection-segmentation-tracking-production/exercise-01-detector-family-choice-drill/SOLUTION.md),
the drill is not about declaring one family universally best — all four
below ship in production in 2026 — but about making the trade-off
**legible to a reviewer** so that the choice can be audited, revisited,
and governed under NIST AI RMF **Map**.

The four families on the short list:

- **Dual-encoder contrastive VLMs.** CLIP, SigLIP. Image and text embed
  into a joint space; scoring is similarity. The service built in
  [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md)
  is the production version of this family. Strong at retrieval,
  zero-shot classification, and open-vocabulary conditioning for
  downstream heads (used in
  [exercise-05](../exercise-05-grounding-dino-owlvit-open-vocab-detection/SOLUTION.md)).
- **LLaVA-style decoder-fused VLMs.** LLaVA-1.5/1.6/NeXT, BakLLaVA,
  Nous-Hermes 2 Vision. Frozen or lightly-tuned CLIP/SigLIP vision
  tower, learned projection ("connector"), LLM decoder (Vicuna,
  Llama 3, Mistral, etc.). Instruction-tuned for VQA and dialog. The
  tuning recipe is the subject of
  [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md).
- **Native multimodal VLMs with variable-resolution input.** Qwen2-VL,
  Qwen2.5-VL, InternVL 2.5, GLM-4V. Image tokens interleaved with text
  tokens in one decoder; vision tower designed for variable aspect
  ratios and resolutions ("any-resolution"). Strong at document
  understanding, OCR, and visual grounding. Grounding / OCR
  capability is the subject of
  [exercise-04](../exercise-04-qwen2-vl-grounding-and-ocr-eval/SOLUTION.md).
- **Closed hosted frontier VLMs.** GPT-4o / GPT-4V / Claude 3.5–4
  Sonnet vision / Gemini 1.5–2 Pro vision. API-only; strongest zero-
  shot performance on broad benchmarks; opaque internals; priced per
  image + output token.

Output artifact: a one-page memo with the problem framing, the chosen
backbone (name + revision + licence), a seven-axis scorecard with
one-sentence evidence per cell, a declared fallback, a licence path,
and a "would change my mind" signal.

---

## 2. Worked implementation

### 2.1 Problem framing (example)

To make the drill concrete, the memo targets this task:

> **Task:** customer-support visual triage for a home-appliance retailer.
> Customers upload one to five photos of the appliance plus a short
> written description; the model (a) classifies the appliance and
> likely issue from a fixed taxonomy of ~400 fault codes, (b) returns
> a grounded crop around the fault region when visible, and (c)
> drafts a one-paragraph summary the human agent reviews before
> replying. Volume: ~30k tickets/day, p95 upload latency budget 4 s,
> average 3 images per ticket. Deployment: on-prem (EU data residency
> requirement — closed hosted APIs are off the table unless they offer
> an EU-residency contract and the vendor passes supply-chain review).
> Taxonomy drifts quarterly as new product lines ship.

Candidates kept on the short list:

- **Qwen2.5-VL-7B-Instruct** (any-resolution, native grounding, open
  weights, Tongyi Qianwen Research licence).
- **LLaVA-NeXT (34B) with SigLIP-SO400M + Llama-3-70B connector**
  (open weights, Llama 3 Community Licence; tight multi-image support).
- **InternVL 2.5 8B** (any-resolution, strong OCR, Apache 2.0 code,
  MIT weights).
- **GPT-4o** (hosted, API only, falls out on residency unless
  procurement obtains the regional contract).

The memo recommends **Qwen2.5-VL-7B-Instruct** as the first-choice
backbone, with **InternVL 2.5 8B** named as the direct fallback (same
any-resolution class, independent architecture, open licence), and a
CLIP + classifier head retained for the subset of fault codes with
tight class-imbalance tails. GPT-4o is explicitly **not** the
fallback: EU residency plus taxonomy-drift retraining argues against
a hosted dependency. The decision is reversed if either §2.3 axis 1
(grounding) or axis 3 (licence) changes materially.

### 2.2 The seven axes

Score each candidate 1–5 on each axis. Write one sentence of evidence
per cell. Totals are tie-breakers, not decisions; the memo must
survive a reviewer asking "why not a different winner on one axis?"

| Axis | What to compare | Why it matters here |
|---|---|---|
| **1. Grounding and localisation** | Can the model return boxes, points, or crops tied to the image? Does the paper / model card test it? | The task requires a grounded fault crop. Qwen2-VL/2.5-VL and InternVL 2.5 have published grounding capabilities; LLaVA-NeXT is primarily a VQA/dialog model and needs an external open-vocab detector (see [exercise-05](../exercise-05-grounding-dino-owlvit-open-vocab-detection/SOLUTION.md)). |
| **2. OCR and dense text** | Document-level benchmarks (DocVQA, OCRBench) in the model's released evals | A fraction of tickets include the appliance's model-number plate; miss it and the triage halves in value. Qwen2.5-VL and InternVL 2.5 publish strong OCRBench numbers; CLIP/SigLIP alone cannot read text. |
| **3. Licence and commercial use** | Weights licence, code licence, redistribution, modification, derivative obligations | EU on-prem means the licence has to permit redistribution of a fine-tuned variant. Apache 2.0 and MIT are clean; Llama 3 Community Licence has a user-count threshold; Tongyi Qianwen Research licence has field-of-use terms to read against the product; GPT-4o is API only. |
| **4. Resolution and aspect-ratio handling** | Native input shape; how the model consumes 3024×4032 phone uploads | Customer uploads are phone-camera-shaped. Fixed-crop 336×336 backbones (vanilla CLIP, LLaVA-1.5) lose most of the fault region to center-crop; "any-resolution" tiling (LLaVA-NeXT, Qwen2-VL/2.5-VL, InternVL) preserves it. |
| **5. Latency and serving cost on the deployment hardware** | Tokens/sec and VRAM at the target batch; whether tensor/pipeline parallelism is needed | 4 s p95 with ~3 images/ticket on-prem is realistic on a 7B/8B class model at bf16 on a single H100 or A100 80 GB; 34B/70B needs multi-GPU and bumps infra cost 3–5×. Hosted APIs externalise cost per call. |
| **6. Hallucination behaviour** | POPE / hallucination evaluations; model-card caveats | A confidently-wrong fault code closes a ticket incorrectly. POPE is the standard benchmark (see [exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md)); the memo cites numbers from the released evals for each candidate rather than guessing. |
| **7. Supply-chain and operational maturity** | HF weight provenance, pinning recipe, release cadence, community support, known RCE / unsafe-code issues in the inference path | On-prem deployment means your team owns the stack. Qwen, LLaVA, and InternVL all ship on HF with signed releases; GPT-4o externalises operational risk to the vendor; the governance control (SHA256 pin, revision pin, licence) is identical to the one in [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md). |

### 2.3 Worked scorecard (example, with explicit evidence per cell)

| Axis | CLIP/SigLIP (+ classifier head) | LLaVA-NeXT-34B | Qwen2.5-VL-7B | InternVL 2.5-8B |
|---|---|---|---|---|
| 1 Grounding | 1 — no native boxes; needs OWL-ViT bridge (ex-05) | 2 — captions only; needs external detector | 5 — publishes grounded boxes and points | 4 — grounding reported in model card |
| 2 OCR / docs | 1 — cannot read text | 3 — competent but not OCR-first | 5 — strong OCRBench numbers in the release | 5 — strong OCRBench numbers in the release |
| 3 Licence | 5 — MIT (CLIP) / Apache (SigLIP) | 3 — Llama-3 Community (user-count condition) | 4 — Tongyi Qianwen Research (read the FOU terms against the product) | 5 — Apache 2.0 code, MIT weights |
| 4 Resolution | 2 — fixed crop | 4 — any-resolution tiling | 5 — native variable resolution | 5 — native variable resolution |
| 5 Latency | 5 — tens of ms on A100 | 2 — 34B class needs ≥2× A100 | 4 — single A100/H100 at target throughput | 4 — single A100/H100 at target throughput |
| 6 Hallucinations | n/a (no generation) | 3 — published POPE numbers; lower precision on adversarial subset | 4 — strong POPE numbers in the release; still verify on our set (ex-06) | 4 — strong POPE numbers in the release; still verify on our set (ex-06) |
| 7 Supply-chain / ops | 5 — well-known weights, pinned via [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md) | 4 — HF release, community-supported | 4 — HF release, vendor-supported | 4 — HF release, vendor-supported |
| **Totals** | 19 (+ external grounding) | 21 | **31** | 31 |

Interpretation:

- Qwen2.5-VL and InternVL tie on this task's weighting. The memo breaks
  the tie on **operational independence**: the team already uses SigLIP
  (from [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md))
  and InternVL also uses a SigLIP-based tower; Qwen2.5-VL uses an
  independent vision tower. Picking Qwen reduces the blast radius of a
  SigLIP revision bump and keeps a true architectural fallback on the
  shelf.
- CLIP+SigLIP alone with a classifier head is the lowest-complexity
  option but costs the OCR capability. It is kept as a **bounded
  fallback** for the ~15 % of fault codes with sparse training data,
  where a dedicated classifier head retrained monthly outperforms a
  generalist VLM. This mirrors the "specialist + generalist" layering
  pattern in
  [mod-103 exercise-04](../../mod-103-detection-segmentation-tracking-production/exercise-04-segment-anything-and-mask2former-walkthrough/SOLUTION.md).
- Hosted GPT-4o / Claude Vision / Gemini falls out on residency and
  recurring API spend at 30k tickets/day; the memo names it as a
  comparison bar only, not a candidate.

### 2.4 Fallback plan

- **Primary fallback:** InternVL 2.5 8B with the same any-resolution
  tiling recipe and prompt template. Swap is one container image + one
  prompt file; no data pipeline change.
- **Degraded fallback:** CLIP (from
  [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md)) +
  per-class logistic regression on the top-100 fault codes. Keeps
  the service up with reduced coverage when the chosen VLM is
  unavailable. Write it as a feature flag, not a code branch.
- **Trip-wire:** if the eval harness in
  [exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md)
  shows the chosen VLM's grounded-crop IoU dropping under 0.5 on the
  internal gold set, the fallback flips automatically.

### 2.5 Would-change-my-mind signal

- **Licence shift.** If Tongyi Qianwen's terms add a field-of-use
  restriction the retailer cannot comply with, the memo flips to
  InternVL 2.5. Record the licence URL and version string in the
  model card and re-check on every revision bump.
- **New open hosted contract.** If a hosted frontier VLM publishes an
  EU-residency contract that passes procurement and legal, re-run
  the scorecard; the hosted option becomes competitive at this
  volume.
- **Internal gold-set regression.** If the quarterly re-eval in
  [exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md)
  shows regression that a fine-tune cannot recover (see
  [exercise-03](../exercise-03-llava-style-visual-instruction-tune/SOLUTION.md)),
  the memo is reopened and the family choice revisited.

---

## 3. Validation steps

1. **Every row has evidence.** Each cell in §2.3 cites a specific
   benchmark number, licence clause, or model-card note from the
   released checkpoint, not folklore. "Qwen is good at OCR" is not an
   evidence cell; "Qwen2.5-VL OCRBench score as reported in the
   release" is.
2. **Deployment envelope first.** The memo opens with device, latency,
   throughput, residency, and fault taxonomy before any family
   discussion. Reviewers that read the first paragraph should be
   able to predict the eventual family.
3. **At least one losing family argued.** The memo *names a family
   and loses the argument on purpose* so the trade-off is legible,
   not implicit. Required: at least one axis per losing family where
   the losing family is actually stronger than the winner.
4. **Fallback is implementable, not aspirational.** The memo cites
   the specific container image or model id that the fallback
   deploys. A fallback that would need a week of integration work
   is not a fallback; it is a wish.
5. **Licence path is current.** Record the licence URL, version, and
   the date of last review. Licences change; the memo's governance
   control is the renewal cadence.
6. **Supply-chain evidence matches [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md).**
   The chosen VLM ships with pinned revision, SHA256, and licence in
   the service's model card. OWASP ML05 and MITRE ATLAS supply-chain
   items are addressed identically to the CLIP/SigLIP service.
7. **Governance Map entries present.** Under NIST AI RMF **Map**, the
   memo records operational context (taxonomy, residency, volume,
   SLAs) and the model's intended use; under **Measure**, the eval
   harness from
   [exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md)
   is referenced; under **Manage**, the fallback trip-wire is named.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Task framing** — envelope, taxonomy, residency, SLA named | one of five | three of five | all five | all five + explicit must-have vs nice-to-have |
| **Candidates diverse** — at least one from each of three of four families | one family | two families | three families | all four, each with an explicit short-list reason |
| **Seven-axis scorecard** — every cell has one-sentence evidence | fewer than five axes | five axes | all seven | all seven + explicit axis weights for this task |
| **Losing argument** — at least one axis per losing family where loser is stronger | no loss argued | one loss noted | one loss argued per loser | explicit per-loser trade and why the chosen family still wins overall |
| **Fallback implementable** — named container/model + flip trigger | no fallback | fallback named | fallback + trigger named | fallback + automated trip-wire linked to [exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md) |
| **Licence path** — URL, version, date, redistribution clause reviewed | not addressed | licence named | licence + redistribution clause | licence + redistribution + renewal cadence in model card |
| **Governance** — NIST AI RMF Map/Measure/Manage entries + supply-chain pin matching [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md) | not addressed | Map only | Map + Measure | Map + Measure + Manage + supply-chain pin and OWASP/ATLAS crosswalk |

---

## 5. Common mistakes

1. **Benchmark number without a task match.** Picking the family with
   the highest MMMU average when the task is OCR + grounding is a
   benchmark-shopping mistake. Weight the axes by the task, not by the
   leaderboard column that is most familiar.
2. **Ignoring the licence.** A model that cannot be redistributed as
   a fine-tuned variant is a non-starter for on-prem deployment with a
   quarterly retrain. The licence is a first-order axis, not an
   afterthought.
3. **One-family tunnel vision.** A memo that only compares two LLaVA
   sizes is not a family comparison. Force at least one candidate from
   each short-listed family.
4. **Hosted vs on-prem without a residency check.** Hosted APIs are
   not cheaper if the data cannot leave the region; the trade is
   infra cost vs vendor lock-in vs residency. Make it explicit.
5. **No fallback.** A single-backbone deploy is one revision bump
   away from an outage. The fallback and the trip-wire belong in the
   memo, not in a separate "future work" section.
6. **Treating VLM as a solved classifier.** A VLM is a generator with
   a vision encoder; a confidently-wrong answer on 1 % of tickets is
   the design problem, addressed by the eval harness in
   [exercise-06](../exercise-06-vlm-eval-plan-mmmu-mmbench-pope/SOLUTION.md)
   and the hallucination axis in the scorecard.
7. **Picking by totals.** The seven-axis totals are a tie-breaker. The
   memo decides on the axes that *matter for this task* (for triage:
   grounding, OCR, licence), not on raw sums.
8. **Governance omission.** No Map/Measure/Manage entries, no
   supply-chain pin, no licence URL means the memo cannot be audited.
   The pin and the model card are the controls OWASP ML Top 10 and
   MITRE ATLAS both call for.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. The Map,
  Measure, and Manage functions are the memo's governance spine; the
  envelope, scorecard evaluation, and trip-wire map 1:1.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Model-supply-chain items apply to every candidate; licence review is
  part of that control.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain and
  model-poisoning techniques apply; the pinned revision + SHA256 from
  [exercise-01](../exercise-01-clip-and-siglip-embedder-standardisation/SOLUTION.md)
  is the minimum operational control.

Reference implementations and project documentation (candidates named
in §2):

- Hugging Face Transformers CLIP / SigLIP docs.
  <https://huggingface.co/docs/transformers/model_doc/clip> and
  <https://huggingface.co/docs/transformers/model_doc/siglip>.
- Qwen2-VL / Qwen2.5-VL on Hugging Face.
  <https://huggingface.co/Qwen>. Model cards include OCR, grounding,
  and licence details.
- InternVL on Hugging Face.
  <https://huggingface.co/OpenGVLab>. Model cards, evaluation reports,
  and licences.
- LLaVA project. <https://llava-vl.github.io/>. Project page, code
  repository, and release notes for LLaVA-1.5 / 1.6 / NeXT.

Foundational papers (candidate families):

- Radford, A. *et al.* *Learning Transferable Visual Models From Natural
  Language Supervision.* ICML 2021 (CLIP).
- Zhai, X. *et al.* *Sigmoid Loss for Language Image Pre-Training.*
  ICCV 2023 (SigLIP).
- Liu, H. *et al.* *Visual Instruction Tuning.* NeurIPS 2023 (LLaVA).
- Wang, P. *et al.* *Qwen2-VL.* Tongyi Qianwen technical report, 2024.
- Chen, Z. *et al.* *InternVL / InternVL 2.5.* Technical reports,
  2024–2025.
