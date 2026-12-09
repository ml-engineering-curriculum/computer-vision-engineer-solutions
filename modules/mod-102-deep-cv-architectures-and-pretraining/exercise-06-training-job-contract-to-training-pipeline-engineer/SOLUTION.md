# Exercise 06 — Training-Job Contract to `training-pipeline-engineer`

Module: `mod-102-deep-cv-architectures-and-pretraining`
Type: design exercise (written contract artifact + schema)

---

## 1. Solution overview

The deliverable is a **training-job contract**: the formal hand-off artifact
that a CV Engineer hands to a Training Pipeline Engineer. It defines what
the CV Engineer owns (the recipe, the dataset reference, the acceptance
criteria) and what the Training Pipeline Engineer owns (the cluster, the
launcher, checkpoint storage, reproducibility, logging). It is the
realisation of the "Training infrastructure and distributed training" row
in the role contract from `mod-101` exercise-01.

Why this matters: two production-grade failure modes vanish when this
contract exists and both parties signed it.

- "The training is slow" / "the training doesn't converge" — ambiguous
  ownership. With a contract, slow is a Training Pipeline concern (cluster,
  launcher, I/O) and non-converge is a CV concern (recipe, data). The
  on-call page routes correctly.
- "The run didn't reproduce." Reproducibility becomes a *joint* obligation
  with named artifacts (config hash, dataset version, container digest, RNG
  seed), not a vibe.

The contract is a versioned file in the shared training-infra repo. The
CV Engineer supplies the recipe side; Training Pipeline enforces the
runtime side; both sign the gate step.

---

## 2. Worked implementation

### 2.1 Contract preamble

```
Training-Job Contract
version: 1.0
owner-cv: CV Engineering Guild
owner-pipeline: Training Pipeline Engineering
governance: NIST AI RMF (Map, Measure, Manage)
security: OWASP ML Top 10, MITRE ATLAS
```

### 2.2 What the CV Engineer delivers (the "recipe side")

The CV Engineer hands over a directory with the following structure (every
field must be filled; `null` is not allowed except where noted):

```
training_job/
├── recipe.yaml
├── dataset_ref.yaml
├── model_card_draft.md
├── eval_contract.yaml
└── README.md
```

#### 2.2.1 `recipe.yaml` (required fields)

```yaml
recipe_version: 1
task:
  name: pallet_subtype_cls
  type: classification          # classification | detection | segmentation | depth | ssl_pretrain
  num_classes: 12
  input_shape: [3, 224, 224]
  input_dtype: float32
model:
  family: convnext              # see transfer-learning standard (exercise-05 §2) for allowed families
  variant: convnext_tiny.fb_in22k_ft_in1k
  init:
    source: timm                # timm | torchvision | hub | local
    identifier: convnext_tiny.fb_in22k_ft_in1k
    weight_hash: sha256:3f1b...  # pin the downloaded file; see standard §7
    license: Apache-2.0
    governance_tier: G1         # see exercise-05 §3
  head:
    type: linear
    num_outputs: 12
preprocessing:
  resize: {policy: shortest_side, size: 256, interpolation: bicubic}
  crop: {policy: center, size: 224}
  normalize: {mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]}
  color_space: RGB
optimizer:
  name: adamw
  lr: 3.0e-4
  weight_decay: 0.05
  betas: [0.9, 0.95]
schedule:
  name: cosine
  warmup_epochs: 2
  epochs: 20
  min_lr: 1.0e-6
loss:
  name: cross_entropy
  label_smoothing: 0.1
regularization:
  dropout: 0.1
  stochastic_depth: 0.1
augmentations:
  - {name: random_resized_crop, scale: [0.8, 1.0]}
  - {name: horizontal_flip, p: 0.5}
  - {name: color_jitter, brightness: 0.2, contrast: 0.2}
  - {name: random_erasing, p: 0.25}
batching:
  global_batch_size: 1024
  per_device_batch_size: 128     # pipeline may adjust via gradient accumulation; see §2.3.5
  gradient_accumulation: auto
precision:
  dtype: bf16                    # bf16 | fp16 | fp32
  loss_scaling: none             # fp16 only
seed: 42
expected_runtime:
  images_seen: 10_000_000        # cost metric that is independent of batch size
  wallclock_estimate_h: 6.0
  hardware_class: 8xA100-40G     # or 4xH100, 8xV100, etc.
```

#### 2.2.2 `dataset_ref.yaml`

```yaml
dataset_name: pallet_v3
version: 3.2.1                   # SemVer; immutable
hash: sha256:9c81...             # dataset manifest hash; MUST be pinned
splits:
  train: {rows: 38271, hash: sha256:...}
  val:   {rows: 4531,  hash: sha256:...}
  test:  {rows: 4612,  hash: sha256:...}
schema: s3://datasets/pallet/v3/schema.json
pii_controls: datasets/pallet/pii_policy.md
retention: 18 months
```

#### 2.2.3 `eval_contract.yaml`

```yaml
primary_metric: macro_f1
ship_threshold: 0.86             # on val, mean of 3 seeds
slice_thresholds:
  night_rain:  0.78
  rare_class:  0.70
  cross_site:  0.80
calibration:
  method: temperature_scaling
  ece_max: 0.03
latency_contract:
  device: T4
  batch_size: 4
  input_size: 224
  p50_ms_max: 22
  p99_ms_max: 35
seeds: [0, 1, 2]
```

#### 2.2.4 `model_card_draft.md`

Short-form card, same fields as the transfer-learning standard §8
([exercise-05](../exercise-05-transfer-learning-standard-authoring/SOLUTION.md)).
Pipeline fills in the "run artifacts" section post-run; CV engineer owns
intended use, limitations, slice metrics, and governance tags.

### 2.3 What the Training Pipeline Engineer owns (the "runtime side")

The pipeline side owns everything that lets the recipe run reliably and
reproducibly. The contract names the following as pipeline-side
obligations:

#### 2.3.1 Launcher

- Picks the right launcher per `hardware_class` (torchrun, torchx, slurm,
  k8s job).
- Sets `OMP_NUM_THREADS`, GPU affinity, NCCL env vars appropriately.
- Pins the container image by digest and records it in the run log.

#### 2.3.2 Distributed strategy

- Picks DDP / FSDP / tensor parallel / pipeline parallel as appropriate
  for the model size and the recipe's `global_batch_size`.
- Ensures the effective global batch size equals `recipe.global_batch_size`
  via the `gradient_accumulation: auto` field (CV Engineer does not
  compute this by hand).
- Applies the linear batch-size LR scaling only if explicitly requested
  in the recipe; silent scaling is prohibited (it breaks reproducibility).

#### 2.3.3 I/O and dataloading

- Chooses the file layout (sharded WebDataset, TFRecord, raw image folder
  on an NVMe tier) that saturates GPU throughput for the `hardware_class`.
- Guarantees `expected_runtime.images_seen` is reached in no more than
  1.1× `wallclock_estimate_h`, or raises before starting.
- Reports measured images/second during the run so the recipe can be
  budgeted properly on future projects.

#### 2.3.4 Checkpointing and resumability

- Writes checkpoints at a cadence that is lossless: on failure, no more
  than one epoch's worth of progress is lost.
- Stores checkpoints under the dataset version + recipe hash + git SHA
  key, so two runs with the same inputs resolve to the same location.
- Verifies that resumed runs reach bit-identical gradients for the next
  step on a small canary batch (or documents the known non-determinism
  source).

#### 2.3.5 Reproducibility

- Pins: container image digest, CUDA/CUDNN version, PyTorch version,
  transformer libraries, random seeds (Python, NumPy, PyTorch CPU,
  PyTorch GPU, CUBLAS workspace).
- Records: git SHA of the training repo, recipe file hash, dataset
  manifest hash, hardware topology.
- Emits a run manifest `run_manifest.yaml` with all the above. No
  manifest → no release.

#### 2.3.6 Logging and metrics

- Emits standardised step logs (step, epoch, loss, LR, grad-norm, token-rate,
  GPU util, host memory).
- Emits a per-epoch eval row that runs the `eval_contract.yaml` suite.
- Streams to the org-approved experiment tracker. Dashboard link is
  recorded in the run manifest.

#### 2.3.7 Failure handling

- Retries transient failures (SIGBUS, preemption, OOM-at-step-0) up to
  `max_retries` times, then surfaces a structured failure record to the
  CV Engineer.
- Does **not** retry convergence failures (loss NaN past step 1000,
  gradient blow-up after warmup) — those route to CV.
- Clear routing rule: cluster/preemption/I/O → Pipeline pages; loss
  divergence, bad accuracy, missing slice coverage → CV pages. This
  rule is written down in §2.4 below.

### 2.4 Paging and ownership (the escalation table)

| Symptom | First responder | Reason |
|---|---|---|
| Job stuck in queue >1 h | Pipeline | Cluster capacity / quota |
| Job OOMs at step 0 with recipe batch size | Pipeline | Memory layout, gradient accumulation, FSDP shard config |
| Loss NaN at step 500 after warmup | CV Engineer | Recipe / optimizer / data |
| Accuracy below `ship_threshold` after full run | CV Engineer | Recipe / data / slice coverage |
| Images-per-second <0.5× of prior run same hardware | Pipeline | Dataloader / I/O regression |
| Checkpoint fails hash comparison on resume | Pipeline | Storage / determinism |
| Weight-hash mismatch on pretrained init | Pipeline | Supply chain; also notifies Security |
| Dataset version drift mid-run | both | Contract was violated; postmortem |

This table is the on-call cheat sheet. It reflects the division of
concerns from the role contract (mod-101 exercise-01).

### 2.5 Gate step

Before a model artifact enters the registry (and therefore the rollout
path), both sides sign a one-line approval:

```
training_gate:
  recipe_hash: sha256:...
  dataset_hash: sha256:...
  run_manifest: s3://.../run_manifest.yaml
  eval_report: s3://.../eval_report.md
  cv_approved_by: <email>
  pipeline_approved_by: <email>
  signed_at: <timestamp>
```

No gate signature → no registry entry → no release. This is where
NIST AI RMF **Manage** attaches.

### 2.6 Change management

- Recipe-side changes (model, optimizer, loss, aug, data) require a new
  recipe hash and a new gate.
- Pipeline-side changes (launcher, container digest, hardware class)
  that affect numerical behavior require a new gate on a canary run.
- Pipeline-side changes that are performance-only (sharding, I/O layout)
  do not require a new gate but must leave the eval metric bit-identical
  on a canary; otherwise they are treated as numerical changes.

---

## 3. Validation steps

A contract passes review when all of these hold:

1. **Every required field in `recipe.yaml` has a value**, including
   `expected_runtime.images_seen`, `seed`, and the pretrained weight
   hash and license.
2. **Dataset is pinned by version and hash**, not by directory path.
   Directory contents change silently; versioned manifests do not.
3. **Eval contract is written before training**, not fitted to the
   result. Ship threshold, slice thresholds, and seeds are declared
   up-front.
4. **Pipeline-owned obligations §2.3 are referenced.** The CV engineer
   does not re-own anything in §2.3; the pipeline engineer does not
   re-own anything in §2.2.
5. **Paging table §2.4 is attached.** Ambiguous ownership is the
   failure mode this contract exists to eliminate.
6. **Gate step §2.5 is a required artifact.** No gate → no release.
7. **Governance trace is present.** At least one row maps to NIST AI
   RMF Map / Measure / Manage. At least one row maps to OWASP ML Top
   10 or MITRE ATLAS (the weight-hash + dataset-hash pinning is the
   supply-chain mitigation).
8. **Change-management rules §2.6 distinguish numerical from
   performance changes.** A perf change that silently alters numerics
   voids reproducibility.

---

## 4. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Recipe completeness** — all required fields present with real values | missing fields | partial | complete | complete + schema-validated |
| **Dataset pinning** — version + hash + splits with row counts | missing | version only | version + hash | version + hash + split hashes |
| **Eval contract written pre-run** — ship threshold, slice thresholds, seeds | missing | overall only | overall + ≥1 slice | overall + ≥2 slices + seed count declared |
| **Ownership split** — recipe vs. runtime obligations clearly separated | overlap | mostly clear | clean | clean + each row named with the artifact that crosses |
| **Paging table** — symptom → first responder with reason | missing | partial | complete | complete + at least one supply-chain row |
| **Gate step** — both-party sign-off, references hashes, blocks release | missing | mentioned | required | required + stored next to the artifact in the registry |
| **Governance / security trace** — NIST AI RMF + OWASP ML Top 10 / MITRE ATLAS | missing | one | both | both + mapped to specific contract rows |
| **Change management** — distinguishes numerical from perf changes | missing | partial | complete | complete + canary rule stated |

---

## 5. Common mistakes

1. **Shipping a recipe without an expected runtime.** Without a
   wall-clock and images-seen target, the pipeline cannot size the
   cluster, and there is no basis for calling a run "slow".
2. **Un-pinned dataset path.** `s3://datasets/pallet/latest` is not a
   dataset reference — it's a moving target. Use the version + manifest
   hash.
3. **Un-pinned pretrained weight hash.** The upstream file can change
   silently; a supply-chain compromise then appears as a mysterious
   regression. Pin by hash.
4. **CV Engineer specifies the launcher.** The launcher is pipeline
   territory. If you need a specific launcher (`torchrun --nproc 8`), say
   so in a "hints" section but do not require it; it conflates concerns.
5. **Pipeline silently scales LR with batch size.** This is the most
   common cause of "we can't reproduce last quarter's run" postmortems.
   Silent scaling is prohibited by §2.3.2.
6. **No paging table.** Without the symptom → owner table, the on-call
   decision is "page the CV Engineer", which defeats the purpose of the
   contract.
7. **No gate step.** Running a model into the registry without the
   two-party gate is how unaudited artifacts reach production. NIST AI
   RMF Manage is the function that fails.
8. **Treating performance optimisation as a free change.** Switching
   dataloader backends can change numerical behavior (prefetch order,
   worker seeding). Perf changes that alter numerics must be re-gated.
9. **Missing `model_card_draft.md`.** A model without an in-progress
   card is a model without governance; the gate step cannot be signed.

---

## 6. References

- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1,
  January 2023 — <https://www.nist.gov/itl/ai-risk-management-framework>.
  The Map function anchors the recipe and dataset provenance pinning; the
  Measure function anchors the eval contract; the Manage function anchors
  the gate step and the change-management rules.
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  The weight-hash pinning in §2.2.1 and dataset-hash pinning in §2.2.2
  are the direct mitigations for the supply-chain categories.
- MITRE ATLAS — <https://atlas.mitre.org/>. Techniques
  `AML.T0010 ML Supply Chain Compromise`, `AML.T0019 Publish Poisoned
  Datasets`, and related IDs apply to the pinning fields and to the
  paging rules that route supply-chain anomalies to Security.
- `mod-101` exercise-01 — role scope and deferral contract — establishes
  that training infrastructure is the shared row between CV and Training
  Pipeline; this contract is the artifact that row demands.
- [exercise-05 — Transfer-Learning Standard](../exercise-05-transfer-learning-standard-authoring/SOLUTION.md) —
  defines the approved backbone register and governance tiers that
  `recipe.yaml` references.
- [exercise-02 — Backbone Sweep](../exercise-02-timm-and-torchvision-backbone-sweep/SOLUTION.md),
  [exercise-03 — DINOv2](../exercise-03-dinov2-feature-extractor-fine-tune/SOLUTION.md),
  and [exercise-04 — MAE](../exercise-04-mae-pretraining-on-a-small-domain-corpus/SOLUTION.md) —
  concrete recipes that this contract is designed to carry across the
  CV / Training Pipeline boundary.
