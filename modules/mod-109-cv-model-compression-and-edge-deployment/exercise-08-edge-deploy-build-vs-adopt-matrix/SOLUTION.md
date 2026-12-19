# Exercise 08 — Author the Edge-Deploy Build-vs-Adopt Matrix

Module: `mod-109-cv-model-compression-and-edge-deployment`
Type: design exercise (comparison matrix + decision records + grading
rubric; no new runtime code required)

---

## 1. Solution overview

The deliverable is a **module-capstone decision matrix**: one short,
auditable document that takes every tool, SDK, and service touched in
exercises 01–07 and, for each one, records the choice the team makes —
**build** (own the stack ourselves), **adopt** (consume a first-party
or open-source stack as-is), or **adopt-with-wrapper** (consume the
upstream and own a thin, replaceable adapter around it) — plus the
rationale, the switching cost, the governance surface, and the
rollback trigger that would flip the decision later.

The matrix is a *contract*, not a tutorial. Its job is to answer
three on-call questions without re-litigating them each quarter:

1. "Why don't we have our own quantizer / our own inference runtime /
   our own mobile SDK?" — the rows explain what we *delegate* and
   why.
2. "Why does the platform shelf look the way it does?" — the matrix
   names which rows are *build* and therefore eat engineer-years
   indefinitely.
3. "What has to change for us to flip a row?" — every row has an
   explicit **rollback trigger**, so a decision is revisitable
   without being re-opened on vibes.

Scoped against the module artifacts upstream:

- Quantization recipe from
  [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md).
- Segmentation distillation from
  [exercise-02](../exercise-02-mobilesam-fastsam-distillation-walkthrough/SOLUTION.md).
- Diffusion step distillation from
  [exercise-03](../exercise-03-lcm-diffusion-step-distillation-for-mobile/SOLUTION.md).
- Server-side GPU serving from
  [exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md).
- Multi-stream video analytics from
  [exercise-05](../exercise-05-deepstream-video-analytics-stream/SOLUTION.md).
- Cross-runtime port from
  [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).
- Snapdragon path from
  [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md).

Output artifacts (all in-repo):

- `BUILD_VS_ADOPT.md` — the matrix itself, plus the tie-break
  heuristics and governance mapping.
- `adr/ADR-0017-edge-platform-shelf.md` — the decision record that
  accompanies the matrix (dated, signed, revisit date set).
- `adr/decision-log.csv` — one row per matrix cell, machine-readable
  for the on-call rota and the completeness audit.
- `playbook/rollback-triggers.md` — the explicit triggers that
  would cause a cell to flip from adopt → build (or vice versa).

---

## 2. Worked answer

### 2.1 Vocabulary

The matrix uses three choices and nothing else. The language is
deliberately narrow so that a reader can tell at a glance what the
team has committed to own.

- **Build.** The team writes and maintains the component. Takes the
  on-call pager for it. Pays the engineer-years to keep it current
  against the model portfolio.
- **Adopt.** The team consumes an upstream component as-is. Pins the
  version, follows upstream security advisories, and accepts upstream
  shape changes. No wrapper code; the *upstream API is the API*.
- **Adopt-with-wrapper.** The team consumes an upstream component
  behind a thin, documented adapter. The wrapper exists so a later
  swap (another runtime, another vendor service) is a swap of one
  file rather than a refactor across the codebase. The wrapper is
  *replaceable*, not *enhancing* — it does not add features.

Two anti-patterns the vocabulary deliberately rules out:

- *Fork.* A fork is "build" with extra steps — now the team owns
  both the divergence and the rebase cost. Record a fork as **build**
  and acknowledge the cost explicitly.
- *Wrap-and-enhance.* A wrapper that adds features becomes a shadow
  library, and the next engineer cannot tell whether a bug lives in
  upstream or in the wrapper. Record this as **build** instead.

### 2.2 The seven axes a row is scored on

Every row in §2.3 is justified against the same seven axes. Writing
the axes explicitly is the point — a row that cannot be defended on
one of these axes is handwaving, and the matrix is a handwaving
detector.

1. **Hardware floor.** Which silicon the component must run on — one
   vendor (NVIDIA only, Qualcomm only) or N vendors (any CPU, any
   mobile NPU). Build cost scales with the *number of hardware
   backends* the team has to support, not with headline FLOPS.
2. **Model-family coverage.** CNN detector, ViT, dense segmentation,
   diffusion UNet, VLM. A row that covers one family cheaply is a
   different decision from one that must cover all five.
3. **Portability requirement.** Whether the artifact has to run on
   more than one runtime without re-training. The [cross-runtime
   port](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md)
   is the test; if parity across OpenVINO + Core ML + LiteRT is the
   acceptance gate, the row has to be portable.
4. **Latency / throughput target.** Server-side batched (Triton,
   DeepStream) vs real-time mobile (<= 33 ms per frame on-device)
   vs interactive diffusion (sub-second) vs batch. Build cost
   scales with how tightly the target is bounded.
5. **Governance surface.** Which NIST AI RMF function dominates
   (Govern / Map / Measure / Manage), which OWASP ML Top 10 risks
   apply, and which MITRE ATLAS techniques the component is exposed
   to. A row with a heavy Govern surface (provenance, supply-chain
   audit) costs more to build.
6. **Team maturity.** How many senior engineers would be pulled onto
   this if we chose build. The staff-altitude CV engineer is one
   person; a decision that needs three of them is not available.
7. **Lock-in / exit cost.** What it would take to leave the adopted
   stack — days, weeks, or a cross-quarter migration. High exit
   cost is a signal to add a wrapper.

### 2.3 The decision matrix

Columns: **Component** · **Exercise anchor** · **Choice** · **Rationale**
· **Switching cost** · **Governance stress (NIST AI RMF)** · **Rollback
trigger**.

| Component | Exercise anchor | Choice | Rationale | Switching cost | Governance stress | Rollback trigger |
|---|---|---|---|---|---|---|
| **Quantization recipe book + PTQ/QAT pipeline** (recipes + `tools/quantize.py` + `eval_quant.py`) | [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md) | **Build** | The recipe is the contract between our model portfolio and every downstream runtime. No off-the-shelf tool knows which of our models tolerate INT4 weight-only and which need FP16 fallback on the segmentation decoder. Portfolio-specific judgment, not a commodity. | High — the recipes encode months of accuracy / latency trade-offs per model family. Replacing this means re-running the evaluation harness end-to-end. | **Measure 2.3** dominates (accuracy under conditions of use). **Manage** second (rollback trigger when a model drifts). | A commodity tool emerges that reads a model-card YAML and produces equivalent QDQ ONNX plus a signed report — then the recipes become *configuration* and we adopt the tool. |
| **Quantization algorithms** (PTQ calibration, QAT, GPTQ, AWQ, SmoothQuant) | [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md) | **Adopt** | Use the first-party implementations from PyTorch, ONNX Runtime, TensorRT Model Optimizer, OpenVINO NNCF, and the published GPTQ / AWQ repos. Each one is one maintainer-team's full-time job. We do not have that headcount and would not win against them even if we did. | Low — swapping between calibration libraries is a flag in the recipe. | **Supply Chain (ML05)** — pin versions; record the algorithm identifier in `recipes/*.yaml`. | A calibration method lands in our recipes that no upstream library ships — then the method (not the library) is a candidate to build. |
| **Distillation harness for MobileSAM / FastSAM** | [exercise-02](../exercise-02-mobilesam-fastsam-distillation-walkthrough/SOLUTION.md) | **Adopt-with-wrapper** | MobileSAM and FastSAM are the published students; both come with released checkpoints and training scripts. Our wrapper is the data-loader + eval-harness that ties the student into our evaluation pipeline, not the training code itself. | Medium — the wrapper is small; swapping the student (e.g., to a newer EfficientSAM variant) keeps the wrapper. | **Map** (define IoU slices for our portfolio) and **Measure** (segmentation metrics at a fixed teacher-agreement band). | A newer promptable-segmentation student outperforms MobileSAM / FastSAM on our slice taxonomy and ships with its own training code — then swap in-place via the wrapper. |
| **LCM-LoRA step distillation training** | [exercise-03](../exercise-03-lcm-diffusion-step-distillation-for-mobile/SOLUTION.md) | **Adopt** | The LCM training recipe and the LCM-LoRA reference implementation are released by the papers' authors and reimplemented in `diffusers`. No reason to maintain a parallel implementation. | Low — swap the training script; LoRA weights are portable. | **Measure 2.3** — perceptual quality at 4–8 steps. **Govern 1.1** — training provenance for the LoRA delta. | A production model needs a step count or scheduler that the released LCM recipes do not support — then that specific extension is a build. |
| **TensorRT engine builder** | [exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md) | **Adopt** | NVIDIA ships the builder (`trtexec` + the TensorRT Python API). Our work is in the *build script* (`tools/build_engine.py`) that pins flags and records provenance, not in the builder itself. | Low — the builder is replaced by the vendor on its own cadence. | **Supply Chain (ML05)** — pin TensorRT version in the build image; record the version + engine hash in `REPORT.md`. **Measure** — engine latency on the reference GPU. | NVIDIA deprecates a path we depend on (e.g., `IInt8EntropyCalibrator2`) without a drop-in replacement — adopt the replacement, do not fork TRT. |
| **Triton model repository layout + config.pbtxt** | [exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md) | **Build** | The layout *is* our deployment contract. Which versions are warm, which are shadow, how the ensemble pre- and post-processing fan out — these are per-deployment decisions no upstream can make for us. | High — the layout is referenced by the blue-green rollout, the metrics exporter, and the regression tests. Replacing it means replacing the deployment pattern. | **Govern 1.1** — accountability (engine hash in the path). **Manage** — rollback via directory switch. | A managed inference service (e.g., Amazon SageMaker, Vertex AI, Google Cloud Triton Inference Service, Azure Machine Learning Online Endpoints) reaches parity with our cost and rollback profile on the specific workload — then the layout becomes **adopt** inside the managed path. |
| **Triton Inference Server** | [exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md) | **Adopt** | Triton is NVIDIA's open-source serving runtime, actively maintained, and already covers our batching, ensemble, and metrics requirements. | Low — swap to another open-source server (e.g., Ray Serve, Torch Serve) by rewriting `config.pbtxt` equivalents; wrapper around the build script keeps engine artifacts portable. | **Measure** — throughput + tail latency; **Supply Chain (ML05)** — pin the container digest. | The server develops a maintained-but-closed-to-contributions posture that blocks a security fix we need — then adopt an alternative with the same model-repository shape. |
| **DeepStream pipeline (GStreamer + `nvinfer`)** | [exercise-05](../exercise-05-deepstream-video-analytics-stream/SOLUTION.md) | **Adopt-with-wrapper** | DeepStream is the NVIDIA-sanctioned path for multi-stream video analytics on NVIDIA GPUs / Jetson. The wrapper is a declarative pipeline manifest (YAML) that renders to `deepstream-app` config so a non-expert can add a stream. | Medium — the wrapper is small, but GStreamer graph shape leaks into the manifest. | **Measure 2.3** — per-stream latency, drops. **Map** — stream ontology. **Manage** — fallback when a decoder fails. | A cross-vendor multi-stream framework (e.g., a FFmpeg + custom scheduler + per-vendor delegate stack) reaches parity on tiling and tensor plumbing — then swap the backend of the wrapper, not the wrapper itself. |
| **Multi-stream scheduler / tiler** | [exercise-05](../exercise-05-deepstream-video-analytics-stream/SOLUTION.md) | **Adopt** | DeepStream's muxer / tiler (`nvstreammux`, `nvmultistreamtiler`) is the right primitive on NVIDIA; building a replacement is expensive and provides no portfolio advantage. | Low — within DeepStream, the elements are interchangeable. | **Measure** — per-source tail latency. | Only if we leave DeepStream entirely. |
| **ONNX as the IR between training and runtimes** | [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md) | **Adopt** | ONNX is the only format all four target runtimes (TensorRT, OpenVINO, Core ML via `coremltools`, LiteRT via `ai-edge-torch`) accept. No in-house IR would reach feature-parity in any useful timescale. | High (conceptually) — ONNX is the lingua franca across every row below. | **Supply Chain (ML05)** — pin ONNX opset; record ONNX SHA. **Govern 1.1** — ONNX SHA in every report. | ONNX fails to track a new operator family the portfolio needs (e.g., a modern attention variant) and the training frameworks' direct-export paths catch up — then bypass ONNX for those paths. |
| **Cross-runtime converters** (`openvino.convert_model`, `coremltools.convert`, `ai-edge-torch.convert`) | [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md) | **Adopt** | Each vendor maintains its converter against its own runtime; building our own is a re-implementation of three teams' work. | Low — swap when a vendor deprecates a converter path. | **Supply Chain (ML05)** — pin converter versions per runtime. | A vendor abandons its converter (unlikely) or removes a path we need — adopt the community alternative (e.g., `openvino_tokenizers`-style spinoff). |
| **Cross-runtime parity harness** (`tools/parity.py`) | [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md) | **Build** | Portfolio-specific — the tolerance bands per model family and the metric slices are ours, not something an upstream tool could define. | High — the harness is the only reason a bug in OpenVINO or Core ML can be caught before a store review cycle. | **Measure 2.3** dominates. | A harness emerges that tests the same tolerance bands and metric slices (unlikely because the slices are portfolio-specific). |
| **Apple Core ML runtime + tooling** | [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md) | **Adopt** | Apple is the only path to the iOS Neural Engine. There is no alternative. | Infinite — leaving the runtime means leaving the platform. | **Supply Chain (ML05)** — pin `coremltools` version. **Govern 1.1** — `.mlpackage` identifier in the response. | None on iOS. The decision is reconsidered only if we abandon iOS. |
| **OpenVINO runtime + NNCF** | [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md) | **Adopt** | Intel's runtime is the right path to iGPU / dGPU / NPU on Intel; NNCF is the quantization companion. Open source, actively maintained. | Low — ONNX Runtime with CPU EP is a backup on x86 CPU if OpenVINO regresses on a workload. | **Supply Chain (ML05)** — pin runtime + NNCF versions. | OpenVINO removes NPU support for a chip the deployment depends on — swap to ONNX Runtime + DirectML or similar. |
| **LiteRT runtime (Android / cross-platform)** | [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md) | **Adopt** | Google's successor to TensorFlow Lite; ships the delegate ecosystem (NNAPI, GPU, QNN via Qualcomm, Core ML via Apple). Replacing it on Android means building a delegate story ourselves. | Low — the delegate ecosystem is the win; we are one of many consumers. | **Supply Chain (ML05)** — pin LiteRT version + delegate versions. **Govern 1.1** — flatbuffer SHA in the build record. | NNAPI deprecation becomes irreversible for the Android floor we support — the decision does not change (LiteRT keeps the delegate story), but the specific delegate choices do. |
| **LiteRT ↔ QNN delegate glue** | [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md) | **Adopt-with-wrapper** | The delegate is Qualcomm's; our wrapper is a per-target-class artifact selector (Gen 2 vs Gen 3 vs 8 Elite vs X Elite) so a single app ships multiple compiled binaries and picks at boot. | Medium — the wrapper is small but opinionated. | **Supply Chain (ML05)** — bundle per-HTP `libQnnHtpV*.so`; pin QNN SDK version. **Govern 1.1** — compile job ID + artifact SHA. | A cross-vendor on-device acceleration API (e.g., Android AI Core's unified abstraction) reaches feature parity for the operators we use — then the wrapper collapses to a single artifact. |
| **Qualcomm AI Hub compile + profile service** | [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md) | **Adopt** | AI Hub is the compile + profile + device-farm front door for Snapdragon. The alternative is a QNN SDK build on our own hardware farm, which is a quarter of work for no incremental value. | Medium — if Qualcomm sunsets the service, we would fall back to QNN SDK locally + a device farm of our own (expensive but possible). | **Govern 1.1** — compile job ID in `REPORT.md`. **Measure 2.3** — on-device latency from the Hub. **Supply Chain (ML05)** — Hub SDK version pinned. | Hub throughput becomes the release bottleneck for a major OS cut-over — self-host QNN compiles and keep Hub for profiling only. |
| **QNN SDK (on-device runtime)** | [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md) | **Adopt** | First-party runtime for Hexagon HTP. Nothing else accesses the HTP. | Infinite inside Qualcomm; zero outside (we do not ship QNN on non-Snapdragon). | **Supply Chain (ML05)** — pin `libQnnHtp*.so` per target class. | None while we ship Snapdragon. |
| **Device farms for on-device latency** | [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md), [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md) | **Adopt** | Qualcomm AI Hub, Apple TestFlight + xcresult, Firebase Test Lab (Android), Intel's reference devices. Running our own device farm is a program, not a project. | Medium — each platform has its own data egress and cost shape. | **Measure 2.3** — on-device latency numbers are only credible from real devices. | Fleet volume justifies a dedicated lab (unlikely unless we ship consumer hardware). |
| **Model governance (model cards, provenance records, signed reports)** | all exercises | **Build** | Model cards, signed evaluation reports, and the `REPORT.md` schema are portfolio-specific — they encode which metrics, which slices, and which thresholds our product owners care about. | High — this is the audit trail. | **Govern 1.1** dominates; **Map 1.6** (define intended use). | None. The governance surface belongs to the team. |
| **Vulnerability tracking against the model-serving stack** | all exercises | **Adopt** | OWASP ML Top 10 and MITRE ATLAS are the published taxonomies. Pin them, read them per release, map our incidents into them. | Low. | **Govern** and **Measure** (incident classification). | The taxonomies stop being maintained (unlikely for OWASP / MITRE). |

Twenty-one rows; thirteen **Adopt**, five **Build**, four
**Adopt-with-wrapper**. The ratio is the point — a shop that is
"Build" more than one-quarter of the rows is paying for a platform
team it does not have.

### 2.4 Tie-break heuristics (what to use when the matrix is close)

When a row is genuinely close, the matrix defers to five
tie-breakers, applied in order. The ordering is the point: cost to
on-call is above cleverness.

1. **Fewer on-call pagers.** The choice that reduces the number of
   components the on-call rota has to understand. "Build" adds a
   pager; "Adopt" adds a vendor-API incident to triage.
2. **Shorter supply chain.** Fewer independent upstream maintainers
   on the path from source checkpoint to running engine. A build
   with one maintainer that we control is less brittle than three
   adopted libraries chained together; but one adopted library is
   cheaper than one built.
3. **Replaceable interfaces.** If the interface is portable (ONNX
   file, QDQ-quantized graph, Triton model repository layout) we
   prefer adopt; the interface protects us from vendor shift. If
   the interface is proprietary (QNN context binary, Core ML
   `.mlpackage`), we accept the lock-in only because we have no
   alternative on that platform.
4. **Governance load.** Rows with heavy Govern 1.1 load (provenance,
   model cards, signed reports) cost more to build and are worth
   building anyway, because the governance owns the audit trail.
5. **Timeline.** If the deadline is next quarter, adopt. A build
   under time pressure produces half-maintained code that will
   survive one release and then rot.

### 2.5 Governance mapping across the matrix

Rather than repeating the governance column in every row, the
matrix maps the most-loaded NIST AI RMF functions and the most
common OWASP ML Top 10 / MITRE ATLAS risks.

| Governance function or risk | Where it lands on the matrix |
|---|---|
| **NIST AI RMF Govern 1.1** — accountability, roles, provenance | Every "Build" row (recipe, Triton layout, parity harness, governance artifacts). Owning the build means owning the audit trail. |
| **NIST AI RMF Map 1.6** — intended use, boundary of applicability | The segmentation distillation wrapper (slice taxonomy), the recipe book (which model families, which budgets). |
| **NIST AI RMF Measure 2.3** — performance under conditions of use | The parity harness, the device-farm rows, DeepStream per-stream latency, Triton tail latency. |
| **NIST AI RMF Manage 4.1** — risk response and rollback | Triton model repository layout (blue-green), recipe-level rollback trigger, the explicit rollback-trigger column itself. |
| **OWASP ML Top 10 ML05 — Supply Chain** | Every "Adopt" row — pin versions, record digests, subscribe to upstream security advisories. |
| **OWASP ML Top 10 ML06 — Model Provenance** | ONNX SHA, compile job ID, engine hash, flatbuffer SHA — the chain from source checkpoint to deployed artifact must be reconstructable. |
| **MITRE ATLAS Supply Chain** | Pinned vendor SDKs (TensorRT, QNN, Core ML, OpenVINO, LiteRT); container digests for Triton; per-target compiled artifacts to prevent silent HTP mismatches. |
| **MITRE ATLAS Model Serialization Attack** | Model-card plus artifact SHA in every `REPORT.md`; signed reports gate the model repository update. |

### 2.6 How rows interact (the dependency closure)

A reader who flips one row has to walk the dependency closure
before signing the ADR. The graph is deliberately shallow:

- **Quantization recipe (build)** depends on **quantization
  algorithms (adopt)**. Flipping the algorithm row toward *build*
  would nearly double the recipe row's headcount.
- **Triton model repository (build)** depends on **Triton server
  (adopt)** and **TensorRT builder (adopt)**. Flipping *any* of
  the three to a managed service (Vertex AI / SageMaker / Azure
  ML) collapses the other two toward the managed version's
  defaults.
- **Cross-runtime parity harness (build)** depends on **ONNX
  (adopt)** and on **the three converters (adopt)**. The harness
  is the *proof* the adopt choices are safe.
- **DeepStream wrapper (adopt-with-wrapper)** depends on **TensorRT
  engines (adopt builder)** and therefore on the **Triton model
  repository (build)** as the source of truth.
- **LiteRT ↔ QNN delegate (adopt-with-wrapper)** depends on **QNN
  SDK (adopt)** and on **Qualcomm AI Hub (adopt)**.
- **Model governance (build)** depends on nothing below it and is
  depended on by everything above.

The implication: the three "build" rows at the top of the graph
(recipe, Triton repository, parity harness, governance) are the
load-bearing commitments. Flipping any of them is a cross-quarter
migration, not a sprint.

### 2.7 Required deliverable format

Submit, in `BUILD_VS_ADOPT.md`:

1. The matrix from §2.3 reproduced verbatim or extended with any
   candidate-specific rows (e.g., if the team ships a Jetson-only
   edge, add a Jetson-specific row).
2. The §2.4 tie-break list as the first thing after the matrix, so
   a reader can tell which heuristic was applied when a close row
   went one way or the other.
3. The §2.5 governance mapping in a short table.
4. One ADR in `adr/ADR-0017-edge-platform-shelf.md` dated and
   signed by the staff-altitude CV engineer, with an explicit
   revisit date (six months out by default).
5. One CSV (`adr/decision-log.csv`) with one row per matrix cell,
   columns `component`, `exercise_anchor`, `choice`, `rationale_snippet`,
   `rollback_trigger`, `revisit_date`.
6. `playbook/rollback-triggers.md` listing the rollback trigger for
   every "Build" and "Adopt-with-wrapper" row (the "Adopt" rows
   inherit their rollback trigger from the vendor advisory
   process — name the vendor and the advisory channel per row).

---

## 3. Implementation

Produce the matrix as follows. The process matters because a matrix
written in the wrong order becomes advocacy for a predetermined
answer.

1. **List the components before the choices.** Open the seven
   upstream exercises and list every tool, library, SDK, service,
   runtime, and artifact they touch. Write the component column in
   §2.3 first and do not fill any other cell yet. This is the only
   way to catch omissions (you will forget the device farm row the
   first time).
2. **Fill the "Exercise anchor" column next.** Every component
   must point back to an exercise under `../exercise-NN-.../SOLUTION.md`.
   A component with no anchor is either not in scope or needs a new
   exercise and is deferred.
3. **Fill the "Rationale" column before the "Choice" column.** This
   is counter-intuitive. Writing the rationale forces you to argue
   from the seven axes in §2.2 before the choice is written down.
   If the rationale fits in a single phrase ("NVIDIA ships it"),
   the choice is adopt. If the rationale needs a paragraph about
   portfolio-specific judgment, the choice is build.
4. **Fill the "Choice" column.** Expect the ratio to come out near
   13 adopt / 5 build / 4 adopt-with-wrapper. A matrix with 15+
   builds has smuggled "wrap-and-enhance" into "build"; look for
   rows that are secretly wrappers and reclassify them.
5. **Fill the "Switching cost" column.** Ask the on-call engineer
   what it would take to replace this row tomorrow. If the answer
   starts with "well, actually, we also have to…" the switching
   cost is high.
6. **Fill the "Rollback trigger" column.** Every row must have an
   explicit trigger — "an upstream deprecates", "a competitor's
   service reaches parity", "a regulation forbids a vendor". A row
   with "we'd revisit if things change" is not a decision; it is
   wishful thinking.
7. **Walk the dependency closure.** Draw the arrows from §2.6.
   If a "Build" row depends on another "Build" row, reconsider
   whether the dependency can be an adopt without losing the
   portfolio advantage.
8. **Have a neighbouring platform peer review the matrix.** The
   peer is explicitly not a CV expert; their job is to stress-test
   the "Build" rows. Every "Build" row they can argue into an
   "Adopt" is a win for next quarter's capacity.
9. **Sign the ADR and set a revisit date.** Decisions without a
   revisit date rot in place. Default to six months; flip early if
   a rollback trigger fires.

---

## 4. Validation steps

1. **Every exercise 01–07 is represented by at least one row.** No
   exercise disappears. If exercise-03's diffusion step distillation
   has no corresponding row, the matrix is incomplete.
2. **Every row has all seven columns filled.** A missing switching-
   cost or rollback-trigger cell is a failed row — the matrix is
   not a decision until every column is explicit.
3. **Build-vs-adopt ratio is sane.** Expect roughly 60% adopt,
   20% adopt-with-wrapper, 20% build. A matrix with more than 50%
   build has missed the point and is proposing a platform team's
   worth of work.
4. **Every "Build" row is defended on the seven §2.2 axes.** A
   "Build" that is defended only on "we want to" fails the axis
   test. Add the axis or flip the row.
5. **Every rollback trigger is specific and falsifiable.** "If
   vendor changes direction" is not falsifiable. "If the QNN SDK
   deprecates `libQnnHtpV79Stub.so` without a drop-in replacement"
   is.
6. **NIST AI RMF, OWASP ML Top 10, and MITRE ATLAS each appear at
   least once in the governance mapping.** The governance column
   is not optional; it is the audit-trail hook.
7. **The ADR names a revisit date.** No revisit date → the matrix
   rots in place. The revisit date defaults to six months and
   shortens if a rollback trigger is near-term.
8. **The decision-log CSV is machine-readable.** The on-call rota
   and the `aicg audit` cycle consume the CSV; a non-parseable file
   fails the completeness check.
9. **The dependency closure (§2.6) has no cycles.** A cycle is a
   sign that one of the rows is really two components collapsed
   together; split it.

---

## 5. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Component coverage** — every exercise represented | ≤ 10 rows | 10–15 rows | 15–20 rows | 20+ rows, every exercise anchored |
| **Choice vocabulary discipline** — only *build / adopt / adopt-with-wrapper* | mixed terms | 1 slip | consistent | consistent + forks explicitly called out as build |
| **Rationale strength** — rows defended on the seven axes | handwaving | 1 axis per row | 2–3 axes per row | 3+ axes per row, portfolio-specific |
| **Switching-cost honesty** — on-call engineer could enumerate the swap | missing | vague | enumerated | enumerated + dependencies named |
| **Rollback triggers** — specific and falsifiable | absent | vague | specific | specific + ties to a named vendor / event |
| **Governance mapping** — NIST AI RMF + OWASP ML Top 10 + MITRE ATLAS | absent | one framework | two frameworks | all three, with per-row load |
| **Dependency closure** — matrix read as a graph | absent | implicit | drawn | drawn + no cycles |
| **ADR hygiene** — dated, signed, revisit date set | absent | dated | dated + signed | dated + signed + revisit date + decision-log CSV |

Automatic failures:

- Any row that is actually a fork recorded as "adopt". A fork is
  **build** with extra steps and must be labelled honestly.
- Any row where the rollback trigger is "we would revisit if
  something changed". Specificity is required.
- Any claim that we "build" something commodity (ONNX Runtime,
  TensorRT builder, Core ML runtime) — the matrix is a credibility
  document, and over-claiming "build" burns credibility fastest.
- Any "Build" row whose rationale is only cost (we can't afford the
  SaaS). Cost is a legitimate reason, but it must be one of three
  or more reasons, not the sole one.

---

## 6. Common mistakes

1. **Hidden forks.** The team has patches sitting on top of
   TensorRT or OpenVINO that never upstreamed. The matrix records
   this as "adopt", but it is really **build** with rebase
   obligations. Call it build; add a row for the maintenance cost.
2. **Wrap-and-enhance mistaken for adopt-with-wrapper.** The
   wrapper adds features that the upstream does not have. Now the
   wrapper is a shadow library; the next engineer does not know
   whether the bug is upstream or in the wrapper. Reclassify as
   **build**.
3. **Build decisions justified only on team pride.** "We want to
   own this" is not a reason. Every build row needs at least three
   of the seven §2.2 axes, and at least one of them has to be
   portfolio-specific.
4. **Adopt decisions without pinned versions.** "We use TensorRT"
   is not adopt — it is adopt-when-it-suits. Record the pinned
   version, the release channel, and the upstream advisory source
   per row.
5. **Missing wrapper on a lock-in path.** Core ML, QNN, and
   TensorRT engine files are vendor-proprietary. If any of them is
   referenced directly from product code (no adapter), the product
   has smuggled vendor lock-in into the application layer. The
   wrapper is the firewall.
6. **"Adopt everything" as a default.** A matrix with zero build
   rows has delegated the governance surface, including the model
   card and the signed report. The team is now accountable for
   decisions it cannot audit. At least the governance rows must
   be build.
7. **No rollback trigger on "Adopt" rows.** The trigger for adopt
   rows is "the vendor advisory channel flags X". Name the channel
   (e.g., NVIDIA Product Security advisories, Apple Developer
   Beta program, OWASP ML Top 10 release notes). Don't leave it
   implicit.
8. **Missing the device-farm row.** Teams routinely omit "device
   farms" because they are not a *library*. They are still a
   decision — running your own farm is a program; adopting Qualcomm
   AI Hub / Firebase Test Lab / TestFlight is a cheque. Record it.
9. **Governance column left for later.** The governance mapping is
   not decoration. Without it, the matrix is a technology inventory,
   not a decision record. Fill it before signing.
10. **Revisit date set to "when we have time".** The ADR's revisit
    date is the forcing function that stops the matrix from rotting.
    Six months is the default; shorter if a rollback trigger is
    near-term.
11. **The matrix is written as advocacy, not analysis.** The
    quickest tell is that all the "Build" rows have long rationales
    and all the "Adopt" rows have one-line rationales. The §2.2
    axes are symmetric; use them on both sides.

---

## 7. References

Official project and standards sources (used as the common
governance and threat-model vocabulary):

- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1,
  January 2023 — <https://www.nist.gov/itl/ai-risk-management-framework>.
  Govern / Map / Measure / Manage used as the governance axes in
  the matrix and in §2.5.
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML05 (Supply Chain) and ML06 (Model Provenance) referenced per
  "Adopt" row.
- MITRE ATLAS — <https://atlas.mitre.org/>. Supply Chain and Model
  Serialization Attack referenced in the governance mapping.

Upstream project documentation (named in the matrix as "adopt"
candidates; link out for the versioned specifics, do not paste
clause numbers from memory):

- NVIDIA TensorRT — <https://developer.nvidia.com/tensorrt>.
- NVIDIA Triton Inference Server — <https://developer.nvidia.com/triton-inference-server>.
- NVIDIA DeepStream SDK — <https://developer.nvidia.com/deepstream-sdk>.
- Intel OpenVINO — <https://docs.openvino.ai/>.
- Intel NNCF — <https://github.com/openvinotoolkit/nncf>.
- Apple Core ML Tools — <https://apple.github.io/coremltools/>.
- Google LiteRT — <https://ai.google.dev/edge/litert>.
- ONNX — <https://onnx.ai/>.
- ONNX Runtime — <https://onnxruntime.ai/>.
- Qualcomm AI Hub — <https://app.aihub.qualcomm.com/docs/>.
- Qualcomm AI Engine Direct (QNN) SDK — <https://developer.qualcomm.com/software/qualcomm-ai-engine-direct-sdk>.
- Hugging Face `diffusers` (LCM reference) — <https://huggingface.co/docs/diffusers>.
- PyTorch quantization — <https://pytorch.org/docs/stable/quantization.html>.

Related in-module exercises (every row in §2.3 anchors to one or
more of these):

- [exercise-01 — INT8/INT4 quantization recipe](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md).
- [exercise-02 — MobileSAM / FastSAM distillation](../exercise-02-mobilesam-fastsam-distillation-walkthrough/SOLUTION.md).
- [exercise-03 — LCM-LoRA diffusion step distillation](../exercise-03-lcm-diffusion-step-distillation-for-mobile/SOLUTION.md).
- [exercise-04 — TensorRT + Triton deploy pipeline](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md).
- [exercise-05 — DeepStream multi-stream analytics](../exercise-05-deepstream-video-analytics-stream/SOLUTION.md).
- [exercise-06 — OpenVINO / Core ML / LiteRT port](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).
- [exercise-07 — Qualcomm AI Hub + Snapdragon](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md).
