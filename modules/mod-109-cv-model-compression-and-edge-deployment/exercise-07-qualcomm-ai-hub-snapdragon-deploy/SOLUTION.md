# Exercise 07 — Qualcomm AI Hub: Snapdragon Deployment

Module: `mod-109-cv-model-compression-and-edge-deployment`
Type: implementation + design exercise (worked Qualcomm AI Hub
submission, device-target choice, runtime integration path, grading
rubric)

---

## 1. Solution overview

The deliverable is a **Snapdragon deployment pipeline for a CV
model**: take the same ONNX / TorchScript source used by
[exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md),
submit it to **Qualcomm AI Hub**, compile it for a specific
Snapdragon target (e.g., Snapdragon 8 Gen 3 or Snapdragon X Elite)
using the Qualcomm AI Engine Direct (**QNN SDK**) runtime, run the
Hub's on-device profiler, and integrate the compiled artifact into
an Android app (or a desktop Snapdragon X Elite app) with the
appropriate QNN delegate.

The exercise is **the shipping path when Android NNAPI / LiteRT GPU
delegates leave Hexagon performance on the table**. For a shallow
CNN (e.g., MobileNet), LiteRT with the XNNPACK CPU delegate or GPU
delegate is enough. For a large detector, a ViT backbone, or the
LCM-LoRA diffusion UNet from
[exercise-03](../exercise-03-lcm-diffusion-step-distillation-for-mobile/SOLUTION.md),
the Hexagon tensor processor (**HTP**) delivers the step change in
latency and power — and the first-party path to the HTP is QNN.

Qualcomm AI Hub is the **compile + profile + benchmark as a service**
front door: upload a model and a target device, get back a compiled
artifact (QNN context binary or LiteRT with QNN delegate),
per-layer profiling, and real on-device latency numbers from the
device farm. The Hub does not host the model at runtime; the
artifact ships inside the Android app or desktop binary.

Output artifacts:

- `tools/submit_to_aihub.py` — the submission + compile + profile
  driver.
- `exports/qnn/` — compiled QNN context binary (or LiteRT + QNN
  delegate flatbuffer).
- `android/` — minimal Android integration (Kotlin + QNN delegate
  or QNN runtime JNI wrapper).
- `REPORT.md` — signed deploy report (compile job ID, target
  device, on-device latency, HTP/CPU op coverage).

---

## 2. Worked implementation

### 2.1 Qualcomm's deploy stack and where AI Hub sits

Qualcomm's on-device ML surface for Snapdragon 8 Gen 2 / 3 and
Snapdragon X Elite has three stacks that engineers conflate:

1. **Qualcomm Neural Processing SDK (SNPE).** The older, standalone
   SDK. Still shipping; new work is moving to QNN.
2. **Qualcomm AI Engine Direct (QNN SDK).** The current-generation
   runtime. Supports HTP, DSP (Hexagon older-gen), GPU (Adreno),
   and CPU as backends under a unified API.
3. **Qualcomm AI Hub.** Qualcomm's web + Python SDK service for
   **compiling, profiling, and benchmarking models against real
   devices** in Qualcomm's device farm. It emits artifacts
   consumed by QNN (or by the LiteRT runtime with the QNN
   delegate).

AI Hub is **not a serving runtime**. The artifact it emits is the
input to the on-device integration; serving still happens on the
phone or on the desktop Snapdragon.

### 2.2 Target device choice

Qualcomm AI Hub supports a growing list of specific Snapdragon
targets; the compile result is specific to the target because HTP
microarchitectures differ across generations. Picking the target
is a product decision:

- **Snapdragon 8 Gen 3 (SM8650).** The 2024 flagship phone target.
  HTP v75; large on-chip tensor scratch; the right target for
  interactive UX on Android flagships.
- **Snapdragon 8 Gen 2 (SM8550).** Older flagship; HTP v73.
  Smaller models fit cleanly; the same compiled artifact does not
  run on v75 and vice versa, so the shipping app needs **one
  artifact per target class**.
- **Snapdragon X Elite / X Plus.** The Windows-on-Arm laptop SKU.
  Different form factor, similar HTP architecture to Gen 3;
  Windows ML and LiteRT desktop paths.
- **Snapdragon 8 Elite (2025).** The newest generation at the time
  of writing; different HTP revision.

The product owner picks the target floor — the lowest Snapdragon
the app will support — and the deployment ships artifacts for each
supported target. HTP-arch-per-SKU mappings and the "loading a
context binary generated for a different HTP arch may give
indeterminate result" compatibility rule are documented in the
Qualcomm AI Runtime (QAIRT) SDK HTP backend reference.

### 2.3 Submission flow

```python
# tools/submit_to_aihub.py — illustrative
import argparse, json, hashlib
from pathlib import Path

import qai_hub as hub
import torch

from onnx2torch import convert as onnx2torch_convert
import onnx


def submit(
    onnx_path: Path,
    device_name: str = "Samsung Galaxy S24",
    example_shape=(1, 3, 640, 640),
    options: str = "--compute_unit all",  # HTP preferred, CPU fallback
):
    # AI Hub's compile_job prefers a TorchScript / exported_program
    # input. We go through the same onnx2torch bridge used in
    # exercise-06 for the same reason: one source of truth.
    torch_model = onnx2torch_convert(onnx.load(str(onnx_path))).eval()
    example = torch.zeros(*example_shape)
    traced = torch.jit.trace(torch_model, example)

    device = hub.Device(device_name)
    compile_job = hub.submit_compile_job(
        model=traced,
        device=device,
        input_specs={"image": example_shape},
        options=options,
    )
    print(f"compile job: {compile_job.job_id}", flush=True)
    compiled_model = compile_job.get_target_model()

    profile_job = hub.submit_profile_job(
        model=compiled_model,
        device=device,
    )
    print(f"profile job: {profile_job.job_id}", flush=True)
    profile = profile_job.download_profile()

    inference_job = hub.submit_inference_job(
        model=compiled_model,
        device=device,
        inputs={"image": [example.numpy()]},
    )
    print(f"inference job: {inference_job.job_id}", flush=True)
    outputs = inference_job.download_output_data()

    out_dir = Path("exports/qnn")
    out_dir.mkdir(parents=True, exist_ok=True)
    compiled_model.download(str(out_dir / "model.bin"))

    manifest = {
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "device": device_name,
        "compile_job_id": compile_job.job_id,
        "profile_job_id": profile_job.job_id,
        "inference_job_id": inference_job.job_id,
        "compiled_sha256": hashlib.sha256((out_dir / "model.bin").read_bytes()).hexdigest(),
        "options": options,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return {"manifest": manifest, "profile": profile, "outputs": outputs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--device", default="Samsung Galaxy S24")
    args = ap.parse_args()
    print(json.dumps(submit(Path(args.onnx), args.device)["manifest"], indent=2))
```

Three operational properties the Hub provides out of the box:

- **Target-specific compile.** The Hub returns an artifact
  compiled for the target device's HTP + runtime version. Attempting
  to run a Gen-3-compiled model on Gen-2 fails to load — this is
  good; it is the compiler telling you the microarchitectures
  diverge enough that you cannot assume portability.
- **Real on-device latency.** `profile_job` runs the compiled
  artifact in the Hub's device farm and returns per-layer latency
  and end-to-end timings. The numbers are the only latency
  signal you should ship in `REPORT.md`; desktop or simulator
  numbers for a Snapdragon workload are not comparable.
- **Reference numerical outputs.** `inference_job` runs on the
  real device and returns outputs. Those outputs are the
  reference for the parity check against the ONNX runtime
  computed on the host (see Validation step 1).

### 2.4 Compile options that matter

- `--compute_unit all` (the default suggested above) lets the
  compiler place layers on HTP, GPU, or CPU. The profile report
  shows the placement; if a critical layer lands on CPU, the
  deployment is paying a 10–100× latency tax on that op.
- `--compute_unit npu` forces HTP placement and fails the compile
  if any op cannot be placed. Useful for the **fail-fast** policy
  — a failed compile is a clear signal the model has an HTP-hostile
  op, which is more useful than a silent CPU fallback.
- `--quantize int8` requests INT8 compile-time quantization using
  AI Hub's calibration step. For models that come in quantized
  via the exercise-01 pipeline (QDQ ONNX) the Hub preserves the
  existing quantization; **do not** stack a second round on top.
- Precision override options let the compiler respect `fallback_fp16`
  hints from exercise-01's recipe. This is the mechanism that keeps
  the segmentation decoder in FP16 end-to-end across runtimes.

### 2.5 Android integration

```kotlin
// android/MainActivity.kt — illustrative
// Two integration paths (pick one):
//
//  A) LiteRT with QNN delegate. The compiled artifact is a .tflite
//     that uses the QNN delegate at runtime. Lightest integration;
//     recommended when the app already has a LiteRT runtime.
//
//  B) QNN SDK directly. The compiled artifact is a QNN context
//     binary (.bin). Better control + lower overhead; requires
//     linking the QNN runtime libraries into the app.
//
// Shown here: path A.

import android.content.Context
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.Delegate
import java.nio.MappedByteBuffer

class SnapdragonDetector(context: Context) {
    private val interpreter: Interpreter

    init {
        val modelBuffer: MappedByteBuffer = loadModelFile(context, "model.tflite")
        val options = Interpreter.Options()
        // Load the QNN delegate. The delegate selects the HTP backend when
        // available, with documented CPU fallback.
        val qnnDelegate: Delegate = QnnDelegate(context)
        options.addDelegate(qnnDelegate)
        options.setNumThreads(1)                 // delegate drives the device; CPU threads do not help
        interpreter = Interpreter(modelBuffer, options)
    }

    fun infer(input: FloatArray, output: Array<FloatArray>) {
        interpreter.run(input, output)
    }
}
```

For path B (native QNN):

```
app/src/main/
  cpp/
    qnn_runner.cpp           # QNN SDK context load + inference
    CMakeLists.txt
  java/MainActivity.java     # JNI calls into qnn_runner
  jniLibs/arm64-v8a/
    libQnnHtp.so             # from QNN SDK; required per target class
    libQnnHtpV79Stub.so
    libQnnHtpV79Skel.so
```

The native path trades integration cost for ~5–15% lower per-call
overhead and explicit control over context persistence across app
backgrounding.

### 2.6 Governance mapping

| Governance requirement | Where satisfied |
|---|---|
| NIST AI RMF **Govern 1.1** — accountability | Compile job ID + profile job ID + compiled artifact SHA in `REPORT.md`; the Hub's job records are auditable |
| NIST AI RMF **Measure 2.3** — performance under conditions of use | On-device latency from AI Hub's device farm, per-layer placement report |
| OWASP ML Top 10 **ML06** — Provenance | ONNX SHA + compile job ID + compiled SHA; the compile toolchain is a Qualcomm cloud service pinned by API version |
| OWASP ML Top 10 **ML05** — Supply Chain | QNN SDK version pinned at app-build time; per-HTP-version `libQnnHtpV*.so` chosen from the pinned SDK release |
| MITRE ATLAS **Supply Chain** | Compile artifact is tied to a specific target device model and HTP revision; a compile for Gen 3 cannot silently run on Gen 2 |

---

## 3. Validation steps

1. **Parity vs ONNX host.** The outputs from `inference_job` on the
   target device must match the ONNX runtime's outputs on the host
   within the FP16 tolerance band defined in
   [exercise-06's parity harness](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).
   A larger gap means the Hub did an INT8 recompute the recipe did
   not ask for.
2. **Placement audit.** The profile report lists per-layer compute
   unit (HTP vs GPU vs CPU). For the shipped artifact, the HTP
   coverage target depends on the model:
   - CNN detector: ≥ 90% of FLOPs on HTP.
   - ViT / foundation backbone: ≥ 75% of FLOPs on HTP (attention
     and layernorm often fall back).
   - Diffusion UNet (LCM-LoRA from exercise-03): ≥ 80% of FLOPs on
     HTP for the shipping latency claim to hold.
   Anything substantially lower means the latency claim is wrong.
3. **Target match.** The compiled artifact's target device matches
   the deployment floor. Attempting to load a Gen-3 artifact on a
   Gen-2 device must **fail at runtime**, not degrade silently.
4. **Thermal and power.** Record end-to-end latency across a
   5-minute inference loop on a warm device. HTP latency can
   double under thermal throttling; the shipping latency claim
   has to be made at steady-state, not cold.
5. **App-level cold start.** Measure time-from-tap to first
   inference response. Context creation on first run is 300 ms – 2 s
   on QNN. The UX needs a loading state; the number lives in
   `REPORT.md`.
6. **Hub job reproducibility.** Re-submit the same ONNX with the
   same options and confirm the compile job returns a byte-identical
   artifact or a documented noise envelope. Non-reproducible compiles
   are a provenance risk; file the ticket.
7. **Delegate fallback test.** Replace the QNN delegate with the
   LiteRT CPU default and rerun the device parity test. The CPU
   fallback must still produce correct results — if the app ever
   runs on a non-Snapdragon device it will hit this path.

---

## 4. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Stack understanding** — AI Hub vs QNN vs SNPE, picked path | conflated | one named | two separated | three stacks separated and picked path defended |
| **Target device choice** — floor defined, HTP revision recorded | not picked | device named | device + HTP class | floor + HTP revision + multi-target artifact policy |
| **Submission driver** — compile + profile + inference jobs | missing | compile only | compile + profile | compile + profile + inference + manifest |
| **Placement audit** — HTP vs CPU coverage reported | not reported | listed | targets per model class | targets + ≥90% / ≥75% / ≥80% thresholds + failing-op list |
| **App integration** — LiteRT+QNN delegate or native QNN path | pseudocode only | one path | one path + fallback | both paths discussed, pick defended |
| **Thermal / steady-state** — latency at steady state, not cold | cold number | steady listed | steady measured | steady + cold-start + 5-min loop |
| **Governance + provenance** — SDK version, job IDs, SHAs | none | one | SHA + job ID | SHA + job IDs + SDK version + HTP revision |
| **Validation drills** — parity, placement, fallback, reproducibility | none | parity only | parity + placement | all four drills with pass criteria |

Automatic failures:

- The Gen-3-compiled artifact silently runs on Gen-2 because the
  app caught the load error and fell back to CPU without
  surfacing the degraded latency.
- Shipping latency claim made from desktop or emulator numbers.
- The compile is redone for every target device inside the shipping
  app at first-run — leaking IP and consuming battery.

---

## 5. Common mistakes

1. **Treating AI Hub as a runtime.** It is a compile + profile
   service. The shipping artifact runs on the device via QNN or
   LiteRT with the QNN delegate; the Hub is not in the serving
   path.
2. **One compiled artifact for all Snapdragon devices.** HTP
   microarchitectures across generations are not binary-compatible.
   Ship an artifact per supported target class and route at app
   startup.
3. **Silent CPU fallback masking a bad compile.** The delegate
   dutifully runs the model on the CPU with a 50× latency penalty
   and the app "works". Set the delegate to error-fail on HTP
   unavailability for the debug build and audit the production
   fallback policy.
4. **`fallback_fp16` hints from exercise-01 discarded.** The Hub
   will happily place a quant-sensitive segmentation decoder on
   HTP in INT8 and metrics drop silently. Pass the recipe's
   precision overrides into the compile options.
5. **Cold-start latency reported as the shipping number.**
   The first inference pays a context-creation tax. The latency
   claim should be made at steady state and the cold-start
   number explicitly reported next to it.
6. **No thermal test.** Shipping a UX that targets 30 ms at 25 °C
   ambient; at 35 °C the device throttles and latency doubles.
   The 5-minute warm loop test exposes this.
7. **AI Hub job logs not retained.** The Hub's compile and profile
   jobs are durable records; the app's `REPORT.md` should link to
   the job IDs so a later audit can replay the measurement.
8. **Delegate linked at runtime without version pinning.** The QNN
   libraries ship inside the app; linking against the "system" QNN
   library leaves the app subject to vendor OTA changes. Bundle
   the pinned `libQnnHtp*.so` with the app.
9. **Snapdragon X Elite deployment reusing the phone pipeline
   verbatim.** The X Elite is a Windows target; the delegate
   story on desktop is different (Windows ML / DirectML share
   consideration). Treat it as a distinct target, not a
   sub-class of the phone deployment.

---

## 6. References

Official project documentation:

- Qualcomm AI Hub documentation.
  <https://app.aihub.qualcomm.com/docs/>.
- Qualcomm AI Hub Python SDK (`qai_hub`).
  <https://pypi.org/project/qai-hub/>.
- Qualcomm AI Hub Models reference examples.
  <https://github.com/quic/ai-hub-models>.
- Qualcomm AI Engine Direct (QNN) SDK documentation.
  <https://developer.qualcomm.com/software/qualcomm-ai-engine-direct-sdk>.
- Qualcomm Neural Processing SDK (SNPE) documentation (legacy
  comparison).
  <https://developer.qualcomm.com/software/qualcomm-neural-processing-sdk>.
- Google LiteRT documentation (QNN delegate integration path).
  <https://ai.google.dev/edge/litert>.

Governance:

- NIST AI RMF 1.0. Govern 1.1, Measure 2.3.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP ML Top 10 — ML05, ML06.
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Related in-module exercises:

- Quantization recipe producing the ONNX source:
  [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md).
- Multi-runtime port (OpenVINO / Core ML / LiteRT without QNN):
  [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).
- Build-vs-adopt decision matrix:
  [exercise-08](../exercise-08-edge-deploy-build-vs-adopt-matrix/SOLUTION.md).
