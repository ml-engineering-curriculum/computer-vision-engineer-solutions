# Exercise 06 — Cross-Platform Port: One Model to OpenVINO, Core ML, and LiteRT

Module: `mod-109-cv-model-compression-and-edge-deployment`
Type: implementation + design exercise (worked port of a single CV
model to three runtimes, numerical parity harness, grading rubric)

---

## 1. Solution overview

The deliverable is a **three-runtime port**: take one quantized CV
model from exercise-01 (the running example is the student
detector/segmentation encoder from
[exercise-02](../exercise-02-mobilesam-fastsam-distillation-walkthrough/SOLUTION.md)
plus the SAM decoder, but the recipe is generic) and ship it on:

1. **Intel OpenVINO** — Linux / Windows x86 desktops and Intel edge
   devices (NUC, Atom, iGPU / dGPU, NPU on Core Ultra).
2. **Apple Core ML** — iPhone / iPad / Mac Neural Engine and GPU.
3. **Google LiteRT** (formerly TensorFlow Lite) — Android GPU /
   NNAPI / Hexagon delegates, plus the on-device web runtime via
   `tflite_runtime` / LiteRT Web.

The engineering substance is **not** "how do you run `openvino.convert`
on an ONNX file" — that is one line. It is **the numerical-parity
and provenance contract across three runtimes** that often disagree
by 0.5–3 percentage points on a task metric depending on how each
runtime handles operator fusion, activation quantization, and padding.
Without a parity harness, "the Android version has lower mIoU" becomes
a six-week debug.

The ONNX exported by exercise-01 is the single source of truth;
every runtime converts from the same ONNX. Any divergence is traced
to *one* converter's behaviour, not to shape drift between three
upstream pipelines.

Output artifacts:

- `exports/openvino/` — `.xml` + `.bin` IR files.
- `exports/coreml/model.mlpackage` — Core ML package.
- `exports/litert/model.tflite` — LiteRT model.
- `tools/port_all.py` — single entry point that reads the ONNX and
  writes all three artifacts.
- `tools/parity_check.py` — numerical-parity harness; the acceptance
  gate.
- `REPORT.md` — signed report (ONNX hash → three runtime hashes,
  parity numbers, per-runtime latency on the actual device).

---

## 2. Worked implementation

### 2.1 Why ONNX is the pivot

ONNX is the lingua franca of the mobile-CV world. Each target
runtime has a first-party converter from ONNX:

- OpenVINO: `openvino.convert_model(onnx_path)`. Reads ONNX
  directly; emits the OpenVINO IR (XML + BIN).
- Core ML: `coremltools.converters.onnx.convert` (deprecated in
  recent coremltools) → the current path is **PyTorch → Core ML
  directly via `coremltools.convert`** or **ONNX → Core ML via an
  intermediate step**. For a model that exists only as ONNX, use
  `python_coreml_stable_diffusion` / `exported_program`
  conversion, or round-trip ONNX → PyTorch → Core ML.
- LiteRT: `onnx2tf` or the first-party **AI Edge Torch** converter
  from PyTorch; AI Edge Torch is Google's recommended path for new
  work and supports the full LiteRT delegate set.

If the ONNX contains ops not supported by every runtime (e.g., a
custom plugin), the port fails before it starts. This is a
deliberate forcing function — model authors have to restrict the
operator set to the shared vocabulary of the three runtimes.

### 2.2 Shared export rules

Four rules must hold in the ONNX before conversion:

1. **Static shapes where possible.** Dynamic batch is fine; dynamic
   spatial dimensions trip at least one of the three runtimes
   (Core ML flexible shapes work but cost real latency on ANE).
   Fix spatial resolution at export.
2. **No custom ops.** If the model uses a custom CUDA kernel, there
   is no cross-platform story for it. Either rewrite the op in the
   standard ONNX vocabulary or accept that this model is
   NVIDIA-only (which is the output of this exercise's decision
   matrix — see also
   [exercise-08](../exercise-08-edge-deploy-build-vs-adopt-matrix/SOLUTION.md)).
3. **QDQ for quantized paths.** The INT8 recipe from exercise-01
   must produce QDQ-style ONNX. OpenVINO's NNCF and LiteRT's
   int8 integer-quantized flatbuffer both consume QDQ cleanly.
   For Core ML the preferred path is the **Core ML
   palettization / weight-compression** APIs — applied after the
   conversion, not read from the ONNX QDQ nodes directly.
4. **Normalization inside or outside the graph — pick one and
   commit.** If pre-processing (mean/std subtraction) is inside
   the graph, it is portable but wastes compute on fast runtimes
   that could fuse it into an earlier layer. If it is outside,
   every runtime consumer has to replicate it correctly or the
   model is silently broken. **Inside** is the right default for
   portability; document it.

### 2.3 Driver script

```python
# tools/port_all.py — illustrative
import argparse, hashlib, json, time
from pathlib import Path

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_openvino(onnx_path: Path, out_dir: Path) -> dict:
    import openvino as ov
    model = ov.convert_model(str(onnx_path))
    ov.save_model(model, str(out_dir / "model.xml"), compress_to_fp16=True)
    return {
        "xml_sha256": sha(out_dir / "model.xml"),
        "bin_sha256": sha(out_dir / "model.bin"),
        "openvino_version": ov.__version__,
    }


def to_coreml(onnx_path: Path, out_dir: Path) -> dict:
    """
    Current best-practice path is PyTorch -> Core ML. For an ONNX-only
    source model we round-trip through a torch tracer:

      import onnx
      from onnx2torch import convert as onnx2torch_convert
      torch_model = onnx2torch_convert(onnx.load(onnx_path))

    then run coremltools against the TorchScript / exported_program.
    """
    import coremltools as ct
    import torch
    from onnx2torch import convert as onnx2torch_convert
    import onnx

    torch_model = onnx2torch_convert(onnx.load(str(onnx_path))).eval()
    example = torch.zeros(1, 3, 640, 640)                 # from recipe
    traced = torch.jit.trace(torch_model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.ImageType(name="image", shape=example.shape, scale=1 / 255.0)],
        compute_units=ct.ComputeUnit.ALL,                 # ANE + GPU + CPU
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
    )
    # Optional weight compression (palettization / linear quant) post-convert.
    mlmodel = ct.compression_utils.palettize_weights(mlmodel, nbits=8)
    out = out_dir / "model.mlpackage"
    mlmodel.save(str(out))
    return {
        "mlpackage_sha256": sha_dir(out),                 # recursive hash of package
        "coremltools_version": ct.__version__,
    }


def to_litert(onnx_path: Path, out_dir: Path) -> dict:
    """
    Reference path for new work: AI Edge Torch (PyTorch -> LiteRT).
    For ONNX-only source, go through the same onnx2torch bridge then
    hand the exported program to ai_edge_torch.convert.
    """
    import ai_edge_torch
    import torch
    from onnx2torch import convert as onnx2torch_convert
    import onnx

    torch_model = onnx2torch_convert(onnx.load(str(onnx_path))).eval()
    example = (torch.zeros(1, 3, 640, 640),)
    edge_model = ai_edge_torch.convert(torch_model, example)
    out = out_dir / "model.tflite"
    edge_model.export(str(out))
    return {
        "tflite_sha256": sha(out),
        "ai_edge_torch_version": ai_edge_torch.__version__,
    }


def port_all(onnx_path: Path, out_root: Path) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "onnx": str(onnx_path),
        "onnx_sha256": sha(onnx_path),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "exports": {},
    }
    for name, fn in (("openvino", to_openvino), ("coreml", to_coreml), ("litert", to_litert)):
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        manifest["exports"][name] = fn(onnx_path, d)
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(json.dumps(port_all(Path(args.onnx), Path(args.out)), indent=2))
```

Pin the converter versions in a `requirements.txt` next to the
driver. The manifest records the versions actually used; the parity
numbers in step 2.4 are only comparable when the converter versions
match.

### 2.4 Parity harness

The port is complete when all three runtimes agree with the ONNX
reference on both numerical outputs and the task metric. The harness
drives the three runtimes against a shared validation jsonl and
produces a diff.

```python
# tools/parity_check.py — illustrative
from pathlib import Path
import json
import numpy as np

from runners import OnnxRunner, OpenVinoRunner, CoreMLRunner, LiteRTRunner
from metrics import task_metric


TOLERANCES = {
    "cosine_similarity": 0.9995,   # per-image embedding cosine
    "max_abs_diff_fp16": 0.05,     # on normalised outputs
    "metric_gap_absolute": 0.2,    # ≤ 0.2 metric points vs ONNX reference
}


def parity(onnx_path: Path, exports_dir: Path, val_jsonl: Path) -> dict:
    ref = OnnxRunner(onnx_path)
    runtimes = {
        "openvino": OpenVinoRunner(exports_dir / "openvino" / "model.xml"),
        "coreml": CoreMLRunner(exports_dir / "coreml" / "model.mlpackage"),
        "litert": LiteRTRunner(exports_dir / "litert" / "model.tflite"),
    }

    val = [json.loads(l) for l in val_jsonl.read_text().splitlines()]
    report = {"per_runtime": {}}
    for name, rt in runtimes.items():
        diffs = []
        for item in val[:512]:
            x = load_input(item)
            y_ref = ref.infer(x)
            y_rt = rt.infer(x)
            diffs.append({
                "cos": cosine(y_ref, y_rt),
                "max_abs": np.max(np.abs(y_ref - y_rt)),
            })
        ref_metric = task_metric(ref, val)
        rt_metric = task_metric(rt, val)
        report["per_runtime"][name] = {
            "mean_cosine": float(np.mean([d["cos"] for d in diffs])),
            "p99_max_abs": float(np.quantile([d["max_abs"] for d in diffs], 0.99)),
            "metric_value": rt_metric,
            "metric_gap": rt_metric - ref_metric,
            "pass": (
                np.mean([d["cos"] for d in diffs]) >= TOLERANCES["cosine_similarity"]
                and np.quantile([d["max_abs"] for d in diffs], 0.99) <= TOLERANCES["max_abs_diff_fp16"]
                and abs(rt_metric - ref_metric) <= TOLERANCES["metric_gap_absolute"]
            ),
        }
    report["pass"] = all(v["pass"] for v in report["per_runtime"].values())
    return report
```

Three tolerance lines are deliberate:

- **Cosine similarity ≥ 0.9995** is strict enough to catch
  operator-fusion drift (e.g., a Core ML softmax picking a different
  epsilon) while loose enough to allow legitimate FP16 differences.
- **p99 max-abs ≤ 0.05** on normalised outputs catches a single
  outlier channel that a single-metric cosine would hide.
- **Task-metric gap ≤ 0.2** is the business gate — the one the
  product owner actually cares about. Everything else is debugging
  signal.

If parity fails on one runtime, the typical fixes (in order):

1. Re-run the conversion at FP32; often the runtime is deciding to
   internally convert to FP16 and the loss is there, not in the
   model.
2. Disable aggressive operator fusion flags in the converter.
3. Pin problematic layers (e.g., layer norm epsilon handling,
   attention softmax precision) to FP32 in the converter's
   compute-precision overrides.
4. Accept the gap but record it: some ANE paths give up 0.1–0.3
   mAP for a real latency win, and that trade is explicit, not
   silent.

### 2.5 Per-runtime notes

**OpenVINO.**

- First-class: `ov.convert_model` → `ov.save_model(..., compress_to_fp16=True)` is the shipping default on Intel CPUs and iGPUs; `INT8` goes through NNCF against the same ONNX.
- NPU on Core Ultra: use the `NPU` device via the OpenVINO runtime; not all ops are supported, so some models fall back to CPU and lose the latency win.
- **Where it bites:** OpenVINO's model-caching by host-GPU-UUID means the compiled model is not portable across workstations without warm-up. This is operational, not correctness — document it in `REPORT.md`.

**Core ML.**

- The ANE is narrow but fast; it supports a specific set of operator shapes. Networks that go through dynamic reshapes, non-standard activations, or very small conv shapes fall back to GPU or CPU and the "ANE deployed" latency claim becomes false.
- Use the **Core ML Tools performance report** (`coremltools.models.utils.compute_report`) to see per-layer compute-unit placement. If a layer falls off ANE, the `REPORT.md` must say so — this is the single most-often-glossed detail in iOS ML deployments.
- `mlprogram` is the only format worth shipping for new work; the older `.mlmodel` protobuf is maintained but not recommended for new models.

**LiteRT.**

- The model file is the same for CPU, GPU delegate, and NNAPI; the choice is at runtime. XNNPACK is the sane CPU default.
- Hexagon delegate for Qualcomm devices is the mobile NPU path; QNN is the newer, Qualcomm-first alternative covered in
  [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md).
- **AI Edge Torch** is the recommended converter path for new work (the older `onnx2tf` + `tf.lite.TFLiteConverter` chain still works but is deprecated in favour of a direct PyTorch path).

### 2.6 Governance mapping

| Governance requirement | Where satisfied |
|---|---|
| NIST AI RMF **Govern 1.1** — accountability | Single ONNX source is hashed; the three runtime artifacts carry derived hashes; `REPORT.md` is the provenance chain |
| NIST AI RMF **Measure 2.3** — performance under conditions of use | Parity harness + per-device latency; the artifact is not shipping until the harness passes |
| OWASP ML Top 10 **ML06** — Model and Data Provenance | Every runtime artifact pins back to a single ONNX SHA + converter version |
| OWASP ML Top 10 **ML05** — Supply Chain | Converter toolchain pinned in `requirements.txt`; CI rebuilds in a known container |
| MITRE ATLAS **Supply Chain** | Shipped artifacts carry the converter version used; a subsequent consumer can audit whether an artifact predates a known-bad converter release |

---

## 3. Validation steps

1. **Static-shape audit.** The exported ONNX has no dynamic spatial
   dimensions. If it does, at least one of the three runtimes will
   pay a measurable latency cost; measure and record, or re-export
   with fixed shape.
2. **Op-coverage pre-check.** Run the converter's op-coverage tool
   against the ONNX before conversion
   (`openvino.frontend.onnx` validator, `coremltools.utils.compute_report`
   on a dry-run conversion, LiteRT converter with `--experimental-check`).
   A missing op discovered at parity time has already cost two
   debugging days; a dry-run catches it at build time.
3. **Parity gate.** `tools/parity_check.py` must return `pass: true`
   on all three runtimes before any mobile app bundles the artifact.
4. **ANE placement check.** For the Core ML artifact,
   `compute_report()` must show the expected layers on ANE. If
   50% of the compute is on CPU, the "ANE deployed" latency claim is
   false; record which layers fell off.
5. **Device latency.** Each runtime's artifact is measured on the
   actual target device (Intel NUC for OpenVINO, iPhone for Core ML,
   Pixel for LiteRT). Measurement harness is in each runtime's
   SDK — do not use desktop simulator numbers for the mobile
   budgets.
6. **Reconversion stability.** Running the driver twice from the
   same ONNX + pinned converter versions must produce artifacts
   whose parity numbers match within noise. A systematic drift
   is a converter non-determinism bug; file it upstream.
7. **Portfolio sanity.** Run the whole pipeline (ONNX + three
   ports + three parity passes) on every portfolio model. If one
   model fails on one runtime, that model is single-platform;
   record the decision in
   [exercise-08's matrix](../exercise-08-edge-deploy-build-vs-adopt-matrix/SOLUTION.md).

---

## 4. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Single source of truth** — ONNX is the pivot | separate exports | ONNX for two | ONNX for three | ONNX + hashed + pinned converter versions |
| **Shared export rules** — static shape, op coverage, QDQ, normalisation | not stated | one rule | three rules | four rules + rationale + enforced in CI |
| **Parity harness** — cosine + max-abs + task metric | missing | one check | two checks | three checks with defended tolerances |
| **ANE / NPU placement** — explicitly reported, not implied | not addressed | listed | measured | measured + reported with layers that fell off |
| **Converter versioning / provenance** — pinned, recorded | ad-hoc versions | one pinned | all pinned | all pinned + CI rebuild check |
| **Per-device latency** — on the actual target hardware | desktop numbers | simulator | one device | all three target devices |
| **Failure mode handling** — what to do when a runtime fails parity | not addressed | mentioned | ladder | ladder + acceptance + documented trade-offs |
| **Governance** — standards mapped to artifacts | not addressed | one standard | two standards | NIST AI RMF, OWASP ML Top 10, MITRE ATLAS |

Automatic failures:

- Three separate upstream exports (not one ONNX source of truth).
  Guarantees future drift across runtimes.
- Parity numbers reported without specifying the validation subset
  or the tolerances.
- A mobile artifact shipped where `ComputeReport` shows < 50% of
  ANE-eligible layers on ANE, without an explicit explanation.

---

## 5. Common mistakes

1. **Dynamic spatial dims kept in the ONNX "for flexibility".**
   The three runtimes behave differently under dynamic shapes —
   Core ML will accept it but the ANE path is disabled; LiteRT's
   GPU delegate will fall back to CPU. Pick a resolution and
   re-export for others.
2. **Three parallel upstream pipelines, one per runtime.** The
   model drifts across runtimes within three releases; the parity
   gate is now unactionable.
3. **Parity measured only via cosine similarity.** Misses a single
   catastrophic channel. The three-tolerance recipe (cosine,
   max-abs, task metric) is the minimum.
4. **ANE placement reported as "most layers run on ANE".** This
   phrasing is always wrong in practice. Report the exact
   fraction from `ComputeReport` and the names of layers that
   fell off; those are the targets for a next iteration.
5. **INT8 OpenVINO artifact produced by a different calibration
   than the INT8 ONNX from exercise-01.** Breaks the provenance
   chain and makes quantization-accuracy regressions impossible
   to diff between runtimes.
6. **`compute_units=ct.ComputeUnit.CPU_AND_GPU`** or similar left
   over from a debug run. Core ML will cheerfully skip ANE and
   nobody notices because the mAP on test is unchanged — only the
   latency has regressed.
7. **Shipping a LiteRT model and relying on NNAPI across all
   Android devices.** NNAPI is deprecated and the delegate story
   is fragmented by vendor. Measure per-device delegate behaviour
   and prefer GPU delegate or the LiteRT XNNPACK CPU path as the
   portable default.
8. **Letterboxing in the client app but not in the model.** If the
   app on iOS letterboxes and the app on Android stretches, the
   two platforms are consuming different images and the reported
   metric gap is a UX bug, not a model bug.
9. **Not recording converter versions.** The parity tolerances are
   meaningless the moment a converter patch releases; the report
   needs the version numbers to be reproducible six months later.
10. **Treating the three runtimes as commodity.** They are not —
    OpenVINO is best on Intel CPUs/NPUs, Core ML is best on Apple
    silicon, LiteRT is best on Android. Shipping the "wrong"
    runtime on the "wrong" platform gives up 2–10× latency for no
    reason.

---

## 6. References

Official project documentation:

- Intel OpenVINO documentation. <https://docs.openvino.ai/>.
- OpenVINO `convert_model` API.
  <https://docs.openvino.ai/2024/openvino-workflow/model-preparation/convert-model-pytorch.html>.
- OpenVINO NNCF (Neural Network Compression Framework).
  <https://github.com/openvinotoolkit/nncf>.
- Apple Core ML Tools documentation.
  <https://apple.github.io/coremltools/docs-guides/>.
- Core ML `mlprogram` format reference.
  <https://apple.github.io/coremltools/mlmodel/Format/MIL.html>.
- Google LiteRT (formerly TensorFlow Lite) documentation.
  <https://ai.google.dev/edge/litert>.
- Google AI Edge Torch (PyTorch → LiteRT) documentation.
  <https://github.com/google-ai-edge/ai-edge-torch>.
- ONNX specification and operator reference.
  <https://onnx.ai/onnx/>.
- `onnx2torch` reference (ONNX → PyTorch bridge for round-tripping).
  <https://github.com/ENOT-AutoDL/onnx2torch>.

Governance:

- NIST AI RMF 1.0. Govern 1.1, Measure 2.3.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP ML Top 10 — ML05, ML06.
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Related in-module exercises:

- Source ONNX comes from:
  [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md)
  (quantized) or
  [exercise-02](../exercise-02-mobilesam-fastsam-distillation-walkthrough/SOLUTION.md)
  (distilled student).
- Qualcomm-specific path:
  [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md).
- Build-vs-adopt decision for runtimes:
  [exercise-08](../exercise-08-edge-deploy-build-vs-adopt-matrix/SOLUTION.md).
