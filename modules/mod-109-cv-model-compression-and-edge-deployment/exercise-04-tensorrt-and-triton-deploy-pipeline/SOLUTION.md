# Exercise 04 — TensorRT + Triton Deploy Pipeline

Module: `mod-109-cv-model-compression-and-edge-deployment`
Type: implementation + design exercise (end-to-end ONNX → TensorRT →
Triton pipeline, model-repository layout, performance validation,
grading rubric)

---

## 1. Solution overview

The deliverable is the **ONNX → TensorRT engine → Triton model
repository → served HTTP/gRPC endpoint** pipeline that every GPU
server-side CV deployment in this portfolio runs on. The goal is not
"get a model running under Triton"; it is **make the pipeline
reproducible, auditable, and safe to roll back**, so that the
compression recipes from
[exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md)
and the distilled students from
[exercise-02](../exercise-02-mobilesam-fastsam-distillation-walkthrough/SOLUTION.md)
and
[exercise-03](../exercise-03-lcm-diffusion-step-distillation-for-mobile/SOLUTION.md)
reach production without the pipeline becoming the limiting factor on
quality or latency.

The reference pattern:

1. **Compress / export** → a quantized ONNX (ships with the signed
   evaluation report from exercise-01).
2. **Build engine** → `trtexec` or the TensorRT Python API, pinned
   TRT version, pinned builder flags, deterministic rebuild from CI.
3. **Compose model repository** → Triton's standard `model_repository/`
   with explicit `config.pbtxt`; optional ensemble / BLS for pre- and
   post-processing.
4. **Serve** → Triton with gRPC + HTTP endpoints, metrics exporter
   to Prometheus, and the request / response schemas validated at
   the gateway.
5. **Roll out** → blue-green with the engine hash in the model
   repository path so the previous version stays warm for rollback.

The multi-stream video pipeline in
[exercise-05](../exercise-05-deepstream-video-analytics-stream/SOLUTION.md)
consumes the *same* engine files; the model repository in this
exercise is the source of truth.

Output artifacts:

- `tools/build_engine.py` — `.onnx` + recipe YAML → `.plan`.
- `model_repository/` — committed Triton model repo layout.
- `ensemble/preprocess_postprocess.py` — Python backend code.
- `tools/validate_engine.py` — accuracy + latency validation harness.
- `deploy/docker-compose.yml` — a reproducible local server stack.
- `deploy/triton.service` — a hardened systemd / k8s pod template.
- `REPORT.md` — signed deploy report (engine hash, Triton version,
  benchmark numbers).

---

## 2. Worked implementation

### 2.1 Engine build — defaults and rationale

`trtexec` is the quick path for ad-hoc builds; the Python API is the
auditable path for CI, because every builder flag is recorded in code
rather than scattered across a shell command. The reference build
script:

```python
# tools/build_engine.py — illustrative
import argparse, hashlib, json, time
from pathlib import Path

import tensorrt as trt

LOG = trt.Logger(trt.Logger.WARNING)


def build(
    onnx_path: Path,
    engine_path: Path,
    *,
    fp16: bool = True,
    int8: bool = False,
    calib_cache: Path | None = None,
    workspace_mib: int = 4096,
    min_opt_max_shapes: dict | None = None,
    max_aux_streams: int = 0,
) -> dict:
    builder = trt.Builder(LOG)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, LOG)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = "\n".join(parser.get_error(i).desc() for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parse failed:\n{errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib << 20)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if int8:
        config.set_flag(trt.BuilderFlag.INT8)
        if calib_cache is None:
            raise ValueError("INT8 requires a pre-computed calibration cache.")
        # Expect an EntropyCalibrator2 cache file emitted by the quantize
        # pipeline from exercise-01; the engine build cannot regenerate it
        # safely without the original calibration imagery.
        config.int8_calibrator = CachedCalibrator(calib_cache)
    if max_aux_streams:
        config.max_aux_streams = max_aux_streams

    # Dynamic shapes — required for any batch-flexible serving.
    if min_opt_max_shapes:
        profile = builder.create_optimization_profile()
        for name, (mn, op, mx) in min_opt_max_shapes.items():
            profile.set_shape(name, mn, op, mx)
        config.add_optimization_profile(profile)

    # Determinism knobs for CI rebuilds.
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    config.builder_optimization_level = 3
    # tactic_sources: keep cublas/cudnn out so the chosen kernels are
    # the pure-TRT kernels; reduces rebuild drift across TRT patch
    # releases.
    config.set_tactic_sources(0)

    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT engine build returned None.")
    engine_path.write_bytes(engine)

    return {
        "engine": str(engine_path),
        "engine_sha256": hashlib.sha256(engine).hexdigest(),
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
        "trt_version": trt.__version__,
        "fp16": fp16,
        "int8": int8,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib-cache")
    args = ap.parse_args()
    out = build(
        Path(args.onnx), Path(args.out),
        fp16=args.fp16, int8=args.int8,
        calib_cache=Path(args.calib_cache) if args.calib_cache else None,
    )
    print(json.dumps(out, indent=2))
```

**Why these flags matter:**

- `EXPLICIT_BATCH` — the only mode TRT supports for new models;
  implicit batch is deprecated.
- `FP16` — safe on every CV workload; the first-class speedup on
  Ampere / Ada / Hopper tensor cores.
- `INT8` requires a calibration cache. The cache is produced by the
  quantize pipeline in exercise-01 — it is *not regenerated here*,
  because that would hide a calibration-data change inside an
  engine-build step and break provenance.
- `PREFER_PRECISION_CONSTRAINTS` keeps the engine honest about
  precision overrides (e.g., the segmentation decoder forced to FP16
  in exercise-01's recipe).
- `max_aux_streams=0` by default; raising it increases throughput on
  concurrent small batches but makes the engine non-deterministic
  across replicas — only raise with explicit SLO benefit.
- A single optimization profile with explicit
  `(min, opt, max)` shapes is the production default. Multiple
  profiles are only useful if the workload has two bi-modal batch
  sizes (e.g., preview + batch).

### 2.2 Model repository layout

Triton reads a directory tree. The committed layout:

```
model_repository/
├── yolo_det/
│   ├── config.pbtxt
│   ├── 1/
│   │   └── model.plan              # the TRT engine
│   └── labels.txt                  # class names
├── yolo_det_preprocess/
│   ├── config.pbtxt
│   └── 1/
│       └── model.py                # Python backend
├── yolo_det_postprocess/
│   ├── config.pbtxt
│   └── 1/
│       └── model.py
└── yolo_det_ensemble/
    ├── config.pbtxt                # ensemble scheduler wires the three
    └── 1/                          # empty; ensemble has no artifact
```

Each model has an integer version subdirectory. The policy is
**always ship a new version directory, never overwrite `1/`**. The
engine's SHA256 lives in a sidecar `model.plan.sha256` so the
pipeline can refuse to load a mutated engine at startup.

A representative `config.pbtxt` for the engine:

```protobuf
# model_repository/yolo_det/config.pbtxt
name: "yolo_det"
platform: "tensorrt_plan"
max_batch_size: 8

input [
  {
    name: "images"
    data_type: TYPE_FP16
    dims: [ 3, 640, 640 ]
  }
]
output [
  {
    name: "boxes"
    data_type: TYPE_FP16
    dims: [ -1, 4 ]
  },
  {
    name: "scores"
    data_type: TYPE_FP16
    dims: [ -1 ]
  },
  {
    name: "class_ids"
    data_type: TYPE_INT32
    dims: [ -1 ]
  }
]

instance_group [
  { count: 2 kind: KIND_GPU gpus: [ 0 ] }
]

dynamic_batching {
  preferred_batch_size: [ 4, 8 ]
  max_queue_delay_microseconds: 2000
}

version_policy { latest { num_versions: 2 } }

model_warmup [
  {
    name: "warmup"
    batch_size: 1
    inputs [
      {
        key: "images"
        value: {
          data_type: TYPE_FP16
          dims: [ 3, 640, 640 ]
          zero_data: true
        }
      }
    ]
  }
]
```

- `dynamic_batching` is the single most-impactful knob: 2 ms of
  queueing nearly doubles throughput at small-batch latency SLOs.
  Over-tuning (e.g., 10 ms) ruins tail latency; measure at 1–3 ms and
  stop.
- `instance_group count: 2` runs two engine instances on the same GPU
  to overlap host preprocessing with on-device inference.
- `version_policy latest num_versions: 2` keeps version N-1 loaded and
  warm, so blue-green rollback is a config change, not a cold load.
- `model_warmup` eliminates the first-request latency spike.

The ensemble wiring:

```protobuf
# model_repository/yolo_det_ensemble/config.pbtxt
name: "yolo_det_ensemble"
platform: "ensemble"
max_batch_size: 8
input [
  { name: "raw_image_bytes" data_type: TYPE_STRING dims: [ 1 ] }
]
output [
  { name: "detections" data_type: TYPE_STRING dims: [ 1 ] }
]
ensemble_scheduling {
  step [
    {
      model_name: "yolo_det_preprocess"
      model_version: -1
      input_map { key: "raw_image_bytes" value: "raw_image_bytes" }
      output_map { key: "images" value: "preprocessed" }
    },
    {
      model_name: "yolo_det"
      model_version: -1
      input_map { key: "images" value: "preprocessed" }
      output_map { key: "boxes" value: "boxes" }
      output_map { key: "scores" value: "scores" }
      output_map { key: "class_ids" value: "class_ids" }
    },
    {
      model_name: "yolo_det_postprocess"
      model_version: -1
      input_map { key: "boxes" value: "boxes" }
      input_map { key: "scores" value: "scores" }
      input_map { key: "class_ids" value: "class_ids" }
      output_map { key: "detections" value: "detections" }
    }
  ]
}
```

### 2.3 Python backend for pre/post

The pre/post split is deliberate. Doing image decode + resize + pad
in Python is slow but keeps the engine input contract fixed; moving
to CV-CUDA or DALI is an optimization, not a design change.

```python
# model_repository/yolo_det_preprocess/1/model.py — illustrative
import numpy as np
import triton_python_backend_utils as pb_utils
from PIL import Image
import io


class TritonPythonModel:
    def initialize(self, args):
        self.input_size = 640

    def execute(self, requests):
        responses = []
        for request in requests:
            raw = pb_utils.get_input_tensor_by_name(request, "raw_image_bytes").as_numpy()
            images = []
            for buf in raw[:, 0]:
                img = Image.open(io.BytesIO(buf)).convert("RGB")
                img = letterbox(img, self.input_size)             # pad + resize
                arr = np.asarray(img, dtype=np.float16) / 255.0
                images.append(arr.transpose(2, 0, 1))             # HWC -> CHW
            out = np.stack(images)                                # (B, 3, 640, 640)
            tensor = pb_utils.Tensor("images", out)
            responses.append(pb_utils.InferenceResponse(output_tensors=[tensor]))
        return responses
```

```python
# model_repository/yolo_det_postprocess/1/model.py — illustrative
import json
import numpy as np
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def execute(self, requests):
        out_all = []
        for request in requests:
            boxes = pb_utils.get_input_tensor_by_name(request, "boxes").as_numpy()
            scores = pb_utils.get_input_tensor_by_name(request, "scores").as_numpy()
            class_ids = pb_utils.get_input_tensor_by_name(request, "class_ids").as_numpy()
            dets = [
                {"box": b.tolist(), "score": float(s), "class_id": int(c)}
                for b, s, c in zip(boxes, scores, class_ids) if s > 0.25
            ]
            payload = np.asarray([json.dumps(dets).encode()], dtype=object)
            out_all.append(pb_utils.InferenceResponse(
                output_tensors=[pb_utils.Tensor("detections", payload)]
            ))
        return out_all
```

For hot paths, migrate the preprocess step to a CV-CUDA
`nvidia-dali`-backed graph; the request contract is unchanged.

### 2.4 Serving container and systemd template

```yaml
# deploy/docker-compose.yml
services:
  triton:
    # Pin a specific release; do not use ":latest".
    image: nvcr.io/nvidia/tritonserver:24.08-py3
    restart: unless-stopped
    command: [
      "tritonserver",
      "--model-repository=/models",
      "--model-control-mode=explicit",
      "--load-model=yolo_det_ensemble",
      "--strict-readiness=true",
      "--exit-on-error=true",
      "--http-port=8000",
      "--grpc-port=8001",
      "--metrics-port=8002",
      "--log-verbose=1",
      "--allow-gpu-metrics=true",
    ]
    volumes:
      - ./model_repository:/models:ro
    ports:
      - "8000:8000"
      - "8001:8001"
      - "8002:8002"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

Key operational properties:

- `--model-control-mode=explicit` with `--load-model` means Triton
  will not auto-load unreviewed models from the repository. A new
  version must be explicitly loaded via the model-control API, which
  is gated on the signed engine SHA from `REPORT.md`.
- `--strict-readiness=true` keeps the readiness probe honest: the
  pod is NotReady until all declared models have loaded, so k8s
  rolling updates do not drain traffic to an empty replica.
- `--metrics-port=8002` exposes the Prometheus scrape endpoint; this
  is how the rollout gate in step 2.5 reads p99 latency during a
  canary.

### 2.5 Blue-green rollout and acceptance

Engine version N replaces N-1 only after an automated canary passes:

1. Load version N under a shadow name
   (e.g., `yolo_det:2` while `yolo_det:1` continues serving).
2. Replay a 5-minute slice of production requests at 10% weight.
3. Gate on three signals from Triton's Prometheus metrics:
   `nv_inference_request_duration_us` p99 ≤ SLO; error rate ≤ 0.1%;
   output distribution (via the postprocess output stats) within
   tolerance of the previous version.
4. On pass, update `yolo_det_ensemble`'s target version via the
   model-control API; the previous version stays loaded under the
   `num_versions: 2` retention policy.
5. On fail, unload N. Logs and metrics persist for the post-mortem.

The validation harness `tools/validate_engine.py` is the local
analogue — it ships inside the engine-build CI and must pass before
the engine ever reaches the staging model repository:

```python
# tools/validate_engine.py — illustrative
from pathlib import Path
import json
import time

from triton_client import TritonClient            # a thin wrapper around tritonclient


def validate(
    engine_path: Path,
    report: dict,
    val_jsonl: Path,
    client: TritonClient,
    model_name: str,
) -> dict:
    # 1. Load the engine into a sidecar Triton instance.
    client.load(model_name=model_name, engine_path=engine_path)

    # 2. Accuracy parity against the recipe's acceptance metric.
    acc = compute_metric(client, model_name, val_jsonl, metric=report["metric"])

    # 3. Latency distribution under the production batch distribution.
    lats = []
    for batch in load_production_batch_distribution(val_jsonl):
        t0 = time.perf_counter()
        _ = client.infer(model_name, batch)
        lats.append((time.perf_counter() - t0) * 1e3)
    lats.sort()
    p50 = lats[len(lats) // 2]
    p99 = lats[int(0.99 * len(lats))]

    result = {
        "engine_sha256": report["engine_sha256"],
        "metric": report["metric"],
        "accuracy": acc,
        "accuracy_within_budget": abs(acc - report["value"]) <= 0.1,
        "p50_ms": p50,
        "p99_ms": p99,
        "p99_within_slo": p99 <= 20.0,            # example SLO; from the recipe
    }
    result["pass"] = result["accuracy_within_budget"] and result["p99_within_slo"]
    return result
```

The invariant: `engine_sha256` in the validation report must match
the `engine_sha256` in the build manifest; if not, someone swapped
the engine between build and validate.

### 2.6 Governance mapping

| Governance requirement | Where satisfied |
|---|---|
| NIST AI RMF **Govern 1.1** — accountability | Engine SHA + Triton version + recipe SHA in `REPORT.md`; model-repository changes require the matching signed report |
| NIST AI RMF **Manage 4.1** — monitoring and incident response | Prometheus metrics, p99 latency alert, output-distribution drift alarm; blue-green retention keeps the previous engine warm for one-command rollback |
| NIST AI RMF **Measure 2.3** — performance under conditions of use | Validation harness replays the production batch distribution before promotion |
| OWASP ML Top 10 **ML06** — Model and Data Provenance | Engine SHA pinned, ONNX SHA pinned, calibration cache SHA pinned (back to exercise-01) |
| OWASP ML Top 10 **ML10** — Model Theft | Triton HTTP / gRPC endpoints bound to internal network; signed image pulls only; GPU metrics sanitised before export |
| MITRE ATLAS **Supply Chain / Model Access** | Triton image pinned to a specific tag; model-repository mount is read-only at runtime; explicit model-control mode means a mutated repository cannot auto-promote |

---

## 3. Validation steps

1. **Deterministic rebuild.** Run `tools/build_engine.py` twice from
   the same ONNX + flags. The engine SHA may differ (TRT's kernel
   autotuner is nondeterministic by default) but the **accuracy must
   be identical** and the **p99 latency** must be within 2%. If
   either drifts, the engine is not interchangeable under rollback.
2. **Loadable at target TRT version.** TRT engines are not portable
   across major versions. The report records the TRT version; CI
   must build on the same minor version that the serving container
   bundles.
3. **Shape profile covers production.** Run a day of production
   request shapes through a canary. If any request falls outside
   `(min, opt, max)`, Triton falls back to a slower path or errors.
   Widen the profile or reject the request at the gateway — do not
   silently pay 10× latency.
4. **Warmup eliminates first-request spike.** Hit `/v2/health/ready`
   after startup, then issue a single request. p99 of the first
   100 requests must match steady-state p99 within 20%.
5. **Model-control-mode explicit test.** Put a mutated engine into
   the repository without an API call. Confirm Triton does *not*
   promote it. If it does, the repository is autoscanning and the
   governance chain is broken.
6. **Rollback drill.** Deploy a deliberately-worse engine via the
   canary; confirm the gate fails and the previous version keeps
   serving. The rollback target must be loaded (not cold), so
   `num_versions: 2` is tested.
7. **Metrics parity.** Prometheus's
   `nv_inference_request_duration_us` and the postprocess stats
   produced by the ensemble must agree on throughput. A systemic gap
   indicates a Python-backend bottleneck.

---

## 4. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Engine-build reproducibility** — pinned flags, hashes, TRT version | `trtexec` shell command | script + flags | script + flags + hashes | script + flags + hashes + CI rebuild check |
| **Model-repository layout** — versions, ensemble, config.pbtxt | single model | model + config | ensemble + versions | ensemble + versions + warmup + instance_group + dynamic_batching |
| **Pre / post boundary** — contract, Python backend or CV-CUDA | preprocess in client | Python backend | Python backend + ensemble | Python backend + ensemble + optimization-ready fallback |
| **Dynamic batching** — tuned with a stated latency budget | off | on, default | tuned preferred sizes | tuned + max_queue_delay + instance_group pair |
| **Rollout strategy** — blue-green + canary gated on metrics | push-to-prod | canary only | canary with gate | canary + metrics-gated + rollback rehearsed |
| **Governance / provenance** — SHAs, signed reports, model-control | unsigned | SHA for engine | SHA chain | SHA chain + explicit model control + read-only mount |
| **Validation harness** — accuracy + latency + shape | missing | latency only | accuracy + latency | accuracy + latency + shape + warmup + metrics parity |
| **Operational hardening** — pinned image, readiness, observability | ad-hoc container | pinned image | + readiness + metrics port | pinned image + strict readiness + metrics + sanitised endpoints |

Automatic failures:

- Engine built with `--model-control-mode=none` and a mutable model
  repository (any file-system change silently redeploys the model).
- No signed engine SHA; the deployed engine cannot be traced to the
  calibration cache from exercise-01.
- Canary roll-out without a metrics-gated promotion step.

---

## 5. Common mistakes

1. **Overwriting `1/model.plan` in place.** Produces a successful
   deployment but destroys rollback: there is no `2/` to switch to,
   and the `1/` model.plan on disk is already the broken one. Every
   engine update **must** go into a new numbered subdirectory.
2. **Treating `trtexec --fp16` as a reproducibility contract.** TRT's
   kernel autotuner picks tactics at build time; different host
   machines pick different tactics even for the same input. Pin the
   TRT version and the host GPU model and rebuild in CI; do not try
   to make the engine byte-identical across hosts.
3. **Running INT8 build without a calibration cache.** The TRT build
   silently regenerates one from a default dataset — i.e., junk. The
   calibration cache must come from the quantize pipeline in
   exercise-01 and is read-only here.
4. **Over-tuning dynamic batching.** `max_queue_delay_microseconds =
   10000` triples throughput and quadruples p99 latency. Tune to the
   SLO, not to the throughput number.
5. **Python backend in the critical path forever.** Fine for a
   prototype; at 10k RPS the GIL and host-side resize are the
   bottleneck. Migrate to CV-CUDA or DALI once the pipeline shape is
   stable.
6. **Model-control mode left at `poll`.** Any file change in the
   repository promotes the model — a `chmod` on `labels.txt` has
   deployed a model in anger before. Use `explicit` in production.
7. **No warmup.** The first N requests after a cold load see
   10×–30× latency spikes while the TRT engine materialises kernels
   and CUDA allocates memory pools. Warmup requests fix this.
8. **Letting the client do letterboxing.** Clients drift; some will
   send 640×480 unpadded, some will stretch, some will pad the
   wrong colour. Standardise the preprocess in the server-side
   ensemble.
9. **Readiness probe without `--strict-readiness`.** The pod reports
   Ready while Triton is still loading engines; traffic drains to a
   half-loaded replica at the start of every rolling update.
10. **Metrics port exposed publicly.** `nv_gpu_memory_used_bytes`
    leaks model footprint; combined with model-name metrics, the
    endpoint discloses the deployed model inventory to anyone who
    can reach the port.

---

## 6. References

Official project documentation:

- NVIDIA Triton Inference Server documentation.
  <https://docs.nvidia.com/deeplearning/triton-inference-server/>.
- NVIDIA Triton Model Repository and `config.pbtxt` reference.
  <https://github.com/triton-inference-server/server/blob/main/docs/user_guide/model_configuration.md>.
- NVIDIA TensorRT Developer Guide.
  <https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/>.
- NVIDIA TensorRT Python API.
  <https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/>.
- NVIDIA DALI documentation (CV-CUDA / DALI as the preprocess
  replacement).
  <https://docs.nvidia.com/deeplearning/dali/user-guide/>.
- Prometheus metrics exposed by Triton.
  <https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html>.

Governance:

- NIST AI RMF 1.0. Manage 4.1 (monitoring and incident response) and
  Govern 1.1 (accountability).
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP ML Top 10 — ML06 (Provenance) and ML10 (Model Theft).
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Related in-module exercises:

- Compression recipes consumed as input:
  [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md).
- Distilled students serving on top of this stack:
  [exercise-02](../exercise-02-mobilesam-fastsam-distillation-walkthrough/SOLUTION.md).
- Multi-stream video pipeline consuming the same engine:
  [exercise-05](../exercise-05-deepstream-video-analytics-stream/SOLUTION.md).
