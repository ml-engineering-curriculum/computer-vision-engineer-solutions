# Exercise 05 — DeepStream Multi-Stream Video Analytics Pipeline

Module: `mod-109-cv-model-compression-and-edge-deployment`
Type: implementation + design exercise (worked DeepStream pipeline for
N concurrent RTSP streams with detection + tracking + optional
secondary classification, capacity sizing, grading rubric)

---

## 1. Solution overview

The deliverable is a **DeepStream reference pipeline**: ingest N RTSP
cameras, run a primary detector (consuming the TensorRT engine from
[exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md)),
run a tracker (NvDCF / ReID), optionally run a secondary classifier
(e.g., vehicle colour, pedestrian attribute), overlay detections, and
emit structured events over Kafka — all inside a single GStreamer
graph on a single edge GPU (Jetson Orin NX / AGX Orin; dGPU host for
higher stream counts).

NVIDIA's DeepStream SDK is a GStreamer-based toolkit purpose-built
for this workload: it supplies batched video decode
(`nvv4l2decoder`), zero-copy GPU tensors (`nvstreammux`,
`nvbufsurface`), the TensorRT inference plugins (`nvinfer`,
`nvinferserver`), tracking plugins (`nvtracker`), and a message
broker (`nvmsgbroker`) in a single stack. The non-trivial work for
the engineer is **capacity sizing** (how many streams fit inside the
GPU's decode bandwidth, inference FLOPs, and memory before p99 FPS
falls off a cliff) and **safe production operation** (signed
engines, lineage from the quantize pipeline, kill-switches when a
stream silently stalls).

The deployed artifact is a single DeepStream `.txt` config plus a
Python `pyds` app that holds the GStreamer loop, publishes metrics,
and tears the pipeline down gracefully. The output artifacts link
back to upstream artifacts (the engine from exercise-04, the
quantization recipe from exercise-01) and feed the cross-platform
evaluation in
[exercise-08](../exercise-08-edge-deploy-build-vs-adopt-matrix/SOLUTION.md).

Output artifacts:

- `app.py` — DeepStream Python application (GStreamer loop, bus
  handler, metrics scraper, graceful shutdown).
- `config/deepstream_app.txt` — top-level pipeline.
- `config/pgie_yolo_int8.txt` — primary (detection) inference.
- `config/sgie_vehicle_colour.txt` — optional secondary classifier.
- `config/tracker_nvdcf.yml` — NvDCF tracker parameters.
- `config/msgbroker_kafka.txt` — Kafka sink config + topic schema.
- `sizing/report_orin_nx.md` — stream capacity report for the
  specific device.
- `REPORT.md` — signed deploy report (engine hashes, DeepStream
  version, measured FPS vs claimed FPS).

---

## 2. Worked implementation

### 2.1 Pipeline topology

The canonical DeepStream graph for an N-camera analytics job:

```
rtspsrc (xN) → rtph264depay → h264parse → nvv4l2decoder →
nvstreammux (batched) → nvinfer (primary detect, batched) →
nvtracker (NvDCF) → nvinfer (secondary classifier, per-object) →
nvdsosd (overlay) → nvstreamdemux (back to per-stream) →
tee → (nvv4l2h264enc → rtspclientsink for display) and
    (nvmsgconv → nvmsgbroker for events)
```

Three elements earn careful configuration; everything else is
glue:

1. `nvstreammux` turns per-stream frames into a single
   N-batch-dimension tensor. Its two critical knobs are
   `batched-push-timeout` (how long to wait for a late stream
   before flushing a short batch) and `width/height` (the fixed
   resize target).
2. `nvinfer` wraps the TensorRT engine and consumes the batched
   tensor. The engine must have `max_batch_size >= N` in its TRT
   profile or DeepStream will serialise across micro-batches.
3. `nvtracker` is the **state** in the pipeline — it persists object
   IDs across frames. Picking NvDCF with ReID produces stable IDs
   across camera occlusions; the lighter `IOU` tracker drops IDs
   on brief occlusions.

### 2.2 Top-level config

```ini
# config/deepstream_app.txt
[application]
enable-perf-measurement=1
perf-measurement-interval-sec=5

[tiled-display]
enable=0                            ; headless production; set 1 for debug tiles

[source0]
enable=1
type=4                              ; 4 = RTSP
uri=rtsp://cam01.lan:554/stream1
num-sources=1
gpu-id=0
latency=100
rtsp-reconnect-interval-sec=5

# repeat [source1]..[sourceN] for each camera

[streammux]
batch-size=8
batched-push-timeout=33000          ; μs; 33 ms ≈ one 30 FPS frame of grace
width=1280
height=720
enable-padding=0
nvbuf-memory-type=0
gpu-id=0

[primary-gie]
enable=1
gpu-id=0
batch-size=8
config-file=pgie_yolo_int8.txt
network-mode=1                      ; 1 = INT8 — see pgie file for cache

[tracker]
enable=1
tracker-width=640
tracker-height=384
ll-lib-file=/opt/nvidia/deepstream/deepstream/lib/libnvds_nvmultiobjecttracker.so
ll-config-file=tracker_nvdcf.yml
gpu-id=0
enable-batch-process=1
display-tracking-id=1

[secondary-gie0]
enable=1
gpu-id=0
batch-size=16
config-file=sgie_vehicle_colour.txt
operate-on-gie-id=1
operate-on-class-ids=2;5;7          ; car, bus, truck

[osd]
enable=0                            ; disable overlay in production; enable for debug

[sink0]                             ; events to Kafka
enable=1
type=6                              ; 6 = nvmsgbroker
msg-conv-config=msgconv.txt
msg-broker-proto-lib=/opt/nvidia/deepstream/deepstream/lib/libnvds_kafka_proto.so
msg-broker-conn-str=kafka-bootstrap.internal;9092
topic=ds-events-prod
sync=0
```

### 2.3 Primary inference config

```ini
# config/pgie_yolo_int8.txt
[property]
gpu-id=0
net-scale-factor=0.0039215697906911373   ; 1/255
model-color-format=0                      ; RGB
model-engine-file=../engines/yolo_det.int8.plan
labelfile-path=labels.txt
int8-calib-file=../engines/yolo_det.int8.cache
network-mode=1                             ; INT8
num-detected-classes=80
cluster-mode=2                             ; 2 = NMS clustering
maintain-aspect-ratio=1
symmetric-padding=1
batch-size=8
process-mode=1                             ; 1 = primary (full frame)
infer-dims=3;640;640
output-blob-names=boxes;scores;class_ids

[class-attrs-all]
pre-cluster-threshold=0.25
nms-iou-threshold=0.5
```

**The engine and calibration cache are read-only artifacts.** They
come from the quantize pipeline in exercise-01 and the engine-build
step in exercise-04. DeepStream will happily auto-rebuild an engine
if it does not find one, but that engine will use a **default,
unreviewed calibration** — a silent provenance failure. Wire the
pipeline so the engine file is required (fail-fast if missing), and
record `yolo_det.int8.plan`'s SHA256 in `REPORT.md`.

### 2.4 Tracker config

NvDCF with embedded ReID is the production default; the lighter
`IOU` tracker is a prototype shortcut that drops IDs through even
mild occlusions. The ReID network is a small MobileNet-class embedding
network that DeepStream ships as an engine file.

```yaml
# config/tracker_nvdcf.yml — abbreviated
BaseConfig:
  minDetectorConfidence: 0.25
  maxTargetsPerStream: 150

TargetManagement:
  enableBboxUnClipping: 1
  minTrackerConfidence: 0.60
  probationAge: 3
  maxShadowTrackingAge: 30
  earlyTerminationAge: 1

TrajectoryManagement:
  useUniqueID: 1                        ; globally unique IDs across streams

DataAssociator:
  dataAssociatorType: 0
  thresholdMahalanobis: 9.4877

ReID:
  reidType: 2
  batchSize: 100
  workspaceSize: 1000
  reidFeatureSize: 256
  reidHistorySize: 100
  inferDims: [256, 128, 3]
  modelEngineFile: ../engines/reid_mars_resnet50_market1501.int8.plan
  keepAspc: 1
```

The *rule*: if the downstream analytics consumes `object_id` (for
example counting unique vehicles per hour), the tracker must have
ReID enabled or the count is systematically inflated.

### 2.5 Python app host

```python
# app.py — illustrative pyds application
import sys
from pathlib import Path

import gi
gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst

import pyds


def bus_call(bus, msg, loop):
    t = msg.type
    if t == Gst.MessageType.EOS:
        print("[eos] pipeline reached EOS; stopping", flush=True)
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, dbg = msg.parse_error()
        print(f"[error] {err}: {dbg}", flush=True, file=sys.stderr)
        loop.quit()
    return True


def osd_probe(pad, info, _):
    buf = info.get_buffer()
    if not buf:
        return Gst.PadProbeReturn.OK
    batch = pyds.gst_buffer_get_nvds_batch_meta(hash(buf))
    if not batch:
        return Gst.PadProbeReturn.OK
    l_frame = batch.frame_meta_list
    while l_frame is not None:
        frame = pyds.NvDsFrameMeta.cast(l_frame.data)
        _emit_frame_metrics(frame)
        l_frame = l_frame.next
    return Gst.PadProbeReturn.OK


def main(config_path: Path) -> int:
    Gst.init(None)
    pipeline_desc = f"deepstream-app -c {config_path}"
    # In production we build the pipeline programmatically to attach the
    # probe and metrics — shown here as a comment for brevity.
    #   pipeline = build_pipeline_from_config(config_path)
    #   osd = pipeline.get_by_name("osd")
    #   osd.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, osd_probe, None)

    loop = GLib.MainLoop()
    try:
        loop.run()
    except KeyboardInterrupt:
        print("[shutdown] draining pipeline", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
```

Three operational properties the probe exposes:

- **Per-stream FPS.** `NvDsFrameMeta.frame_num` + wall clock. A
  stream whose FPS drops below 80% of its camera's claimed rate is
  silently stalling — alert.
- **Primary-GIE batch fullness.** The ratio of the actual batch
  size to the configured batch size. Persistently under-filled
  batches mean the pipeline is decode-bound, not inference-bound,
  and more streams can be added.
- **Tracker ID churn.** New-IDs-per-second per stream; a sudden
  spike means a scene change or an ID-swap pathology, both of which
  invalidate downstream analytics for a window.

### 2.6 Capacity sizing

The question "how many RTSP streams fit?" has three independent
ceilings and the pipeline runs at the minimum:

1. **Decode bandwidth.** The NVDEC unit on the target device has a
   fixed throughput. The Jetson Orin NX datasheet (DS-10712-001)
   gives up to 11 simultaneous 1080p30 H.264 Baseline/Main/High
   streams as the on-module decode ceiling; the DeepStream-usable
   number is lower once inference and memory are accounted for, and
   per-codec limits shift with JetPack releases.
2. **Inference FLOPs.** `N_streams × target_fps × per-frame_cost`.
   At batch size B with amortisation, measure on the actual engine
   and device; the TRT profiler reports it.
3. **Video memory.** Each stream carries a frame queue plus tracker
   state plus NvBufSurface backing buffers.

**How to size without guessing:**

1. Start with 1 stream. Record steady-state GPU and NVDEC utilization.
2. Add streams in increments of 2. Record the same utilization and
   each stream's p50 / p99 FPS.
3. Stop when **any** metric crosses its ceiling: FPS below target
   on p95 of the streams; GPU utilization > 85%; NVDEC utilization
   > 85%; VRAM headroom < 10%.
4. Back off 20% for operational headroom (reconnect spikes, GC
   pauses, ReID feature cache resize). Deploy at that number.

The `sizing/report_orin_nx.md` artifact records the measurements
that back the deployment number so it is defensible and re-measurable.

### 2.7 Operational hardening

- **Engine file is required, not optional.** Set
  `model-engine-file` in the `pgie` config without an
  `onnx-file` fallback. DeepStream will error if the engine is
  missing — this is the intended behaviour; auto-rebuild from ONNX
  without an int8 cache is a silent provenance failure.
- **RTSP reconnects are expected.** Cameras drop. The pipeline
  must tolerate a sub-second reconnect per stream without
  dropping the pipeline. `rtsp-reconnect-interval-sec=5` plus
  per-source `select-stream-count` is the baseline.
- **Kafka outage must not stall the pipeline.** `nvmsgbroker` has
  a bounded internal queue; once full it starts dropping. Set
  `sync=0` and configure `msgbroker-config` with explicit
  queue-overflow policy = drop-oldest, and log the drop count.
  Never configure `sync=1` on the broker sink — a stalled Kafka
  broker will then stall the decode path.
- **Watchdog on per-stream FPS.** A stream silently frozen at 0 FPS
  with a healthy bus is a classic DeepStream bug. The probe above
  emits per-stream FPS; the Prometheus alert fires at < 1 FPS for
  10 s and the control plane re-adds the source.
- **TLS + SRTP where the cameras support it.** RTSP in the clear
  on a flat LAN is an OWASP ML Top 10 ML05 (Model and Data Supply
  Chain) concern: it is trivial to splice a stream mid-flight and
  poison the detection output.

### 2.8 Governance mapping

| Governance requirement | Where satisfied |
|---|---|
| NIST AI RMF **Manage 4.1** — monitoring and incident response | Per-stream FPS watchdog, Kafka drop-count metric, bus-error path tears down gracefully |
| NIST AI RMF **Measure 2.3** — performance under conditions of use | Sizing report records the stream count the pipeline was validated at; operational deploy stays at the validated number with 20% headroom |
| OWASP ML Top 10 **ML05** — Model and Data Supply Chain | Engine + INT8 cache files are read-only, SHA-pinned, and come from the signed artifact in exercise-01 / exercise-04 |
| OWASP ML Top 10 **ML06** — Model and Data Provenance | `REPORT.md` records engine SHA, DeepStream version, ReID engine SHA, and the stream manifest the sizing report was built on |
| MITRE ATLAS **Model Access / Supply Chain** | DeepStream container pinned to a specific tag; Kafka credentials fetched from a secrets store, not committed; RTSP TLS where supported |

---

## 3. Validation steps

1. **Engine fail-fast.** Rename `yolo_det.int8.plan` and start the
   pipeline. It must exit with an error, not auto-rebuild. If it
   auto-rebuilds, provenance is broken — fix the config.
2. **Stream capacity.** Run the pipeline at the sized N and assert
   p95-of-streams p99 FPS ≥ target. Run at N+2 and assert at
   least one metric exceeds its ceiling (you have found the
   breaking point; the deployed N should not be at it).
3. **Reconnect drill.** Kill one of the RTSP cameras for 30 s.
   Confirm: (a) the dead stream's FPS probe trips the watchdog,
   (b) the other streams keep their FPS, (c) the stream
   reconnects within 10 s of camera recovery.
4. **Kafka outage drill.** Block egress to Kafka for 60 s.
   Confirm: (a) the pipeline keeps decoding and inferring,
   (b) the drop-count metric climbs, (c) no frame FPS falls on
   the healthy path.
5. **Tracker ID stability.** Walk a person across the camera
   frame with a one-second occlusion. The track ID must survive
   the occlusion (NvDCF + ReID); if it does not, ReID is off or
   its engine file is missing.
6. **Overlay-off in production.** Confirm `[osd]` is disabled on
   the production config. OSD costs real compute; it is for
   debugging, not for ops.
7. **Metrics parity.** The Python probe's per-stream FPS and
   DeepStream's `perf-measurement-interval-sec` log must agree
   within 5%. A systematic gap means the probe is not attached
   to the right pad.

---

## 4. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Pipeline topology** — sources, mux, GIEs, tracker, broker | partial | missing tracker or broker | all present | all present + tee for display + events |
| **Engine provenance** — SHA-pinned, fail-fast, no auto-rebuild | auto-rebuild on | engine named | engine SHA recorded | SHA + fail-fast + required-file test |
| **Tracker configuration** — NvDCF + ReID with reasoning | IOU only | NvDCF only | NvDCF + ReID | NvDCF + ReID + object-id downstream contract |
| **Capacity sizing** — measured not guessed | guessed | measured once | measured + reported | measured + headroom + per-ceiling breakdown |
| **Operational hardening** — reconnect, Kafka outage, watchdog | none | reconnect only | reconnect + watchdog | reconnect + watchdog + Kafka drop-policy + TLS |
| **Metrics + probes** — per-stream FPS, batch fullness | no probes | one probe | per-stream FPS | per-stream FPS + batch + ID churn |
| **Governance** — standards mapped to artifacts | not addressed | one standard | two standards | NIST AI RMF, OWASP ML Top 10, MITRE ATLAS |
| **Validation drills** — engine fail-fast, reconnect, Kafka | none | one | two | three or more drills with pass criteria |

Automatic failures:

- Engine auto-rebuilds from ONNX with a default calibration
  (any INT8 cache missing). Silent provenance failure.
- OSD enabled in the production config without a comment
  justifying the cost.
- Kafka sink configured with `sync=1`, allowing a broker stall to
  halt decode.

---

## 5. Common mistakes

1. **Matching the mux batch size to the camera count without
   batched-push-timeout tuning.** A pipeline with 8 streams but
   `batched-push-timeout=4000` ignores stragglers and inflates
   effective FPS by missing frames. At 30 FPS, the right default is
   ~33 ms.
2. **Letting DeepStream rebuild the engine on first run.** The
   automatic rebuild uses a default INT8 calibration that nobody
   reviewed. The committed engine file + cache is non-negotiable.
3. **IOU tracker used for anything that consumes `object_id`
   downstream.** The analytics job that counts unique cars will
   over-count by 1.3–2× depending on scene density.
4. **Secondary GIE applied to all classes.** A vehicle-colour
   classifier applied to "person" and "bicycle" wastes compute and
   emits meaningless colour labels into the event stream. Scope
   with `operate-on-class-ids`.
5. **`[osd]` left on in production.** The overlay step bakes bboxes
   into NV12 buffers; on Orin NX this costs several percent of GPU.
   Headless production disables OSD; debug tooling re-enables it on
   a side-car pipeline.
6. **Hard-coded max batch size in the engine profile smaller than
   `nvstreammux` batch-size.** DeepStream will split into
   micro-batches and the sizing headroom disappears. Build the
   engine's TRT profile with `max >= N`.
7. **Metrics without a watchdog.** Per-stream FPS metrics that no
   one acts on just document the stall after the fact. A 1 FPS /
   10 s trigger that re-adds the source closes the loop.
8. **Kafka sink in the hot path with `sync=1`.** A broker hiccup
   backpressures the mux and everything stalls. Configure the
   drop-oldest policy and treat the drop-count metric as
   ground truth.
9. **ReID engine missing or at the wrong resolution.** ReID silently
   falls back to no-ReID association; IDs flicker on occlusions and
   downstream counts drift upward without an obvious cause.
10. **Camera RTSP streams on an untrusted VLAN.** OWASP ML05 supply
    chain risk; cameras speak H.264 with no auth, and a splicer on
    the LAN can inject frames. TLS / SRTP where supported; segment
    the camera VLAN otherwise.

---

## 6. References

Official project documentation:

- NVIDIA DeepStream SDK documentation.
  <https://docs.nvidia.com/metropolis/deepstream/dev-guide/>.
- NVIDIA DeepStream reference apps and config files.
  <https://github.com/NVIDIA-AI-IOT/deepstream_reference_apps>.
- NVIDIA DeepStream tracker user guide (NvDCF, IOU, ReID).
  <https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvtracker.html>.
- NVIDIA DeepStream Python bindings (`pyds`).
  <https://github.com/NVIDIA-AI-IOT/deepstream_python_apps>.
- GStreamer core documentation.
  <https://gstreamer.freedesktop.org/documentation/>.
- NVIDIA Triton Inference Server (consumed via `nvinferserver`).
  <https://docs.nvidia.com/deeplearning/triton-inference-server/>.
- Apache Kafka — used as the `nvmsgbroker` backend.
  <https://kafka.apache.org/documentation/>.

Governance:

- NIST AI RMF 1.0. Manage 4.1 (monitoring).
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP ML Top 10 — ML05, ML06.
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Related in-module exercises:

- Engine + calibration cache source:
  [exercise-01](../exercise-01-int8-and-int4-quantization-recipe-cv/SOLUTION.md).
- Engine build + Triton serving (for the `nvinferserver` variant):
  [exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md).
- Cross-platform port for non-NVIDIA targets:
  [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).
