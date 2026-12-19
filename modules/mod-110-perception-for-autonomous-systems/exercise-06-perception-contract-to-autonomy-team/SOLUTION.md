# Exercise 06 — Perception Contract Handoff to the Autonomy Team

Module: `mod-110-perception-for-autonomous-systems`
Type: design exercise (schema + behavioural contract + versioning
policy + grading rubric)

---

## 1. Solution overview

The deliverable is a **perception-to-autonomy interface contract**:
the single document (plus its machine-readable schema) that
specifies everything the autonomy team receives from the perception
team, and under which operating assumptions it is valid. The
contract is the handoff point for every output produced in
exercises 01–03.

The contract's job is to answer three questions without renegotiating
them per sprint:

1. **What is in a perception frame?** A frozen schema with field
   semantics, units, frames, and confidence representations.
2. **When is a perception frame valid?** Operating-design-domain
   (ODD) fields and degradation signals that let the autonomy
   team gate planner behaviour when the perception component is
   not operating in a regime it has evidence for.
3. **How does the contract evolve?** A version policy that
   prevents silent schema breaks and gives the autonomy team a
   migration window.

Design claims the contract commits to:

1. **One schema, many producers.** The detection stack from
   exercise-01, the occupancy stack from exercise-02, and any
   future sensor-fusion variant all emit the same schema. The
   autonomy team writes against one interface.
2. **Operating-design-domain membership is published per frame.**
   Not just "the system has an ODD" — each frame declares whether
   it was produced in-ODD, and names the degradation signals that
   are active.
3. **Confidence is calibrated and documented.** A confidence of
   0.8 means the same thing frame-to-frame and release-to-release.
   Teams that treat confidence as "whatever the softmax emits"
   lose the ability to tune planner thresholds without retraining.
4. **Schema evolution is a contract, not a code change.** Field
   additions are minor-version; semantic changes to existing
   fields are major-version; a major-version bump triggers a
   migration window with dual-publish from perception.

Output artifacts (all in-repo):

- `contract/perception_frame.proto` — the canonical schema (Protobuf
  for cross-language stability).
- `contract/semantics.md` — the per-field semantics document that
  the autonomy team reads alongside the schema.
- `contract/odd.md` — the ODD statement that scopes the contract
  (aligned with
  [exercise-05](../exercise-05-iso-26262-sotif-r157-engineering-slice/SOLUTION.md)'s
  `odd_statement.md`).
- `contract/versioning.md` — the version policy (sem-ver +
  migration-window rules).
- `tests/contract_conformance_test.py` — runnable conformance
  tests that fail loudly on schema drift.
- `tests/replay_regression.py` — replay-based regression harness
  the two teams share.

---

## 2. Worked implementation

### 2.1 Schema (`contract/perception_frame.proto`)

The schema is Protobuf because:

- it has first-class language bindings for every stack the two
  teams use (C++, Python, Rust, Kotlin);
- it has a documented backward-compatibility story (field numbers
  are stable; adding optional fields does not break old readers);
- it serialises to a compact binary form suitable for recording,
  replay, and bandwidth-sensitive channels.

ROS 2 `.msg` or Foxglove `.fbs` schemas are acceptable alternatives
but either the autonomy team must agree on the mapping or the
contract is published in both forms with a cross-reference. The
canonical copy is Protobuf.

```proto
// contract/perception_frame.proto
syntax = "proto3";

package perception.contract;

import "google/protobuf/timestamp.proto";

// ---- Coordinate frame conventions ----------------------------------
// All positions and velocities are expressed in the ego vehicle
// frame, defined by ISO 8855 (X forward, Y left, Z up), with the
// origin at the rear-axle centre at ground height. Units are SI
// (metres, seconds, radians, m/s).

message Vec3 { double x = 1; double y = 2; double z = 3; }

message Covariance3 {
  // Row-major upper-triangular 3x3 covariance: xx, xy, xz, yy, yz, zz.
  repeated double upper = 1;
}

// ---- Enums ----------------------------------------------------------

enum DetectionClass {
  CLASS_UNKNOWN = 0;
  CAR = 1;
  TRUCK = 2;
  BUS = 3;
  TRAILER = 4;
  CONSTRUCTION_VEHICLE = 5;
  PEDESTRIAN = 6;
  MOTORCYCLE = 7;
  BICYCLE = 8;
  TRAFFIC_CONE = 9;
  BARRIER = 10;
}

enum OccupancyClass {
  OCC_FREE = 0;
  OCC_UNKNOWN = 1;
  OCC_GENERAL_OBJECT = 2;
  OCC_VEHICLE = 3;
  OCC_VULNERABLE_ROAD_USER = 4;
  OCC_DRIVABLE_SURFACE = 5;
  OCC_SIDEWALK = 6;
  OCC_VEGETATION = 7;
  OCC_BUILDING = 8;
  // Additional semantic classes may be added at MINOR version bumps.
}

enum SensorHealth {
  SENSOR_OK = 0;
  SENSOR_DEGRADED = 1;
  SENSOR_FAULT = 2;
  SENSOR_OFFLINE = 3;
}

// ---- Per-object detection ------------------------------------------

message Detection {
  uint64 track_id = 1;              // Stable across frames, 0 if untracked
  DetectionClass class_ = 2;
  double class_confidence = 3;      // Calibrated [0, 1], see semantics.md

  Vec3 center = 4;                  // Ego frame, metres
  Vec3 size = 5;                    // length, width, height (metres)
  double yaw = 6;                   // radians, CCW from +X
  Vec3 velocity = 7;                // m/s, ego frame

  Covariance3 position_covariance = 8;
  Covariance3 velocity_covariance = 9;

  double existence_probability = 10;  // P(object truly exists), see semantics.md
}

// ---- Occupancy -----------------------------------------------------

message OccupancyGrid {
  uint32 dim_x = 1;                 // number of voxels along X
  uint32 dim_y = 2;
  uint32 dim_z = 3;
  double voxel_size_m = 4;          // metres per voxel (isotropic)

  Vec3 origin = 5;                  // ego-frame position of (0, 0, 0)

  // Dense volume, row-major (x -> y -> z).
  // Each entry is an OccupancyClass enum value.
  bytes class_data = 6;

  // Optional per-voxel confidence in [0, 1], same shape, uint8-quantised.
  bytes class_confidence = 7;
}

// ---- Validity -------------------------------------------------------

message SensorStatus {
  string sensor_id = 1;
  SensorHealth health = 2;
  string note = 3;                  // human-readable diagnostic
}

message ValidityStatus {
  // True iff every sensor is OK and ODD is satisfied.
  bool is_valid = 1;
  // ODD membership — if false, autonomy must engage its fallback.
  bool in_odd = 2;
  // Human-readable summary of why `is_valid` is false.
  string reason = 3;
  // Per-sensor health; the full list is required even when all OK.
  repeated SensorStatus sensors = 4;
}

// ---- Frame ----------------------------------------------------------

message PerceptionFrame {
  // Monotonic ego-clock timestamp at which this frame is valid.
  google.protobuf.Timestamp timestamp = 1;

  string model_version = 2;         // e.g., "perception_v3.2"
  string contract_version = 3;      // e.g., "v1.3.0"

  repeated Detection detections = 4;
  OccupancyGrid occupancy = 5;

  ValidityStatus validity = 6;

  // Cryptographic hash of the model binary that produced this frame.
  // Enables run-time pairing with the exercise-05 evidence slice.
  string model_hash = 7;
}
```

Key schema invariants the semantics document pins:

- **Frame.** All geometry is in the ISO 8855 ego frame
  (<https://www.iso.org/standard/51180.html>). Any other frame
  (sensor, map, world) is a protocol error.
- **Units.** Metres, seconds, radians. No "centimetres for comfort"
  anywhere.
- **Class confidence vs. existence probability.** These are two
  numbers with two meanings. `class_confidence` is
  P(class = c | object exists). `existence_probability` is
  P(object exists). Autonomy multiplies them (or takes a product-
  of-experts) depending on the manoeuvre.
- **Covariance.** Every geometric estimate carries a covariance.
  A missing covariance is not "assume zero"; it is a protocol
  error. If the perception component cannot estimate covariance,
  it publishes a constant conservative covariance and documents
  the fact in `semantics.md`.
- **Occupancy grid is dense.** Sparse representations make the
  serialisation cheaper but push geometric reasoning onto the
  consumer. The contract pays the bandwidth to let the planner
  consume a dense grid directly.

### 2.2 Semantics document (`contract/semantics.md`)

A schema says *what* the bits are. The semantics document says
*what the bits mean*. The two together are the contract.

Representative entries:

- **`class_confidence` is calibrated.** The perception team runs a
  post-hoc calibration (temperature scaling or isotonic
  regression) on the detector logits so that the per-class
  reliability curve is approximately the identity. "Approximately"
  = max-ECE ≤ 0.05 on the eval split from exercise-01. The
  autonomy team may therefore set a planner gate at
  `class_confidence >= 0.6` with a stable, interpretable meaning.
- **`existence_probability` is calibrated differently.** It
  incorporates the detector's existence score, the sensor health,
  and the track-persistence history. A new track with no history
  starts at a lower prior; a track that has persisted over N
  frames gets a higher prior. The planner cannot derive this from
  the detector output alone.
- **`track_id` is stable across frames but not across sessions.**
  Track IDs are assigned by the tracker in exercise-01 and persist
  as long as the track is visible or in a short-term occlusion.
  IDs are *not* comparable across ignition cycles.
- **`validity.in_odd = false` is a hard signal.** When `in_odd` is
  false the autonomy team must engage the published fallback (ego
  hand-over, controlled slow-down, or similar) within a documented
  reaction time. The planner does not have the option to "use the
  frame anyway." This is enforced by the exercise-05
  triggering-condition catalog.
- **`validity.is_valid = false` with `in_odd = true` is a sensor
  fault.** The scenario is within ODD but a sensor is degraded or
  offline. The planner's behaviour is specified in the autonomy
  contract.
- **Frame cadence.** Perception publishes at a fixed rate declared
  in `semantics.md` (10 Hz for the running example). Consumers
  must tolerate missed frames and fall back on the published
  reaction-time budget.
- **Occupancy grid alignment.** The grid's `origin` is in the ego
  frame; the voxel (0,0,0) maps to the location of `origin`. A
  misaligned grid is the most common source of mystery
  regressions.

### 2.3 ODD statement (`contract/odd.md`)

The ODD cited in the contract is the same ODD cited in
[exercise-05](../exercise-05-iso-26262-sotif-r157-engineering-slice/SOLUTION.md).
The contract repeats the fence here so a contract reader does not
need the safety case to understand when the contract is valid.

Representative fields the ODD pins:

- Road type: divided highway, ≥ 2 lanes per direction.
- Speed range: 0–60 km/h.
- Weather: dry, ≥ 500 m visibility.
- Lighting: daylight (sun elevation ≥ 10°).
- Geography: countries where UN R157 is adopted.
- Degradation triggers that flip `in_odd` to false: any sensor's
  `SensorHealth != OK` for more than N frames; ego-pose
  uncertainty above the published bound; rain-sensor state engaged.

### 2.4 Version policy (`contract/versioning.md`)

The contract version follows sem-ver with explicit per-field
rules:

| Change | Version impact | Migration rule |
|---|---|---|
| New optional field at the end of a message | MINOR | No migration; old readers ignore unknown fields |
| New required semantic (e.g., new enum value) | MINOR with written note | Autonomy declares support, perception publishes both the pre- and post-change meaning for one release |
| Field rename | MAJOR | Dual-publish both the old and the new field for one release |
| Semantic change on an existing field (e.g., `class_confidence` becomes raw-softmax) | MAJOR | Dual-publish both representations for one release; autonomy switches when it has evidence |
| New message type for a new modality | MINOR | Opt-in consumer; old readers ignore |
| Breaking a wire-format invariant (field-number reuse, type change) | FORBIDDEN | Protobuf field numbers are never reused |

The dual-publish mechanism uses alternate field names (e.g.,
`class_confidence` and `class_confidence_v2`) during the migration
window. After the window, the deprecated field is deleted at the
next MAJOR bump.

### 2.5 Conformance tests (`tests/contract_conformance_test.py`)

Three categories of tests, all runnable by both teams:

```python
# tests/contract_conformance_test.py  (sketch)
from perception.contract import perception_frame_pb2 as pb


def test_frame_has_required_fields(frame: pb.PerceptionFrame):
    assert frame.contract_version, "contract_version is required"
    assert frame.model_version, "model_version is required"
    assert frame.timestamp.IsInitialized(), "timestamp required"
    assert frame.model_hash, "model_hash required"


def test_detection_covariance_shape(d: pb.Detection):
    # Row-major upper triangular length = 6.
    assert len(d.position_covariance.upper) == 6
    assert len(d.velocity_covariance.upper) == 6


def test_validity_consistency(frame: pb.PerceptionFrame):
    # If any sensor is non-OK, is_valid MUST be false.
    bad = [s for s in frame.validity.sensors if s.health != pb.SENSOR_OK]
    if bad:
        assert not frame.validity.is_valid
        assert frame.validity.reason, "reason required when invalid"


def test_in_odd_implies_valid_when_sensors_ok(frame: pb.PerceptionFrame):
    all_ok = all(s.health == pb.SENSOR_OK for s in frame.validity.sensors)
    if frame.validity.in_odd and all_ok:
        assert frame.validity.is_valid


def test_occupancy_dimensions_match_payload(frame: pb.PerceptionFrame):
    g = frame.occupancy
    expected = g.dim_x * g.dim_y * g.dim_z
    assert len(g.class_data) == expected


def test_class_confidence_is_in_unit_interval(d: pb.Detection):
    assert 0.0 <= d.class_confidence <= 1.0
    assert 0.0 <= d.existence_probability <= 1.0
```

These tests run in both the perception team's CI (on sample
outputs from the detector) and the autonomy team's CI (on
recorded perception frames in replay). A failing conformance
test is a deploy-blocker.

### 2.6 Replay regression harness (`tests/replay_regression.py`)

The shared replay harness:

1. Reads a corpus of perception frames (either live-recorded or
   synthesised from the exercise-03 Isaac-Sim pipeline).
2. Feeds them to the autonomy team's planner stub.
3. Records planner decisions.
4. On a new perception build, runs the same corpus through the
   new build, then through the stub, and diffs decisions.

A decision diff is not a failure by itself — perception
improvements change planner behaviour, which is the point. The
harness flags *categories* of diff for human review:

- Any diff that changes a planner decision in an ODD-marginal
  scenario.
- Any diff where the new perception build emits a `validity`
  change (ODD-in vs ODD-out) that the old build did not.
- Any diff where track IDs change in a way that breaks the
  planner's track-persistence logic.

### 2.7 Cross-walk to AR/XR pose (`exercise-04`)

[Exercise-04](../exercise-04-ar-xr-hand-and-body-pose-on-device/SOLUTION.md)'s
`PoseFrame` schema is a different contract for a different domain;
the two share the structural pattern:

- single canonical schema,
- per-platform adapters,
- `TrackingState` / `ValidityStatus` as a first-class field,
- version policy that is explicit about field adds vs. semantic
  changes.

Teams that run both stacks reuse the schema-evolution conventions,
even though the schemas themselves are not interoperable.

### 2.8 Governance mapping

| Requirement | How this contract satisfies it |
|---|---|
| NIST AI RMF **Govern 1.4** — accountability for measurement choices | `model_hash` + `contract_version` in every frame, auditable end-to-end |
| NIST AI RMF **Measure 2.3 / 2.5** — evaluation + robustness | Replay regression harness enforces that contract-conformant frames continue to behave within planner tolerance |
| NIST AI RMF **Manage 2.1** — risk prioritization + mitigation | `validity.in_odd` + degradation triggers are the runtime equivalent of the SOTIF triggering-condition catalog |
| OWASP ML Top 10 **ML06** — model and data provenance | `model_hash` is a required field |
| OWASP ML Top 10 **ML05** — model-output manipulation | Replay harness detects contract-conformant frames that change planner behaviour unexpectedly |
| MITRE ATLAS — *Evade ML model* | Calibrated confidences mean planner gates have stable meaning across adversarial inputs; sudden calibration drift is caught by the ECE check in exercise-01 |

---

## 3. Validation steps

1. **Round-trip the schema.** Generate a `PerceptionFrame`
   proto in C++, serialise, deserialise in Python, re-serialise,
   diff. Byte-identical is the pass condition.
2. **Conformance tests on the live producer.** Run
   `contract_conformance_test.py` against a replay of a day's
   worth of perception frames. Zero failures is the pass.
3. **Negative tests.** Deliberately corrupt a frame (set
   `in_odd = true` with a `SENSOR_FAULT` sensor; set
   `class_confidence = 1.5`; publish an occupancy grid whose
   payload length does not match its dimensions). Each must fail
   a conformance test loudly.
4. **Calibration audit.** Measure the expected-calibration-error
   (ECE) of `class_confidence` on the frozen eval split from
   [exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md).
   Must be ≤ 0.05; otherwise the semantics document's calibration
   claim is a lie.
5. **Version-policy drill.** Author a mock MAJOR change (rename
   `class_confidence` to `class_score`). Publish both for one
   release; autonomy CI consumes both; the mock change is
   retired. The drill is annual.
6. **Replay regression on a release candidate.** Every perception
   release candidate runs the replay harness; planner-decision
   diffs are categorised by the harness and reviewed before
   deploy.
7. **ODD-consistency check.** For a day's worth of recorded
   frames, verify that `in_odd` transitions match the
   degradation-trigger log. Transitions that happen without a
   matching trigger (or triggers that fire without an `in_odd`
   change) are protocol violations.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Single schema, one source of truth** — not multiple parallel schemas | missing | one modality | detection + occupancy | detection + occupancy + validity, machine-readable |
| **Semantics documented** — units, frames, confidence meaning | prose only | partial | complete | complete + calibration audit |
| **Validity + ODD** — first-class fields, planner-actionable | missing | boolean only | boolean + reason | boolean + reason + per-sensor health |
| **Confidence calibration** — ECE bound in semantics + measured | not addressed | discussed | discussed + bound | bounded + measured on frozen split |
| **Version policy** — sem-ver + migration-window rules | missing | sem-ver only | sem-ver + rules | sem-ver + rules + MAJOR drill |
| **Conformance + replay tests** — both producers and consumers run them | missing | one side | both sides | both sides + negative tests |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Multiple parallel schemas (one per producer) with no cross-walk.
- Missing `model_hash` or `contract_version` in the frame.
- `validity.is_valid = true` when a sensor is non-OK (the contract
  is self-inconsistent).
- Confidence claimed to be calibrated with no ECE number.
- A MAJOR change made without a dual-publish migration window.

---

## 5. Common mistakes

1. **A JSON contract instead of Protobuf.** JSON is easy to write
   and impossible to version. Field renames break every consumer
   simultaneously. Protobuf's field-number rule (never reuse)
   gives a bounded migration surface.
2. **Treating confidence as "whatever softmax emits."** An
   uncalibrated confidence means every planner threshold is
   coupled to the training run that produced it. A calibrated
   confidence lets the planner tune thresholds against domain
   understanding.
3. **Omitting covariance.** Planner behaviour (e.g., Kalman
   filtering, safe-distance computation) needs geometric
   uncertainty. A point estimate without covariance forces the
   planner to assume a conservative constant, which costs
   headroom.
4. **ODD membership implicit in sensor flags.** "The autonomy
   team can figure out ODD from the sensor list" pushes the
   policy into the consumer. The contract owns ODD; publishing a
   single `in_odd` boolean is the right surface.
5. **Track-ID semantics unstated.** The autonomy team builds
   state against `track_id`. If IDs reset on every frame the
   state is useless; if they persist across sessions they lie
   about identity. State the rule.
6. **Dense vs. sparse occupancy at the contract layer.** Publishing
   a sparse occupancy for bandwidth reasons pushes geometric
   reasoning onto the planner. The contract layer pays the
   bandwidth; a bandwidth-optimised internal representation can
   live upstream of the contract serialiser.
7. **Version bumps without migration windows.** A MAJOR bump that
   renames `class_confidence` without a dual-publish window
   breaks the planner on day zero. The window is the whole point
   of the version policy.
8. **No replay regression harness.** The schema can be perfect and
   the planner can still regress because perception shifted
   confidences in a way the schema does not forbid. Replay is the
   backstop.

---

## 6. References

Serialisation and coordinate-frame standards:

- Google. *Protocol Buffers Language Reference.*
  <https://protobuf.dev/programming-guides/proto3/>. The
  backward-compatibility rules the version policy relies on.
- ISO 8855:2011. *Road vehicles — Vehicle dynamics and road-
  holding ability — Vocabulary.*
  <https://www.iso.org/standard/51180.html>. Defines the ego
  coordinate frame the contract uses.

Interchange formats used in practice (acceptable alternatives):

- ROS 2 Message Definition.
  <https://design.ros2.org/articles/legacy_interface_definition.html>.
- Foxglove MCAP and Schemas.
  <https://mcap.dev/> and <https://foxglove.dev/docs/visualization/message-schemas>.

Calibration:

- Guo, C. et al. *On Calibration of Modern Neural Networks.*
  ICML 2017. <https://arxiv.org/abs/1706.04599>. Temperature
  scaling and ECE definition used by the semantics audit.
- Naeini, M. P. et al. *Obtaining Well Calibrated Probabilities
  Using Bayesian Binning.* AAAI 2015.
  <https://ojs.aaai.org/index.php/AAAI/article/view/9602>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Upstream exercises that produce frames conforming to this
contract:

- [exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md)
  — populates `detections` from the fusion baseline.
- [exercise-02](../exercise-02-bev-and-occupancy-prediction-recipe/SOLUTION.md)
  — populates `occupancy` from the BEV + occupancy stack.
- [exercise-03](../exercise-03-isaac-sim-sim-to-real-recipe/SOLUTION.md)
  — synthesises frames in this contract for offline evaluation.
- [exercise-05](../exercise-05-iso-26262-sotif-r157-engineering-slice/SOLUTION.md)
  — the ODD cited here is the same ODD cited in the safety-case
  evidence slice; keeping the two in sync is a release gate.
