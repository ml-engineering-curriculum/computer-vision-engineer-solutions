# Exercise 04 — AR / XR Hand + Body Pose On-Device

Module: `mod-110-perception-for-autonomous-systems`
Type: implementation recipe (on-device pose pipeline + first-party
API wiring + evaluation harness + grading rubric)

---

## 1. Solution overview

The deliverable is an **on-device hand- and body-pose pipeline**
for an AR/XR app, structured so that:

1. On a Meta Quest headset, the app consumes hand joints from the
   OpenXR `XR_EXT_hand_tracking` extension.
2. On an iPhone / iPad, the app consumes hand joints from ARKit's
   `ARHandPoseEstimation` request and body landmarks from Vision's
   `VNDetectHumanBodyPose3DRequest`.
3. On an Android device, the app consumes landmarks from
   MediaPipe Hand Landmarker and Pose Landmarker (LiteRT /
   TensorFlow Lite under the hood).
4. The app's business logic consumes a **single, platform-agnostic
   skeleton schema** that each platform adapter fills in.

The exercise's job is to ground three ideas:

1. **Do not reinvent the detector.** Each platform ships a vendor-
   maintained, calibrated pose stack. Rewriting a hand-landmark
   model from scratch and shipping it in your app is almost always
   a loss — the vendor stacks are deeply tuned to the camera,
   depth sensor, and SoC.
2. **The joint taxonomy is a contract.** OpenXR, ARKit, and
   MediaPipe each have their own skeleton with different joint
   counts and names. The app owns a canonical schema and an
   explicit per-platform mapping; everything else is lossy.
3. **Latency, confidence, and tracking state are first-class
   outputs.** A skeleton without per-joint confidence and a
   tracking-state field is a liability; downstream UX logic
   silently uses stale or hallucinated joints.

Design claims the recipe commits to:

1. **Vendor APIs are the detector; this code is the adapter.**
2. **One canonical skeleton schema, three adapters.** Platform
   differences are isolated.
3. **Confidence + tracking-state are required fields.** Not
   optional, not derived — populated by each adapter from the
   vendor API's own confidence output.
4. **Evaluation is per-platform on a per-platform reference set.**
   There is no cross-platform mAP; the headline per platform is a
   per-joint positional error (`MPJPE`-style) against the vendor's
   published evaluation set, where one exists, plus an in-app
   user-task success rate.

Output artifacts (all in-repo):

- `schema/pose.proto` — the canonical skeleton + hand schema.
- `src/adapters/openxr_hand.cpp` — OpenXR adapter for Quest.
- `src/adapters/arkit_hand.swift` — ARKit adapter for iOS.
- `src/adapters/arkit_body.swift` — Vision body-pose adapter for
  iOS.
- `src/adapters/mediapipe_hand.kt` — MediaPipe Hand Landmarker
  adapter for Android.
- `src/adapters/mediapipe_pose.kt` — MediaPipe Pose Landmarker
  adapter for Android.
- `eval/run_eval.py` — per-platform evaluation harness driver.
- `README.md` — build and run notes per platform.

---

## 2. Worked implementation

### 2.1 The canonical schema (`schema/pose.proto`)

```proto
// schema/pose.proto
syntax = "proto3";

package perception.pose;

// Metric 3D point in the head/device frame: right-handed metres,
// +X right, +Y up, +Z out of the display. Only set by adapters
// whose vendor API returns true metric joints.
message Vec3Metric { float x = 1; float y = 2; float z = 3; }

// Image-space landmark. x, y are normalised image coordinates in
// [0, 1] across the source frame. z is either 0 (2D vendor APIs
// such as ARKit hand) or a wrist-relative pseudo-depth in the
// same normalised units (MediaPipe); the enclosing
// `CoordinateSpace` discriminates. NOT metres, NOT in the
// head/device frame.
message ImageLandmark { float x = 1; float y = 2; float z = 3; }

// How to interpret a Joint's `metric_position` / `image_landmark`
// payload. The schema does not silently assume metric device-frame
// coordinates: adapters that publish image-space landmarks (ARKit
// hand, MediaPipe hand) must declare it, so downstream consumers
// do not treat normalised [0, 1] image coordinates or wrist-
// relative landmark units as metres in the head/device frame.
enum CoordinateSpace {
  COORDINATE_SPACE_UNKNOWN = 0;
  // Right-handed metres, +X right, +Y up, +Z out of the display,
  // origin at the head/device. Use only when the vendor API
  // actually returns metric 3D joints (OpenXR hand, Vision 3D
  // body pose). Joints populate `metric_position`.
  COORDINATE_SPACE_DEVICE_METRIC = 1;
  // Normalised image coordinates: x, y in [0, 1] across the
  // source frame; z is undefined (set to 0). Used by ARKit's 2D
  // hand pose and, when depth is unavailable, by MediaPipe hand.
  // Joints populate `image_landmark`.
  COORDINATE_SPACE_IMAGE_NORMALIZED = 2;
  // MediaPipe landmark space: x, y in normalised image
  // coordinates and z as a wrist-relative pseudo-depth in the
  // same normalised units — NOT metres. Joints populate
  // `image_landmark`.
  COORDINATE_SPACE_MEDIAPIPE_LANDMARK = 3;
}

enum TrackingState {
  TRACKING_UNKNOWN = 0;
  TRACKING_NONE = 1;      // Joint is not visible / not tracked.
  TRACKING_INFERRED = 2;  // Position was estimated / extrapolated.
  TRACKING_TRACKED = 3;   // Position came directly from the sensor.
}

message Joint {
  string name = 1;              // From the canonical joint list.
  // Exactly one of the two coordinate payloads is populated,
  // matching the enclosing Hand/Body `coordinate_space`. The
  // `oneof` prevents a consumer from accidentally reading an
  // image-space landmark as a metric 3D position.
  oneof coords {
    Vec3Metric metric_position = 2;  // DEVICE_METRIC only.
    ImageLandmark image_landmark = 5;// IMAGE_NORMALIZED or
                                     // MEDIAPIPE_LANDMARK.
  }
  float confidence = 3;         // [0, 1] from the vendor API.
  TrackingState state = 4;
}

message Hand {
  enum Side { UNKNOWN = 0; LEFT = 1; RIGHT = 2; }
  Side side = 1;
  repeated Joint joints = 2;
  float handedness_confidence = 3;
  // Coordinate space shared by every joint in `joints`. Must be
  // populated; UNKNOWN is a bug.
  CoordinateSpace coordinate_space = 4;
}

message Body {
  repeated Joint joints = 1;
  // Coordinate space shared by every joint in `joints`.
  CoordinateSpace coordinate_space = 2;
}

message PoseFrame {
  int64 timestamp_ns = 1;       // Monotonic, device clock.
  string device_id = 2;
  repeated Hand hands = 3;
  Body body = 4;
  string adapter_version = 5;
}
```

**Canonical joint list.** The recipe adopts the 21-joint hand
taxonomy that MediaPipe and ARKit already agree on, and a reduced
17-joint body taxonomy aligned with COCO / BlazePose. The adapters
map vendor joints to this list. Any vendor joint that has no
canonical slot is dropped; any canonical slot not supplied by a
vendor is marked `TRACKING_NONE`.

### 2.2 OpenXR adapter (Quest; `openxr_hand.cpp`)

OpenXR's `XR_EXT_hand_tracking` extension is the Khronos-supported
API for retrieving hand-joint poses. The extension defines 26 hand
joints per hand (palm, wrist, 4 joints × 5 fingers + 1 metacarpal
tip per finger), each with a pose and a velocity, and a
`XR_SPACE_LOCATION_ORIENTATION_VALID_BIT` /
`XR_SPACE_LOCATION_POSITION_VALID_BIT` flag per joint. The
extension specification is at
<https://registry.khronos.org/OpenXR/specs/1.0/html/xrspec.html#XR_EXT_hand_tracking>.

Adapter sketch:

```cpp
// src/adapters/openxr_hand.cpp
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

// 21-joint canonical mapping from XrHandJointEXT.
static const XrHandJointEXT kCanonicalMap[21] = {
  XR_HAND_JOINT_WRIST_EXT,
  XR_HAND_JOINT_THUMB_METACARPAL_EXT,
  XR_HAND_JOINT_THUMB_PROXIMAL_EXT,
  XR_HAND_JOINT_THUMB_DISTAL_EXT,
  XR_HAND_JOINT_THUMB_TIP_EXT,
  // ... index, middle, ring, little in the same order ...
};

PoseFrame BuildFrame(XrHandTrackerEXT tracker, XrTime time,
                     XrSpace reference_space) {
  XrHandJointLocationEXT locations[XR_HAND_JOINT_COUNT_EXT];
  XrHandJointLocationsEXT info{XR_TYPE_HAND_JOINT_LOCATIONS_EXT};
  info.jointCount = XR_HAND_JOINT_COUNT_EXT;
  info.jointLocations = locations;

  XrHandJointsLocateInfoEXT locate{XR_TYPE_HAND_JOINTS_LOCATE_INFO_EXT};
  locate.baseSpace = reference_space;
  locate.time = time;
  xrLocateHandJointsEXT(tracker, &locate, &info);

  Hand hand;
  // OpenXR returns metric 3D joints in the reference space, which
  // the adapter converts into the canonical device frame.
  hand.set_coordinate_space(COORDINATE_SPACE_DEVICE_METRIC);
  for (int i = 0; i < 21; ++i) {
    const auto& loc = locations[kCanonicalMap[i]];
    Joint* j = hand.add_joints();
    j->set_name(kCanonicalNames[i]);
    const bool pos_valid = (loc.locationFlags &
        XR_SPACE_LOCATION_POSITION_VALID_BIT) != 0;
    const bool pos_tracked = (loc.locationFlags &
        XR_SPACE_LOCATION_POSITION_TRACKED_BIT) != 0;
    // OpenXR returns true metric joints; populate the metric
    // arm of the oneof. image_landmark is left unset.
    j->mutable_metric_position()->set_x(loc.pose.position.x);
    j->mutable_metric_position()->set_y(loc.pose.position.y);
    j->mutable_metric_position()->set_z(loc.pose.position.z);
    j->set_state(pos_tracked ? TRACKING_TRACKED :
                 pos_valid   ? TRACKING_INFERRED :
                               TRACKING_NONE);
    j->set_confidence(pos_tracked ? 1.0f : 0.5f);
  }
  return WrapAsFrame(hand);
}
```

Design notes:

- **The adapter maps 26 OpenXR joints to 21 canonical joints.** The
  five that are dropped (metacarpal bases that the canonical list
  does not expose) are listed in the mapping file so the loss is
  explicit.
- **`confidence` is derived from the OpenXR tracking flag.**
  OpenXR does not expose a per-joint confidence as a float, so the
  adapter uses 1.0 for `TRACKED` and 0.5 for `INFERRED`. The
  canonical schema's consumers are warned not to treat OpenXR
  confidences as calibrated.
- **Coordinate frame conversion.** OpenXR returns poses in the
  reference space (typically `LOCAL` or `STAGE`). The adapter
  converts to the canonical head/device frame; the conversion
  matrix is in the adapter, not the business logic.

### 2.3 ARKit adapters (iOS; `arkit_hand.swift`, `arkit_body.swift`)

ARKit / Vision exposes:

- `VNDetectHumanHandPoseRequest` — hand landmarks from a
  `CVPixelBuffer`. Defines 21 keypoints per hand (one of the two
  vendors the canonical list agrees with).
- `VNDetectHumanBodyPose3DRequest` — 3D body landmarks (iOS 17+).

References:

- Apple. *Vision Framework — Detecting Human Body Poses in 3D.*
  <https://developer.apple.com/documentation/vision/detecting_human_body_poses_in_3d_with_vision>.
- Apple. *Vision Framework — Detecting Human Hand Poses.*
  <https://developer.apple.com/documentation/vision/detecting_hand_poses_with_vision>.

Adapter outline (hand):

```swift
// src/adapters/arkit_hand.swift
import Vision

final class ARKitHandAdapter {
    private let request = VNDetectHumanHandPoseRequest()

    func process(buffer: CVPixelBuffer, timestampNs: Int64) throws -> PoseFrame {
        request.maximumHandCount = 2
        let handler = VNImageRequestHandler(cvPixelBuffer: buffer,
                                            orientation: .up)
        try handler.perform([request])

        var hands: [Hand] = []
        for observation in request.results ?? [] {
            let points = try observation.recognizedPoints(.all)
            var joints: [Joint] = []
            for name in CanonicalHandJoints.ordered {
                guard let p = points[name.vnKey] else {
                    joints.append(Joint(name: name.rawValue,
                                        state: .trackingNone))
                    continue
                }
                // Vision hand pose is 2D image-space. Populate the
                // image_landmark arm of the oneof (NOT metric_position);
                // z = 0 is a placeholder because Vision supplies no
                // depth, and the schema forbids writing it into the
                // metric field.
                joints.append(Joint(
                    name: name.rawValue,
                    imageLandmark: ImageLandmark(x: Float(p.location.x),
                                                 y: Float(p.location.y),
                                                 z: 0),
                    confidence: p.confidence,
                    state: p.confidence > 0.3 ? .trackingTracked
                                              : .trackingInferred))
            }
            hands.append(Hand(side: observation.chirality.side,
                              joints: joints,
                              handednessConfidence: observation.chirality.confidence,
                              // Vision hand pose is 2D image-space;
                              // declare the space so consumers do not
                              // treat normalised image coords as metres.
                              coordinateSpace: .imageNormalized))
        }
        return PoseFrame(timestampNs: timestampNs,
                         hands: hands,
                         adapterVersion: "arkit-hand-v1")
    }
}
```

> **Pin-before-merge note.** Confirm the exact chirality /
> confidence accessor on `VNHumanHandPoseObservation` against
> the iOS 17/18 SDK headers before merging; Apple's naming has
> shifted across releases (e.g., `chirality` is the current
> property; earlier betas exposed `handedness`).

Design notes:

- **ARKit hand pose is 2D by default.** The adapter writes to
  `Joint.image_landmark` (the image-space arm of the schema's
  `oneof`), sets `z = 0` as a placeholder, *and* publishes
  `Hand.coordinate_space = COORDINATE_SPACE_IMAGE_NORMALIZED`.
  Because `metric_position` is left unset, a consumer that reads
  `Joint.metric_position` gets a clear "not set" signal instead
  of a 2D landmark masquerading as metres. Writing 2D landmarks
  into a metric field is a schema lie — the `oneof` plus the
  coordinate-space discriminator make it structurally
  impossible.
- **Vision 3D body pose returns depth.** The body adapter writes
  to `Joint.metric_position` in metres and sets
  `Body.coordinate_space = COORDINATE_SPACE_DEVICE_METRIC`; the
  canonical schema is already 3D-aware.
- **Confidence is a real [0, 1] float from Vision.** No remapping
  is needed, unlike with OpenXR.

### 2.4 MediaPipe adapters (Android; `mediapipe_hand.kt`, `mediapipe_pose.kt`)

MediaPipe Tasks provides `HandLandmarker` and `PoseLandmarker` as
pre-built tasks, each backed by a LiteRT model.

References:

- Google. *MediaPipe Hand Landmarker.*
  <https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker>.
- Google. *MediaPipe Pose Landmarker.*
  <https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker>.
- MediaPipe repo: <https://github.com/google-ai-edge/mediapipe>.

Both tasks emit the 21-joint hand taxonomy and (for pose) the
33-joint BlazePose taxonomy. The pose adapter maps the 33 joints
to the canonical 17.

Adapter outline:

```kotlin
// src/adapters/mediapipe_hand.kt
class MediaPipeHandAdapter(context: Context) {
    private val options = HandLandmarker.HandLandmarkerOptions.builder()
        .setBaseOptions(
            BaseOptions.builder()
                .setModelAssetPath("hand_landmarker.task")
                .build()
        )
        .setNumHands(2)
        .setRunningMode(RunningMode.LIVE_STREAM)
        .setResultListener { result, input ->
            onResult(result, input.timestampMs() * 1_000_000L)
        }
        .build()

    private val landmarker = HandLandmarker.createFromOptions(context, options)

    fun process(frame: MPImage, timestampMs: Long) {
        landmarker.detectAsync(frame, timestampMs)
    }

    private fun onResult(result: HandLandmarkerResult, timestampNs: Long) {
        val hands = result.landmarks().mapIndexed { i, hand ->
            val handedness = result.handedness()[i][0]
            Hand(
                side = if (handedness.categoryName() == "Left") Side.LEFT else Side.RIGHT,
                handednessConfidence = handedness.score(),
                // MediaPipe landmarks are normalised image coords
                // with a wrist-relative pseudo-depth z — not metres.
                coordinateSpace = CoordinateSpace.MEDIAPIPE_LANDMARK,
                joints = hand.mapIndexed { j, lm ->
                    Joint(
                        name = CANONICAL_JOINTS[j],
                        // MediaPipe gives normalised image coords
                        // with a wrist-relative pseudo-depth z.
                        // Populate image_landmark (NOT metric_position):
                        // the oneof prevents consumers from reading
                        // this as a metric 3D position.
                        imageLandmark = ImageLandmark(lm.x(), lm.y(), lm.z()),
                        confidence = lm.visibility().orElse(1.0f),
                        state = TrackingState.TRACKED
                    )
                }
            )
        }
        publish(PoseFrame(timestampNs = timestampNs,
                          hands = hands,
                          adapterVersion = "mediapipe-hand-v1"))
    }
}
```

Design notes:

- **Running mode is `LIVE_STREAM` for AR use.** Image mode on a
  per-frame basis creates a copy; stream mode reuses the task's
  buffers.
- **MediaPipe landmark z is relative to the wrist**, not in
  metres. The adapter writes to `Joint.image_landmark` (NOT
  `metric_position`) and publishes `Hand.coordinate_space =
  COORDINATE_SPACE_MEDIAPIPE_LANDMARK`, so consumers either
  accept the relative scale explicitly or re-project the
  landmarks using the camera intrinsics into `metric_position`
  with `coordinate_space = COORDINATE_SPACE_DEVICE_METRIC`
  before use. The pose adapter does the same for BlazePose
  landmarks.
- **Model versions are pinned.** The `.task` assets live in the
  app's bundle with a documented version string; a silently-
  updated model is a classification-of-gestures regression waiting
  to happen.

### 2.5 Evaluation harness (`eval/run_eval.py`)

Each platform's adapter is evaluated against the dataset the
*vendor itself* publishes where possible, plus an in-app task
success rate.

| Platform | Vendor dataset | In-app metric |
|---|---|---|
| OpenXR (Quest) | No public Meta dataset of hand GT for evaluation. Use FreiHAND <https://lmb.informatik.uni-freiburg.de/projects/freihand/> and InterHand2.6M <https://mks0601.github.io/InterHand2.6M/> as third-party references. | Pinch-gesture success rate on a scripted 10-task UX test |
| ARKit (iOS) | No public Apple GT; use FreiHAND for hands, 3DPW <https://virtualhumans.mpi-inf.mpg.de/3DPW/> or Human3.6M for body (subject to licence) | Same scripted UX test |
| MediaPipe (Android) | MediaPipe's model card reports evaluation on the authors' internal set; replicate with FreiHAND for hands, BlazePose evaluations for body | Same scripted UX test |

The harness reports, per platform:

- **MPJPE** (mean-per-joint position error) in millimetres on the
  reference dataset, using the vendor adapter end-to-end.
- **PCK@5cm** (percentage of joints within 5 cm of ground truth)
  as a complement to MPJPE.
- **In-app success rate** on the scripted UX test, with 95% CI.
- **Latency p50 and p95** per frame, measured in the app on a
  reference device.
- **Battery / thermal** notes — adapters record whether sustained
  operation triggers thermal throttling on the reference device.

> **Pin-before-merge note.** Confirm licence constraints for
> FreiHAND, InterHand2.6M, 3DPW, and Human3.6M for the specific
> use (app evaluation + public reporting) before adopting them in
> production grading. For a learning exercise the reference-set
> constraint is cite-only; for a shipping app the licence review
> is mandatory.

### 2.6 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Govern 1.1** — AI is developed with input from diverse perspectives | Reference datasets are selected to include diverse hand shapes / skin tones / body shapes; adapters cite which sets they evaluate on |
| NIST AI RMF **Measure 2.3** — AI system performance | Per-platform MPJPE + PCK + UX success rate; no cross-platform single number |
| NIST AI RMF **Measure 2.11** — fairness and bias | Reference datasets' demographic coverage is reported; adapters flag known failure modes (e.g., occluded hands, uncommon skin tones) |
| OWASP ML Top 10 **ML06** — model and data provenance | MediaPipe `.task` version pinned; OpenXR runtime version logged; ARKit framework minimum version declared |
| MITRE ATLAS — technique: *Spoof camera input* | The adapter rejects frames older than a threshold and tracks per-joint `TrackingState`, so downstream logic cannot mistake a stale frame for a live one |

Privacy note: hand- and body-pose adapters process live camera
frames. The recipe runs all inference on-device; raw frames do not
leave the device. Both iOS and Android require declarations
(`NSCameraUsageDescription`, `android.permission.CAMERA`) and the
recipe includes those in the README.

---

## 3. Validation steps

1. **Schema round-trip.** For each platform, produce 100 pose
   frames; serialise + deserialise them through the canonical
   schema; assert no fields are lost. A schema that loses
   `handedness_confidence` or `TrackingState` under serialisation
   is a bug waiting to surprise a reviewer.
2. **Joint-mapping unit tests.** Each adapter has a unit test that
   produces a stub input (a known-position fake camera frame or a
   mocked OpenXR tracker) and asserts the canonical output has the
   expected joints at the expected positions. Catches off-by-one
   joint-order bugs, which are the hardest to debug in the field.
3. **Static assertion of joint order.** The canonical joint-name
   list is referenced by name in each adapter; a renamed joint
   fails at build time, not at runtime.
4. **Latency budget.** Measure p95 adapter latency on the
   reference device. Exceeding the frame budget (typically ~22 ms
   for 45 Hz AR passthrough, ~16 ms for 60 Hz handheld AR) fails
   the exercise; the whole point of using the vendor stacks is
   their latency.
5. **Confidence discipline.** For a scripted test where one hand
   is occluded, assert `TrackingState != TRACKED` on the occluded
   joints. An adapter that emits `TRACKED` for joints the vendor
   did not actually see is misleading.
6. **Reference-dataset eval.** Run the harness on FreiHAND and
   3DPW (or declared alternatives) and record MPJPE + PCK. The
   point is not to beat the vendor's number; it is to detect
   silent regressions when an adapter is updated.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Vendor-first** — no attempt to replace the vendor detector | custom model shipped | custom + vendor | vendor-only | vendor-only + justification memo |
| **Canonical schema** — single schema, one joint taxonomy | missing | hand or body | hand + body | hand + body + per-platform mapping files |
| **Tracking-state and confidence** — present and populated | missing | one platform | two platforms | all three platforms |
| **Coordinate / unit discipline** — units declared, frames converted | undocumented | unit-only | units + frames | units + frames + schema invariant test |
| **Evaluation per platform** — vendor-appropriate metric + in-app UX | missing | one platform | two platforms | all three platforms, with CIs |
| **Versioning** — vendor framework / model asset pinned | missing | partial | complete | complete + asset hash in telemetry |
| **Governance + privacy mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS, camera-permission declarations | missing | one | two | all three + privacy declarations |

Automatic failures:

- Returning hallucinated joint positions (e.g., Kalman-filtered
  extrapolation beyond the vendor's tracking window) as
  `TRACKING_TRACKED`.
- A canonical schema whose joint list is a union of three vendors'
  taxonomies with no mapping (i.e., every adapter populates a
  different subset).
- Shipping the raw camera frame off-device for pose inference
  without explicit user consent and the privacy declarations.
- Treating MediaPipe landmark z as metric depth.

---

## 5. Common mistakes

1. **Building a one-size-fits-all model.** Teams often try to
   train a single landmark model that runs on all three platforms.
   This loses access to each platform's depth / stereo hardware
   and is strictly worse than the vendor stacks.
2. **Dropping tracking state.** Downstream UX code pinch-detects
   based on thumb-tip-to-index-tip distance. When the thumb is
   occluded and the adapter emits a hallucinated joint, the
   pinch fires spuriously. `TrackingState != TRACKED` must gate
   the gesture.
3. **Mixing 2D and 3D joints silently.** ARKit `VNDetectHumanHandPoseRequest`
   returns 2D image-space points; MediaPipe's z is relative;
   OpenXR's is metric. The schema forces each adapter to populate
   either `Joint.metric_position` or `Joint.image_landmark` (the
   `oneof` makes it impossible to write to both) and to declare
   `coordinate_space`; an adapter that emits numbers into a field
   whose space it hasn't declared is a bug factory.
4. **Latency measured on the simulator.** iOS Simulator ARKit runs
   on a desktop GPU; Quest Link runs on a desktop GPU. Headline
   latency numbers must come from the device, not the simulator.
5. **Pinning the framework but not the model.** MediaPipe's
   `HandLandmarker.task` asset version matters as much as the
   library version; silent in-app updates can shift joint
   positions by millimetres.
6. **No handedness discipline.** When OpenXR / ARKit / MediaPipe
   each disagree about which hand is "left" (the user's left vs
   the mirrored left), the UX pinch code breaks. The canonical
   schema fixes handedness to the user's left hand (anatomical),
   and each adapter converts.
7. **Benchmarking only on the vendor's own eval set.** Vendor eval
   sets are not adversarial. A third-party set (FreiHAND, 3DPW)
   is the regression gate; the vendor's number is the ceiling.
8. **No permission declarations.** Shipping an AR app without the
   platform-specific camera-usage declaration is a privacy failure
   and will be rejected at store review. The recipe treats this
   as a first-class rubric item.

---

## 6. References

Official platforms and APIs:

- Khronos Group. *OpenXR specification — XR_EXT_hand_tracking.*
  <https://registry.khronos.org/OpenXR/specs/1.0/html/xrspec.html#XR_EXT_hand_tracking>.
- Apple. *Vision Framework — Detecting Human Hand Poses.*
  <https://developer.apple.com/documentation/vision/detecting_hand_poses_with_vision>.
- Apple. *Vision Framework — Detecting Human Body Poses in 3D.*
  <https://developer.apple.com/documentation/vision/detecting_human_body_poses_in_3d_with_vision>.
- Google. *MediaPipe Hand Landmarker (LiteRT).*
  <https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker>.
- Google. *MediaPipe Pose Landmarker (LiteRT).*
  <https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker>.
- Meta. *OpenXR Hand Tracking on Meta Quest.*
  <https://developers.meta.com/horizon/documentation/native/android/mobile-openxr-hand-tracking/>.

Reference datasets:

- Zimmermann, C. et al. *FreiHAND: A Dataset for Markerless
  Capture of Hand Pose and Shape from Single RGB Images.* ICCV
  2019. <https://lmb.informatik.uni-freiburg.de/projects/freihand/>.
- Moon, G. et al. *InterHand2.6M: A Dataset and Baseline for 3D
  Interacting Hand Pose Estimation from a Single RGB Image.* ECCV
  2020. <https://mks0601.github.io/InterHand2.6M/>.
- von Marcard, T. et al. *Recovering Accurate 3D Human Pose in
  the Wild Using IMUs and a Moving Camera (3DPW).* ECCV 2018.
  <https://virtualhumans.mpi-inf.mpg.de/3DPW/>.
- Bazarevsky, V. et al. *BlazePose: On-device Real-time Body Pose
  Tracking.* arXiv 2020. <https://arxiv.org/abs/2006.10204>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Downstream exercises:

- [exercise-06](../exercise-06-perception-contract-to-autonomy-team/SOLUTION.md)
  — the `PoseFrame` schema is the second concrete contract
  published alongside the autonomy-team interface; the two share
  the schema-invariant-test pattern.
