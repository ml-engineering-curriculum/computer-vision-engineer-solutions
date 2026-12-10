# Exercise 06 — ByteTrack and OC-SORT Multi-Object Tracking

Module: `mod-103-detection-segmentation-tracking-production`
Type: implementation exercise (runnable tracker + MOTChallenge evaluation)

---

## 1. Solution overview

The deliverable is a **multi-object tracking (MOT) pipeline** that
converts per-frame detections from the detector in
[exercise-02](../exercise-02-yolo-v11-training-and-deployment-walkthrough/SOLUTION.md)
(or the Faster R-CNN fallback in
[exercise-03](../exercise-03-detectron2-mmdetection-cross-framework-port/SOLUTION.md))
into stable per-object tracks. Two trackers are compared on the same
detector input: **ByteTrack** (Zhang et al., ECCV 2022) and **OC-SORT**
(Cao et al., CVPR 2023). Both are tracking-by-detection with Kalman-filter
motion models; the difference is how low-confidence detections are
re-associated (ByteTrack's second-stage match) and how occlusion recovery
uses observation history (OC-SORT's ORU / OCM / OCR fixes). A third
tracker, BoT-SORT, is documented as an alternative but not scored here.

Output artifacts:

- `track_bytetrack.py` — runs ByteTrack on a video clip + detections JSON.
- `track_ocsort.py` — runs OC-SORT on the same inputs.
- `evaluate_mot.py` — runs TrackEval / `motmetrics` and emits
  HOTA / MOTA / IDF1 per tracker.
- `tracking_report.md` — narrative deliverable that chooses a tracker and
  defends the choice.

---

## 2. Worked implementation

### 2.1 The tracking-by-detection contract

A tracker consumes a sequence of **per-frame detection sets**. Each
detection is `{xyxy, score, class_id}`. The tracker returns a sequence of
**per-frame track sets**; each track adds a stable `track_id`. Contract
rules:

1. **Frame cadence.** The detector and the tracker see the same frame
   order and the same frame cadence. Dropped frames must be marked
   explicitly, not silently skipped.
2. **Class policy.** Both trackers below are **class-agnostic** by default
   — they associate boxes without consulting the class label. If classes
   must not cross (e.g. a person track must never pick up a forklift box
   on occlusion), partition the detections by class **before** passing
   them to the tracker. Record the policy in the model card.
3. **Confidence policy.** ByteTrack splits detections by a `track_thresh`
   and uses the low-confidence pool for a second association pass. Set
   this threshold deliberately based on the detector's score distribution
   on the validation set; do not copy the default blindly.
4. **Kalman-filter state.** Both trackers model `[x, y, aspect, h, dx, dy,
   da, dh]` (ByteTrack-style) or a similar 8-dim state. The state is
   per-track and discarded when the track is lost for more than
   `track_buffer` frames (ByteTrack) / `max_age` frames (OC-SORT).
5. **Output stability.** A track id is stable across frames; it must not be
   reused after the track is deleted. Downstream consumers (counting
   pipelines, re-ID systems) key on this.

### 2.2 ByteTrack runner

ByteTrack is distributed under its official repo and ships as a module
inside Ultralytics (`ultralytics/trackers/byte_tracker.py`) and inside
MMTracking. Use the official module when available; the implementation
below shows the minimal driver on top of the stand-alone package.

```python
# track_bytetrack.py
"""ByteTrack driver: detections.json + frames/ -> tracks.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from yolox.tracker.byte_tracker import BYTETracker


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", required=True,
                        help="per-frame JSON: [{frame, xyxy, score, class_id}, ...]")
    parser.add_argument("--img-size", type=int, nargs=2, default=(1080, 1920),
                        help="(H, W) of the source frames")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--track-thresh", type=float, default=0.5,
                        help="high-confidence split; detections >= this enter the first match")
    parser.add_argument("--track-buffer", type=int, default=30,
                        help="frames a lost track is held before deletion")
    parser.add_argument("--match-thresh", type=float, default=0.8,
                        help="IoU gating for association")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tracker = BYTETracker(
        SimpleNamespace(
            track_thresh=args.track_thresh,
            track_buffer=args.track_buffer,
            match_thresh=args.match_thresh,
            mot20=False,
        ),
        frame_rate=args.fps,
    )

    dets_by_frame: dict[int, list[dict]] = {}
    for d in json.loads(Path(args.detections).read_text()):
        dets_by_frame.setdefault(d["frame"], []).append(d)

    out: list[dict] = []
    frame_ids = sorted(dets_by_frame)
    for frame_id in frame_ids:
        dets = dets_by_frame[frame_id]
        if not dets:
            continue
        xyxy = np.array([d["xyxy"] for d in dets], dtype=np.float32)
        scores = np.array([d["score"] for d in dets], dtype=np.float32)
        # BYTETracker expects (xyxy, score, class) as rows
        inputs = np.concatenate(
            [xyxy, scores[:, None], np.zeros((len(dets), 1), dtype=np.float32)],
            axis=1,
        )
        online_targets = tracker.update(inputs, args.img_size, args.img_size)
        for t in online_targets:
            tlwh = t.tlwh.tolist()
            out.append({
                "frame": frame_id,
                "track_id": int(t.track_id),
                "tlwh": tlwh,
                "score": float(t.score),
            })

    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
```

Flags of consequence:

- `track_thresh` splits the detection pool. A value too high throws away
  recoverable tracks on partial occlusions; a value too low pollutes the
  high-confidence pool with noise. Calibrate on a held-out validation
  video, not on gut feel.
- `track_buffer` is the number of frames a track survives without being
  seen. At 10 FPS, 30 frames = 3 seconds. Longer values recover from
  longer occlusions but cause id-swap risk when a new instance appears in
  roughly the same place.
- `match_thresh` is the IoU gate. Values below ~0.5 produce spurious
  matches in crowded scenes; above ~0.9 they refuse recoverable matches.

### 2.3 OC-SORT runner

OC-SORT is distributed from `noahcao/OC_SORT` and ships inside the
`BoxMOT` library. The API is similar to ByteTrack's.

```python
# track_ocsort.py
"""OC-SORT driver, same contract as track_bytetrack.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ocsort.ocsort import OCSort


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detections", required=True)
    parser.add_argument("--det-thresh", type=float, default=0.3)
    parser.add_argument("--max-age", type=int, default=30)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--iou-threshold", type=float, default=0.3)
    parser.add_argument("--delta-t", type=int, default=3,
                        help="observation-centric time window")
    parser.add_argument("--inertia", type=float, default=0.2)
    parser.add_argument("--use-byte", action="store_true",
                        help="enable BYTE-style second-stage association")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tracker = OCSort(
        det_thresh=args.det_thresh,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_threshold,
        delta_t=args.delta_t,
        inertia=args.inertia,
        use_byte=args.use_byte,
    )

    dets_by_frame: dict[int, list[dict]] = {}
    for d in json.loads(Path(args.detections).read_text()):
        dets_by_frame.setdefault(d["frame"], []).append(d)

    out: list[dict] = []
    for frame_id in sorted(dets_by_frame):
        dets = dets_by_frame[frame_id]
        if not dets:
            continue
        rows = np.array(
            [[*d["xyxy"], d["score"]] for d in dets], dtype=np.float32
        )
        tracks = tracker.update(rows, img_info=None, img_size=None)
        # OC-SORT returns rows of (x1, y1, x2, y2, track_id, [score, class])
        for row in tracks:
            x1, y1, x2, y2, tid = row[:5]
            out.append({
                "frame": frame_id,
                "track_id": int(tid),
                "tlwh": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(row[5]) if row.shape[0] > 5 else None,
            })

    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
```

OC-SORT-specific flags:

- `delta_t` and `inertia` govern the Observation-Centric fixes (ORU, OCM,
  OCR). They are what distinguishes OC-SORT from vanilla SORT on
  occlusion recovery. Follow the paper's defaults for the first run.
- `use_byte=True` layers BYTE's low-confidence pass on top of OC-SORT's
  association. This is sometimes an unambiguous win and sometimes
  neutral; measure.

### 2.4 Evaluation on MOT metrics

The MOT community reports **HOTA**, **MOTA**, and **IDF1**. HOTA (Luiten
et al., IJCV 2021) is the current reference metric; MOTA and IDF1 remain
reported for backwards comparison. The reference evaluator is the
`TrackEval` repository (JonathonLuiten / TrackEval).

```python
# evaluate_mot.py (sketch; calls into TrackEval)
import subprocess
import json
from pathlib import Path


def eval_mot(gt_dir: Path, tracker_results_dir: Path, out: Path) -> dict:
    """
    gt_dir and tracker_results_dir must follow the MOTChallenge layout:
      gt_dir/{SEQ}/gt/gt.txt
      tracker_results_dir/{tracker_name}/data/{SEQ}.txt
    """
    subprocess.check_call([
        "python", "scripts/run_mot_challenge.py",
        "--USE_PARALLEL", "False",
        "--METRICS", "HOTA", "CLEAR", "Identity",
        "--GT_FOLDER", str(gt_dir.parent),
        "--GT_SEQMAP", str(gt_dir / "seqmap.txt"),
        "--TRACKERS_FOLDER", str(tracker_results_dir.parent),
        "--OUTPUT_FOLDER", str(out),
    ])
    summary = json.loads((out / "trackers_summary.json").read_text())
    return summary
```

Report per-sequence HOTA / MOTA / IDF1 for each tracker and the aggregate.
Do not report only the aggregate: MOT regressions typically concentrate on
one or two sequences with crowded or occluded conditions.

### 2.5 `motmetrics` cheap-eval alternative

For a fast inner-loop check without setting up TrackEval, use the pure-Python
`py-motmetrics` package:

```python
import motmetrics as mm

acc = mm.MOTAccumulator(auto_id=True)
for frame in frames:
    gt_ids, gt_boxes = ground_truth_at(frame)
    pr_ids, pr_boxes = predictions_at(frame)
    dist = mm.distances.iou_matrix(gt_boxes, pr_boxes, max_iou=0.5)
    acc.update(gt_ids, pr_ids, dist)

mh = mm.metrics.create()
summary = mh.compute(acc, metrics=["mota", "motp", "idf1", "num_switches"], name="seq")
print(mm.io.render_summary(summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))
```

This yields MOTA / MOTP / IDF1 / id-switches quickly. For HOTA use
TrackEval.

### 2.6 Tracker-choice report (required artifact)

The report names:

1. The detector input (provenance, class list, score distribution).
2. The partitioning policy (per-class or class-agnostic).
3. The chosen tracker and the exact flag values.
4. Per-sequence HOTA / MOTA / IDF1 for both trackers.
5. Known-failure video clips (id-swap on occlusion, lost track on exit /
   re-entry). Hash the clips.
6. Licensing and governance: ByteTrack is **MIT**; OC-SORT is **MIT**;
   TrackEval is **MIT**; MOTChallenge data has its own CC license — do
   not redistribute without checking. Record each.

---

## 3. Validation steps

A tracker pipeline passes review when all of these hold:

1. Both runners accept the same detections JSON schema (frame, xyxy,
   score, class_id). A tracker that depends on an undocumented quirk of
   one detector's output is not portable.
2. Per-sequence HOTA / MOTA / IDF1 are reported for both trackers. The
   aggregate is a summary, not a decision.
3. Flag values deviate from the official defaults only when the report
   names the slice that motivated the deviation.
4. The class-partition policy is explicit. A class-agnostic tracker that
   is used on multi-class detections must either (a) be re-run per
   class, or (b) document the risk of cross-class id-swap.
5. The known-failure clips exist and are named in the report.
6. Licensing attestation names MIT for both trackers and TrackEval, and
   names the dataset license separately.

---

## 4. Rubric

Scored out of 18. 13+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Detection contract** — schema explicit, both trackers consume it | missing | partial | complete | complete + per-class partition policy |
| **Flag discipline** — `track_thresh`, `track_buffer`, `delta_t` named and defended | defaults copied | one named | all named | all named + swept on validation |
| **MOT metrics** — HOTA / MOTA / IDF1 per sequence + aggregate | none | aggregate only | per-sequence | per-sequence + id-swap count + per-slice |
| **Failure-case catalog** — occlusion / re-entry / crowded scene examples | none | one | two+ | two+ + hashed, playable, named in the report |
| **Tool parity** — both trackers run on the same detections set | one tracker | both, with deltas | both, aligned | both + ablation on `use_byte`, `multi-class` |
| **Governance** — licensing, dataset provenance, MITRE ATLAS surface | missing | one | two | three+, mapped to NIST AI RMF Manage |

---

## 5. Common mistakes

1. **Running a class-agnostic tracker on multi-class detections without
   partitioning.** The tracker will happily associate a person box with a
   forklift box across an occlusion if they are spatially close and the
   detector momentarily misses one. Partition by class or accept the risk
   in writing.
2. **Copying the default `track_thresh`.** ByteTrack's default is
   calibrated against the authors' detector on MOT17. Your detector's
   score distribution is different. Set the threshold from the detector's
   score histogram on the validation set.
3. **Reporting MOTA only.** MOTA undercounts id-swaps and overweights
   per-frame miss / false positives. HOTA (Luiten et al., 2021) is the
   current reference metric; report both.
4. **Treating `track_buffer` / `max_age` as a fit parameter.** Larger
   values recover more occlusions but swap identities more often in
   crowded scenes. Record the chosen value and the operational trade-off
   in the model card.
5. **Mixing SORT variants without reading the paper.** ByteTrack, OC-SORT,
   BoT-SORT, StrongSORT, and Deep OC-SORT differ in which stages use
   appearance features vs. motion vs. IoU. Pick one, read the paper, and
   justify.
6. **Forgetting to reset the tracker between clips.** Both trackers hold
   state across `update` calls. Instantiate a fresh tracker per clip, or
   use the library's `reset()` method if one exists.
7. **Not logging id-swaps separately.** HOTA aggregates them; MOTA weights
   them. For a safety-critical track (a person entering a forklift
   zone), the individual id-swap event matters more than the metric.
8. **Ignoring the detector→tracker feedback loop.** NMS tuning on the
   detector changes box stability and therefore tracker performance. If
   the detector is retrained, re-measure MOT metrics; do not assume the
   tracker's previous numbers still hold.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques for evasion at
  inference apply to the detector input stream.

Official project documentation:

- ByteTrack. <https://github.com/ifzhang/ByteTrack>. License: MIT.
- OC-SORT. <https://github.com/noahcao/OC_SORT>. License: MIT.
- BoT-SORT (alternative tracker). <https://github.com/NirAharon/BoT-SORT>.
  License: MIT.
- TrackEval (HOTA / MOTA / IDF1 evaluator).
  <https://github.com/JonathonLuiten/TrackEval>. License: MIT.
- `py-motmetrics`. <https://github.com/cheind/py-motmetrics>. License: MIT.
- MOTChallenge benchmarks. <https://motchallenge.net/>. Data under
  separate license.

Foundational papers:

- Zhang, Y., et al. *ByteTrack: Multi-Object Tracking by Associating
  Every Detection Box.* ECCV 2022 (arXiv:2110.06864).
- Cao, J., et al. *Observation-Centric SORT: Rethinking SORT for Robust
  Multi-Object Tracking.* CVPR 2023 (arXiv:2203.14360).
- Luiten, J., et al. *HOTA: A Higher Order Metric for Evaluating
  Multi-Object Tracking.* IJCV 2021 (arXiv:2009.07736).
- Bewley, A., et al. *Simple Online and Realtime Tracking.* ICIP 2016
  (arXiv:1602.00763). The SORT baseline that both trackers extend.

Cross-references:

- [exercise-02](../exercise-02-yolo-v11-training-and-deployment-walkthrough/SOLUTION.md)
  — the detector that feeds the tracker.
- [exercise-03](../exercise-03-detectron2-mmdetection-cross-framework-port/SOLUTION.md)
  — the Faster R-CNN alternative detector.
- [exercise-05](../exercise-05-sam-and-sam2-promptable-segmentation-pipeline/SOLUTION.md)
  — SAM 2's memory module partially overlaps with tracker functionality
  for the segmentation path.
