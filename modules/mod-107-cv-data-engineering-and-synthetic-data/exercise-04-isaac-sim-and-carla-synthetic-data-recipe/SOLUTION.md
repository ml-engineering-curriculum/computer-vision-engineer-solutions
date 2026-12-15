# Exercise 04 — Isaac Sim / CARLA Synthetic-Data Recipe

Module: `mod-107-cv-data-engineering-and-synthetic-data`
Type: design exercise (simulator-choice memo + reproducible generation
recipe + sim-to-real transfer plan + grading rubric)

---

## 1. Solution overview

The deliverable is a **simulator-grounded synthetic-data recipe**: a
decision memo that commits to one simulator (Isaac Sim or CARLA) for
one task, a reproducible generation recipe (scene parameters, domain
randomisation knobs, camera / sensor configuration), and a sim-to-real
transfer plan with a measurable success criterion on real data.

Unlike exercise-03's diffusion augmentation, simulator-generated data is
*physically consistent* — geometry, kinematics, lighting, and sensor
noise are produced by a simulator with a known forward model. That is
its advantage (labels are free and perfect) and its weakness (the
simulator's forward model is not the real world's). The exercise is
about designing the recipe so sim-to-real transfer is testable, not
assumed.

Two running examples (the memo commits to *one*):

- **Isaac Sim recipe**: indoor-robot perception, same task as
  exercise-01. Isaac Sim is NVIDIA's robotics simulator built on
  Omniverse; it supports USD scene description, photoreal rendering
  (RTX path tracing), per-instance 2D / 3D box and semantic / instance
  segmentation ground truth, and PhysX-based dynamics. Replicator is
  the Python API for scripted scene randomisation and data output.
- **CARLA recipe**: outdoor autonomous-driving perception (not the
  indoor robot). CARLA is an open-source urban-driving simulator built
  on Unreal Engine; it ships towns, vehicles, pedestrians, and a
  Python client API for scenario scripting, sensor placement, and data
  capture (RGB, depth, semantic seg, LiDAR, IMU, GNSS).

The recipe applies regardless of simulator; where behaviour diverges
is called out. The worked example in §2 is Isaac Sim because that is
what the running module task (indoor service robot) actually needs.

Dependencies on the rest of the module:

- Ontology and class list from
  [exercise-01](../exercise-01-labelling-platform-choice-and-ontology-governance/SOLUTION.md).
  The simulator class list is generated *from* the ontology, never the
  other way round.
- Synthetic frames land in the dataset version from
  [exercise-05](../exercise-05-dvc-and-fiftyone-dataset-version-and-analysis/SOLUTION.md)
  under a `split=synthetic_sim` partition — separate from the
  `split=synthetic` (diffusion) and real splits, so real / diffusion /
  simulator are all independently ablatable.
- The datasheet in
  [exercise-06](../exercise-06-datasheets-for-one-production-dataset/SOLUTION.md)
  documents the simulator, its version, its asset licences, and the
  domain-randomisation ranges in the dataset's provenance.

Output artifacts:

- `simulator_decision.md` — the comparison and the committed choice.
- `scene_recipe.yaml` — scene composition, class → USD asset map, DR
  ranges, sensor config, number of frames.
- `generate_scenes.py` — the Replicator (or CARLA client) script that
  consumes `scene_recipe.yaml` and writes images + COCO-shaped
  labels + the per-frame provenance record.
- `sim2real_plan.md` — the measurement protocol that proves the
  synthetic set actually helps on real data.

---

## 2. Worked implementation (Isaac Sim example)

### 2.1 Simulator choice

| Dimension | Isaac Sim (NVIDIA) | CARLA (open source) |
|---|---|---|
| **Primary domain** | Robotics, warehouse / indoor / manipulation | Urban driving |
| **Scene description** | USD (Pixar / Omniverse) | Unreal maps + Python scenarios |
| **Rendering** | RTX path tracing + ray tracing; photoreal | Unreal rasterisation + post-process; stylised photoreal |
| **Physics** | PhysX | PhysX (via Unreal) |
| **Programmatic DR** | Omniverse Replicator Python API | CARLA Python client + Scenario Runner |
| **Ground truth annotations** | 2D box, 3D box, semantic / instance segmentation, depth, normals, occlusion, keypoints (joint positions via rigging) | 2D box (via post-process), semantic / instance segmentation, depth, LiDAR, GNSS |
| **Sensor models** | RGB (RTX), depth, segmentation, lidar, IMU, GNSS; realistic noise modelling via plugins | RGB, depth, semantic seg, LiDAR, Radar, IMU, GNSS; noise and intrinsics configurable |
| **Determinism** | Seeded; same seed + same scene config → same frames | Seeded; same seed + same scenario → same frames (subject to engine-version pinning) |
| **Licence** | NVIDIA EULA; free for research and development, commercial terms via NVIDIA | MIT |
| **Scale-out** | Omniverse Cloud or on-prem Omniverse; multi-GPU rendering | Containerised, easy headless scale-out |
| **Where it bites** | Vendor lock-in on USD + Omniverse; RTX GPUs required for photoreal | Styling gap from real-world photos; stylised shading hurts some down-stream features |

Decision for the indoor-robot task: **Isaac Sim**.

Rationale:

1. The task is indoor robotics; Isaac Sim is built for exactly that
   scene class and ships USD content that matches.
2. The ontology requires dense semantic segmentation on floor types;
   Replicator exposes semantic segmentation as a first-class output.
3. Path-traced indoor lighting matches real homes better than CARLA's
   Unreal-based rasteriser for this domain.
4. The team already has RTX hardware; Isaac Sim's hardware requirement
   is satisfied.

For the alternate example (outdoor driving), the reverse argument
holds: CARLA is the committed choice.

### 2.2 Scene recipe (`scene_recipe.yaml`)

The recipe is a single declarative file. The generator script is
deliberately a *consumer* of this file so reviewers diff recipe
changes, not generator code.

```yaml
# scene_recipe.yaml
recipe_version: 2026.12.0
simulator: isaac_sim
isaac_sim_version: 2024.1.0           # major.minor.patch, matches EULA-accepted build
usd_content_bundle: residential_v3     # pinned asset bundle hash below
asset_bundle_sha256: <64-hex>
ontology_version: 2026.12.0            # must match the dataset version
render_mode: rtx_pathtraced
total_frames: 20000
seed: 1337

sensors:
  rgb:
    resolution: [1920, 1080]
    intrinsics_model: pinhole
    focal_mm: 4.8
    sensor_width_mm: 6.17
    noise:
      shot_noise: true
      read_noise_std_e: 2.0
  depth:
    resolution: [1920, 1080]
  semantic_segmentation:
    resolution: [1920, 1080]
    palette: ontology_v2026.12.0.palette.json
  instance_segmentation:
    resolution: [1920, 1080]

scenes:
  - name: living_room
    weight: 0.35
    base_asset: scenes/living_room.usd
    randomisation:
      floor:
        choices: [floor_hard_oak, floor_hard_tile, floor_soft_carpet_beige, floor_soft_carpet_grey]
      lighting:
        time_of_day: {min: 06:00, max: 22:00}
        color_temp_K: {min: 2700, max: 6500}
        intensity_lux: {min: 50, max: 1500}
      camera_pose:
        robot_height_m: {min: 0.28, max: 0.42}  # service-robot eye line
        pitch_deg: {min: -10, max: 10}
        yaw_deg: {min: 0, max: 360}
      object_placement:
        person: {count: {min: 0, max: 3}, poses: [standing, sitting, walking]}
        dog: {count: {min: 0, max: 2}}
        # ... all 14 detection classes
      occlusion_props:
        count: {min: 0, max: 8}
        library: props/clutter/*.usd

  - name: kitchen
    weight: 0.25
    # ...

  - name: hallway
    weight: 0.20
    # ...

  - name: bedroom
    weight: 0.20
    # ...

label_mapping:
  # Mapping from USD semantic label strings to ontology IDs.
  # Generated by tools/ontology_to_isaac_labels.py; do NOT hand-edit.
  file: generated/isaac_label_map.json

output:
  images_per_scene: proportional_to_weight
  format: png
  labels_format: coco
  write_provenance: true
```

Design points:

- **Determinism depth.** Simulator version, asset bundle hash, seed,
  and ontology version are all pinned. Replaying the recipe on a
  different Isaac Sim build is *not* guaranteed to be bit-identical —
  renderers change — so the dataset version in exercise-05 pins the
  simulator build hash too.
- **Randomisation grounded in reality.** Lighting ranges correspond to
  realistic residential lux values (not "0–100000 lux, uniformly").
  Camera height corresponds to a service-robot eye line. Nothing
  random is random for its own sake; every range has a physical
  justification in the recipe comments.
- **Weighted scene sampling.** Scene weights are chosen to match the
  deployment distribution (e.g., living rooms are where the robot
  spends most of its wall-clock time). Equal weighting over-samples
  rare scenes in training.
- **Label map is generated.** Same contract as exercise-01: a Python
  script reads `ontology.yaml` + the asset bundle, emits
  `isaac_label_map.json`. Mismatches are a hard error.

### 2.3 Generator (`generate_scenes.py`) — Isaac Sim / Replicator

```python
# generate_scenes.py
"""Consume scene_recipe.yaml, drive Isaac Sim Replicator, emit a COCO
dataset + provenance sidecars.

Run under Isaac Sim's Python environment:
  $ISAAC_SIM/python.sh generate_scenes.py --recipe scene_recipe.yaml

Structure follows Replicator's writer pattern: register randomisers,
hook semantic data to the output writer, run N frames.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import omni.replicator.core as rep
import yaml

from provenance import write_record  # same contract as exercise-03


def deterministic_seed(recipe: dict, frame_idx: int) -> int:
    h = hashlib.sha256(
        f"{recipe['recipe_version']}:{frame_idx}:{recipe['seed']}".encode()
    ).digest()
    return int.from_bytes(h[:4], "big")


def build_scene_graph(scene_cfg: dict, label_map: dict):
    """Instantiate the scene's USD, register randomisers per field."""
    stage = rep.create.stage_from_url(scene_cfg["base_asset"])
    # Each randomisation key below registers a Replicator distribution
    # that fires on every "on_frame" trigger.
    r = scene_cfg["randomisation"]

    with rep.trigger.on_frame(num_frames=scene_cfg["num_frames"]):
        # Lighting
        with rep.utils.get_usd_context():
            rep.modify.attribute(
                "/World/SkyLight.inputs:intensity",
                rep.distribution.uniform(
                    r["lighting"]["intensity_lux"]["min"],
                    r["lighting"]["intensity_lux"]["max"],
                ),
            )
            rep.modify.attribute(
                "/World/SkyLight.inputs:color_temperature",
                rep.distribution.uniform(
                    r["lighting"]["color_temp_K"]["min"],
                    r["lighting"]["color_temp_K"]["max"],
                ),
            )

        # Camera
        rep.modify.pose(
            "/World/Camera",
            position=rep.distribution.uniform((-3, r["camera_pose"]["robot_height_m"]["min"], -3),
                                              ( 3, r["camera_pose"]["robot_height_m"]["max"],  3)),
            rotation=rep.distribution.uniform(
                (r["camera_pose"]["pitch_deg"]["min"], r["camera_pose"]["yaw_deg"]["min"], 0),
                (r["camera_pose"]["pitch_deg"]["max"], r["camera_pose"]["yaw_deg"]["max"], 0),
            ),
        )

        # Object placement — each ontology detection class
        for cls_name, spec in r["object_placement"].items():
            k = rep.distribution.uniform(spec["count"]["min"], spec["count"]["max"])
            rep.create.from_usd_folder(
                path=f"assets/{cls_name}", count=k,
                semantic_label=cls_name,  # key for the label map
            )

        # Clutter props as occluders
        rep.create.from_usd_folder(
            path="assets/props/clutter",
            count=rep.distribution.uniform(
                r["occlusion_props"]["count"]["min"],
                r["occlusion_props"]["count"]["max"],
            ),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recipe = yaml.safe_load(Path(args.recipe).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    label_map = json.loads(Path(recipe["label_mapping"]["file"]).read_text())

    # Replicator writer: COCO shape + semantic / instance masks.
    writer = rep.WriterRegistry.get("BasicWriter")
    writer.initialize(
        output_dir=str(out_dir),
        rgb=True, bounding_box_2d_tight=True,
        instance_segmentation=True, semantic_segmentation=True,
        colorize_semantic_segmentation=False, semantic_filter_predicate="class:*",
    )

    for scene_cfg in recipe["scenes"]:
        scene_cfg = dict(scene_cfg)
        scene_cfg["num_frames"] = int(scene_cfg["weight"] * recipe["total_frames"])
        rep.orchestrator.set_seed(deterministic_seed(recipe, 0))
        build_scene_graph(scene_cfg, label_map)
        writer.attach([rep.utils.get_camera("/World/Camera")])
        rep.orchestrator.run()

    # Convert Replicator output to COCO + provenance pass.
    for frame_path in sorted(out_dir.glob("rgb_*.png")):
        write_record(frame_path, dict(
            recipe_version=recipe["recipe_version"],
            simulator="isaac_sim",
            isaac_sim_version=recipe["isaac_sim_version"],
            asset_bundle_sha256=recipe["asset_bundle_sha256"],
            ontology_version=recipe["ontology_version"],
            render_mode=recipe["render_mode"],
            seed=recipe["seed"],
            sha256=hashlib.sha256(frame_path.read_bytes()).hexdigest(),
            scene=parse_scene_from_name(frame_path.name),
            frame_index=parse_index_from_name(frame_path.name),
        ))


if __name__ == "__main__":
    main()
```

What this script *does not* do (on purpose):

- Mix synthetic and real splits (handled by exercise-05).
- Define success (handled by the sim-to-real plan below).
- Skip the provenance step on failure (fail closed, not open).

### 2.4 Sim-to-real transfer plan (`sim2real_plan.md`)

```markdown
# Sim-to-real plan — indoor service robot, v2026.12

Hypothesis: training on sim-only degrades real-val mAP by ≥ 15 points
vs. the real-only baseline; training on real + sim (sim down-weighted
0.3 on long-tail classes only, same structure as exercise-03) closes
≥ 50% of that gap *and* improves long-tail recall by ≥ 2 absolute
points at matched head-class mAP.

Variants:
  R.  Real-only baseline (same as exercise-03's variant A).
  S.  Sim-only (sanity floor; expected to lose).
  RS. Real + sim (sim weight 0.3, long tail only).
  RSD. Real + sim + diffusion (merges exercise-03 variant C).

Metrics (all on REAL validation):
  - mAP@0.5 overall and per class.
  - Minority-slice recall (dark-skinned subjects in low light).
  - Floor-class semantic IoU.

Sim-to-real gap diagnosis:
  - If S lags R by >> 15 points, the domain gap is too large — iterate
    on DR ranges or add exercise-03 diffusion restyling pass over sim
    frames before training.
  - If RS lags R, the simulator is actively hurting; do not ship.
    Record the outcome in the datasheet and the module memo.

Governance (NIST AI RMF Measure 2.11, Govern 1.5):
  - Simulator version, asset-bundle hash, and DR ranges are part of
    the dataset version's provenance.
  - Asset licences (USD content) are tracked; anything with a
    non-commercial clause is excluded if the target deployment is
    commercial.
  - Any human-likeness asset (person characters, faces) is reviewed
    for bias representation; documented in exercise-06.
```

### 2.5 Governance / supply-chain mapping

| Risk | Where it's addressed |
|---|---|
| NIST AI RMF Govern 1.5 — IP / licensing | Asset bundle hash + per-asset licence recorded; EULA-pinned simulator version |
| NIST AI RMF Map 2.3 — dataset content | Scene weights + DR ranges in the recipe |
| NIST AI RMF Measure 2.11 — fairness implications | Human-likeness assets reviewed; minority-slice metric in the s2r plan |
| OWASP ML Top 10 ML02 — data poisoning | Asset bundle is content-addressed (sha256); recipe is version-controlled |
| OWASP ML Top 10 ML06 — data provenance | Per-frame sidecars identical in shape to exercise-03 |
| MITRE ATLAS — supply chain | Simulator binary + asset bundle pinned; "latest" is never used |

---

## 3. Validation steps

1. **Recipe → frames determinism.** Running `generate_scenes.py` twice
   with the same `scene_recipe.yaml` and the same Isaac Sim version
   must yield identical sha256 per frame. If not, the seed path (or
   Replicator's RNG state) is unpinned.
2. **Label-map correctness.** For 20 random frames, overlay the
   emitted 2D boxes on the RGB image. Every box must correspond to
   the expected class in the ontology. A one-pixel mismatch on the
   label map (ontology ID 7 ↔ asset "dog" vs. "doorway") breaks all
   downstream training silently.
3. **DR coverage.** Histogram the realised distributions (lighting,
   pose, object counts) across 1 000 generated frames. They should
   match the configured distributions within sampling tolerance. A
   silent deviation (e.g., only morning lighting) means a randomiser
   is misconfigured.
4. **Sim-to-real floor test.** Train Variant S (sim-only); it must
   produce *recognisable* predictions on real val frames (non-trivial
   mAP, even if low). If mAP is near zero, the sim rendering is far
   enough from real that even this low bar fails; iterate on
   rendering / DR before investing in RS.
5. **Asset licence check.** CI parses the asset bundle manifest and
   verifies every asset has a licence string in an allow-list. Missing
   or non-allowed licence → build fails.
6. **Split separation.** The `split=synthetic_sim` label is present on
   every emitted frame; exercise-05 refuses to merge if the split
   label is absent.
7. **Replay cross-build.** On a *different* Isaac Sim minor version
   (e.g., 2024.1.0 → 2024.1.1), accept that bit-level sha256 may
   change, but per-class statistics (count distributions, lighting)
   must stay within tolerance. If they drift, the recipe is leaning
   on an undocumented engine behaviour.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Simulator choice** — defended against the alternative, task-grounded | ad-hoc | one option named | both compared | both compared + task-matched rationale |
| **Recipe as data** — scene, DR, sensors live in a committed file | hard-coded in script | partial config | full recipe | full recipe + generator refuses to run without it |
| **Determinism depth** — simulator version, asset hash, seed all pinned | seed only | seed + simulator | seed + simulator + assets | seed + simulator + assets + ontology version |
| **Ontology-driven labels** — simulator class list generated from ontology | hand-written | generated once | generated + checked | generated + checked + CI enforcement |
| **DR ranges grounded** — physical justification for every range | uniform-everywhere | some ranges | ranges with notes | ranges + physical justification + deployment-weighted scene sampling |
| **Sim-to-real plan** — real-val mAP is the arbiter, with a gap hypothesis | hoped-for | mAP on sim val | mAP on real val | mAP on real val + gap hypothesis + variants ablated |
| **Governance evidence** — asset licence, simulator EULA, provenance sidecar | missing | partial | full | full + CI allow-list enforced |

Automatic failures:

- Simulator version or asset bundle not pinned.
- Success measured on sim validation (within-distribution) instead of
  real validation.
- Missing per-frame provenance.

---

## 5. Common mistakes

1. **"Simulator ≈ reality."** Rendering looks great; you ship on sim
   data; real deployment fails on floor types the DR did not sample.
   Always measure on real validation, no exceptions.
2. **Uniform-everything domain randomisation.** Sampling lighting
   uniformly over 0–100 000 lux produces a dataset dominated by
   impossibly bright or impossibly dark frames; real-world intensity
   is bimodal (day vs. artificial) within a bounded range. DR is
   randomisation *within a realistic manifold*, not raw uniform noise.
3. **Mismatched label semantics.** The simulator's asset tagged
   `"carpet"` corresponds to ontology ID `floor_soft` — but the label
   map was written by hand and used the wrong ID for `floor_hard`.
   Every simulator frame mislabels the floor; the detector learns the
   wrong class. Generated label maps + validation step §3.2 are the
   defence.
4. **Taking Replicator's `BasicWriter` output as production-ready.**
   Replicator's default COCO format has well-known quirks (e.g., the
   per-image file structure, how occluded objects are reported). Writing
   a tiny converter from Replicator's native schema to the project's
   canonical COCO shape (same as real-data exports from
   exercise-01) is required; do not consume the raw writer output.
5. **Mixing simulator versions across the dataset.** Different Isaac
   Sim minor versions can render the same scene differently. A
   dataset built across versions becomes impossible to re-derive; pin
   the version per dataset.
6. **Asset licence drift.** Omniverse's content library has a mix of
   licence postures; some assets are permitted for research but not
   for shipped products. "We rendered with the free assets" is not
   proof; the asset manifest + CI allow-list is.
7. **Modelling only daytime.** Service robots see mornings, evenings,
   and artificial-light-only nights. If the recipe's lighting range
   collapses to daytime, the trained model fails on real evening
   captures. Match DR ranges to deployment conditions, not to what
   looks good in the viewport.
8. **Human-likeness bias.** USD character libraries are
   famously-non-diverse. Using them without curation produces a model
   that over-fits to a narrow demographic. Document the character
   roster in the datasheet; supplement with additional assets where
   gaps exist.
9. **Simulator as substitute for consent.** Synthetic humans do not
   require consent, but they also do not substitute for consented
   real humans in deployment risk evaluation. The s2r plan must
   include real-data fairness checks on the deployment distribution.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Map 2.3
  (dataset content), Measure 2.11 (fairness implications), and
  Govern 1.5 (IP / licensing) directly shape the recipe artifacts.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (Data Poisoning) and ML06 (Model and Data Provenance) frame the
  content-addressed asset bundle and recipe-pinning requirements.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain compromise
  techniques apply to pretrained simulator binaries and asset bundles.

Reference implementations and project documentation:

- NVIDIA. *Isaac Sim documentation.*
  <https://docs.omniverse.nvidia.com/isaacsim/latest/>. Scene composition,
  USD content, rendering modes.
- NVIDIA. *Omniverse Replicator documentation.*
  <https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html>.
  Python API for randomisers, writers, and ground-truth annotation types
  used in `generate_scenes.py`.
- CARLA simulator. *CARLA documentation.* <https://carla.readthedocs.io/>.
  Python client API, sensors, scenario runner — used as the alternate
  recipe for the outdoor driving case.
- Pixar. *Universal Scene Description (USD) specification.*
  <https://openusd.org/>. The scene-description format Isaac Sim uses.

Foundational references on domain randomisation and sim-to-real:

- Tobin, J. et al. *Domain Randomization for Transferring Deep Neural
  Networks from Simulation to the Real World.* IROS 2017. The original
  DR formulation the recipe's randomiser ranges are grounded in.
- Dosovitskiy, A. et al. *CARLA: An Open Urban Driving Simulator.*
  CoRL 2017. The CARLA companion to the Isaac Sim recipe.
- Richter, S. et al. *Playing for Data: Ground Truth from Computer
  Games.* ECCV 2016. Early precedent for simulator-generated
  perception data and the domain-gap discipline.
