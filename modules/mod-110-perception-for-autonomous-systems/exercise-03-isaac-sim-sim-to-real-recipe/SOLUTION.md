# Exercise 03 — Isaac Sim Sim-to-Real Recipe

Module: `mod-110-perception-for-autonomous-systems`
Type: implementation recipe (synthetic-data pipeline + domain
randomization config + sim-vs-real evaluation harness + grading
rubric)

---

## 1. Solution overview

The deliverable is a **sim-to-real recipe** that uses NVIDIA Isaac
Sim / Isaac Lab to generate synthetic driving scenes, trains the
BEV + occupancy stack from
[exercise-02](../exercise-02-bev-and-occupancy-prediction-recipe/SOLUTION.md)
on them, and measures the resulting *sim-to-real gap* on the
nuScenes split used in
[exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md).

The recipe's job is to ground three sim-to-real ideas:

1. **Synthetic data is not a dataset — it is a *distribution*.**
   The thing the team owns is the generator and its
   randomization parameters, not the particular 50k frames it
   emitted on Tuesday.
2. **Domain randomization is the first lever, not photorealism.**
   Varying lighting, textures, camera pose, and object placement
   closes a large fraction of the gap before any style-transfer
   or GAN-based refinement is attempted.
3. **The sim-to-real gap is a number, not a narrative.** The
   recipe reports `Δ_sim→real = metric(trained on real) − metric(trained on sim, evaluated on real)` on
   the same frozen nuScenes split, with a confidence interval.

Design claims the recipe commits to:

1. **One generator, three mix ratios.** The recipe trains the same
   model at `sim-only`, `real-only`, and `50/50 sim+real`. A single
   mix ratio is a point measurement; three points are a curve.
2. **Randomization parameters live in a pinned config.** The
   randomization is not "turned up until results get better."
   Every value is in the Isaac Lab config and is versioned.
3. **Evaluation is on real data only.** A sim-to-sim validation
   number is useful for sanity but is *never* the headline. The
   headline is nuScenes-eval on real sensors.
4. **The generator's assets are versioned.** USD scenes, HDRI
   environments, and vehicle meshes are referenced by hash. A
   silently-updated asset breaks reproducibility of the sim-only
   baseline.

Output artifacts (all in-repo):

- `src/sim/isaac_scene.py` — Isaac Sim / Isaac Lab scene definition
  (loads the USD stage, instantiates the ego vehicle, cameras,
  LiDAR, and dynamic traffic).
- `src/sim/randomize.py` — the domain-randomization config +
  per-episode randomizer.
- `src/sim/exporters.py` — writes frames in nuScenes-compatible
  JSON so the exercise-01 loader works unchanged.
- `src/eval/sim_to_real_report.py` — computes `Δ_sim→real` and
  writes the report consumed by the SOTIF evidence slice in
  [exercise-05](../exercise-05-iso-26262-sotif-r157-engineering-slice/SOLUTION.md).
- `configs/sim_mini.yaml` — frozen Isaac Lab + export config.
- `README.md` — how to run the generator and the three training
  variants.

---

## 2. Worked implementation

### 2.1 Why Isaac Sim / Isaac Lab

Isaac Sim is NVIDIA's robotics simulator built on Omniverse and
PhysX; Isaac Lab is the robotics-research framework layered on top
of it, which provides the scene-management, randomization, and
RL-training APIs that the recipe uses.

- Isaac Sim documentation:
  <https://docs.isaacsim.omniverse.nvidia.com/>.
- Isaac Lab documentation:
  <https://isaac-sim.github.io/IsaacLab/>.

The recipe uses Isaac Lab because it ships a published,
documented `DomainRandomizationManagerCfg` (or equivalent — check
the pinned version), which keeps the randomization vocabulary
honest.

> **Pin-before-merge note.** Confirm the exact name of Isaac
> Lab's domain-randomization configuration primitive against the
> version pinned in `configs/sim_mini.yaml`. The public docs use
> a `randomization`/`events` taxonomy that evolves between minor
> releases; pin the version before merging the walkthrough.

The alternatives the recipe does not pick, and why:

- **CARLA.** Mature, open-source, widely used for research. The
  recipe acknowledges CARLA is a valid substitute and provides a
  stub `src/sim/carla_backend.py` for teams already on CARLA. The
  reason the headline uses Isaac Sim is the tighter asset pipeline
  via USD, which the module's data-engineering sibling
  (mod-107) also standardises on.
- **Pure Blender / Unity.** Usable, but the randomization and
  sensor-simulation APIs need to be re-authored; the recipe would
  not be a recipe.

### 2.2 Scene definition (`isaac_scene.py`)

```python
# src/sim/isaac_scene.py  (sketch)
"""
A minimal Isaac Lab scene that mirrors the nuScenes sensor rig:
  - 6 surround cameras (CAM_FRONT, CAM_FRONT_LEFT, etc.) at the
    nuScenes extrinsics, resolution 1600x900 downscaled on export.
  - 1 32-beam LiDAR at the nuScenes roof mount.
  - Ego-vehicle + traffic agents scripted along recorded trajectories
    or sampled from a layout generator.

The scene is configured ONCE here; randomization goes in
`randomize.py`. Keeping the two apart is how the recipe proves
that the same scene, with different randomizations, produces the
training-distribution change.
"""

from isaaclab.envs import ManagerBasedEnv
# (actual symbol names depend on the pinned Isaac Lab version;
#  see configs/sim_mini.yaml for the pin.)


def build_scene(cfg):
    # 1. Load the USD stage (e.g., a parameterised urban layout).
    # 2. Attach sensors with nuScenes-matching extrinsics.
    # 3. Spawn traffic agents from the layout generator.
    # 4. Return a scene handle the exporter can step().
    ...
```

The key properties the scene definition pins:

- **Extrinsics match nuScenes.** Camera and LiDAR extrinsics on the
  synthetic ego are the same as the nuScenes ones from the
  exercise-01 loader. If the sim rig differs from the real rig,
  the model learns a rig the real robot does not have.
- **Resolution and timing match.** Camera resolution and the
  LiDAR scan period are matched to the nuScenes values at export
  time. Cheaper resolutions are allowed for faster training, but
  the eval export must match.
- **The USD stage is referenced by hash.** The `isaac_scene.py`
  consumes a stage URI with an attached version/hash; silently
  updating the USD breaks reproducibility.

### 2.3 Randomization (`randomize.py`)

The randomization follows the domain-randomization formulation of
Tobin, J. et al. *Domain Randomization for Transferring Deep
Neural Networks from Simulation to the Real World.* IROS 2017
<https://arxiv.org/abs/1703.06907>: train on a distribution of
simulated environments broad enough that the real world looks
like just another sample from the distribution.

The recipe's randomization axes:

| Axis | Range | Why |
|---|---|---|
| Sun azimuth | `[0°, 360°)` uniform | matches the full day of possible sun positions |
| Sun elevation | `[−20°, 70°]` uniform | includes dusk and overhead sun |
| HDRI environment | sample from a set of ≥16 HDR skies | matches cloud / overcast / clear variation |
| Camera exposure | `±1.5 EV` uniform | real cameras auto-expose; sim should too |
| Material albedo | `±20%` multiplicative per material | matches paint and road-marking variation |
| Object scale on vehicles | `±5%` per axis | matches intra-model variation |
| Ego-pose perturbation | `±2°` yaw at episode start | discourages overfitting to perfectly-calibrated extrinsics |
| Traffic density | `[0.5, 2.0]×` the baseline layout | varies the number of vehicles and pedestrians |
| Pedestrian clothing albedo | `uniform(color_palette)` | pedestrian variation is where the real dataset is thin |

```yaml
# configs/sim_mini.yaml excerpt
randomization:
  sun_azimuth:    { type: uniform, low: 0,    high: 360 }
  sun_elevation:  { type: uniform, low: -20,  high: 70 }
  hdri_env:       { type: choice, values_file: assets/hdri_sky.txt }
  camera_ev:      { type: uniform, low: -1.5, high: 1.5 }
  material_scale: { type: uniform_per_mat, low: 0.8, high: 1.2 }
  traffic_density:{ type: uniform, low: 0.5, high: 2.0 }
  ego_yaw_jitter: { type: uniform, low: -0.0349, high: 0.0349 }  # ±2°

generator:
  seed: 20261219
  frames_per_episode: 400
  episodes: 50                 # -> 20k frames for the mini recipe
  export_format: nuscenes_v1.0
  stage_uri: "omniverse://localhost/Projects/sim2real/urban_v3.usd#sha256:<pinned>"
```

Two design choices to flag:

1. **Randomize structure, not pixels.** The recipe does not add
   noise directly to the rendered pixels. Pixel noise is useful
   for data augmentation at training time, but as a sim-to-real
   lever it confounds the model's learning of lighting and
   materials. Randomize the lighting and materials; let the
   renderer produce the pixels.
2. **Ego-pose perturbation is small but non-zero.** A model trained
   on a perfectly-calibrated rig fails on the real robot the first
   time calibration drifts. The ±2° yaw jitter is a cheap way to
   force the model to be robust to small extrinsics errors.

### 2.4 Export to nuScenes format (`exporters.py`)

The exporter writes synthetic episodes to disk in a format the
exercise-01 nuScenes loader consumes without modification. This is
a deliberate design choice:

- Training pipeline is the same code regardless of real/sim source.
- A/B evaluation on the same eval harness is trivial.
- Downstream exercises don't learn a second data format.

Fields the exporter produces per sample:

- `sample` records with `prev` / `next` chaining.
- `sample_data` entries for each camera + LiDAR, pointing at the
  rendered PNG / PCD files.
- `calibrated_sensor` entries with the sim rig's intrinsics +
  extrinsics (matching nuScenes conventions: translation + rotation
  as a quaternion, LiDAR frame as the sensor origin).
- `ego_pose` entries from the Isaac-Sim scene.
- `sample_annotation` records for each dynamic object the scene
  owns, in the nuScenes box format (centre, size, rotation).

The exporter runs a round-trip test on every episode: load the
written files with the `nuscenes-devkit`, verify the devkit opens
the mini-version without errors, and reject the episode otherwise.
A silent format break is the most common sim-to-real pipeline bug.

### 2.5 Sim-to-real evaluation (`sim_to_real_report.py`)

Three training runs, same model architecture, same evaluation
split:

| Run | Training data | Eval data | Purpose |
|---|---|---|---|
| `real-only` | nuScenes `train` split within `v1.0-trainval` (via `nuscenes.utils.splits.train`) | nuScenes `val` split | ceiling |
| `sim-only` | 20k synthetic frames | nuScenes `val` split | baseline |
| `mixed-50` | 50/50 real (`train` split) + synthetic | nuScenes `val` split | combined |

Training *must* use the official `train` scene list from the
devkit, not the full `trainval` superset. `trainval` is the union
`train ∪ val`, so training on `trainval` leaks every evaluation
scene into the real-only baseline — invalidating the reported
Δ<sub>sim→real</sub> and the mixed-vs-real decision below. The
mixed run pulls its real half from the same `train` split.

The report records, per run:

- NDS and mAP from the nuScenes devkit, with 1,000-sample bootstrap
  CI. (Protocol: same as
  [exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md).)
- `Δ_sim→real = NDS(real-only) − NDS(sim-only)`, with CI from
  the bootstrap replicates.
- A per-class breakdown — some classes (large vehicles) close
  faster than others (pedestrians).

The report also asks one specific question: *does the mixed run
beat the real-only run?* If yes by a statistically significant
margin, the synthetic data is paying its weight. If no, the
recipe records the result honestly and moves on; sim-only
pretraining followed by a real-data finetune is the fallback.

```python
# src/eval/sim_to_real_report.py  (sketch)
import json


def generate_report(real_eval, sim_eval, mixed_eval, out_path):
    def ci(x):
        # Bootstrap 95% CI on NDS over the detection matches.
        ...
    report = {
        "real_only": {"NDS": real_eval["NDS"],
                      "mAP": real_eval["mAP"],
                      "NDS_CI": ci(real_eval["NDS"])},
        "sim_only":  {"NDS": sim_eval["NDS"],
                      "mAP": sim_eval["mAP"],
                      "NDS_CI": ci(sim_eval["NDS"])},
        "mixed_50":  {"NDS": mixed_eval["NDS"],
                      "mAP": mixed_eval["mAP"],
                      "NDS_CI": ci(mixed_eval["NDS"])},
        "delta_sim_to_real": real_eval["NDS"] - sim_eval["NDS"],
    }
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=2)
```

### 2.6 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Measure 2.5** — robustness and distribution shift | `Δ_sim→real` is the explicit shift measurement; the recipe refuses to report sim-only numbers as if they were real |
| NIST AI RMF **Measure 2.6** — AI system fit for purpose | Mixed training is only adopted if it statistically beats the real-only baseline |
| OWASP ML Top 10 **ML06** — model and data provenance | USD assets and HDRI pack referenced by hash; randomization config under version control |
| OWASP ML Top 10 **ML02** — data poisoning / silent change | The exporter's devkit round-trip is a tripwire for silent format drift |
| MITRE ATLAS — technique: *Poisoning (via synthetic data)* | The real-only baseline is always reported alongside the sim-only and mixed runs; synthetic data cannot silently replace real data |

---

## 3. Validation steps

1. **Rig-parity check.** Dump the synthetic calibration
   (intrinsics + extrinsics for all cameras and LiDAR) and diff
   against the nuScenes calibration. The fields should match to
   within a mm / degree.
2. **Exporter round-trip.** Load five synthetic episodes with the
   `nuscenes-devkit` and run the exercise-01 calibration
   round-trip test: project LiDAR into each camera, keep only the
   positive-depth (`z > 0` in that camera's frame) subset — points
   behind the camera or in a neighbouring sector are expected to
   miss — and require ≥90% of the forward-depth subset to land
   in-frame. If the test fails on synthetic data but passes on
   real, the exporter is broken.
3. **Overfit-one-episode.** Train the model on a single synthetic
   episode until the loss is near-zero. Protects against an
   exporter-side label bug (e.g., box coordinates in the wrong
   frame).
4. **Three runs, same seed.** `real-only`, `sim-only`, `mixed-50`
   are run with the same seed, same model code, same eval harness.
   `sim_to_real_report.py` emits all three in one JSON.
5. **CI on the delta.** `Δ_sim→real` without a CI is not a result.
   The report includes the bootstrap CI, and the rubric fails any
   submission that reports a point estimate alone.
6. **Randomization audit.** For each randomization axis, histogram
   the sampled values over the generated dataset and verify the
   histogram matches the declared config. A silently-clipped
   randomizer (e.g., Isaac Sim refusing a value outside its
   internal bounds) is a real failure mode.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Three-run protocol** — real / sim / mixed, same split | missing | real-only | real + sim | real + sim + mixed |
| **Rig parity** — synthetic rig matches nuScenes | not stated | asserted | diff'd at startup | diff'd + exporter round-trip test |
| **Randomization pinned** — config under version control, per-axis ranges documented | missing | partial | complete | complete + histogram audit |
| **Asset provenance** — USD / HDRI referenced by hash | missing | referenced | referenced + versioned | referenced + hashed + change log |
| **Δ_sim→real reporting** — includes CI, not just point | no delta | point estimate | CI reported | CI + per-class breakdown |
| **Mixed-vs-real policy** — explicit decision rule | missing | implicit | stated | stated + enforced in CI |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Reporting a sim-only number as if it were a production metric
  without a real-eval leg.
- Reusing sim frames in both training and evaluation (even with
  different episode names — the layout is still the same).
- Randomization axes outside the pinned ranges (e.g., the simulator
  clipping internally). Silent clipping is a data-provenance
  failure.
- The exporter writing `nuscenes_v1.0` files that the devkit
  cannot open.

---

## 5. Common mistakes

1. **Optimising photorealism first.** Photorealistic rendering is
   expensive. Teams pour weeks into it before trying domain
   randomization. The literature is consistent that randomization
   closes most of the gap; photorealism is the long-tail
   optimisation. Randomize first; tune renderer second.
2. **Sim-to-sim eval reported as the headline.** Running `sim-only
   -> sim-val` and getting 0.92 NDS is encouraging and meaningless.
   The headline is `sim-only -> real-val`.
3. **Dropping the real-only baseline.** Every sim-to-real report
   should report the real-only ceiling. A sim-only model matching
   the real-only ceiling is the goal; a sim-only model beating the
   real-only ceiling is suspicious and should be audited.
4. **Rig drift.** The synthetic rig's camera FOV is 73° while the
   real one is 70°. The 3° drift silently degrades everything. A
   mm/degree-level calibration diff at startup catches this.
5. **Over-randomization.** Teams randomize to `± anything` because
   "more is better." Beyond a point, the model learns to ignore
   signals that are actually informative in the real world (e.g.,
   lane paint colour). The config pins ranges that are
   defensible from real-world variation.
6. **Training budget asymmetry.** Giving the sim-only run 10× the
   data of the real-only run makes the comparison meaningless.
   The recipe matches budget by effective training steps, not by
   frame count.
7. **No randomization audit.** The simulator may silently clip a
   value, or the randomizer may never trigger for a particular
   axis due to an off-by-one in the config loader. The histogram
   audit in §3.6 is a cheap tripwire.
8. **Versionless USDs.** Omniverse's USD stages are mutable. A
   collaborator updating the urban scene while the team is mid-
   training breaks everyone's baseline. The config pins the stage
   URI with a hash.

---

## 6. References

Official platforms:

- NVIDIA. *Isaac Sim documentation.*
  <https://docs.isaacsim.omniverse.nvidia.com/>.
- NVIDIA. *Isaac Lab documentation.*
  <https://isaac-sim.github.io/IsaacLab/>.
- NVIDIA. *Universal Scene Description (USD).*
  <https://developer.nvidia.com/usd>.

Canonical sim-to-real references:

- Tobin, J. et al. *Domain Randomization for Transferring Deep
  Neural Networks from Simulation to the Real World.* IROS 2017.
  <https://arxiv.org/abs/1703.06907>.
- Sadeghi, F. and Levine, S. *CAD²RL: Real Single-Image Flight
  Without a Single Real Image.* RSS 2017.
  <https://arxiv.org/abs/1611.04201>.
- Peng, X. B. et al. *Sim-to-Real Transfer of Robotic Control with
  Dynamics Randomization.* ICRA 2018.
  <https://arxiv.org/abs/1710.06537>.

Benchmarks:

- nuScenes evaluation harness and splits (same as exercise-01):
  <https://www.nuscenes.org/nuscenes>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Upstream / downstream exercises:

- [exercise-01](../exercise-01-nuscenes-camera-lidar-fusion-walkthrough/SOLUTION.md)
  — the fusion baseline the sim-trained model is evaluated
  against.
- [exercise-02](../exercise-02-bev-and-occupancy-prediction-recipe/SOLUTION.md)
  — the BEV + occupancy stack trained on the synthetic data.
- [exercise-05](../exercise-05-iso-26262-sotif-r157-engineering-slice/SOLUTION.md)
  — consumes `sim_to_real_report.json` as evidence for the
  SOTIF triggering-conditions argument.
