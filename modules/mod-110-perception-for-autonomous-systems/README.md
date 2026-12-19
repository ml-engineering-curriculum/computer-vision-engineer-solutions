# mod-110-perception-for-autonomous-systems: Perception for Autonomous Systems — Solutions

Reference implementations and per-exercise walkthroughs for the
perception-for-autonomous-systems module.

The exercises in this module form a connected arc:

1. `exercise-01-nuscenes-camera-lidar-fusion-walkthrough` — stands
   up a camera + LiDAR fusion baseline on the nuScenes dataset and
   grounds the fusion vocabulary (early / mid / late, BEV /
   feature-level) used in the rest of the module.
2. `exercise-02-bev-and-occupancy-prediction-recipe` — extends the
   fusion model into a BEV detector and a 3D occupancy predictor
   on the nuScenes / Occ3D benchmarks.
3. `exercise-03-isaac-sim-sim-to-real-recipe` — generates synthetic
   driving data with NVIDIA Isaac Sim / Isaac Lab, closes the
   sim-to-real gap with domain randomization, and validates against
   the nuScenes split.
4. `exercise-04-ar-xr-hand-and-body-pose-on-device` — ports a
   different perception stack (hand + body pose) to the AR/XR
   setting under the OpenXR hand-tracking extension and the
   first-party mobile frameworks.
5. `exercise-05-iso-26262-sotif-r157-engineering-slice` — authors
   the ML-engineering evidence slice for ISO 26262, ISO 21448
   (SOTIF), and UN Regulation No. 157 (ALKS) against the perception
   stack built in exercises 01–03.
6. `exercise-06-perception-contract-to-autonomy-team` — authors the
   perception-to-autonomy interface contract that every output from
   exercises 01–04 must conform to.

All exercises are explicitly mapped to the OWASP Machine Learning
Security Top 10, MITRE ATLAS, and the NIST AI Risk Management
Framework; the mapping lives in each exercise's governance section.

Run `aicg audit --repo <this-repo>` to see which exercises still need
solutions; `aicg org daily` plans and queues work items.
