# Exercise 02 — Production Perception Stack Block Diagram

Module: `mod-101-cv-role-and-perception-stack-architecture`
Type: design exercise (diagram + rationale, no code required)

---

## 1. Solution overview

The deliverable is a **block diagram of a production perception stack** plus a
short rationale that justifies each boundary. It must show, at minimum:

1. The data path from sensor to consumer, with every long-lived component.
2. The training/retraining loop, including dataset curation and labeling.
3. The evaluation/monitoring loop, including online telemetry and offline
   regression.
4. The governance and safety surfaces (model card, drift monitor, kill switch,
   red-team feedback).
5. Explicit **ownership bands** that trace back to the role contract from
   [exercise-01](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md).

The diagram is the artifact a staff-altitude CV Engineer uses to run design
reviews, scope incident response, and negotiate interfaces with adjacent teams.
It is deliberately vertical-agnostic; the [vertical shape
map](../exercise-04-vertical-breadth-regulatory-shape-map/SOLUTION.md) explains
how the same topology specialises per vertical.

---

## 2. Worked answer

### 2.1 Reference block diagram (ASCII)

Use the following as the canonical layout. Candidates may render it in Mermaid,
draw.io, or on paper; shape and names matter, not the tool.

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                               OWNERSHIP BANDS                                │
│   Platform/Infra    Data Eng    CV Engineer    MLOps    Product/Legal       │
└──────────────────────────────────────────────────────────────────────────────┘

                          ┌───────────────┐
                          │  Sensors /    │  ← cameras, lidar, RGB-D, scanners
                          │  Capture rig  │     (Platform/Infra owns device)
                          └──────┬────────┘
                                 │  raw frames + metadata (ts, pose, calib)
                                 ▼
                          ┌───────────────┐
      ┌───────────────────│  Ingest &     │
      │  raw archive      │  decode       │        (Data Eng)
      │                   └──────┬────────┘
      ▼                          │  normalised frames
┌────────────┐                   ▼
│ Cold store │            ┌───────────────┐
│ (raw +     │◀──sample──▶│ Preprocess:   │  resize, color-correct, undistort,
│  labels)   │            │ calibration & │  temporal sync, ROI crop
└────┬───────┘            │ normalisation │        (CV Engineer owns recipe,
     │                    └──────┬────────┘         Platform owns runtime)
     │ curated                   │
     │ slices                    ▼
     │                    ┌───────────────┐
     │                    │  Model        │  detection / segmentation /
     │                    │  inference    │  tracking / depth / VLM head
     │                    │  (serving)    │        (CV Eng owns recipe,
     │                    └──────┬────────┘         Platform owns runtime)
     │                           │ raw predictions
     │                           ▼
     │                    ┌───────────────┐
     │                    │ Postprocess:  │  NMS, class-merge, temporal
     │                    │ fusion /      │  smoothing, multi-camera fusion,
     │                    │ tracking /    │  ID reconciliation
     │                    │ thresholding  │
     │                    └──────┬────────┘
     │                           │ structured output (schema'd)
     │                           ▼
     │                    ┌───────────────┐          ┌────────────────────┐
     │                    │ Consumer app  │◀────────▶│ Human-in-the-loop  │
     │                    │ (robot,       │  review  │ (triage, override) │
     │                    │  app, portal) │          └────────┬───────────┘
     │                    └──────┬────────┘                   │
     │                           │ outcome signal             │ corrections
     │                           ▼                            ▼
     │                    ┌──────────────────────────────────────────┐
     │                    │  Telemetry bus (prediction + context +   │
     │                    │  outcome + user correction)              │
     │                    └──────────────┬───────────────────────────┘
     │                                   │
     │        ┌──────────────────────────┼──────────────────────────┐
     │        ▼                          ▼                          ▼
     │ ┌────────────┐          ┌──────────────┐          ┌──────────────────┐
     │ │ Drift and  │          │ Online KPIs  │          │ Incident capture │
     │ │ slice      │          │ / SLO board  │          │ (hard cases,     │
     │ │ monitors   │          │              │          │  near-misses)    │
     │ └────┬───────┘          └──────────────┘          └────────┬─────────┘
     │      │ regression / drift alert                            │
     │      ▼                                                     │
     │ ┌──────────────┐                                            │
     │ │ Offline eval │◀── scheduled + alert-driven                │
     │ │ harness      │                                            │
     │ │ (slices,     │                                            │
     │ │  hard cases) │                                            │
     │ └────┬─────────┘                                            │
     │      │ failing slices / gaps                                │
     │      ▼                                                     │
     │ ┌──────────────┐           ┌────────────────────┐          │
     │ │ Dataset      │◀──────────│ Labeling workflow  │◀─────────┘
     │ │ curation &   │           │ (queue, QC,        │
     │ │ versioning   │           │ adjudication)      │
     │ └────┬─────────┘           └────────────────────┘
     │      │ new / revised dataset version
     │      ▼
     │ ┌──────────────┐
     │ │ Training     │  config = recipe from CV Eng
     │ │ pipeline     │  runtime = Training Pipeline Eng
     │ │ (distributed │
     │ │  training)   │
     │ └────┬─────────┘
     │      │ candidate checkpoint
     │      ▼
     │ ┌──────────────┐
     │ │ Model        │  gate = offline eval + fairness + robustness
     │ │ registry &   │         + card update
     │ │ gating       │
     │ └────┬─────────┘
     │      │ approved artifact
     │      ▼
     │ ┌──────────────┐
     └▶│ Canary /     │  rollback = MLOps; perception sign-off = CV Eng
       │ shadow /     │
       │ progressive  │
       │ rollout      │
       └──────┬───────┘
              │
              └──▶ back to "Model inference (serving)"

┌──────────────────────────────────────────────────────────────────────────────┐
│ Cross-cutting surfaces (sit beside every band):                              │
│  • Model card + limitations statement                 (CV Eng, Govern)       │
│  • Red-team feedback loop (MITRE ATLAS techniques)    (Security + CV Eng)    │
│  • Safe-stop / kill switch                            (Product + Platform)   │
│  • Privacy / retention controls over raw archive      (Data Eng + Legal)     │
│  • Audit log of model+dataset+config versions         (MLOps)                │
└──────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 Rationale for each boundary

- **Capture → Ingest.** The sensor is physical; failures here (dirty lens, bad
  calibration, dropped frames) are not model failures. Separating them is what
  lets drift monitors distinguish "world changed" from "sensor degraded".
- **Preprocess separate from the model.** Preprocessing is deterministic, must
  match between train and serve, and is the single most common cause of
  silent accuracy loss. A box of its own forces an interface check at every
  release.
- **Postprocess separate from the model.** NMS thresholds, class merges, and
  tracker association are *policy*, not learned weights. They change far more
  often than the model. Separating them lets you A/B policy changes without a
  retrain.
- **Telemetry bus in the middle.** Everything downstream — monitors, offline
  eval, incident capture, labeling priority — is a subscriber. Without a single
  bus, each consumer implements its own join between predictions and outcomes
  and they silently disagree.
- **Model registry and gating as a hard choke point.** Every artifact that
  reaches canary must pass offline eval + fairness/robustness checks + a card
  update. This is where NIST AI RMF **Measure** and **Manage** attach: a
  release without a card is not releasable.
- **Canary / shadow / progressive.** Rollback is a platform concern; the
  perception-specific concern is the *sign-off*: who decides the canary passed.
  That sign-off belongs to the CV Engineer, not to MLOps.
- **Cross-cutting surfaces listed separately.** Model card, red-team loop, kill
  switch, privacy controls, and audit log are *orthogonal* to any one box —
  they attach to many. Drawing them inline tends to hide missing instances.

### 2.3 Required legend

Every version of this diagram must label:

- **Owner per box** — one of: Platform/Infra, Data Eng, CV Engineer,
  Training Pipeline Eng, MLOps, Product, Legal. (Owners trace to
  [exercise-01](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md).)
- **Artifact per arrow** — what crosses the arrow: raw frame, normalised frame,
  prediction tensor, structured output, outcome event, labeled example,
  dataset version, checkpoint, approved artifact.
- **Governance tag per cross-cutting surface** — Govern / Map / Measure /
  Manage from the NIST AI RMF (NIST AI 100-1, 2023).

---

## 3. Implementation

Produce the diagram as follows:

1. **Start from the data path, not the cloud.** Place the sensor on the
   left, the consumer app on the right, and then insert preprocess, model,
   and postprocess between them in that order. Resist the urge to draw the
   training loop first — half the common mistakes in §5 come from diagrams
   that start with "the model" and attach the rest as decoration.
2. **Draw the telemetry bus before the monitors.** Every monitoring,
   evaluation, and incident-capture box subscribes to the same bus. Drawing
   the bus first forces you to decide what event schema the predictions
   publish. If every subscriber invents its own join, their accuracy
   numbers will not agree.
3. **Close the retraining loop explicitly.** Trace a pen from the offline
   eval harness through labeling → dataset → training → gating → rollout →
   serving → telemetry → offline eval. If any arrow is missing, the loop is
   open and the diagram fails validation step §4.4.
4. **Add owners before shapes.** Before polishing the diagram's visual
   style, label every box with a role from
   [exercise-01](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md).
   Owner-less boxes are the most expensive long-term bug; they show up at
   2am as unattributed arrows.
5. **Attach artifact types to every arrow.** "Data" is not an artifact.
   Use raw frame, normalised frame, prediction tensor, structured output,
   outcome event, labeled example, dataset version, checkpoint, approved
   artifact, etc. Arrows that cannot name their payload are hiding an
   interface that will skew train-serve behavior.
6. **Add the three cross-cutting surfaces last.** Model card, red-team
   loop, kill switch. Each must map to a NIST AI RMF function and to a
   specific OWASP ML Top 10 risk or MITRE ATLAS technique. Without these,
   the diagram is a dataflow picture, not a governance artifact.
7. **Walk the three failure scenarios.** Narrate what happens when the
   lens is smudged, when the drift monitor fires, and when a user files a
   complaint. Each walk must land on a specific box without hand-waving —
   that is the final smoke test before the diagram is done.

---

## 4. Validation steps

A candidate's diagram is complete when all of these hold:

1. **No orphan boxes.** Every box has at least one inbound and one outbound
   arrow (with the single exception of the sensor, which has only outbound).
2. **Every arrow has a named artifact type.** "Data" is not an artifact.
3. **Every box has a named owner.** Multiple owners allowed only if the row in
   the exercise-01 contract marks that interface as shared.
4. **The retraining loop closes.** Starting from the offline eval harness, you
   can trace a path through labeling → dataset → training → gating → rollout
   → serving → telemetry → offline eval. If any arrow is missing, the loop is
   open and drift will never heal.
5. **Three cross-cutting surfaces are present:** model card, red-team / threat
   surface, kill switch. All three map to specific NIST AI RMF functions and
   to specific OWASP ML Top 10 risks or MITRE ATLAS techniques.
6. **One failure walkthrough.** The candidate must narrate what happens when:
   (a) the camera lens is smudged, (b) the drift monitor fires, (c) a user
   files a complaint about a specific prediction. Each should land on a box in
   the diagram without hand-waving.

---

## 5. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Data path completeness** (sensor → consumer with preprocess + postprocess split out) | missing boxes | collapsed boxes | complete | complete + artifact types on arrows |
| **Retraining loop closure** | open loop | closes but skips labeling or gating | closes through all stages | closes + names the trigger (schedule, drift, incident) on each inbound arrow |
| **Evaluation + monitoring surface** (offline eval + online KPIs + drift monitors + hard-case capture) | one of four | two of four | three of four | all four, with the bus as a shared producer |
| **Governance surfaces** (model card, kill switch, red-team) | absent | one | two | all three, each mapped to a NIST AI RMF function |
| **Security surface** (OWASP ML Top 10 / MITRE ATLAS referenced on at least one arrow or box) | absent | mentioned | attached to a surface | attached + names the specific risk/technique |
| **Ownership legend** | missing | present but partial | complete | complete + matches exercise-01 contract exactly |
| **Failure walkthrough** (§3.6) | missing | one scenario | two scenarios | all three + the diagram survives each |

---

## 6. Common mistakes

1. **Collapsing preprocess into "the model"**. Train-serve preprocessing skew
   is one of the most common root causes of production accuracy loss; hiding
   it in the model box guarantees the team misses it in reviews.
2. **No telemetry bus, each consumer builds its own.** Three subscribers with
   three different join keys will silently disagree on "accuracy on slice X".
3. **Open retraining loop.** Diagrams often show training feeding into
   serving but never show the slice/drift signal feeding *back* into labeling.
   With no feedback, dataset drift is invisible.
4. **No gating box.** "Model artifact → canary" with no gate between them is
   how untracked regressions get promoted. The gate is where NIST AI RMF
   Measure/Manage attaches.
5. **Omitting the human-in-the-loop path.** For almost every regulated
   vertical, overrides and adjudications are both a product feature and a
   label source. If HITL isn't drawn, it won't be funded.
6. **Treating security/red-team as "ops concerns" and leaving them off the
   diagram.** MITRE ATLAS techniques land squarely in this stack (model
   evasion at inference, poisoned data at labeling, model extraction at
   serving). The diagram has to show the surface, even if a different team
   runs the attack.
7. **Owner-less arrows.** An arrow with no named producer or consumer becomes
   the on-call engineer's problem at 2am. Insist on named owners.
8. **Vertical assumptions baked into a reference diagram.** This diagram must
   be vertical-agnostic. Vertical-specific additions (DICOM pipelines, PACS
   integration, in-vehicle time-sync, GIS tiling) belong in
   [exercise-04](../exercise-04-vertical-breadth-regulatory-shape-map/SOLUTION.md).

---

## 7. References

- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, January
  2023 — <https://www.nist.gov/itl/ai-risk-management-framework>. The Govern /
  Map / Measure / Manage functions annotate the gating box and the
  cross-cutting surfaces.
- MITRE ATLAS — <https://atlas.mitre.org/>. Techniques across the ML attack
  lifecycle (reconnaissance, resource development, initial access, ML attack
  staging, exfiltration, impact) map onto specific boxes and arrows in the
  diagram; red-team surface uses this taxonomy.
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>. The
  training-pipeline and model-registry boxes are the primary attack surface
  for data poisoning and model supply-chain tampering.

Note: specific vertical additions (DICOM/PACS for medical, time-sync and lidar fusion for automotive, GIS tile servers for geospatial) are intentionally omitted from this reference diagram because they belong to vertical shapes, not the generic stack. See the exercise-04 solution for how each vertical bends these boxes.
