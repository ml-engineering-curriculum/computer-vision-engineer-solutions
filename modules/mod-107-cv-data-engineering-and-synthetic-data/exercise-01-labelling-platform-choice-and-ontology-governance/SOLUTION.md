# Exercise 01 — Labelling Platform Choice and Ontology Governance

Module: `mod-107-cv-data-engineering-and-synthetic-data`
Type: design exercise (platform-selection memo + ontology-governance
contract + grading rubric)

---

## 1. Solution overview

The deliverable is a **labelling platform decision** and the
**ontology-governance contract** that makes the choice safe to live with
for the life of a dataset. Picking an annotation tool is a surface
decision; what actually determines whether the labelled corpus becomes
trustworthy training data is: who owns the ontology, how changes to it
are versioned and propagated, and how the platform's export schema maps
to the downstream model's loss function.

The exercise asks the reader to commit to one platform for one concrete
CV task (the running example here is *mixed 2D detection + semantic
segmentation for an indoor-robotics perception stack*), to defend the
choice against two concrete alternatives, and to produce the
ontology-change procedure the team will actually follow. The procedure
is the audit evidence that the dataset satisfies the NIST AI RMF
**Govern** function's accountability requirements and the data-quality
expectations in the **Map** function.

Later exercises in this module depend on the artifacts produced here:

- The ontology and its version identifier are the key against which the
  active-learning loop in
  [exercise-02](../exercise-02-active-learning-loop-with-bald-and-coreset/SOLUTION.md)
  queries acquisitions.
- The same ontology is what the diffusion-augmentation pipeline in
  [exercise-03](../exercise-03-diffusion-augmentation-and-hard-negative-mining/SOLUTION.md)
  conditions on; a label-schema drift breaks synthetic-real alignment.
- The simulator class list in
  [exercise-04](../exercise-04-isaac-sim-and-carla-synthetic-data-recipe/SOLUTION.md)
  has to be driven by the ontology, not vice versa.
- The dataset version in
  [exercise-05](../exercise-05-dvc-and-fiftyone-dataset-version-and-analysis/SOLUTION.md)
  is the physical manifestation of a locked ontology snapshot.
- The datasheet in
  [exercise-06](../exercise-06-datasheets-for-one-production-dataset/SOLUTION.md)
  cites both the ontology version and the platform export version.

Output artifacts (all markdown, in-repo):

- `platform_decision.md` — the three-way comparison and the recommended
  platform with rationale.
- `ontology.yaml` — the versioned class list, taxonomy, and ambiguous-case
  rules.
- `ontology_changelog.md` — the change procedure (RFC → review →
  bump → migration).
- `labeling_sop.md` — standard operating procedure for annotators and
  reviewers, keyed to the ontology version.

---

## 2. Worked implementation

### 2.1 Task framing

Without a task, platform selection is noise. The example commitment:

> We are building a perception stack for an indoor service robot.
> Required labels: 2D bounding boxes for 14 object classes (people,
> pets, furniture, appliances, hazards) and dense semantic segmentation
> for 6 floor/ground classes. Corpus target: 50k images at 1920×1080,
> growing by ~5k/month from on-robot captures. Three internal
> annotators; one perception-lead reviewer.

All the platform trade-offs below are evaluated against *this* task.

### 2.2 Platform comparison

Three candidates were evaluated. Each is a general-purpose vision
labelling platform with well-documented ontology/export behaviour; the
names below are the open-source / self-hostable projects a small team
can actually stand up and inspect.

| Dimension | CVAT (open source, self-hostable) | Label Studio (open source, self-hostable) | Roboflow / hosted equivalent |
|---|---|---|---|
| **Licensing** | MIT (CVAT core); permissive self-host | Apache 2.0 | Commercial; data-residency terms vary by plan |
| **Supported CV tasks** | Boxes, polygons, cuboids, points, skeletons, tracks, semantic masks | Boxes, polygons, points; semantic masks via community templates | Boxes, polygons, semantic masks, instance masks |
| **Ontology surface** | Project-level label schema + per-label attributes; hierarchical via attributes, not native taxonomy | Flexible XML-based config; taxonomy is a choices tag — the team writes the schema | Workspace-level classes; attributes; versioned datasets with class remap on export |
| **Change control** | Edit project labels; existing annotations survive but new labels require re-tagging | Edit template XML; existing annotations preserved against the old template | Create a new dataset version; class remap recorded as part of the version |
| **Export formats** | COCO, Pascal VOC, YOLO, CVAT native, mask PNGs | COCO, Pascal VOC, YOLO, JSON; export templates are user-written | COCO, Pascal VOC, YOLO, TFRecord, HF Datasets |
| **Review workflow** | Jobs → assignees → review states (annotation / validation / acceptance) | Users + roles + task statuses; reviewer workflow configurable | Assignee + reviewer; built-in QA pass |
| **Deployment & data residency** | Docker-compose on team hardware → full control over PII-sensitive frames | Docker-compose or `pip install` → full control | SaaS; data leaves the perimeter unless an enterprise contract allows otherwise |
| **CLI / API for CI** | REST + CVAT CLI; good for scripted exports in CI | REST + `label-studio` CLI; good for scripted exports | REST + `roboflow` CLI; versioned datasets |
| **Where it bites** | UI for dense segmentation is heavyweight; AI-assist plugins need separate ML backend | Dense masks slower than CVAT; template drift is a real failure mode | Egress of raw frames may violate PII policy for in-home imagery |

Recommended choice for the task above: **CVAT, self-hosted**.

Rationale:

1. **Data residency.** Indoor-robot captures contain faces and children;
   PII cannot leave the team's perimeter. SaaS options are ruled out by
   the governance constraint, not by feature parity. This is a NIST AI
   RMF **Govern 1.1** accountability concern (data provenance and
   permitted processing locations) and MITRE ATLAS exposes the
   adversarial-data-access risk from third-party storage.
2. **Dense masks.** The 6-class semantic-segmentation requirement makes
   CVAT's native mask tooling meaningfully cheaper to annotate than
   Label Studio's community templates for the same work.
3. **Review workflow native.** CVAT's job → review → accept state
   machine matches the three-annotator-plus-one-reviewer setup and
   does not require writing custom review tooling.
4. **Export stability.** CVAT's COCO export is what the detector
   backbone training script in
   [mod-103](../../mod-103-detection-segmentation-tracking-production/README.md)
   already consumes.

Against ruling candidates:

- **Label Studio** is the right pick for a *multimodal* project (text +
  image + audio). Here the project is image-only and the mask-labelling
  surface area is the dominant cost; CVAT wins.
- **Roboflow (hosted)** is the right pick if (a) annotation throughput
  is the bottleneck, and (b) the dataset is not PII-sensitive, and (c)
  the team wants dataset-version management out of the box. None of
  those apply.

### 2.3 Ontology contract (`ontology.yaml`)

The ontology is the source of truth for class names, IDs, and the
*interpretation* rules for ambiguous cases. Everything downstream — the
labelling tool's schema, the training script's `num_classes`, the
simulator class table — has to be generated from this file.

```yaml
# ontology.yaml
ontology_version: 2026.12.0
owner: perception-lead
reviewers: [perception-lead, data-eng-lead, legal]
created: 2026-12-01
changelog: ontology_changelog.md

# Any ID change requires a MAJOR bump. New classes bump MINOR. Rule
# clarifications that do not change IDs bump PATCH.
classes:
  - id: 0
    name: person
    task: [detection]
    definition: >
      A human being, visible head-to-knee or more. Partial occlusion
      down to 30% visible area is still labelled; below 30%, label as
      `person_partial`.
    examples: [examples/person/*.jpg]
    notes:
      - Infants in arms: label both the carrier and the infant.
      - Reflections (mirrors): do NOT label; see `_reflections` rule.

  - id: 1
    name: person_partial
    task: [detection]
    definition: A human whose visible area is < 30%.
    notes:
      - Used to mark hard negatives; downweighted in training loss.

  - id: 2
    name: dog
    task: [detection]
    # ... (14 detection classes total; abbreviated)

segmentation_classes:
  - id: 0
    name: background
  - id: 1
    name: floor_hard   # tile, hardwood, laminate
  - id: 2
    name: floor_soft   # carpet, rug
  - id: 3
    name: wall
  - id: 4
    name: stair
  - id: 5
    name: threshold    # door frames, transitions
  # Boundary rule: when hard and soft floor abut, the boundary pixel
  # follows the carpet fibre tip, not the geometric edge.

attributes:
  occluded: [bool]        # all detection classes
  truncated: [bool]       # object clipped by image border
  lighting: [day, night, mixed]  # per-image, not per-instance

ambiguous_cases:
  - case: Dog on couch
    rule: Label dog as `dog`; the couch remains `furniture`. No overlap merge.
  - case: Mirror reflection of person
    rule: Not labelled. See _reflections.
  - case: Person seated on stair
    rule: Both label `person` box and `stair` mask apply. Stacking allowed.

_reflections:
  rule: Do not annotate specular reflections of real objects as instances.
  rationale: >
    Downstream geometry layers treat these pixels as occluders; a label
    there would create a phantom object.

export_mapping:
  cvat_labels: generated/cvat_labels.json
  coco_categories: generated/coco_categories.json
  training_class_map: generated/class_map.py
```

Key design notes:

- **Version is semver on the ontology itself**, not on the dataset. A
  dataset version from exercise-05 pins `ontology_version:` into its
  manifest.
- **IDs are frozen on MAJOR bump only.** Downstream models load weights
  keyed by class index; adding a new class at index 7 silently
  breaks every pre-trained checkpoint unless the index is appended.
- **Ambiguous-case rules are part of the ontology**, not the SOP. The
  rule, not the example, is the contract.
- **Export mappings are generated**, not hand-written. One Python script
  reads `ontology.yaml` and emits the CVAT label config, the COCO
  category table, and the training class map in a single pass. This is
  what prevents drift.

### 2.4 Ontology change procedure (`ontology_changelog.md`)

```markdown
# Ontology change procedure

1. **Propose.** Open an RFC PR that edits `ontology.yaml` AND adds an
   entry to this changelog. Explain: what label is changing, why,
   worked examples of frames that triggered the change.
2. **Review.** Perception-lead + data-eng-lead must both approve. If
   the change may affect consent or PII handling (new sensitive class,
   biometric attribute), legal review is required (NIST AI RMF
   Govern 1.4).
3. **Decide version bump:**
   - **MAJOR** (`X.0.0`): any ID change, class deletion, rule change
     that re-labels existing instances.
   - **MINOR** (`x.Y.0`): new class with a new ID appended; new
     attribute; new ambiguous-case rule that does not re-label
     existing data.
   - **PATCH** (`x.y.Z`): wording clarification, typo, example links.
4. **Migrate.** For MINOR or MAJOR, write a migration note:
   - Which existing annotations must be re-labelled.
   - Whether the model has to be retrained from scratch or can be
     fine-tuned from the previous checkpoint.
   - The deadline for the re-label task (added to the annotation
     backlog as a labelled job in the platform).
5. **Regenerate exports.** CI runs `python tools/gen_ontology_exports.py`
   and commits the regenerated CVAT config, COCO category table, and
   training class map. The PR does not merge without a green CI check.
6. **Announce.** Post a one-line summary to the team channel with the
   new version, the breaking-ness class, and a link to the migration
   note. The dataset version in
   [exercise-05](../exercise-05-dvc-and-fiftyone-dataset-version-and-analysis/SOLUTION.md)
   bumps whenever an ontology MAJOR or MINOR bumps.
```

### 2.5 Labelling SOP (`labeling_sop.md`)

The SOP is concise on purpose. The ontology holds the rules; the SOP
tells annotators how to work the platform against those rules.

```markdown
# Labelling SOP — v2026.12.0

Target ontology: `ontology.yaml` @ v2026.12.0.
Platform: CVAT self-hosted at <internal-url>.

## Daily workflow
1. Pull your assigned jobs from the CVAT dashboard.
2. Open `ontology.yaml` in a side tab. Every decision references a rule
   there. If no rule applies, DO NOT GUESS — flag the frame with the
   `needs_rule` tag and move on.
3. For each image:
   - Detection pass first (boxes), then segmentation (masks).
   - Toggle attributes per instance: `occluded`, `truncated`.
   - Verify `lighting` per image.
4. Mark the job state as "annotated" when done.

## Quality bar
- Pixel accuracy of masks at the boundary pixels: within 2 px of the
  true edge.
- Boxes: tight, no padding beyond the smallest enclosing rectangle.
- Hands-off rule: if two instances overlap, do not split one; label
  both and let `occluded` carry the information.

## Reviewer pass
- Reviewer opens each annotated job in "validation" mode.
- Reviewer MUST skim the `needs_rule` flags first; those drive ontology
  RFCs for the next sprint.
- Accept → "accepted" state → export becomes eligible for the next
  dataset version.

## When you disagree with a rule
- File an RFC per the change procedure, NOT a one-off override. The
  ontology is the contract.
```

### 2.6 Governance mapping

| Governance requirement | Where it's satisfied |
|---|---|
| NIST AI RMF Govern 1.1 — accountability for data | `ontology.yaml` owner + reviewers field; changelog |
| NIST AI RMF Govern 1.4 — legal review for sensitive data | PII trigger in change procedure |
| NIST AI RMF Map 2.1 — context and intended use documented | `platform_decision.md` task framing |
| NIST AI RMF Map 2.3 — scope, limitations, assumptions | Ambiguous-case rules in `ontology.yaml` |
| OWASP ML Top 10 — ML02 Data Poisoning risk | Review pass + export regeneration via CI prevents hand-edited exports |
| OWASP ML Top 10 — ML06 Model Provenance | Ontology version is pinned into every dataset manifest and model card |
| MITRE ATLAS — adversarial poisoning of training data | Self-hosted platform keeps labelling behind the team's perimeter |

---

## 3. Validation steps

1. **Round-trip the ontology.** Running
   `python tools/gen_ontology_exports.py` against `ontology.yaml`
   must produce exactly the committed CVAT config, COCO category JSON,
   and training class map. If regeneration produces a diff on an
   unchanged `ontology.yaml`, the generator is non-deterministic and is
   itself a governance bug.
2. **Replay an annotator's decision.** Pick 10 frames containing at
   least one ambiguous-case. A second annotator, given the frames and
   the ontology version pinned in the manifest, should produce the same
   labels to within the stated pixel tolerance. If not, the rule is
   underspecified → file an RFC.
3. **Change-procedure drill.** Propose a trivial PATCH change (fix a
   typo) and a MINOR change (add one hazard class). Both must:
   - Update `ontology.yaml`.
   - Append a changelog entry.
   - Regenerate exports.
   - Pass the CI check.
   If step 4 fails the PR but the changelog entry is already merged,
   the procedure is broken.
4. **Role separation.** The export regenerator and the training-class
   map must be the *same* Python script. Two different scripts drifting
   is a classic silent-bug pattern.
5. **Platform handover.** A new annotator onboarded with only the SOP
   and the ontology (no shoulder-surfing) must produce review-grade
   annotations on a 20-frame starter pack within two days. If not, the
   SOP is leaving tacit knowledge in the team's heads.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Task framing** — the platform choice is defended against the actual CV task, corpus, team size | task not stated | task named | task + volume + review structure | task + volume + review + growth + PII posture |
| **Alternatives** — at least two credible alternatives were evaluated | one option | two named | two + trade-off per dimension | three + dimension-by-dimension matrix |
| **Ontology as source-of-truth** — exports are *generated*, not hand-edited | hand-written exports | exports in-repo | generator script | generator + CI check |
| **Versioning policy** — semver meaning is defined and enforced | ad-hoc | version field only | semver with rules | semver + ID-freeze rule + MAJOR migration note |
| **Ambiguous-case rules** — the actual hard labels are written down | missing | 1–2 examples | 5+ rules | 5+ rules + a `needs_rule` escape valve |
| **Governance mapping** — the artifacts are explicitly mapped to standards | not addressed | one standard named | two standards mapped | NIST AI RMF, OWASP ML Top 10, MITRE ATLAS all mapped |
| **SOP usability** — a new annotator can work from it | missing | step list | step list + review | step list + review + escalation + onboarding target |

Automatic failures:

- The recommended platform violates the stated PII / data-residency
  posture (e.g., SaaS chosen for home-interior imagery without consent
  review).
- The ontology file is not versioned.
- Exports are hand-edited (any diff that touches a generated file
  without touching `ontology.yaml`).

---

## 5. Common mistakes

1. **Platform-first, task-second.** Starting from "the team already
   knows Label Studio" without checking whether the task's mask burden
   fits is how teams spend six months on tooling they will replace.
2. **Ontology lives in the platform UI.** CVAT and Label Studio both
   let you edit the label schema in-tool. Doing so without a commit
   trail means the ontology is unreproducible and the dataset is
   effectively unversioned.
3. **ID reuse on class deletion.** Deleting class ID 7 and reusing it
   for a new class is a silent correctness bug: all past annotations
   with `category_id=7` now mean something different. Deletion is
   always MAJOR and the ID is tombstoned.
4. **Attributes used to encode missing classes.** "Just add an
   `is_carpet` boolean to `floor`" postpones the semantic-segmentation
   split and makes the attribute a second-class ontology element.
   Promote to a real class with a MINOR bump.
5. **Ignoring reflections / shadows / phantom objects.** The downstream
   model learns the labels you give it. If reflections are
   inconsistently annotated (sometimes labelled, sometimes not), the
   model will hallucinate phantom instances at test time.
6. **Review state conflated with export eligibility.** Exporting
   "annotated" (not "accepted") data leaks unreviewed labels into
   training. Export filter must be `state == accepted` and this filter
   lives in CI, not an annotator's muscle memory.
7. **No `needs_rule` escape valve.** When annotators have no legitimate
   way to say "the ontology doesn't cover this frame," they guess. The
   guesses are indistinguishable from signal downstream.
8. **Hosted platform chosen for PII-sensitive imagery without a data
   processing agreement.** This is simultaneously a legal, a NIST AI
   RMF **Govern**, and an OWASP ML Top 10 ML06 (model and data
   provenance) failure. Self-host or sign the DPA — do not hope.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Govern 1.1
  (accountability for data) and Map 2.1–2.3 (context and scope of
  intended use) frame the ontology-as-contract requirement.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>. ML02
  (Data Poisoning) and ML06 (Model and Data Provenance) are the
  attack surfaces the ontology-change procedure defends against.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques covering training
  data manipulation apply to any labelling platform where review state
  does not gate export.

Reference implementations and project documentation:

- CVAT project documentation.
  <https://docs.cvat.ai/>. Label schema, review workflow states,
  COCO / Pascal VOC export semantics.
- Label Studio project documentation.
  <https://labelstud.io/guide/>. Taxonomy template, user roles,
  JSON / COCO export.
- Hugging Face `datasets` schema conventions (used by the export map
  consumers). <https://huggingface.co/docs/datasets/>.

Foundational references on ontology / dataset governance:

- Gebru, T. et al. *Datasheets for Datasets.* Communications of the
  ACM, 2021. Motivation and provenance questions the ontology file
  helps answer; the datasheet itself is produced in
  [exercise-06](../exercise-06-datasheets-for-one-production-dataset/SOLUTION.md).
- Paullada, A. et al. *Data and its (dis)contents: A survey of dataset
  development and use in machine learning research.* Patterns, 2021.
  Classes of failures the ambiguous-case rules are designed to prevent.
