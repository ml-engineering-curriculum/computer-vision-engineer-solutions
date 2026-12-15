# Exercise 05 — DVC and FiftyOne: Dataset Version and Analysis

Module: `mod-107-cv-data-engineering-and-synthetic-data`
Type: implementation + design exercise (runnable DVC + FiftyOne harness
with dataset-version contract, analysis views, and grading rubric)

---

## 1. Solution overview

The deliverable is a **dataset-versioning + analysis harness**: DVC
tracks the physical dataset (images, labels, provenance sidecars,
splits) with content-addressed storage and reproducible pipelines;
FiftyOne provides the analysis plane — label-quality views,
per-slice metrics, duplicate detection, mistake-mining, and the
evidence surface for the data decisions the module takes.

The division of labour is deliberate:

- **DVC answers the *what*.** What exact bytes are in dataset
  `v2026.12.3`? Where did they come from? Which labelling-platform
  export, active-learning round, diffusion-augmentation batch, and
  simulator recipe contributed them? What is the hash?
- **FiftyOne answers the *is-this-good*.** Which frames have
  conflicting labels? Which classes are under-represented? Which
  images are near-duplicates? Which minority-slice frames need
  attention? Where is the model from exercise-02 making its mistakes?

Neither tool replaces the other. Teams that use only DVC ship broken
labels with perfect reproducibility; teams that use only FiftyOne
produce great insight into a dataset no one can reproduce.

Design claims this exercise encodes:

1. **A dataset version is an immutable artefact.** Once
   `v2026.12.3` is tagged, its contents never change. Fixes land in
   `v2026.12.4`. This is a NIST AI RMF **Map 2.3** auditability
   requirement.
2. **Every frame has a provenance sidecar** (shape defined in
   exercise-03). DVC enforces that no frame is admitted without one.
3. **Splits are first-class columns in the manifest**, not directory
   layouts. A frame can be `split=train,source=real,ontology=2026.12.0`
   simultaneously; a flat directory layout cannot express this.
4. **FiftyOne views are the human-readable audit trail.** Written-down
   saved views reproduce the analysis a reviewer ran. A Jupyter
   notebook that generates "a plot" without a saved view is not
   evidence.

Dependencies on the rest of the module:

- Ontology and labelling export from
  [exercise-01](../exercise-01-labelling-platform-choice-and-ontology-governance/SOLUTION.md).
- Active-learning round manifests from
  [exercise-02](../exercise-02-active-learning-loop-with-bald-and-coreset/SOLUTION.md).
- Diffusion-synthetic frames + provenance from
  [exercise-03](../exercise-03-diffusion-augmentation-and-hard-negative-mining/SOLUTION.md).
- Simulator-synthetic frames + provenance from
  [exercise-04](../exercise-04-isaac-sim-and-carla-synthetic-data-recipe/SOLUTION.md).
- The datasheet in
  [exercise-06](../exercise-06-datasheets-for-one-production-dataset/SOLUTION.md)
  is generated *from* the dataset version produced here.

Output artifacts:

- `dvc.yaml` — the DAG pipeline that materialises a dataset version
  from the upstream sources.
- `params.yaml` — the version numbers, split ratios, and ontology
  pin.
- `dataset_manifest.parquet` — the per-frame table (split, source,
  ontology version, class counts, sha256).
- `fiftyone_load.py` — one-shot script that materialises a FiftyOne
  dataset from the DVC-tracked bits.
- `analysis_views.py` — the saved views (label errors, duplicates,
  slice metrics, mistake-mining against the exercise-02 model).
- `version_release_memo.md` — the released-version memo (what
  changed, why, how to roll back).

---

## 2. Worked implementation

### 2.1 Dataset version semantics

Semver on the dataset itself, not on the codebase. Rules:

- **MAJOR (`X.0.0`)** — ontology MAJOR bump (ID change, class
  deletion). All consumers (training scripts, model cards) must adapt.
- **MINOR (`x.Y.0`)** — new frames, new split, new source (e.g.,
  simulator added), ontology MINOR bump (new class). Backward
  compatible for existing training code.
- **PATCH (`x.y.Z`)** — label-fix only. No frame added or removed.
  Same frame set, better labels. Safe to adopt without retraining,
  but recommended.

Version strings include the ontology pin:
`v2026.12.3+ont2026.12.0`. The `+ont…` suffix is build metadata per
semver — it makes the ontology dependency visible without affecting
version ordering.

### 2.2 DVC pipeline (`dvc.yaml`)

DVC's primary role is content-addressed storage + a reproducible DAG.
The pipeline materialises a dataset version from the upstream sources.

```yaml
# dvc.yaml
stages:
  pull_real_labels:
    cmd: python tools/export_from_cvat.py
          --ontology-version ${ontology_version}
          --state accepted
          --out stages/real/
    deps:
      - tools/export_from_cvat.py
      - ontology/ontology.yaml
    params:
      - ontology_version
      - cvat_project_id
    outs:
      - stages/real/

  pull_active_learning_rounds:
    cmd: python tools/collect_al_rounds.py
          --from-round ${al_start_round}
          --to-round ${al_end_round}
          --out stages/al/
    deps:
      - tools/collect_al_rounds.py
      - stages/real/              # AL rounds extend the real set
    params:
      - al_start_round
      - al_end_round
    outs:
      - stages/al/

  pull_diffusion_synthetic:
    cmd: python tools/collect_synthetic.py
          --source diffusion
          --batch ${diffusion_batch}
          --out stages/synth_diffusion/
    deps:
      - tools/collect_synthetic.py
    params:
      - diffusion_batch
    outs:
      - stages/synth_diffusion/

  pull_simulator_synthetic:
    cmd: python tools/collect_synthetic.py
          --source isaac_sim
          --recipe ${sim_recipe_version}
          --out stages/synth_sim/
    deps:
      - tools/collect_synthetic.py
    params:
      - sim_recipe_version
    outs:
      - stages/synth_sim/

  check_provenance:
    cmd: python tools/check_provenance.py
          --dirs stages/real stages/al stages/synth_diffusion stages/synth_sim
    deps:
      - tools/check_provenance.py
      - stages/real/
      - stages/al/
      - stages/synth_diffusion/
      - stages/synth_sim/

  build_manifest:
    cmd: python tools/build_manifest.py
          --dirs stages/real stages/al stages/synth_diffusion stages/synth_sim
          --split-ratios ${split_ratios}
          --seed ${split_seed}
          --ontology-version ${ontology_version}
          --out dataset/dataset_manifest.parquet
    deps:
      - tools/build_manifest.py
      - stages/real/
      - stages/al/
      - stages/synth_diffusion/
      - stages/synth_sim/
    params:
      - split_ratios
      - split_seed
      - ontology_version
    outs:
      - dataset/dataset_manifest.parquet

  package_dataset_version:
    cmd: python tools/package_version.py
          --manifest dataset/dataset_manifest.parquet
          --version ${dataset_version}
          --out dataset/${dataset_version}/
    deps:
      - tools/package_version.py
      - dataset/dataset_manifest.parquet
    params:
      - dataset_version
    outs:
      - dataset/${dataset_version}/
```

Notes:

- **`check_provenance` is a gate.** The stage reads every file in the
  staging directories and asserts the presence of a `.provenance.json`
  sidecar with the required fields (defined in exercise-03). Any frame
  without provenance is a hard error; DVC refuses to continue, which
  means refuses to publish a dataset version.
- **Deterministic splits.** `split_seed` is a params entry; changing it
  requires a MINOR bump. Changing `split_ratios` is also a MINOR bump
  (consumer training scripts may need to re-evaluate).
- **Content-addressed storage.** DVC's cache stores each file by its
  sha256; the `dvc push` to remote is write-once, so no dataset
  version can accidentally overwrite another.

### 2.3 Manifest (`dataset_manifest.parquet`)

The manifest is the source of truth for *what is in this dataset
version*. Every downstream consumer (training, FiftyOne, model-card
builder) reads the manifest, not the directory tree.

Schema (one row per frame):

| Column | Type | Notes |
|---|---|---|
| `frame_id` | string | Globally unique; sha256(provenance_sidecar) |
| `path` | string | Relative path in the dataset version |
| `image_sha256` | string | Content hash of the image bytes |
| `width` | int | Pixels |
| `height` | int | Pixels |
| `source` | enum | `real`, `al_round`, `diffusion`, `isaac_sim` |
| `source_round` | string | Round or batch identifier (nullable) |
| `ontology_version` | string | Must match the version-level pin |
| `split` | enum | `train`, `val`, `test`, `held_out` |
| `fairness_slice` | string | Slice tag or empty |
| `license` | string | Per-frame licence string |
| `has_people` | bool | Fast filter for governance review |
| `num_boxes_total` | int | Precomputed for budget views |
| `num_boxes_per_class` | map<int,int> | Precomputed for class balance |
| `creation_date` | date | Capture or synth generation date |
| `labelling_platform` | string | `cvat`, `generated`, `simulator` |
| `labelling_reviewer` | string | Reviewer ID (nullable for synth) |

Why precomputed class counts in the manifest:

- Analysis views in FiftyOne rely on them for fast group-by queries.
- Governance checks (e.g., "no frame is 90% of one class in the
  training split") run from the manifest, not by re-reading images.
- Any manifest refresh re-derives these, so they cannot drift.

### 2.4 Provenance check

```python
# tools/check_provenance.py
"""Reject any frame in the staging dirs without a required provenance
sidecar; reject any sidecar whose fields do not match the pinned
ontology version.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REQUIRED = {
    "real":        {"ontology_version", "class_id", "image_sha256", "labelling_platform"},
    "al_round":    {"ontology_version", "class_id", "image_sha256", "al_round", "policy"},
    "diffusion":   {"ontology_version", "base_model", "controlnet", "scheduler", "seed", "sha256"},
    "isaac_sim":   {"ontology_version", "isaac_sim_version", "asset_bundle_sha256", "seed", "sha256"},
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--ontology-version", required=True)
    args = ap.parse_args()

    errors: list[str] = []
    for d in map(Path, args.dirs):
        kind = d.name.removeprefix("stages/").removeprefix("synth_")
        kind = {"real": "real", "al": "al_round",
                "diffusion": "diffusion", "sim": "isaac_sim"}.get(kind, kind)
        required = REQUIRED.get(kind)
        if required is None:
            errors.append(f"unknown source dir: {d}")
            continue
        for img in d.rglob("*.png"):
            sidecar = img.with_suffix(img.suffix + ".provenance.json")
            if not sidecar.exists():
                errors.append(f"missing sidecar: {img}")
                continue
            rec = json.loads(sidecar.read_text())
            missing = required - rec.keys()
            if missing:
                errors.append(f"{img} missing fields: {sorted(missing)}")
                continue
            if rec["ontology_version"] != args.ontology_version:
                errors.append(f"{img} ontology mismatch: {rec['ontology_version']}")

    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

### 2.5 FiftyOne load (`fiftyone_load.py`)

```python
# fiftyone_load.py
"""Materialise a FiftyOne dataset from the DVC-tracked manifest.

The FiftyOne dataset carries all manifest columns + the detection /
segmentation labels. From there, analysis_views.py registers the saved
views that are the human-readable audit surface.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import fiftyone as fo
import pandas as pd

from io_utils import load_labels_for_frame   # COCO loader keyed by frame_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--version", required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.manifest)
    ds_name = f"indoor_robot_{args.version.replace('.', '_').replace('+', '_')}"
    if ds_name in fo.list_datasets():
        fo.delete_dataset(ds_name)
    ds = fo.Dataset(ds_name, persistent=True)
    ds.tags = [args.version]

    samples = []
    for row in df.itertuples(index=False):
        sample = fo.Sample(filepath=str(Path(args.dataset_root) / row.path))
        sample["frame_id"] = row.frame_id
        sample["source"] = row.source
        sample["ontology_version"] = row.ontology_version
        sample["split"] = row.split
        sample["fairness_slice"] = row.fairness_slice
        sample["license"] = row.license
        sample["labelling_platform"] = row.labelling_platform
        sample["labelling_reviewer"] = row.labelling_reviewer
        sample["num_boxes_total"] = row.num_boxes_total

        labels = load_labels_for_frame(row.frame_id, args.dataset_root)
        sample["ground_truth"] = fo.Detections(detections=labels["detections"])
        if "segmentation" in labels:
            sample["gt_segmentation"] = labels["segmentation"]
        samples.append(sample)
    ds.add_samples(samples)
    print(f"loaded {len(samples)} samples into FiftyOne dataset {ds_name}")


if __name__ == "__main__":
    main()
```

### 2.6 Saved analysis views (`analysis_views.py`)

Saved views are the key artefact — they survive kernel restarts and
are the evidence that a specific analysis was run against a specific
dataset version.

```python
# analysis_views.py
"""Register the canonical saved views used by reviewers.

Run once after fiftyone_load.py. The same code is re-runnable; views
with the same name are overwritten.
"""
from __future__ import annotations

import fiftyone as fo
import fiftyone.brain as fob
import fiftyone.utils.eval as foue
from fiftyone import ViewField as F


def register_views(ds: fo.Dataset, model_predictions_field: str | None = None) -> None:

    # 1. Label density & class balance
    ds.save_view(
        "class_balance_train",
        ds.match(F("split") == "train")
          .group_by("num_boxes_total")
          .limit(5_000),
    )

    # 2. Minority-slice coverage audit
    ds.save_view(
        "minority_slice_coverage",
        ds.match(F("fairness_slice") != "")
          .sort_by("fairness_slice"),
    )

    # 3. Potential label errors — FiftyOne Brain's `mistakenness` run
    if model_predictions_field is not None:
        fob.compute_mistakenness(
            ds, pred_field=model_predictions_field,
            label_field="ground_truth",
        )
        ds.save_view(
            "label_errors_top",
            ds.sort_by("mistakenness", reverse=True).limit(500),
        )

    # 4. Near-duplicate detection — uniqueness run
    fob.compute_uniqueness(ds)
    ds.save_view(
        "near_duplicates",
        ds.sort_by("uniqueness").limit(500),
    )

    # 5. Synthetic vs real distribution — class balance split
    ds.save_view(
        "synthetic_vs_real_class_balance",
        ds.match(F("source").is_in(["real", "diffusion", "isaac_sim"])),
    )

    # 6. Per-source audit — provenance drill-down
    for src in ["real", "al_round", "diffusion", "isaac_sim"]:
        ds.save_view(
            f"source_{src}",
            ds.match(F("source") == src),
        )

    # 7. Mistake mining — against the exercise-02 model
    if model_predictions_field is not None:
        results = foue.evaluate_detections(
            ds, pred_field=model_predictions_field,
            gt_field="ground_truth", eval_key="eval_v1",
            iou=0.5, compute_mAP=True,
        )
        ds.save_view(
            "fn_hard_cases",
            ds.match(F("eval_v1_fn") > 0).sort_by("eval_v1_fn", reverse=True),
        )
        ds.save_view(
            "fp_hard_cases",
            ds.match(F("eval_v1_fp") > 0).sort_by("eval_v1_fp", reverse=True),
        )


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--predictions-field", default=None)
    args = ap.parse_args()
    ds = fo.load_dataset(args.dataset)
    register_views(ds, model_predictions_field=args.predictions_field)
    print("registered views:", ds.list_saved_views())


if __name__ == "__main__":
    main()
```

The views close the loop with the other exercises:

- `fn_hard_cases` is the input to the hard-negative miner in
  exercise-03.
- `label_errors_top` is what the exercise-01 reviewer attacks on the
  next labelling SOP pass.
- `near_duplicates` is the sanity check for the AL batches in
  exercise-02; CORESET should not have surfaced true duplicates.

### 2.7 Release memo (`version_release_memo.md`)

Short, standardised, one per MINOR / MAJOR tag:

```markdown
# Dataset release — v2026.12.3+ont2026.12.0

Previous: v2026.12.2+ont2026.12.0.

Change summary:
- Added 2 000 real frames from AL rounds 7–8 (policy: hybrid).
- Added 400 diffusion-synthetic long-tail frames (variant C config).
- No ontology change.
- Three label corrections against mistakenness view run on v2026.12.2
  (class 7 `cat`, class 11 `highchair`).

Impact:
- Training-eligible: +2 400 frames, split per deterministic hash.
- Val split: UNCHANGED frames; two label fixes.
- Minority slice coverage: +40 frames in `dark_lowlight_infant`;
  still below target (160 / 300).

Rollback:
- `dvc checkout v2026.12.2+ont2026.12.0` restores the prior dataset
  bit-for-bit. Models trained on v2026.12.2 remain valid consumers.

Signed-off: perception-lead, data-eng-lead.
```

### 2.8 Governance mapping

| Governance requirement | Where it's satisfied |
|---|---|
| NIST AI RMF Map 2.3 — dataset content documented | Manifest + per-frame provenance sidecars; datasheet (exercise-06) |
| NIST AI RMF Measure 2.6 — ongoing monitoring | FiftyOne mistake-mining / mistakenness views re-run per version |
| NIST AI RMF Measure 2.11 — fairness implications | `minority_slice_coverage` view + release memo slice-counts |
| OWASP ML Top 10 ML02 — poisoning | Content-addressed storage; `check_provenance` gate; no mutable dataset versions |
| OWASP ML Top 10 ML06 — provenance | Per-frame sidecars + per-version manifest + semver with ontology pin |
| MITRE ATLAS — training-data manipulation | Write-once remote; dataset history is in-repo and signed |

---

## 3. Validation steps

1. **DAG reproducibility.** `dvc repro` on a clean checkout rebuilds
   the manifest; the manifest sha256 is identical to the committed
   value. Any drift means a stage is non-deterministic (e.g., parallel
   enumeration order).
2. **Provenance gate.** Delete one `.provenance.json` sidecar from
   staging; `dvc repro` must fail at `check_provenance` with the
   missing-file path called out.
3. **Version immutability.** Attempting to overwrite
   `dataset/v2026.12.3/` must fail (the DVC remote is write-once;
   enforce via remote config).
4. **Manifest ↔ FiftyOne parity.** Count rows by source in the
   manifest; count samples by source in FiftyOne. Must match exactly.
   Drift indicates `fiftyone_load.py` silently skipped rows.
5. **Saved view roundtrip.** `register_views` → close process → open
   fresh process → `fo.load_dataset(...).list_saved_views()` returns
   all the registered views. Views that do not persist indicate the
   dataset was created non-persistent.
6. **Slice coverage check.** For each named fairness slice, the
   manifest's per-slice count must meet the target in the release
   memo. If not, the release is blocked.
7. **Determinism of splits.** Re-running `build_manifest.py` with the
   same `split_seed` yields identical split assignments. Changing the
   seed changes assignments; that is a MINOR bump.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **DVC DAG** — pipeline rebuilds bit-identical from params | ad-hoc scripts | partial DVC | full DAG | full DAG + dvc.lock committed + CI repro check |
| **Manifest as source of truth** — consumers read the manifest, not the directory | directory layout | partial manifest | complete manifest | manifest + schema-validated |
| **Provenance gating** — no admittance without a sidecar | not enforced | spot-check | hard-gate stage | hard-gate + per-source required fields |
| **Version semantics** — semver + ontology pin | no versioning | version only | semver | semver + ontology pin + rollback |
| **FiftyOne analysis** — saved views, not notebooks | ad-hoc notebook | one view | several views | full view set + mistake-mining + brain runs |
| **Slice coverage** — minority slices are measured and gated | missing | present | measured | measured + release-blocking target |
| **Release memo** — one per minor / major, with rollback | missing | summary only | summary + impact | summary + impact + rollback + sign-off |

Automatic failures:

- A dataset version was mutated after tagging.
- Any frame admitted without a provenance sidecar.
- Splits re-randomise per run (non-deterministic assignment).

---

## 5. Common mistakes

1. **Using git for images.** Git's packfiles are not a dataset
   backend; the repo bloats and the dataset becomes unreproducible.
   DVC's content-addressed store exists for exactly this reason.
2. **Directory-as-manifest.** `train/`, `val/`, `test/` directories
   preclude multi-dimensional splits (by source, by fairness slice,
   by ontology version). The manifest-as-table design is the fix.
3. **Mutable dataset versions.** "I'll just add the three missing
   frames to v2026.12.3." Now there are two different
   `v2026.12.3`'s in the wild. Every fix is a new version, no
   exceptions.
4. **Skipping the provenance gate in CI.** Teams add `check_provenance`
   locally but let CI merge PRs that bypass it. The gate must run in
   CI and on `dvc repro` — treating it as an optional local check
   defeats it.
5. **FiftyOne notebooks as audit trail.** A one-off Jupyter cell is
   not reproducible evidence. Register saved views and keep the
   registration script in-repo; the notebook is an inspection
   surface, not a record.
6. **Random splits per run.** Non-seeded splits across versions make
   leakage detection impossible. Pin `split_seed`; a change to the
   seed is a MINOR bump with retraining implications.
7. **One dataset, many ontologies.** Admitting frames labelled
   against different ontology versions into the same dataset version
   produces silent label-schema mixing. The manifest's
   `ontology_version` column must equal the version-level pin for
   every row.
8. **Ignoring dvc.lock.** `dvc.lock` is the exact-input-hashes
   contract. If it is not committed, pipeline "reproducibility" is
   marketing, not fact.
9. **Trusting `uniqueness` on synthetic-heavy sets.** FiftyOne Brain's
   uniqueness ranking is based on learned embeddings; synthetic frames
   cluster tightly in embedding space and can appear "unique" or
   "duplicated" depending on the model. Always re-run after a
   synthetic batch is added, and sanity-check by eye.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF 1.0).*
  NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Map 2.3
  (dataset content), Measure 2.6 (ongoing monitoring), and Measure
  2.11 (fairness implications) frame the manifest + FiftyOne audit
  trail.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (Data Poisoning) and ML06 (Model and Data Provenance) shape the
  immutable-version + content-addressed-storage requirements.
- MITRE ATLAS. <https://atlas.mitre.org/>. Training-data manipulation
  techniques are the adversarial model behind write-once remotes.

Reference implementations and project documentation:

- DVC project documentation.
  <https://dvc.org/doc>. Pipeline definition, params, remotes,
  content-addressed storage.
- Voxel51. *FiftyOne documentation.*
  <https://docs.voxel51.com/>. Dataset model, views, FiftyOne Brain
  (`compute_uniqueness`, `compute_mistakenness`), evaluation API.
- Apache Parquet.
  <https://parquet.apache.org/docs/>. Manifest storage format.

Foundational references:

- Gebru, T. et al. *Datasheets for Datasets.* Communications of the
  ACM, 2021. The dataset-level documentation the manifest and
  release memo feed into; delivered in
  [exercise-06](../exercise-06-datasheets-for-one-production-dataset/SOLUTION.md).
- Krishna, R. et al. *Visual Genome — Connecting Language and Vision
  Using Crowdsourced Dense Image Annotations.* IJCV 2017. An
  illustrative case for why manifests and class-balance views matter
  at scale.
