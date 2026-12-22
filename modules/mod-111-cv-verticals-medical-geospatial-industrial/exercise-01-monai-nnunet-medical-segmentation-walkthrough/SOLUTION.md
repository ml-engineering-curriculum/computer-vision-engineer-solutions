# Exercise 01 — MONAI + nnU-Net Medical Segmentation Walkthrough

Module: `mod-111-cv-verticals-medical-geospatial-industrial`
Type: implementation walkthrough (data loader + segmentation
baseline + evaluation harness + grading rubric)

---

## 1. Solution overview

The deliverable is a **runnable 3D medical-segmentation baseline**
that:

- reads a volumetric dataset in a format every medical-imaging
  pipeline must accept (NIfTI for research, DICOM for clinical),
- trains a self-configuring U-Net on it using **nnU-Net** as the
  reference planner and trainer,
- is wrapped in **MONAI** transforms and metrics so the loader,
  augmentations, and Dice / Hausdorff reporting match the medical-
  imaging convention the rest of the vertical uses,
- and emits an evaluation artefact (`results/eval_summary.json`)
  that is the item-level evidence
  [exercise-02](../exercise-02-fda-samd-gmlp-pccp-ml-engineering-slice/SOLUTION.md)
  consumes.

The walkthrough's job is not to beat any public benchmark. Its job
is to **ground the medical-imaging vocabulary** — spacing, direction,
foreground voxels, per-class Dice — that the FDA-evidence slice and
all downstream exercises reuse, and to pin the exact tooling that
the FDA's own documentation and recent competitions treat as
reference.

Why MONAI *and* nnU-Net together:

- **MONAI** is the PyTorch-idiomatic medical-imaging toolkit —
  transforms (`LoadImaged`, `Spacingd`, `Orientationd`,
  `ScaleIntensityRanged`), metrics (`DiceMetric`,
  `HausdorffDistanceMetric`), and sliding-window inference. It is
  the right framework for the parts of the pipeline that are
  everyday ML code. <https://monai.io/>.
- **nnU-Net** is the self-configuring segmentation framework —
  given a dataset in its expected layout, it plans spacing, patch
  size, batch size, architecture (2D vs 3D vs cascade), and
  training schedule without manual tuning, and has won or
  near-won most public medical segmentation benchmarks since 2018.
  It is the right framework for the "pick a sensible default U-Net
  for this specific volumetric dataset" decision.
  <https://github.com/MIC-DKFZ/nnUNet>.

Output artifacts (all in-repo):

- `src/data/medical_loader.py` — MONAI `CacheDataset` + transform
  pipeline that reads either a NIfTI or a DICOM series into a
  canonically-oriented, resampled 4D tensor.
- `src/train/nnunet_wrapper.py` — thin wrapper that calls
  `nnUNetv2_plan_and_preprocess`, `nnUNetv2_train`, and
  `nnUNetv2_predict` with pinned flags and a frozen fold layout.
- `src/eval/medical_eval.py` — MONAI-based Dice + 95-th-percentile
  Hausdorff distance (`HD95`) reporter.
- `configs/msd_task09_spleen.yaml` — frozen config for the
  walkthrough dataset (Medical Segmentation Decathlon task 09,
  spleen) so numbers are reproducible on a single workstation GPU.
- `README.md` — how to run it end-to-end.

---

## 2. Worked implementation

### 2.1 Dataset and scope

The walkthrough uses **Task 09 (Spleen)** from the Medical
Segmentation Decathlon (MSD). MSD is a public benchmark suite of
ten 3D medical-imaging tasks covering ten anatomies / modalities,
released under CC-BY-SA with a canonical train / test split. Task
09 is a single-class, single-modality CT task — small enough to
converge on one GPU in a few hours but large enough to exercise
every vocabulary point the module needs.

Reference: Antonelli, M. et al. *The Medical Segmentation
Decathlon.* Nature Communications 13, 4128 (2022).
<https://www.nature.com/articles/s41467-022-30695-9>. Download
page: <http://medicaldecathlon.com/>.

The pipeline runs unchanged on any MSD task and on any
nnU-Net-formatted dataset. Task 09 is chosen for reproducibility,
not because spleen segmentation is the most interesting problem;
the rubric's "generalisation" line requires the author to run one
additional task from MSD (or a similar public dataset) and record
results so the config is not silently overfit.

### 2.2 File formats

Two formats appear and cannot be confused:

- **NIfTI** (`.nii`, `.nii.gz`) — the research-imaging container.
  One file per volume; metadata (spacing, orientation, affine) is
  in the file header. MONAI's `LoadImaged` and nnU-Net's planner
  both expect NIfTI by default.
- **DICOM** (`.dcm`) — the clinical-imaging container. One file
  per slice, with per-slice metadata and a PatientID / StudyID /
  SeriesID / SOPInstanceUID hierarchy. Required when the dataset
  originates in a clinical PACS. `pydicom` and MONAI's
  `LoadImaged(image_only=False, reader="PydicomReader")` handle the
  read; explicit reconstruction to a NIfTI-canonical oriented
  volume is the recommended pre-processing step before training.

Reference: NEMA. *Digital Imaging and Communications in Medicine
(DICOM) Standard.* <https://www.dicomstandard.org/>. The DICOM
standard is the controlling specification for clinical imaging
data; any pipeline that claims clinical compatibility must honour
the standard's orientation and spacing conventions.

The walkthrough's loader reads MSD NIfTI files directly. A
separate `dicom_to_nifti_demo.py` script shows the clinical-side
round-trip using `pydicom` + `SimpleITK`, so the downstream
regulatory slice has a demonstrable DICOM-ingestion path.

### 2.3 Loader (`medical_loader.py`)

```python
# src/data/medical_loader.py
"""
MONAI-based loader for 3D medical segmentation.

Returns, per sample:
  - image:   Tensor[C, D, H, W]   (C=1 for CT, C=4 for multi-modal MRI)
  - label:   Tensor[1, D, H, W]   (integer class map)
  - meta:    dict with affine, original_affine, spacing

Transforms happen on the CPU inside the dataset. The order is
intentional: Load -> EnsureChannelFirst -> Orientation -> Spacing
-> Intensity, then randomised augments only in the training branch.
Changing the order (e.g., intensity before spacing) silently
changes voxel statistics and breaks reproducibility against the
nnU-Net planner, which expects the canonical order.
"""

from pathlib import Path
from typing import Sequence

from monai.data import CacheDataset, DataLoader, list_data_collate
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    EnsureTyped,
)


def make_transforms(spacing: Sequence[float] = (1.5, 1.5, 2.0),
                    hu_range: Sequence[int] = (-57, 164),
                    patch: Sequence[int] = (96, 96, 96),
                    train: bool = True) -> Compose:
    base = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=spacing,
                 mode=("bilinear", "nearest")),
        ScaleIntensityRanged(keys=["image"],
                             a_min=hu_range[0], a_max=hu_range[1],
                             b_min=0.0, b_max=1.0, clip=True),
        CropForegroundd(keys=["image", "label"], source_key="image"),
    ]
    if train:
        base += [
            RandCropByPosNegLabeld(
                keys=["image", "label"], label_key="label",
                spatial_size=patch, pos=1, neg=1, num_samples=4,
                image_key="image", image_threshold=0,
            ),
            RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
            RandRotate90d(keys=["image", "label"], prob=0.5,
                          max_k=3, spatial_axes=(0, 1)),
        ]
    base += [EnsureTyped(keys=["image", "label"])]
    return Compose(base)


def build_dataloader(data_list, train: bool, cache_rate: float = 1.0,
                     batch_size: int = 2, num_workers: int = 4):
    tf = make_transforms(train=train)
    ds = CacheDataset(data=data_list, transform=tf,
                      cache_rate=cache_rate, num_workers=num_workers)
    return DataLoader(ds, batch_size=batch_size, shuffle=train,
                      num_workers=num_workers, collate_fn=list_data_collate)
```

Four conventions the loader commits to:

1. **Orientation is fixed to RAS.** MONAI's `Orientationd` writes
   the volume into Right-Anterior-Superior canonical orientation.
   Every downstream module assumes RAS; omitting it is the single
   most common source of silent left-right flips in medical
   segmentation.
2. **Spacing is fixed.** `Spacingd` resamples to the voxel pitch
   nnU-Net's planner computed for this dataset (`(1.5, 1.5, 2.0)`
   mm for MSD task 09 on the default plan). Training at native
   spacing is not forbidden — it is just not the planner's
   default, and reporting against the planner's default is what
   makes numbers comparable.
3. **Intensity is clipped to a modality-appropriate window.** CT
   uses Hounsfield units; for abdominal organs the soft-tissue
   window `[-57, 164]` HU is the nnU-Net default for task 09.
   Using the full int16 range instead silently amplifies noise.
   MRI uses z-score normalisation per volume (not shown here);
   the loader accepts either strategy via config.
4. **Patch cropping is positive/negative-balanced.** The
   foreground-background class ratio in a volumetric CT is
   typically 1:1000+; `RandCropByPosNegLabeld` samples balanced
   patches so training is not dominated by background voxels.

### 2.4 nnU-Net wrapper (`nnunet_wrapper.py`)

nnU-Net v2 expects a specific on-disk layout. The wrapper
materialises MSD task 09 into that layout and then invokes the
command-line entry points:

```python
# src/train/nnunet_wrapper.py
"""
Thin wrapper around nnU-Net v2 CLI entry points.

Rationale: nnU-Net's value proposition is its *planner*. Replacing
the planner with hand-tuned code loses the published reproducibility
guarantees and voids the reference numbers nnU-Net reports in its
papers. The wrapper exists only to materialise the dataset and
invoke the planner / trainer / predictor with pinned flags.
"""

import os
import subprocess
from pathlib import Path


DATASET_ID = 9          # nnU-Net dataset ID used in results
PLAN_NAME = "nnUNetPlans"
TRAINER = "nnUNetTrainer"
CONFIG = "3d_fullres"   # or "2d", "3d_lowres", "3d_cascade_fullres"


def _env():
    # nnU-Net v2 reads three environment variables.
    env = os.environ.copy()
    env.setdefault("nnUNet_raw", str(Path("data/nnUNet_raw").resolve()))
    env.setdefault("nnUNet_preprocessed",
                   str(Path("data/nnUNet_preprocessed").resolve()))
    env.setdefault("nnUNet_results",
                   str(Path("data/nnUNet_results").resolve()))
    return env


def plan_and_preprocess():
    subprocess.check_call(
        ["nnUNetv2_plan_and_preprocess",
         "-d", str(DATASET_ID), "--verify_dataset_integrity"],
        env=_env(),
    )


def train(fold: int = 0):
    subprocess.check_call(
        ["nnUNetv2_train",
         str(DATASET_ID), CONFIG, str(fold),
         "--npz"],                          # save softmax for ensembling
        env=_env(),
    )


def predict(input_dir: str, output_dir: str, fold: int = 0):
    subprocess.check_call(
        ["nnUNetv2_predict",
         "-i", input_dir, "-o", output_dir,
         "-d", str(DATASET_ID), "-c", CONFIG, "-f", str(fold),
         "-tr", TRAINER, "-p", PLAN_NAME,
         "--save_probabilities"],
        env=_env(),
    )
```

The wrapper does **not** reimplement the planner, the trainer, or
the cross-validation logic. nnU-Net's planner computes patch size,
batch size, pool kernels, strides, number of stages, and training
schedule from the dataset fingerprint (median spacing, median
shape, foreground intensity distribution). Replacing the planner
is the fastest way to regress against nnU-Net's reported numbers;
the rubric penalises it.

Primary reference: Isensee, F. et al. *nnU-Net: a self-configuring
method for deep learning-based biomedical image segmentation.*
Nature Methods 18, 203–211 (2021).
<https://www.nature.com/articles/s41592-020-01008-z>. The v2
code and docs are at <https://github.com/MIC-DKFZ/nnUNet>.

### 2.5 Evaluation (`medical_eval.py`)

The walkthrough reports two primary metrics, both standard in the
medical-segmentation literature:

- **Dice similarity coefficient** — per-class overlap. In MONAI
  this is `DiceMetric`. The MSD leaderboard reports per-task mean
  Dice as its primary score.
- **95-th percentile Hausdorff distance (HD95)** — a boundary
  metric that is less sensitive to a single outlier voxel than
  the full Hausdorff maximum. In MONAI this is
  `HausdorffDistanceMetric(percentile=95)`.

```python
# src/eval/medical_eval.py
import json
from pathlib import Path

import torch
from monai.metrics import DiceMetric, HausdorffDistanceMetric
from monai.transforms import AsDiscrete


def evaluate(pred_probs, gt_labels, num_classes, out_path):
    """pred_probs: Tensor[B, C, D, H, W]; gt_labels: Tensor[B, 1, D, H, W]."""
    to_onehot = AsDiscrete(to_onehot=num_classes)
    argmax = AsDiscrete(argmax=True, to_onehot=num_classes)

    dice = DiceMetric(include_background=False, reduction="mean_batch")
    hd95 = HausdorffDistanceMetric(include_background=False,
                                   percentile=95, reduction="mean_batch")

    preds = [argmax(p) for p in pred_probs]
    gts = [to_onehot(g) for g in gt_labels]
    dice(y_pred=preds, y=gts)
    hd95(y_pred=preds, y=gts)

    summary = {
        "dice_per_class": dice.aggregate().tolist(),
        "hd95_per_class": hd95.aggregate().tolist(),
        "num_classes": num_classes,
    }
    Path(out_path).write_text(json.dumps(summary, indent=2))
    return summary
```

Reporting rules the walkthrough fixes:

- **Report per-class, never only global.** A model with mean Dice
  0.9 driven entirely by the background class is a model with
  zero utility. Per-class Dice is the item-level evidence
  [exercise-02](../exercise-02-fda-samd-gmlp-pccp-ml-engineering-slice/SOLUTION.md)
  cites.
- **Exclude background from the reduction.**
  `include_background=False` matches MSD and nnU-Net reporting
  conventions. Including it is a protocol error.
- **HD95, not full Hausdorff.** The maximum Hausdorff is dominated
  by any single misclassified voxel at distance and is not
  reproducible across runs; HD95 is the field's compromise.

### 2.6 Config (`configs/msd_task09_spleen.yaml`)

```yaml
dataset:
  name: msd_task09_spleen
  root: data/MSD/Task09_Spleen
  nnunet_dataset_id: 9
  num_classes: 2            # background + spleen
  modality: CT
  spacing: [1.5, 1.5, 2.0]  # from nnU-Net planner default
  hu_window: [-57, 164]

monai:
  patch_size: [96, 96, 96]
  cache_rate: 1.0
  num_workers: 4
  batch_size: 2

nnunet:
  config: 3d_fullres
  trainer: nnUNetTrainer
  plan: nnUNetPlans
  folds: [0, 1, 2, 3, 4]    # 5-fold CV is the nnU-Net default

eval:
  include_background: false
  metrics: [dice, hd95]
  gate:
    dice_mean_floor: 0.92   # spleen task; MSD leaderboard typical
    hd95_mean_ceiling_mm: 5.0
```

The config is pinned by hash in the evaluation summary so a
release-time report can be traced back to the exact training
configuration.

### 2.7 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Measure 2.1 / 2.3** — identify + evaluate performance metrics | Dice + HD95 per class via MONAI metrics; per-class reporting is required |
| NIST AI RMF **Measure 2.5** — robustness and shift | Fold-level Dice is reported (5-fold CV); cross-task generalisation line in the rubric forces a second dataset |
| NIST AI RMF **Govern 1.4** — accountability | Config is pinned; model binary hash + eval-split hash logged in `results/eval_summary.json` |
| OWASP ML Top 10 **ML06** — model and data provenance | MSD dataset version pinned; nnU-Net plan + trainer names recorded |
| MITRE ATLAS — technique: *ML Supply Chain Compromise* | nnU-Net and MONAI versions pinned in `pyproject.toml`; install from a locked requirements file |

---

## 3. Validation steps

1. **Install smoke test.** `python -c "import monai, nnunetv2; print(monai.__version__, nnunetv2.__version__)"`
   prints two pinned versions. A missing import blocks the
   walkthrough — do not substitute hand-rolled U-Net code.
2. **Dataset integrity check.** `nnUNetv2_plan_and_preprocess -d 9 --verify_dataset_integrity`
   must complete without warnings. The integrity check verifies
   that every training image has a matching label, spacings are
   consistent, and no labels are outside the declared class range.
3. **Orientation round-trip.** Load one volume, write it back to
   NIfTI, re-read it. Spacing and direction in the header must
   match the original to within floating-point tolerance. A
   mismatch means `Orientationd` and the write path disagree, and
   downstream clinical tools (which read affines, not axis
   indices) will see mirrored volumes.
4. **Overfit-one-case.** Train one fold on a single training case
   for 50 epochs; training Dice must approach 1.0 on that case.
   A model that cannot overfit one case has a label-order or
   loss-wiring bug.
5. **Fold parity.** The 5-fold Dice values are reported
   individually in `results/eval_summary.json`. A standard
   deviation across folds greater than 0.05 Dice on MSD task 09
   is a sign of unstable training (check learning-rate schedule,
   seed, and whether the planner was rerun after a dataset
   change).
6. **DICOM ingestion demo.** `dicom_to_nifti_demo.py` round-trips
   a public DICOM series (the walkthrough uses one series from
   The Cancer Imaging Archive) through `pydicom` + `SimpleITK`
   and produces a NIfTI whose spleen-channel prediction matches
   the NIfTI-native prediction on the same case to within 0.02
   Dice. This is the clinical-ingestion assurance that
   exercise-02 cites.
7. **Report dump.** The final step writes `results/eval_summary.json`
   containing per-class Dice, per-class HD95, per-fold values,
   the config hash, the nnU-Net plan name, and MONAI + nnU-Net
   version strings. This file is the input to
   [exercise-02](../exercise-02-fda-samd-gmlp-pccp-ml-engineering-slice/SOLUTION.md).

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Loader correctness** — RAS orientation, planner spacing, modality-appropriate intensity window | ad-hoc loader | MONAI loader | MONAI loader with RAS + spacing | RAS + spacing + modality-appropriate intensity + foreground-balanced patch cropping |
| **nnU-Net used as published** — planner, trainer, 5-fold CV | hand-rolled U-Net | nnU-Net called but planner replaced | nnU-Net called with default planner + 1 fold | nnU-Net with default planner + 5-fold CV |
| **Metrics correct** — per-class Dice + HD95, background excluded | global accuracy | per-class Dice | per-class Dice + HD95 | per-class Dice + HD95 + per-fold + CI |
| **File-format literacy** — NIfTI + DICOM round-trip documented | neither | NIfTI only | NIfTI + DICOM demo | NIfTI + DICOM demo with Dice-parity assertion |
| **Config is frozen** — single YAML + hash in result JSON | no config | partial | full YAML | full YAML + hash in result JSON |
| **Generalisation** — a second MSD / public task is run with the same config to show the pipeline is not task-tuned | one task | second task but failing | second task with Dice in published range | second task + per-task Dice table + nnU-Net plan comparison |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Replacing the nnU-Net planner with a hand-rolled U-Net while
  still claiming nnU-Net numbers.
- Reporting global Dice without per-class breakdown.
- Including background in the Dice reduction while comparing to
  MSD or nnU-Net leaderboard numbers.
- Mixing MSD training and test subjects across folds.
- Shipping a clinical demo without the DICOM path (orientation
  and spacing must survive the round-trip).

---

## 5. Common mistakes

1. **Writing a U-Net from scratch to "understand it better" and
   then reporting numbers against nnU-Net's.** The architecture
   is the easy part; the planner's patch size, spacing, and
   augmentation schedule are the hard part. Reproducing nnU-Net's
   numbers requires nnU-Net's planner.
2. **Left–right flips from an unfixed orientation.** A model
   trained on LAS-oriented volumes and deployed on RAS-oriented
   volumes will segment the right kidney when the clinician asked
   about the left. `Orientationd(axcodes="RAS")` prevents this.
3. **Treating DICOM pixel values as HU without rescaling.** DICOM
   CT slices store raw ADC values; the HU conversion is
   `pixel_value * RescaleSlope + RescaleIntercept`, and the
   `RescaleIntercept` of −1024 is the usual trap. `pydicom` and
   `SimpleITK` apply this automatically; raw `pydicom.dcmread`
   plus `ds.pixel_array` does *not*.
4. **Reporting a single Dice number for the whole model.** Dice
   is per-class; aggregated Dice without per-class breakdown
   hides catastrophic failures on small classes.
5. **Comparing full Hausdorff instead of HD95.** The full
   Hausdorff is non-robust to single-voxel outliers and is not
   the reported quantity in modern medical segmentation papers.
6. **Changing the fold layout.** nnU-Net's cross-validation
   splits are deterministic and published; redefining them
   invalidates any comparison to leaderboard numbers.
7. **Skipping the dataset integrity check.** A missing label
   file, a labelled class that does not exist in the task
   definition, or a spacing outlier will all be caught by
   `nnUNetv2_plan_and_preprocess --verify_dataset_integrity`. A
   silent planner run on inconsistent data produces a silent
   planner regression.
8. **Confusing MSD validation and MSD test.** MSD releases a
   test-set split with hidden labels (evaluation is server-side).
   Reporting "test Dice" computed on the training split is a
   protocol error and is the single most common reason for
   inflated internal numbers.

---

## 6. References

Frameworks (official projects):

- MONAI Consortium. *Medical Open Network for AI (MONAI).*
  <https://monai.io/>. Transforms, metrics, and sliding-window
  inference used in `src/data/medical_loader.py` and
  `src/eval/medical_eval.py`.
- Isensee, F. et al. *nnU-Net: a self-configuring method for deep
  learning-based biomedical image segmentation.* Nature Methods
  18, 203–211 (2021).
  <https://www.nature.com/articles/s41592-020-01008-z>. Code:
  <https://github.com/MIC-DKFZ/nnUNet>.

Dataset:

- Antonelli, M. et al. *The Medical Segmentation Decathlon.*
  Nature Communications 13, 4128 (2022).
  <https://www.nature.com/articles/s41467-022-30695-9>. Dataset
  portal: <http://medicaldecathlon.com/>.

File formats and standards:

- NEMA. *Digital Imaging and Communications in Medicine (DICOM)
  Standard.* <https://www.dicomstandard.org/>.
- `pydicom` reference implementation.
  <https://pydicom.github.io/>.
- NIfTI-1 specification. NIH / NIMH.
  <https://nifti.nimh.nih.gov/nifti-1>.
- `SimpleITK`. <https://simpleitk.org/>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Downstream exercises that consume this baseline:

- [exercise-02](../exercise-02-fda-samd-gmlp-pccp-ml-engineering-slice/SOLUTION.md)
  cites `results/eval_summary.json` as the item-level performance
  evidence for the FDA SaMD / GMLP / PCCP slice.
