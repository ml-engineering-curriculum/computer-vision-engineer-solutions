# Exercise 03 — Geospatial Change-Detection Recipe

Module: `mod-111-cv-verticals-medical-geospatial-industrial`
Type: implementation recipe (data loader + co-registration + change
detector + evaluation harness + grading rubric)

---

## 1. Solution overview

The deliverable is a **reproducible change-detection pipeline** on
multi-temporal, medium-resolution satellite imagery that:

- reads a canonical building-change dataset (**LEVIR-CD**) as a
  pair-of-tiles input,
- pre-processes each tile through a geospatial-standard chain —
  reproject, co-register, mask clouds — using the Python tools
  (`rasterio`, `pyproj`, `rioxarray`) that every geospatial team
  already depends on,
- trains a **siamese Feature Pyramid Network** change detector
  on top of the pair, outputting a per-pixel change mask,
- is evaluated with per-class precision / recall / F1 and an
  IoU-based protocol matching the LEVIR-CD leaderboard,
- and emits an evaluation artefact (`results/change_summary.json`)
  that
  [exercise-04](../exercise-04-samgeo-geospatial-segmentation-walkthrough/SOLUTION.md)
  consumes as its baseline for comparing SAM-propagated labels
  against supervised baselines.

The recipe's job is not to beat the LEVIR-CD leaderboard. Its job
is to **ground the geospatial vocabulary** — CRS, reprojection,
co-registration, cloud masking, class imbalance — that the rest of
the vertical reuses.

Output artifacts (all in-repo):

- `src/data/levir_cd_loader.py` — reads a LEVIR-CD pair + label
  into a canonical `(T0, T1, mask)` tuple with a shared CRS and a
  pixel-aligned geotransform.
- `src/preproc/geo_align.py` — reprojection + co-registration
  helpers (ECC / phase-correlation fallback).
- `src/preproc/cloud_mask.py` — thin wrapper over an off-the-shelf
  cloud detector (the recipe supports both scene-classification
  bands from Sentinel-2 L2A and a model-based mask for RGB-only
  data).
- `src/model/siamese_fpn.py` — a two-stream FPN change detector.
- `src/eval/change_eval.py` — precision / recall / F1 / IoU
  reporter.
- `configs/levir_cd.yaml` — frozen config for the walkthrough so
  numbers are reproducible on a single workstation GPU.
- `README.md` — how to run it end-to-end.

---

## 2. Worked implementation

### 2.1 Dataset and scope

**LEVIR-CD** is a public remote-sensing building-change-detection
benchmark of 637 pairs of Google Earth RGB tiles over Texas from
2002–2018, each 1024 × 1024 at 0.5 m/pixel, with binary building-
change masks. The dataset has a canonical train / val / test
split, is released under a research-use license, and is the de-
facto baseline that new change-detection papers compare against.

Reference: Chen, H. and Shi, Z. *A Spatial-Temporal Attention-Based
Method and a New Dataset for Remote Sensing Image Change
Detection.* Remote Sensing 12, 1662 (2020).
<https://doi.org/10.3390/rs12101662>. Dataset:
<https://justchenhao.github.io/LEVIR/>.

The pipeline runs unchanged on other change-detection datasets
(e.g., WHU-CD, SpaceNet-7) with only a different loader. LEVIR-CD
is chosen because its ortho-rectified pairs minimise the amount
of co-registration the baseline must perform, so the recipe can
focus on the rest of the pipeline. A line in the rubric requires
the author to run one additional pair from a dataset that is
*not* ortho-rectified (e.g., a Sentinel-2 L2A pair) so the
co-registration step is exercised.

### 2.2 Geospatial vocabulary

Terms used throughout the recipe (fixed definitions):

- **CRS — Coordinate Reference System.** The mapping from
  (longitude, latitude) on the earth to planar (x, y) coordinates
  in a raster. Expressed as an EPSG code (e.g., `EPSG:4326` for
  WGS 84 lat/lon, `EPSG:32614` for UTM zone 14N over Texas).
  Non-matching CRS between two tiles is the single most common
  silent bug.
- **Geotransform / affine.** The 6-parameter affine that maps
  pixel (row, col) to CRS (x, y). `rasterio` exposes it as
  `src.transform`.
- **Reprojection.** Resampling a raster from its native CRS to a
  target CRS (and typically a target resolution). `rasterio.warp`
  and `rioxarray.reproject` are the standard entry points.
- **Co-registration.** Pixel-aligning two rasters after
  reprojection, correcting for sub-pixel offsets caused by
  different acquisition geometries. Required even when both
  rasters are already in the same CRS.
- **Cloud mask.** A per-pixel binary mask marking pixels obscured
  by cloud / cirrus / shadow. Required for optical imagery; a
  change detector that is not told about clouds will report every
  cloud edge as a change.
- **Reflectance.** The physical quantity measured by an optical
  satellite — the ratio of reflected to incident irradiance.
  Scene-level atmospheric correction (Sentinel-2 L2A, Landsat
  Collection 2 Level-2) converts raw digital numbers into surface
  reflectance; comparing non-reflectance digital numbers across
  time is uncalibrated.
- **GSD — Ground Sample Distance.** The on-ground size of one
  pixel. Mixing GSDs across the two tiles without resampling to
  a common GSD produces class-imbalance artefacts.

### 2.3 Loader (`levir_cd_loader.py`)

```python
# src/data/levir_cd_loader.py
"""
LEVIR-CD loader. Returns, per sample:
  - t0:    Tensor[3, H, W]
  - t1:    Tensor[3, H, W]
  - label: Tensor[1, H, W]   (0 = unchanged, 1 = building change)
  - meta:  dict with crs, transform, bounds, pair_id

The loader asserts the two tiles of a pair share CRS and
transform. If a dataset (e.g., Sentinel-2 L2A) does not satisfy
this precondition, the pair is passed through geo_align.reproject
and geo_align.coregister BEFORE indexing.
"""

from pathlib import Path
from typing import List

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset


class LevirCD(Dataset):
    def __init__(self, root: str, split: str = "train",
                 transform=None):
        root = Path(root)
        self.pairs: List[tuple] = []
        for a_path in sorted((root / split / "A").glob("*.png")):
            b_path = root / split / "B" / a_path.name
            label_path = root / split / "label" / a_path.name
            assert b_path.exists() and label_path.exists()
            self.pairs.append((a_path, b_path, label_path))
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        a_path, b_path, label_path = self.pairs[idx]
        t0, meta_a = self._read(a_path)
        t1, meta_b = self._read(b_path)
        label, _ = self._read(label_path, dtype="uint8")

        if meta_a["crs"] != meta_b["crs"] \
                or meta_a["transform"] != meta_b["transform"]:
            raise ValueError(
                f"CRS / transform mismatch for pair {a_path.stem}; "
                f"run geo_align on this pair before using the loader."
            )

        label = (label > 0).astype("float32")
        item = {
            "t0": torch.from_numpy(t0).float() / 255.0,
            "t1": torch.from_numpy(t1).float() / 255.0,
            "label": torch.from_numpy(label).unsqueeze(0),
            "meta": {
                "crs": str(meta_a["crs"]),
                "transform": tuple(meta_a["transform"]),
                "pair_id": a_path.stem,
            },
        }
        return self.transform(item) if self.transform else item

    @staticmethod
    def _read(path: Path, dtype: str = "float32"):
        with rasterio.open(path) as src:
            arr = src.read().astype(dtype)   # [C, H, W]
            return arr, {"crs": src.crs, "transform": src.transform}
```

Conventions the loader commits to:

1. **CRS + transform must match within a pair.** The loader
   fails loudly rather than silently assuming the pair aligns.
   This is the single most load-bearing invariant of the
   pipeline.
2. **Raster reads via `rasterio`, not PIL.** `rasterio` carries
   the geotransform and the CRS; PIL silently drops them. For
   LEVIR-CD the PNGs happen not to carry geotransforms, but
   using `rasterio` here keeps the loader interface identical to
   the Sentinel-2 loader used in the generalisation case.
3. **Normalisation is per-channel, bounded by the sensor's bit
   depth.** `/ 255.0` works for 8-bit RGB; the Sentinel-2 L2A
   loader uses `/ 10000.0` because L2A reflectance is scaled to
   `[0, 10000]`. Mixing bit depths across loaders without this
   per-sensor divisor silently halves intensity for one time.

### 2.4 Reprojection and co-registration (`geo_align.py`)

For LEVIR-CD, A and B pairs are already in the same CRS. For
non-ortho data (Sentinel-2 L2A pairs), the pipeline needs both
reprojection and sub-pixel alignment:

```python
# src/preproc/geo_align.py
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
import cv2


def reproject_to_match(src_path: str, template_path: str, out_path: str,
                        resampling: Resampling = Resampling.bilinear):
    """Reproject src to match template's CRS + transform + shape."""
    with rasterio.open(template_path) as tmpl, \
            rasterio.open(src_path) as src:
        kwargs = src.meta.copy()
        kwargs.update({
            "crs": tmpl.crs, "transform": tmpl.transform,
            "width": tmpl.width, "height": tmpl.height,
        })
        with rasterio.open(out_path, "w", **kwargs) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform, src_crs=src.crs,
                    dst_transform=tmpl.transform, dst_crs=tmpl.crs,
                    resampling=resampling,
                )


def coregister_ecc(ref: np.ndarray, mov: np.ndarray,
                   max_iter: int = 200, eps: float = 1e-6) -> np.ndarray:
    """Return mov warped to align with ref using OpenCV's ECC."""
    ref_g = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mov_g = cv2.cvtColor(mov, cv2.COLOR_RGB2GRAY).astype(np.float32)
    warp = np.eye(2, 3, dtype=np.float32)
    _, warp = cv2.findTransformECC(
        ref_g, mov_g, warp, cv2.MOTION_EUCLIDEAN,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                  max_iter, eps),
    )
    aligned = cv2.warpAffine(
        mov, warp, (ref.shape[1], ref.shape[0]),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
    )
    return aligned
```

Two rules the co-registration step commits to:

1. **Reproject first, co-register second.** Reprojection fixes
   large errors (wrong CRS, wrong GSD). Co-registration fixes the
   remaining sub-pixel shift. Running them in reverse means the
   co-registration operates on mis-scaled pixels and produces
   drift.
2. **Record the alignment transform.** `warp` from the ECC step
   is stored alongside the pair. If the detector reports a false
   positive, the first question is whether the alignment moved
   that pixel — the transform makes the answer auditable.

### 2.5 Cloud masking (`cloud_mask.py`)

Two modes, picked by sensor type:

- **Sentinel-2 L2A.** Use the `SCL` (Scene Classification Layer)
  band. The Copernicus spec documents the SCL class codes; the
  pipeline treats the union of `{3=cloud_shadows, 7=cloud_low,
  8=cloud_medium, 9=cloud_high, 10=thin_cirrus}` as the cloud
  mask.
  <https://sentiwiki.copernicus.eu/web/s2-processing#S2Processing-SceneClassification>.
- **RGB-only (e.g., LEVIR-CD).** No embedded cloud band.
  Use a standalone cloud detector (the recipe supports
  `s2cloudless` and `omnicloudmask` as pluggable backends via
  the config). Document the chosen backend in the output.

```python
# src/preproc/cloud_mask.py
def scl_cloud_mask(scl_band):
    cloud_codes = {3, 7, 8, 9, 10}
    return np.isin(scl_band, list(cloud_codes))
```

A change detector run on a pair where one tile has a cloud over
a building and the other does not will declare the whole cloud
footprint "changed." The recipe drops cloud-pixel supervision
from both the loss and the metrics via the mask. This is
mandatory for L2A data.

### 2.6 Change detector (`siamese_fpn.py`)

The baseline is a siamese Feature Pyramid Network: two weight-
shared encoders process `t0` and `t1`, per-level features are
differenced (concat + 1×1 conv in the stronger baseline), and the
FPN decoder predicts a binary change mask.

```python
# src/model/siamese_fpn.py (sketch)
import torch
import torch.nn as nn
from torchvision.models import resnet50


class SiameseFPN(nn.Module):
    def __init__(self, num_classes: int = 1):
        super().__init__()
        backbone = resnet50(weights="DEFAULT")
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1,
                                  backbone.relu, backbone.maxpool)
        self.layers = nn.ModuleList([backbone.layer1, backbone.layer2,
                                     backbone.layer3, backbone.layer4])
        self.fpn = FPN(in_channels=[256, 512, 1024, 2048],
                       out_channels=256)
        self.head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.GroupNorm(32, 256),
            nn.GELU(),
            nn.Conv2d(256, num_classes, 1),
        )

    def _encode(self, x):
        x = self.stem(x)
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return feats

    def forward(self, t0, t1):
        f0 = self._encode(t0)
        f1 = self._encode(t1)
        diff = [torch.cat([a, b, torch.abs(a - b)], dim=1)
                for a, b in zip(f0, f1)]
        feats = self.fpn(diff)
        logits = self.head(feats[0])
        return logits
```

Three design choices the baseline fixes:

- **Weight sharing across the two streams.** A model whose two
  streams have independent weights can memorise seasonal
  differences as a feature, which is exactly the opposite of
  what change detection wants. Weight sharing enforces the
  "difference" interpretation.
- **Feature-level fusion with concat + abs-difference.** Simple
  per-pixel difference discards sign; concat + `|a - b|` gives
  the decoder both signed and magnitude information.
- **Loss = binary cross-entropy + Dice.** Change-detection labels
  are heavily imbalanced (building change is typically < 5% of
  pixels). Dice loss stabilises training on small-positive-class
  data; BCE alone collapses to the all-zero prediction.

### 2.7 Evaluation (`change_eval.py`)

The walkthrough reports the LEVIR-CD-standard quantities:

- **Precision / Recall / F1** on the change class, computed on
  the test split at a fixed threshold (sigmoid > 0.5).
- **IoU** on the change class (`change_iou`).
- **Overall accuracy** as supporting context only — the pixel-
  imbalance makes it nearly uninformative on its own.

```python
# src/eval/change_eval.py
import json
import torch


def binary_metrics(pred_mask: torch.Tensor, gt_mask: torch.Tensor,
                   ignore_mask: torch.Tensor = None):
    if ignore_mask is not None:
        keep = ~ignore_mask.bool()
        pred_mask, gt_mask = pred_mask[keep], gt_mask[keep]
    tp = ((pred_mask == 1) & (gt_mask == 1)).sum().item()
    fp = ((pred_mask == 1) & (gt_mask == 0)).sum().item()
    fn = ((pred_mask == 0) & (gt_mask == 1)).sum().item()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    iou = tp / max(tp + fp + fn, 1)
    return {"precision": precision, "recall": recall,
            "f1": f1, "iou": iou, "tp": tp, "fp": fp, "fn": fn}
```

Reporting rules:

- **Change-class only.** The "unchanged" class dominates;
  reporting its metrics inflates numbers without reflecting the
  task.
- **Cloud-pixel exclusion.** `ignore_mask` is the union cloud mask
  of the two tiles. Pixels declared "cloud" in either time are
  excluded from both loss and metrics.
- **Fixed threshold.** The threshold is set on the val split
  before test evaluation. Per-image threshold tuning is a
  protocol violation.

### 2.8 Config (`configs/levir_cd.yaml`)

```yaml
dataset:
  name: levir_cd
  root: data/LEVIR-CD
  splits: [train, val, test]
  tile_size: 256
  stride: 128
  num_classes: 2

preproc:
  reprojection: null              # LEVIR-CD pairs share CRS
  coregistration: null            # ortho-rectified pairs
  cloud_mask: null                # RGB-only, no cloud detector by default

model:
  name: siamese_fpn
  backbone: resnet50
  backbone_weights: DEFAULT
  num_classes: 1
  fusion: concat_abs_diff

train:
  optimizer: adamw
  lr: 3.0e-4
  weight_decay: 0.01
  batch_size: 8
  epochs: 100
  grad_clip: 5.0
  loss:
    bce_weight: 1.0
    dice_weight: 1.0
  augment:
    flip_horizontal: 0.5
    flip_vertical: 0.5
    rotate_90: 0.5

eval:
  threshold: 0.5
  report_classes: [change]
  gate:
    f1_floor: 0.88
    iou_floor: 0.78

generalisation:
  second_dataset:
    name: sentinel2_l2a_demo_pair
    enable_reprojection: true
    enable_coregistration: ecc
    cloud_mask: scl
```

### 2.9 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Measure 2.1 / 2.3** — identify + evaluate performance metrics | Change-class precision / recall / F1 / IoU on the canonical LEVIR-CD split, with worst-tile floor |
| NIST AI RMF **Measure 2.5** — robustness and shift | Generalisation line requires a second dataset (Sentinel-2 L2A pair) with reprojection + co-registration + cloud masking |
| NIST AI RMF **Govern 1.4** — accountability | CRS + transform are asserted at load time; per-pair alignment transform is logged |
| OWASP ML Top 10 **ML06** — model and data provenance | LEVIR-CD version pinned; backbone weights pinned; model + config hash logged |
| OWASP ML Top 10 **ML02** — data poisoning | Cloud masking + sensor-value scaling guard against trivial adversarial changes (a planted cloud would otherwise read as a "change") |
| MITRE ATLAS — technique: *Erode ML Model Integrity* | Fixed threshold and loud alignment-failure detection prevent silent degradation from mis-registered inputs |

---

## 3. Validation steps

1. **Install smoke test.** `python -c "import rasterio, torch, torchvision, cv2; print(rasterio.__version__)"`
   prints. A missing `rasterio` is a hard stop — do not substitute
   PIL.
2. **Pair CRS / transform assertion.** The loader is invoked over
   all `train` / `val` / `test` pairs; a CRS / transform mismatch
   terminates the run with the offending pair id. For LEVIR-CD
   this must be clean on the stock dataset.
3. **Alignment regression test.** For the Sentinel-2
   generalisation case, reproject + co-register, then project
   five known ground-truth features from `t0` into `t1` using the
   logged transform; the pixel error must be ≤ 1 at 10 m GSD.
4. **Cloud-ignoring CI check.** Synthetically paste a cloud patch
   into `t1`; without a cloud mask the F1 on the synthetic case
   collapses, with the cloud mask it does not. This is the
   cloud-handling contract test.
5. **Overfit-one-tile.** Train on a single pair for 200 epochs;
   F1 must approach 1.0 on that pair. A model that cannot overfit
   one tile has a loss-wiring or label-polarity bug.
6. **Reproducibility.** Running `train.py --config configs/levir_cd.yaml --seed 42`
   twice yields F1 within ±0.005. Larger drift means a non-
   deterministic data loader or augmentation.
7. **Report dump.** Final step writes `results/change_summary.json`
   with F1, IoU, precision, recall, per-split values, the config
   hash, the backbone weights' hash, and the `rasterio` / `torch`
   versions. This is the input to
   [exercise-04](../exercise-04-samgeo-geospatial-segmentation-walkthrough/SOLUTION.md).

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Loader correctness** — reads via rasterio, asserts CRS + transform match within pair | PIL / no CRS | rasterio, no assertion | rasterio + assertion | rasterio + assertion + per-pair logging |
| **Co-registration literacy** — reprojection and sub-pixel alignment demonstrated on a non-ortho pair | neither | reprojection only | reproject + ECC | reproject + ECC + logged transform + ground-truth pixel error ≤ 1 |
| **Cloud handling** — a cloud mask is produced and used for both loss and metrics | ignored | mask produced | mask used in metrics | mask used in metrics + loss + synthetic-cloud CI check |
| **Model correctness** — siamese with weight sharing, imbalance-aware loss | non-siamese | siamese, BCE only | siamese + Dice + BCE | siamese + Dice + BCE + ablation on fusion type |
| **Metrics correct** — change-class P/R/F1/IoU on test split with fixed threshold | accuracy only | one of P/R/F1 | all four | all four + per-tile worst-case floor |
| **Generalisation** — pipeline exercised on a second dataset with reprojection + cloud mask | one dataset | second dataset but failing | second dataset with cloud mask | second dataset + co-registration + cloud mask + F1 reported |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Loading rasters with PIL / `imageio.imread` and claiming
  "geospatial pipeline."
- Mixing CRSs within a pair without reprojection.
- Ignoring cloud pixels in metrics but keeping them in the loss
  (or vice versa).
- Reporting overall accuracy as the headline on LEVIR-CD, where
  change pixels are a small minority.
- Per-tile threshold tuning on the test split.

---

## 5. Common mistakes

1. **PIL opens the pixels, loses the geotransform.** Opening a
   geoTIFF with PIL silently drops the CRS and the affine.
   Downstream code that trusts pixel indices without a transform
   is accurate on the training set and wrong everywhere else.
2. **Same pixel ≠ same ground point.** Two pairs with identical
   dimensions can still be mis-registered by several pixels;
   co-registration is required before any pixel-wise loss.
3. **Comparing raw digital numbers across time.** Sensors drift,
   atmospheric conditions vary, acquisition angles differ.
   Compare surface reflectance (L2A for Sentinel-2, Collection 2
   Level-2 for Landsat), not raw DN.
4. **Treating clouds as a feature.** A cloud edge is a sharp
   contrast boundary that looks exactly like a building to an
   un-masked detector. Cloud masking is not optional on optical
   data.
5. **Ignoring class imbalance.** Change pixels can be < 2% of a
   tile; BCE alone collapses to all-zero. Dice + BCE is the
   standard imbalance-aware recipe.
6. **Weight-sharing abandoned.** Independent encoders for `t0`
   and `t1` can learn to encode seasonal differences as "change"
   features. Weight sharing enforces the correct inductive bias.
7. **Reporting F1 at per-image best threshold.** On an imbalanced
   task this inflates numbers without reflecting operating
   behaviour. Threshold must be set once on val and reused on
   test.
8. **Mixing GSDs.** A 30 cm Google-Earth tile and a 10 m
   Sentinel-2 tile cannot be compared without resampling to a
   common GSD. The pipeline resamples the coarser to the finer
   (or vice versa) and records the choice.

---

## 6. References

Dataset:

- Chen, H. and Shi, Z. *A Spatial-Temporal Attention-Based Method
  and a New Dataset for Remote Sensing Image Change Detection.*
  Remote Sensing 12, 1662 (2020).
  <https://doi.org/10.3390/rs12101662>.
- LEVIR-CD project page:
  <https://justchenhao.github.io/LEVIR/>.

Tooling (official projects):

- `rasterio`. <https://rasterio.readthedocs.io/>. Raster I/O with
  CRS and geotransform.
- `pyproj`. <https://pyproj4.github.io/pyproj/>. CRS
  transformations.
- `rioxarray`. <https://corteva.github.io/rioxarray/>. xarray +
  rasterio.
- OpenCV `findTransformECC` reference.
  <https://docs.opencv.org/4.x/dc/d6b/group__video__track.html>.

Satellite data standards:

- Copernicus Sentinel-2 L2A processing baseline, including the
  Scene Classification (SCL) layer.
  <https://sentiwiki.copernicus.eu/web/s2-processing>.
- USGS Landsat Collection 2 Level-2 Surface Reflectance.
  <https://www.usgs.gov/landsat-missions/landsat-collection-2-level-2-science-products>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Downstream exercises that consume this baseline:

- [exercise-04](../exercise-04-samgeo-geospatial-segmentation-walkthrough/SOLUTION.md)
  compares SAM-propagated labels against this baseline using
  `results/change_summary.json`.
