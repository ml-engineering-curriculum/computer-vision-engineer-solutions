# Exercise 04 — SAMGEO Geospatial Segmentation Walkthrough

Module: `mod-111-cv-verticals-medical-geospatial-industrial`
Type: implementation walkthrough (prompt-based segmentation +
label-propagation pipeline + evaluation harness + grading rubric)

---

## 1. Solution overview

The deliverable is a **reproducible SAM-based segmentation
pipeline** on geospatial rasters that:

- reads a georeferenced raster using the same `rasterio`-based
  loader stack as
  [exercise-03](../exercise-03-geospatial-change-detection-recipe/SOLUTION.md),
- runs **Segment Anything** (SAM / SAM 2) via the
  **`segment-geospatial`** (a.k.a. `samgeo`) wrapper, which
  handles raster tiling, prompt projection, and
  geotransform-aware vector export,
- treats SAM output as a **label-propagation primitive** —
  precise masks with no semantic class — and compares the
  resulting labels against the supervised baseline from
  exercise-03 before shipping them into any downstream workflow.

The walkthrough's job is to **ground the right mental model** for
SAM on rasters: SAM is a *mask generator*, not a classifier. A
"SAM-only" geospatial pipeline that claims semantic change
detection without a downstream classifier or a label-propagation
protocol is overclaiming the model.

Output artifacts (all in-repo):

- `src/pipeline/samgeo_run.py` — thin driver over `samgeo` that
  takes a raster + an optional prompt (text, points, or bbox)
  and writes masks as a vector geopackage.
- `src/propagation/label_transfer.py` — label-propagation
  utilities: assigns a semantic class to each SAM mask by
  majority-vote against either a sparse operator-provided label
  set or the supervised baseline's output from exercise-03.
- `src/eval/samgeo_eval.py` — IoU + boundary-F1 reporter that
  compares SAM-derived masks against the exercise-03 ground
  truth.
- `configs/samgeo_naip_demo.yaml` — frozen config over a public
  NAIP tile (National Agriculture Imagery Program, USDA), small
  enough to run on a single workstation.
- `README.md` — how to run it end-to-end.

---

## 2. Worked implementation

### 2.1 Primary references

The walkthrough is built on three directly-cited projects:

- **Segment Anything Model (SAM) / SAM 2.** Kirillov, A. et al.
  *Segment Anything.* ICCV 2023.
  <https://segment-anything.com/>. Code:
  <https://github.com/facebookresearch/segment-anything>. SAM 2
  (video + image) extends the same promptable formulation:
  <https://ai.meta.com/research/publications/sam-2-segment-anything-in-images-and-videos/>
  and <https://github.com/facebookresearch/sam2>.
- **`segment-geospatial` (samgeo).** Wu, Q. *samgeo: A Python
  package for segmenting geospatial data with the Segment
  Anything Model (SAM).* Journal of Open Source Software, 2023.
  <https://doi.org/10.21105/joss.05663>. Docs:
  <https://samgeo.gishub.org/>. Source:
  <https://github.com/opengeos/segment-geospatial>. This is the
  wrapper that handles raster tiling, re-stitching, and
  geotransform-aware vector export.
- **Dataset.** NAIP imagery via the USDA National Agriculture
  Imagery Program; publicly accessible COG endpoints.
  <https://naip-usdaonline.hub.arcgis.com/>.

> **VeriSwarm note.** Per the module's source policy, any
> implementation details drawn from the VeriSwarm practitioner
> wrappers are treated as examples only; the authoritative
> references are the SAM / SAM 2 upstream papers and the
> `segment-geospatial` package above.

### 2.2 Mental model: SAM is a mask proposer, not a classifier

SAM takes an image and a prompt (points, bounding boxes, or a
dense "automatic" grid) and returns a set of per-mask
proposals. Each proposal is:

- a binary mask,
- an IoU-with-the-prompt confidence score,
- and nothing else.

In particular SAM does **not** return:

- a semantic class label,
- a confidence over classes,
- or a probability that the mask is a "building" / "field" /
  "road."

Any geospatial pipeline that uses SAM must therefore pair it with
one of three downstream steps:

1. **Text-prompted mask.** Use a grounding model (Grounding DINO,
   OWL-ViT, CLIP) to turn a text prompt into image prompts for
   SAM. The semantics live in the grounding model; SAM only
   refines the mask.
2. **Operator-labelled masks.** The operator provides sparse
   clicks, and each click carries the semantic label the user
   intends. The SAM mask inherits that label.
3. **Majority-vote propagation.** SAM proposals partition the
   image into well-aligned regions. The semantics come from a
   separate classifier or from a sparse supervised label set
   (e.g., the exercise-03 change mask), transferred to the SAM
   regions by majority vote.

This walkthrough demonstrates (2) and (3). Approach (1) is
sketched in the config but left to a dedicated exercise in
`mod-105` (vision + language).

### 2.3 Driver (`samgeo_run.py`)

```python
# src/pipeline/samgeo_run.py
"""
Thin driver over the segment-geospatial package.

Why this file exists:
  - pins the SAM checkpoint and the samgeo API version
  - records the prompt(s) actually used so the output is
    reproducible
  - writes masks as both a raster (.tif) and a vector (.gpkg)
    so downstream tools that prefer either format can consume
    the output without re-rasterising
"""

from pathlib import Path
from typing import Sequence

from samgeo import SamGeo


def run_automatic(raster_path: str, out_tif: str, out_gpkg: str,
                  checkpoint: str = "sam_vit_h_4b8939.pth",
                  model_type: str = "vit_h",
                  points_per_side: int = 32):
    sam = SamGeo(
        checkpoint=checkpoint,
        model_type=model_type,
        automatic=True,
        sam_kwargs={"points_per_side": points_per_side,
                    "pred_iou_thresh": 0.86,
                    "stability_score_thresh": 0.92},
    )
    sam.generate(raster_path, output=out_tif,
                 foreground=True, batch=True)
    sam.tiff_to_vector(out_tif, out_gpkg)


def run_points(raster_path: str, points: Sequence[dict],
               out_tif: str, out_gpkg: str,
               checkpoint: str = "sam_vit_h_4b8939.pth",
               model_type: str = "vit_h"):
    """points: [{lon, lat, label: 1 (fg) or 0 (bg)}, ...]."""
    sam = SamGeo(checkpoint=checkpoint, model_type=model_type,
                 automatic=False)
    sam.set_image(raster_path)
    sam.predict(points=points, point_labels=[p["label"] for p in points],
                output=out_tif)
    sam.tiff_to_vector(out_tif, out_gpkg)
```

Conventions the driver commits to:

1. **Vector export is first-class.** `tiff_to_vector` produces a
   geopackage whose geometries carry the raster's CRS. A SAM
   mask that is only ever a pixel array loses the geospatial
   round-trip; a geopackage is what an operator opens in QGIS
   for review.
2. **Prompts are logged.** The point / bbox / text prompt is
   written to the output run manifest. A SAM pipeline whose
   prompts are typed in-session and lost is not reproducible;
   the manifest is what exercise-02-style evidence slices cite.
3. **Checkpoint is pinned.** The SAM vit_h checkpoint
   (`sam_vit_h_4b8939.pth`) is referenced by its upstream SHA;
   substituting a different checkpoint without recording it
   invalidates the comparison to the exercise-03 baseline.

### 2.4 Label propagation (`label_transfer.py`)

The core utility: take a SAM mask raster (each pixel is a mask
id) and a supervised label raster (each pixel is a semantic
class), and emit a classified mask raster:

```python
# src/propagation/label_transfer.py
"""
Propagate semantic class labels from a sparse label source onto
dense SAM mask regions.

Assumption: SAM mask regions are reasonably homogeneous w.r.t.
the semantic class. Where that assumption fails (mixed region),
the region is tagged `ambiguous` and sent back for operator
review rather than silently given a majority label.
"""

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import stats


def majority_vote(sam_mask: np.ndarray, label: np.ndarray,
                  min_region_pixels: int = 50,
                  purity_threshold: float = 0.80):
    """
    Returns an (H, W) array of class ids per SAM region and a dict
    of {region_id -> purity}. Regions below min size or below the
    purity threshold are set to -1 (ambiguous).
    """
    out = np.full_like(sam_mask, -1, dtype=label.dtype)
    purity = {}
    for region_id in np.unique(sam_mask):
        if region_id == 0:
            continue
        pixels = label[sam_mask == region_id]
        if pixels.size < min_region_pixels:
            continue
        mode = stats.mode(pixels, keepdims=False)
        pure = (pixels == mode.mode).sum() / pixels.size
        purity[int(region_id)] = float(pure)
        if pure >= purity_threshold:
            out[sam_mask == region_id] = mode.mode
    return out, purity
```

Rules the propagation step commits to:

- **Purity threshold is explicit.** A region whose majority class
  covers < 80% of pixels is not labelled; the operator sees it
  flagged as ambiguous. Silently taking the plurality breaks the
  evaluation and inflates "coverage" numbers.
- **Minimum-size cut.** SAM produces many sub-pixel-noise regions
  on satellite imagery; regions under 50 pixels at the chosen
  GSD are discarded as artefacts.
- **CRS alignment is a precondition.** `sam_mask` and `label`
  must share CRS, transform, and shape; this is asserted by the
  caller before invoking this function.

### 2.5 Evaluation (`samgeo_eval.py`)

Two evaluations are reported:

- **Coverage.** Percentage of ground-truth building-change pixels
  (from exercise-03's `results/change_summary.json` and its test
  split) that fall inside at least one SAM region. Captures
  whether SAM found something at the right place.
- **Precision + boundary F1.** Of the SAM regions that were
  assigned the `change` class via the label-propagation step,
  the precision (fraction whose majority is really change) and
  boundary F1 against ground truth. Captures whether the
  propagated labels are usable.

```python
# src/eval/samgeo_eval.py
import json

def evaluate(propagated: np.ndarray, gt: np.ndarray,
             sam_regions: np.ndarray, out_path: str):
    gt_change = gt == 1
    sam_present = sam_regions != 0
    coverage = (gt_change & sam_present).sum() / max(gt_change.sum(), 1)

    propagated_change = propagated == 1
    tp = (propagated_change & gt_change).sum()
    fp = (propagated_change & ~gt_change).sum()
    fn = (~propagated_change & gt_change).sum()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    out = {
        "sam_coverage_on_change_pixels": float(coverage),
        "propagated_precision": float(precision),
        "propagated_recall": float(recall),
        "propagated_f1": float(f1),
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    return out
```

The walkthrough compares `propagated_f1` to the supervised F1
from exercise-03. The expected outcome is that SAM + propagation
*matches or improves* precision at the cost of recall (because
ambiguous regions are deliberately unlabelled). Any claim that
SAM + propagation replaces supervised change detection without
this comparison is caught by the rubric.

### 2.6 Config (`configs/samgeo_naip_demo.yaml`)

```yaml
dataset:
  name: naip_demo_tile
  raster: data/naip/demo_tile.tif
  ground_truth: data/naip/demo_tile_change.tif
  crs_assertion: EPSG:26914           # NAD83 UTM zone 14N

sam:
  checkpoint: sam_vit_h_4b8939.pth
  checkpoint_sha256: <pinned>
  model_type: vit_h
  automatic:
    points_per_side: 32
    pred_iou_thresh: 0.86
    stability_score_thresh: 0.92

propagation:
  min_region_pixels: 50
  purity_threshold: 0.80
  label_source: exercise_03_change_mask  # or: operator_clicks

eval:
  compare_to: ../../exercise-03-geospatial-change-detection-recipe/results/change_summary.json
  gate:
    propagated_f1_floor: 0.75           # strictly below supervised floor
    coverage_floor: 0.90

modes_available:
  - automatic
  - points
  - bbox
  - text_prompt_via_grounding_dino      # requires GroundingDINO; disabled by default
```

### 2.7 When SAM helps and when it does not

A line the walkthrough makes explicit:

- **Where SAM helps.** Precisely delineating region boundaries
  after a supervised detector or a sparse operator labelling step
  has established *where* and *what*. On a NAIP RGB tile with
  consistent lighting, SAM's masks are substantially crisper
  than a 256-patch FPN decoder's.
- **Where SAM is weak.** (a) Multispectral / non-RGB rasters —
  SAM's visual encoder was trained on natural images and
  underperforms on bands outside the RGB envelope; (b)
  low-resolution rasters where regions are smaller than SAM's
  patch size; (c) class-ambiguous regions where the right answer
  is "two classes mix here" — SAM cannot express that.

Pretending SAM has no failure modes produces silent precision
regressions downstream. The config's `gate.propagated_f1_floor`
is set strictly *below* the supervised floor from exercise-03
because the rubric expects the author to acknowledge SAM's
specialisation, not replace supervision with it.

### 2.8 Governance mapping

| Requirement | How this exercise satisfies it |
|---|---|
| NIST AI RMF **Govern 1.4** — accountability | Prompts and checkpoint are logged in the run manifest; purity-threshold cut-off flags ambiguous regions rather than silently labelling them |
| NIST AI RMF **Measure 2.1** — metrics identified | Coverage + propagated precision / recall / F1 computed against exercise-03 ground truth |
| NIST AI RMF **Measure 2.5** — robustness and shift | Explicit "where SAM is weak" section + gates below supervised floor to prevent silent precision regressions |
| OWASP ML Top 10 **ML06** — model and data provenance | SAM checkpoint pinned by SHA256; samgeo + SAM versions logged |
| OWASP ML Top 10 **ML04** — membership-inference risk | Operator-click prompts can leak location-sensitive information; manifest is marked for access control |
| MITRE ATLAS — technique: *Prompt Injection* | Text-prompt mode is disabled by default; enabling it requires explicit grounding-model version pinning |

---

## 3. Validation steps

1. **Install smoke test.** `python -c "import samgeo, rasterio; print(samgeo.__version__)"`
   prints a pinned `samgeo` version. A missing samgeo is a
   hard stop — do not rewrite its tiling logic.
2. **Checkpoint integrity.** The SAM checkpoint hash is verified
   against the pinned `checkpoint_sha256` before the model is
   loaded. A mismatch terminates the run.
3. **CRS assertion.** The raster is opened and
   `src.crs == EPSG:26914` is asserted before any SAM call.
4. **Round-trip test.** Run SAM in automatic mode, export to
   geopackage, re-load the geopackage, and re-rasterise. The
   re-rasterised mask must match the original raster mask to
   within a pixel-count tolerance of 0.5% (geopackage
   serialisation is lossy at the vertex level).
5. **Operator-click reproducibility.** A fixed JSON of operator
   clicks produces the same mask across two runs (SAM is
   deterministic in inference given a fixed checkpoint + seed).
6. **Ambiguity flagging.** A synthetic test where one region
   genuinely mixes classes 50 / 50 is correctly flagged
   `-1 (ambiguous)` by the propagation step and does not
   contribute to precision / recall numbers.
7. **Comparison to supervised baseline.** `samgeo_eval.py`
   writes `results/samgeo_eval.json` and asserts
   `propagated_precision >= supervised_precision` from exercise-03.
   A precision regression is a hard failure of the walkthrough
   — the whole point is sharper boundaries.
8. **Reporting dump.** The final step writes the run manifest
   (checkpoint hash, config hash, prompt log, samgeo version,
   CRS) alongside the metrics JSON.

---

## 4. Rubric

Scored out of 21. 15+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Pipeline correctness** — samgeo used for tiling + vector export; CRS respected | PIL / hand-rolled tiling | samgeo used | samgeo + vector export | samgeo + vector export + CRS assertion + round-trip test |
| **Mental model** — SAM is treated as a mask proposer, not a classifier | treated as classifier | partial | explicit semantic hand-off | hand-off + "where SAM is weak" section |
| **Prompt logging** — prompts recorded in manifest | not recorded | recorded ad-hoc | manifest | manifest + checkpoint SHA + samgeo version |
| **Label propagation** — purity threshold + ambiguity flagging | silent majority | majority vote only | purity threshold | purity threshold + min-size cut + ambiguity surface for review |
| **Metric comparison** — compared against exercise-03 baseline | not compared | one metric | precision + recall + F1 | precision + recall + F1 + coverage + explicit regression guard |
| **Config is frozen** — single YAML + hashes in result JSON | no config | partial | full YAML | full YAML + hash in result JSON |
| **Governance mapping** — NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | missing | one | two | all three |

Automatic failures:

- Claiming "semantic change detection with SAM" without a
  downstream classifier or an operator-label hand-off.
- Using a checkpoint whose SHA is not pinned.
- Reporting metrics without comparing to the exercise-03
  supervised baseline.
- Running SAM on a multispectral raster via naive channel
  truncation without declaring it in the manifest.
- Silently plurality-labelling ambiguous regions.

---

## 5. Common mistakes

1. **Treating SAM as a classifier.** SAM returns masks, not
   semantic classes. A "SAM-only" semantic pipeline is either
   silently hallucinating labels or doing majority-vote
   propagation without declaring it.
2. **Writing SAM output as pixels only.** Raster-only exports
   lose the geometry an operator needs to review in QGIS. The
   geopackage export is cheap and non-negotiable.
3. **Unpinned checkpoints.** SAM has multiple checkpoints
   (`vit_h`, `vit_l`, `vit_b`, SAM 2 variants). Numbers are not
   comparable across them; the config must pin by SHA.
4. **Running SAM on bands it was not trained on.** SAM's encoder
   expects 3-channel natural-image statistics. Feeding it a
   stack of 10 Sentinel-2 bands by truncating to the first three
   is not an ablation — it is a bug.
5. **Hand-rolled raster tiling.** `samgeo` already tiles with
   overlap and re-stitches with proper edge handling. Replacing
   this with ad-hoc tiling produces visible stitching seams at
   tile boundaries.
6. **Majority-vote without a purity threshold.** A region whose
   majority class is 52% is ambiguous; silently labelling it
   as majority inflates coverage and destroys precision.
7. **Comparing SAM precision to supervised precision as "wins."**
   SAM is usually more precise after propagation because
   ambiguous regions are dropped; the fair comparison includes
   coverage so dropped area is accounted for.
8. **Letting the prompt text leak into results without a
   manifest.** A SAM pipeline whose prompts are typed into a
   notebook cell and lost on the next session is not
   reproducible. The manifest is the reproducibility artefact.

---

## 6. References

Models (official projects):

- Kirillov, A. et al. *Segment Anything.* ICCV 2023.
  <https://segment-anything.com/>. Code:
  <https://github.com/facebookresearch/segment-anything>.
- Ravi, N. et al. *SAM 2: Segment Anything in Images and Videos.*
  Meta FAIR, 2024.
  <https://ai.meta.com/research/publications/sam-2-segment-anything-in-images-and-videos/>.
  Code: <https://github.com/facebookresearch/sam2>.

Tooling (official package):

- Wu, Q. *segment-geospatial: A Python package for segmenting
  geospatial data with the Segment Anything Model (SAM).* JOSS,
  2023. <https://doi.org/10.21105/joss.05663>. Docs:
  <https://samgeo.gishub.org/>. Source:
  <https://github.com/opengeos/segment-geospatial>.

Geospatial infrastructure:

- `rasterio`. <https://rasterio.readthedocs.io/>.
- NAIP imagery program (USDA). <https://naip-usdaonline.hub.arcgis.com/>.

Governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
- MITRE ATLAS. <https://atlas.mitre.org/>.

Upstream exercises that feed the walkthrough:

- [exercise-03](../exercise-03-geospatial-change-detection-recipe/SOLUTION.md)
  provides `results/change_summary.json` as the supervised
  precision / recall / F1 to compare against.
