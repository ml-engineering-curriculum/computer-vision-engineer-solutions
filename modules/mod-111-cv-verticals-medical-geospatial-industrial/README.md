# mod-111-cv-verticals-medical-geospatial-industrial: CV Verticals — Solutions

Reference implementations and per-exercise walkthroughs for the
`mod-111-cv-verticals-medical-geospatial-industrial` module. The
module pivots from the generic computer-vision stack into the three
verticals that most often require their own evaluation vocabulary,
regulatory evidence, and data conventions:

1. `exercise-01-monai-nnunet-medical-segmentation-walkthrough`
   — grounds the medical-imaging segmentation baseline on MONAI and
   nnU-Net and anchors the DICOM / NIfTI vocabulary reused by the
   regulatory slice.
2. `exercise-02-fda-samd-gmlp-pccp-ml-engineering-slice` — authors
   the FDA Software-as-a-Medical-Device (SaMD) + Good Machine
   Learning Practice (GMLP) + Predetermined Change Control Plan
   (PCCP) evidence slice against the model from exercise-01.
3. `exercise-03-geospatial-change-detection-recipe` — a
   change-detection recipe over multi-temporal satellite imagery
   that grounds the geospatial sensing vocabulary (reflectance,
   co-registration, cloud masking) used by the next exercise.
4. `exercise-04-samgeo-geospatial-segmentation-walkthrough` —
   applies Segment Anything (via `samgeo`) to geospatial rasters,
   treating the SAM output as a label-propagation primitive rather
   than a finished classifier.
5. `exercise-05-face-recognition-nist-frvt-reporting-recipe` —
   authors the FRVT/FRTE reporting bundle for a 1:1 verification
   system, extending the demographic-audit drill from
   `mod-108` to match NIST's public-report structure.
6. `exercise-06-industrial-anomaly-detection-patchcore-padim` —
   a reproducible PatchCore / PaDiM / Reverse Distillation
   anomaly-detection walkthrough on the MVTec AD benchmark.

Every exercise is mapped to the OWASP Machine Learning Security
Top 10, MITRE ATLAS, and the NIST AI Risk Management Framework;
the mapping lives in each exercise's governance section.

Run `aicg audit --repo <this-repo>` to see which exercises still
need solutions; `aicg org daily` plans and queues work items.
