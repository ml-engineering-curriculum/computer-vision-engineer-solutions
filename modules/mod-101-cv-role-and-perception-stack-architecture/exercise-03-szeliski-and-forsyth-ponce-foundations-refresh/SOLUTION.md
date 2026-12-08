# Exercise 03 — Szeliski and Forsyth & Ponce Foundations Refresh

Module: `mod-101-cv-role-and-perception-stack-architecture`
Type: self-assessment + written refresh (no code required)

---

## 1. Solution overview

The deliverable is a **foundations self-assessment** across the classical
computer-vision topics that staff-altitude CV Engineers are expected to
recall under pressure — plus a short written refresh of any topic the
candidate scored themselves below "can explain to a new hire".

The two canonical references for the refresh are:

- **Szeliski, *Computer Vision: Algorithms and Applications* (2nd edition,
  Springer, 2022).** A freely available author's draft is distributed at
  <https://szeliski.org/Book/>; verify you are reading the current edition
  before citing.
- **Forsyth & Ponce, *Computer Vision: A Modern Approach* (2nd edition,
  Pearson, 2011).** Still the standard for geometric vision and
  radiometric/imaging foundations.

The point of this exercise is *not* to memorise formulas. It is to establish
a shared minimum vocabulary so that when the module moves into deep
architectures, detection/segmentation, and 3D vision, the candidate is not
quietly papering over gaps. A CV Engineer who cannot explain focal length,
epipolar geometry, or the difference between intrinsics and extrinsics will
produce brittle designs in [exercise-02](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md)
without knowing why.

---

## 2. Worked answer

### 2.1 Self-assessment grid

Score each row **0 / 1 / 2 / 3**:

- **0** — "I would need to open the book."
- **1** — "I can follow it if someone else drives."
- **2** — "I can derive the key result on a whiteboard."
- **3** — "I can explain it to a new hire *and* give a real production
  example of why it matters."

Target at submission: **≥ 2 on every row, ≥ 3 on the bolded rows.**

#### A. Image formation and radiometry

1. Pinhole camera model: intrinsics `K`, extrinsics `[R | t]`, and the
   projection `x = K [R | t] X`.
2. **Focal length vs. field of view vs. sensor size**, and how changing any
   one affects the other two.
3. Lens distortion (radial and tangential), undistortion, and why
   calibration is required before any geometric reasoning.
4. Exposure, gain, white balance, HDR — and the production implication:
   *your model trains on whatever ISP pipeline produced the training
   corpus, and will drift when that pipeline changes.*
5. Color spaces (sRGB vs. linear RGB vs. Y′CbCr) and gamma. Dataset bugs
   that look like model bugs frequently live here.

#### B. Geometric vision

6. Homogeneous coordinates and projective transforms (homography,
   similarity, affine, projective).
7. **Epipolar geometry**: epipoles, epipolar lines, the essential matrix
   `E`, the fundamental matrix `F`, and the relationship `E = K'ᵀ F K`.
8. **Two-view triangulation** and why minimising reprojection error is the
   right objective, not algebraic error.
9. Camera calibration (Zhang's planar-target method) and when it is
   insufficient (wide-angle, rolling-shutter).
10. Structure-from-motion in outline: feature matching → essential matrix
    → relative pose → triangulation → bundle adjustment.

#### C. Features and matching

11. Corners and blobs: Harris, DoG, and the general scale-space story.
12. **Descriptor invariants** — what SIFT buys you (scale, rotation,
    moderate illumination), and what it does *not* (large viewpoint
    change, non-rigid deformation).
13. Nearest-neighbour matching, Lowe's ratio test, and RANSAC for
    geometric verification.
14. Why learned descriptors supersede SIFT on most benchmarks but why
    the geometric *pipeline* around them is unchanged.

#### D. Classical segmentation and grouping

15. Thresholding (Otsu), connected components, and morphology.
16. Graph-based segmentation (min-cut / normalized cut) and why the
    ideas return in modern transformer-based masking (query-to-pixel
    grouping).
17. Superpixels (SLIC) — rarely a shipping component today but a useful
    mental model for query-based masks.

#### E. Classical object detection and tracking

18. Sliding-window + classifier (Viola-Jones) — the ancestor of every
    modern one-stage detector, and the origin of NMS.
19. HOG + SVM — the pre-deep baseline for pedestrian detection.
20. **Kalman filter and constant-velocity models** — still live in every
    production tracker's association step.
21. Data association: Hungarian / JPDA — still live in every production
    multi-object tracker.

#### F. Optical flow and stereo

22. Brightness constancy, the aperture problem, and Lucas-Kanade.
23. Horn-Schunck and the role of smoothness priors.
24. Stereo matching: cost volume, matching cost, aggregation,
    disparity → depth via `Z = fB/d`.

#### G. Statistics and estimation

25. Bayes rule and maximum likelihood vs. MAP.
26. **Robust estimation**: M-estimators and RANSAC — and why least
    squares is wrong in the presence of outliers (every real dataset).
27. Cross-validation and the difference between validation set, test
    set, and *holdout slice*.

### 2.2 Short refresh — worked examples

A candidate who scored below 2 on any row owes a 1-paragraph refresh of that
row. Two worked examples follow as a template.

**Row 7 (epipolar geometry) — refresh template.**
Given two calibrated cameras viewing the same scene, every point `x` in
image 1 constrains its correspondence `x'` in image 2 to the epipolar line
`l' = F x`. The fundamental matrix `F` encodes the geometry of the camera
pair and satisfies `x'ᵀ F x = 0` for every true correspondence. With known
intrinsics `K`, `K'`, the essential matrix `E = K'ᵀ F K` decomposes into a
relative rotation and a translation (up to scale). Production implication:
calibration errors show up as systematic reprojection bias along epipolar
lines; a stereo pipeline that reports "noisy depth" is often really
reporting "miscalibrated baseline".
> Reference: Szeliski 2nd ed., chapter on *Structure from Motion and SLAM*;
> Forsyth & Ponce, chapters on *Geometric Camera Models* and *Stereopsis*.
> Exact chapter numbers vary between printings; verify against the copy you are reading before citing specifics.

**Row 20 (Kalman + constant-velocity models) — refresh template.**
A Kalman filter maintains a Gaussian belief over a state (position,
velocity) under linear-Gaussian dynamics. For a tracked detection with
state `[x, y, ẋ, ẏ]`, the constant-velocity model predicts
`x_{t+1} = x_t + ẋ_t · Δt` (and similarly for `y`) and updates on
measurements with the Kalman gain. Modern trackers (SORT, ByteTrack,
BoT-SORT) keep this exact structure: deep models supply detections and
appearance embeddings; a Kalman filter + Hungarian matching still drives
the association. Production implication: a tracker that jitters under
occlusion almost always has the wrong *process-noise* covariance, not a
model-quality problem.
> Reference: Szeliski 2nd ed., chapter on *Video-based Tracking*; see
> also the original SORT paper (Bewley et al., 2016) for the exact
> Kalman + Hungarian recipe used in practice. Re-check the SORT paper's
> exact filter parameters against the current arXiv version before relying
> on them in a shipping tracker.

### 2.3 Deliverable format

Submit a single markdown file with:

1. The 27-row self-assessment with scores.
2. A one-paragraph refresh for every row scored below 2.
3. A one-paragraph refresh for every **bolded** row regardless of score —
   because these are the ones that recur in every production incident.
4. At least two cross-links to concrete production implications (e.g. "row
   4 explains why our swap of the camera ISP in Q2 caused a 3% precision
   drop"). The implication does not have to be from your own history; a
   plausible one drawn from the generic reference stack is acceptable.

---

## 3. Implementation

Produce the self-assessment as follows:

1. **Score first, read second.** Walk the 27 rows and assign your honest
   initial score before cracking a textbook. The point is to find your
   gaps, not to produce a flat sheet of 2s after refreshing. A row where
   you scored yourself 2 but your refresh paragraph is thin should be
   re-scored to 1.
2. **Keep a side notebook per weak row.** For every row you scored below
   2, create a short note with the key equation, a worked numeric example,
   and one production failure mode the gap could cause. Use the §2.2
   templates as the minimum depth. This notebook — not the score grid — is
   the real output of the exercise.
3. **Verify every citation against the physical book or author draft.**
   Open Szeliski's author draft and the Forsyth & Ponce copy you are
   working from and paste the chapter name into your refresh paragraph.
   If the edition or printing is uncertain, say so in the paragraph itself
   rather than inventing a page number.
4. **Cross-link each refresh to a box in the stack.** For at least two
   rows, name the specific box in the
   [exercise-02 diagram](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md)
   that the gap would silently damage (e.g. "row 5 is upstream of the
   Preprocess box; an ISP change bypasses every monitor downstream of it").
   Rows without a production link are academic.
5. **Pair-read the bolded rows.** Rows 2, 7, 8, 12, 20, and 26 must have
   a refresh paragraph regardless of score; sit with a teammate and walk
   each one on the whiteboard. These are the ones that resurface in every
   production incident, and silent gaps here will bend every downstream
   design.
6. **Timebox the whole exercise to one working day.** The goal is honest
   calibration plus targeted refresh, not re-reading both textbooks cover
   to cover. If a row is still below 2 at the end of the day, mark it as a
   standing study item and schedule it rather than faking the score.

---

## 4. Validation steps

1. **Every row has a score.** Ungraded rows do not pass; the exercise is
   about honesty, not polish.
2. **Every sub-2 row has a refresh paragraph.** If a candidate claims 2+
   on every row, flag it — this is unusual and worth a verbal check.
3. **Every refresh paragraph cites one of Szeliski or Forsyth & Ponce.**
   Vague "see the textbook" references do not count; chapter or section
   name is required. If the edition is uncertain, write "verify edition"
   in the paragraph rather than inventing a page number.
4. **Production implication for at least two rows.** The refresh is
   useless if it ends at the chalkboard. Link to [exercise-02](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md) boxes where applicable.
5. **No LLM hallucinated citations.** Reviewers should spot-check at least
   one reference per submission. A wrong page number is a fail.

---

## 5. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Coverage** — all 27 rows scored | ≤ 20 | 21–24 | 25–26 | all 27 |
| **Honest calibration** — scores look like a real self-assessment, not all 2s and 3s | implausible | mostly flat | credible mix | credible + candidate names one weak area out loud |
| **Refresh depth** — sub-2 rows have paragraphs that would help a new hire | missing | thin | solid | solid + includes derivation or counter-example |
| **Bolded-row refresh** — rows 2, 7, 8, 12, 20, 26 covered regardless of score | missing | partial | all covered | all covered + each links to a production scenario |
| **Citation discipline** — Szeliski / F&P referenced with chapter or section | vague | one correct citation | multiple correct citations | multiple + edition noted and page numbers either verified or explicitly flagged as "verify edition" |
| **Production linkage** — refresh connects to the perception stack | absent | one link | two links | three+ links, each tied to a box or arrow in [exercise-02](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md) |
| **Calibration-vs-model distinction** — candidate separates "the camera/ISP changed" from "the model regressed" | conflates them | partial | distinguishes | distinguishes + names a monitor from the stack that detects each |

---

## 6. Common mistakes

1. **Scoring every row a 2.** Nobody is a 2 on all 27 rows; a uniformly flat
   self-assessment usually means the candidate skimmed the list. Follow up
   verbally on the weakest-looking rows.
2. **Refreshing with Wikipedia-style definitions.** "Epipolar geometry is the
   geometry of stereo vision" is not a refresh. The template in §2.2 is the
   minimum depth.
3. **Citing editions or page numbers without checking.** Szeliski's 1st
   (2010) and 2nd (2022) editions reorder chapters. Verify the edition you
   are citing from and leave a "verify edition" note when uncertain.
4. **Treating the classical stack as "deprecated by deep learning".** Kalman
   filters, RANSAC, Hungarian matching, bundle adjustment, and Lowe's ratio
   test all still run in modern production pipelines (SLAM, SfM, trackers).
   A candidate who writes them off has not read their own tracker's code.
5. **Skipping the imaging/radiometry rows because they feel "pre-ML".** The
   ISP pipeline is upstream of every pixel the model ever sees, and silent
   ISP changes are a top-5 production regression cause in practice.
6. **Ignoring the gap between algebraic and geometric error.** Minimising
   `‖F x‖` is not the same as minimising reprojection error; this is a
   recurring interview question *and* a recurring production bug when the
   outputs of SfM / SLAM subsystems are consumed uncritically.
7. **Confusing the holdout slice with the test set.** The test set measures
   headline accuracy; the holdout slice measures whether the long-tail is
   broken. Both are needed in [exercise-02](../exercise-02-production-perception-stack-block-diagram/SOLUTION.md)'s
   offline-eval box.

---

## 7. References

- Szeliski, R. *Computer Vision: Algorithms and Applications* (2nd ed.),
  Springer, 2022 — author draft:
  <https://szeliski.org/Book/>. Primary source for the refresh. Verify the
  edition and chapter numbering before citing specifics.
- Forsyth, D. A., and Ponce, J. *Computer Vision: A Modern Approach* (2nd
  ed.), Pearson, 2011. Primary source for radiometric imaging, geometric
  camera models, and classical segmentation.
- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, January
  2023 — <https://www.nist.gov/itl/ai-risk-management-framework>. Used
  here only to justify why the "test set vs. holdout slice" distinction
  is a *Measure*-function concern, not a textbook footnote.

Note: specific chapter and section numbers for Szeliski (2nd ed.) and Forsyth & Ponce (2nd ed.) were deliberately not pinned in this reference because they vary between printings. Candidates and reviewers must verify against the copy they are reading.
