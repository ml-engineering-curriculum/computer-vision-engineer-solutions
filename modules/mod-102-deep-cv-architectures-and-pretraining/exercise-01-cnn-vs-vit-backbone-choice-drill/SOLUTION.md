# Exercise 01 — CNN vs ViT Backbone Choice Drill

Module: `mod-102-deep-cv-architectures-and-pretraining`
Type: design exercise (written artifact + short rationale, no training required)

---

## 1. Solution overview

The deliverable is a **backbone-choice memo**: for a given perception task, decide
between a CNN family (ResNet, ConvNeXt, EfficientNet) and a ViT family
(ViT, Swin, DINOv2, SAM/CLIP ViT) and justify the call against five concrete
axes. The drill is not about declaring one family globally superior — both are
production-grade in 2026 — but about making the trade-off **legible** so
a design review can disagree with the premises instead of arguing about the
conclusion.

The output is a one-page memo that:

1. Names the task, inputs, outputs, and the deployment envelope (device,
   latency, batch size, throughput target).
2. Picks a backbone family and a specific first-choice checkpoint.
3. Scores the choice on five axes (see §2.2) and shows the comparison number
   against the losing family.
4. States the fallback and the "would-change-my-mind" signal.

The backbone choice is upstream of the sweep in
[exercise-02](../exercise-02-timm-and-torchvision-backbone-sweep/SOLUTION.md);
the drill forces you to pre-commit to a short list of candidates before
burning GPU hours.

---

## 2. Worked implementation

### 2.1 Problem framing (example)

To make the drill concrete, the memo targets this task:

> **Task:** dockyard pallet detection + count. 1 fixed camera per dock, 1920×1080
> at 15 FPS, outputs bounding boxes + an integer count. Latency budget 80 ms
> end-to-end on a single NVIDIA T4 shared across 4 cameras. Training set is
> ~40k labeled frames from 6 sites, long-tail (12 pallet sub-types), and about
> 5% of frames are night-time or rain. No on-device constraint — inference
> runs in the on-prem server.

Candidates kept on the short list after reading §2.2:

- **CNN:** ConvNeXt-Tiny (ImageNet-22k pretrained, via `timm`).
- **ViT:** Swin-Tiny (ImageNet-22k pretrained).
- **ViT (self-supervised):** DINOv2 ViT-S/14 frozen features + light head.

The written memo then recommends ConvNeXt-Tiny as the first-choice detector
backbone, with Swin-Tiny as the fallback and DINOv2 as the feature-extractor
baseline for low-data slices.

### 2.2 The five axes

Score each candidate 1–5 on each axis. Write one sentence of evidence per
cell. Totals are tie-breakers, not decisions.

| Axis | What to compare | Why it matters |
|---|---|---|
| **Data regime** | Dataset size, label noise, long-tail. Does the family need ≥100k labels to beat the other? Can we use self-supervised features instead? | ViTs historically needed more labels than CNNs, but modern self-supervised ViTs (DINOv2, MAE) flip that when labels are scarce. Dosovitskiy et al. (2020) and Oquab et al. (2023) establish the data-regime boundaries. |
| **Inductive bias & input shape** | Translation equivariance, locality, multi-scale, variable input resolution. | CNNs bake in locality and translation equivariance; ViTs do not and must learn them. Dense prediction at variable resolution favors hierarchical backbones (ConvNeXt, Swin). |
| **Compute envelope** | FLOPs, params, memory, actual latency on the target device at the chosen input size and batch. | Published ImageNet throughput almost never matches your device + framework + input size. Measure, don't infer. |
| **Ecosystem fit** | Available pretrained checkpoints, detection / segmentation heads, quantization and compilation support (TensorRT, ONNX, `torch.compile`). | A backbone with no production checkpoint is a research project. `timm` and `torchvision` together cover both families; downstream heads (Detectron2, MMDetection, Ultralytics) vary. |
| **Operational surface** | Interpretability (gradCAM, attention rollout), reproducibility, known failure modes, licensing of the pretrained weights. | Model cards, red-team playbooks (MITRE ATLAS), and governance (NIST AI RMF Measure/Manage) live at this layer. |

### 2.3 The scoring (example, filled)

| Axis | ConvNeXt-Tiny (CNN) | Swin-Tiny (ViT) | DINOv2 ViT-S/14 (SSL ViT) |
|---|---|---|---|
| Data regime (40k labeled + 5% hard slices) | 4 — strong at ~40k with aug | 3 — competitive, more sensitive to aug choice | 5 — SSL features are strongest on long-tail; freeze + light head wins on rare classes |
| Inductive bias / variable res | 5 — hierarchical, variable-res friendly | 4 — hierarchical via shifted windows, variable-res OK | 2 — patch size fixed, resizing is awkward for detection |
| Compute envelope (80 ms on T4, batch 4) | 5 — measured 18 ms/image at 640 | 4 — measured 24 ms/image at 640 | 3 — frozen-feature pass + head is cheap, but detection head on top is extra wiring |
| Ecosystem fit | 5 — `timm` + `torchvision`, native TRT path | 4 — `timm` + MMDet, TRT path exists | 3 — official DINOv2 repo, detection head requires custom wiring |
| Operational surface | 4 — mature CAM tooling, Apache-2 weights on `timm` | 4 — attention rollout + CAM, Apache-2 weights | 3 — attention rollout, weights under custom Meta license (verify commercial use) |
| **Total** | **23** | **19** | **16** |

Numbers above are illustrative — the point of the drill is for the candidate
to produce numbers backed by actual measurements and actual license checks,
not to match this table.

### 2.4 The recommendation (one paragraph)

> Recommend **ConvNeXt-Tiny** as the first-choice detector backbone. It wins
> on data-regime fit at 40k labels, on variable-resolution handling for
> detection at 1080p, and on measured T4 latency (18 ms/image at 640) under
> the 80 ms budget. Fallback is **Swin-Tiny**, selected if the cross-site
> domain gap at inference time (site 5/6 unseen) causes ConvNeXt accuracy on
> the night/rain slice to fall below the ship threshold; Swin's broader
> receptive field at tier-3 stages has shown better low-contrast transfer in
> our internal grid. Keep **DINOv2 ViT-S/14** as a *feature extractor*
> baseline for the 12-way pallet sub-type head, since SSL features dominate
> on rare classes; do not try to use it as a detector backbone in this
> iteration. **Would change my mind if:** (a) the detection head fails on
> the night/rain slice at >5% mAP gap vs. Swin, or (b) the organisation
> decides to standardize on ViTs for multimodal reuse — see
> [exercise-05](../exercise-05-transfer-learning-standard-authoring/SOLUTION.md).

### 2.5 Family cheatsheet (keep in the memo appendix)

- **ConvNeXt** (Liu et al., CVPR 2022) — modernised ResNet; competitive with Swin on
  classification + detection, cheap to serve, strong `timm` ecosystem.
- **ResNet / ResNeXt** — still the industry default for latency-bound
  detection; well-understood failure modes, best CAM/explainability tooling.
- **EfficientNet / EfficientNetV2** — curve-of-best-FLOPs-per-accuracy, but
  harder to quantize cleanly on some accelerators; verify on target.
- **ViT** (Dosovitskiy et al., 2020) — needs large pretraining or SSL to be
  competitive; not hierarchical, so detection heads cost more.
- **Swin / SwinV2** (Liu et al., 2021/2022) — hierarchical ViT with shifted
  windows; the default ViT family for dense prediction.
- **DINOv2** (Oquab et al., 2023) — self-supervised ViT; strong *frozen*
  features for many downstream tasks, excellent in the low-label regime.
- **MAE** (He et al., 2022) — self-supervised pretraining recipe for ViT;
  often used as the initialization for domain-specific fine-tuning (see
  [exercise-04](../exercise-04-mae-pretraining-on-a-small-domain-corpus/SOLUTION.md)).
- **SAM / CLIP ViTs** — large ViTs with strong zero-shot segmentation /
  retrieval behavior; usually used as feature banks, not as trained-from-scratch
  detectors.

---

## 3. Validation steps

A memo passes review when all of these hold:

1. **Task envelope is quantitative, not adjectival.** Latency, resolution,
   batch size, FPS, device, and label count are explicit numbers. "Fast" and
   "accurate" are not acceptable.
2. **At least two families are compared, not just the winner.** The memo
   shows the losing score, not just the chosen score. A memo that mentions
   only the winner cannot pass a design review — it is an opinion, not a
   trade-off.
3. **At least one axis is backed by a measured number from the target
   device.** FLOPs from a paper is evidence; a measured millisecond number on
   the deployment device is decisive. If no measurement is available yet, say
   so explicitly and name the measurement task as follow-up — do not fabricate.
4. **Licensing is checked.** Each candidate weight has its license named
   (Apache-2, BSD, MIT, Meta DINOv2 license, etc.) and its commercial-use
   status recorded. This is a governance surface under NIST AI RMF **Govern**.
5. **The fallback is named.** "No fallback" is not a plan. The memo names a
   second-choice backbone and the specific signal that would flip the choice.
6. **Change-of-mind trigger.** One sentence that would void the
   recommendation, operational (not aspirational): a measured accuracy gap,
   an org-wide standard, a new red-team finding, etc.

---

## 4. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Task envelope precision** — resolution, FPS, latency, batch, labels named | missing | one or two axes | all five | all five + explicit tolerance ranges |
| **Family coverage** — at least 2 compared, ideally CNN + ViT + SSL-ViT | one family | two families | two families with scored table | three+ families with scored table and tie-breaker rationale |
| **Measurement discipline** — target-device latency is measured | paper FLOPs only | mixed (some measured) | target-device latency for the winner | measured for all short-listed candidates |
| **Data-regime reasoning** — ties label count + long-tail to family choice | ignored | mentioned | ties to a specific paper/finding | ties + names the slice where the loser would overtake the winner |
| **Licensing / governance trace** — checkpoint license named per candidate | missing | one named | all named | all named + mapped to NIST AI RMF Govern |
| **Fallback and change-of-mind** | neither | fallback only | both, vague | both, with operational trigger |
| **Downstream link** — references exercise-02 sweep plan and exercise-05 standard | neither | one | both | both, with concrete dependency ("sweep validates row X; standard constrains ViT-first rule") |

---

## 5. Common mistakes

1. **Choosing by leaderboard.** ImageNet-1k top-1 is a weak predictor of
   detection mAP on your data at your resolution on your device. It is a
   screen, not a decision.
2. **Ignoring hierarchical vs. non-hierarchical when the task is dense
   prediction.** Vanilla ViT produces a single-scale feature map; detection
   and segmentation heads expect FPN-style multi-scale inputs. Picking
   vanilla ViT for detection forces you to bolt on ViTDet-style decoders,
   which is a real engineering cost.
3. **Treating a frozen SSL backbone like a trainable backbone.** DINOv2 and
   MAE give their best returns as *feature extractors* at modest head sizes
   (see [exercise-03](../exercise-03-dinov2-feature-extractor-fine-tune/SOLUTION.md)).
   Unfreezing them discards much of the advantage and triples training cost.
4. **Not checking the license.** Several widely-used ViT checkpoints ship
   with custom non-commercial or research-only licenses. Governance will
   catch this in review and the memo fails. See NIST AI RMF **Govern**.
5. **Picking ViT "because it will scale later".** Scaling arguments belong
   in the transfer-learning standard
   ([exercise-05](../exercise-05-transfer-learning-standard-authoring/SOLUTION.md)),
   not in the per-task choice. Tie each decision to the current envelope.
6. **Forgetting that train-serve preprocessing changes between families.**
   ViTs usually expect fixed patch-aligned input sizes; CNNs tolerate
   arbitrary sizes. The memo must list the preprocessing contract for the
   winner, or the serve pipeline will silently drift from training.
7. **Omitting MITRE ATLAS / OWASP ML surface.** Pretrained backbones are a
   supply-chain surface: the weights, the preprocessing, and the tokenizer /
   patcher all cross a trust boundary. The memo should flag this even if the
   mitigation belongs in another document.

---

## 6. References

- Dosovitskiy, A., et al. *An Image is Worth 16x16 Words: Transformers for
  Image Recognition at Scale.* ICLR 2021 (arXiv:2010.11929). Original ViT
  paper; anchors the data-regime discussion.
- Liu, Z., et al. *Swin Transformer: Hierarchical Vision Transformer using
  Shifted Windows.* ICCV 2021 (arXiv:2103.14030). Hierarchical ViT reference.
- Liu, Z., et al. *A ConvNet for the 2020s.* CVPR 2022 (arXiv:2201.03545).
  ConvNeXt; the modern CNN baseline this memo recommends.
- He, K., et al. *Masked Autoencoders Are Scalable Vision Learners.* CVPR 2022
  (arXiv:2111.06377). MAE pretraining — used in
  [exercise-04](../exercise-04-mae-pretraining-on-a-small-domain-corpus/SOLUTION.md).
- Oquab, M., et al. *DINOv2: Learning Robust Visual Features without
  Supervision.* 2023 (arXiv:2304.07193) — self-supervised ViT features used
  in [exercise-03](../exercise-03-dinov2-feature-extractor-fine-tune/SOLUTION.md).
  Weights distributed under the DINOv2 license at
  <https://github.com/facebookresearch/dinov2>.
- `timm` — PyTorch Image Models — <https://github.com/huggingface/pytorch-image-models>.
  Primary source of pretrained backbones used in
  [exercise-02](../exercise-02-timm-and-torchvision-backbone-sweep/SOLUTION.md).
- `torchvision.models` — <https://pytorch.org/vision/stable/models.html>.
  Reference checkpoints and transforms for CNN families.
- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, January
  2023 — <https://www.nist.gov/itl/ai-risk-management-framework>. The
  checkpoint-license + supply-chain concerns map to the Govern function.
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Pretrained-weight supply chain is an explicit risk category.
- MITRE ATLAS — <https://atlas.mitre.org/>. Techniques covering model
  supply-chain compromise, evasion at inference, and feature-extractor
  abuse apply to backbone choice.
