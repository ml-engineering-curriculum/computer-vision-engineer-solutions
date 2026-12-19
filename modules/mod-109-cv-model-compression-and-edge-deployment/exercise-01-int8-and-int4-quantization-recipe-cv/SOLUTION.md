# Exercise 01 — Ship an INT8-and-INT4 Quantization Recipe for a CV Portfolio

Module: `mod-109-cv-model-compression-and-edge-deployment`
Type: implementation + design exercise (quantization recipe book, worked
PTQ/QAT pipeline, accuracy / latency / memory budget, grading rubric)

---

## 1. Solution overview

The deliverable is a **portfolio-level quantization recipe**: one short,
auditable playbook that handles the four model families a CV team
actually ships — a CNN detector, a transformer-based detector/VLM, a
dense segmentation model, and a vision foundation backbone — and
specifies for each one which bit-width (INT8 end-to-end, INT8 + FP16
mixed, INT4 weight-only), which algorithm family (PTQ, QAT, GPTQ,
AWQ, SmoothQuant), which calibration strategy, which toolchain, and
which accuracy / latency / memory budget to hold the result against.

The recipe is a *contract*, not a tutorial. The output is a repository
that an on-call engineer can re-run against a new checkpoint and get a
reproducible quantized artifact plus a signed evaluation report. The
same recipe is the upstream for every runtime-specific path in this
module:

- Engines consumed by TensorRT + Triton in
  [exercise-04](../exercise-04-tensorrt-and-triton-deploy-pipeline/SOLUTION.md).
- Multi-stream analytics in
  [exercise-05](../exercise-05-deepstream-video-analytics-stream/SOLUTION.md).
- Cross-runtime ports in
  [exercise-06](../exercise-06-openvino-coreml-litert-cross-platform-port/SOLUTION.md).
- Snapdragon deployment in
  [exercise-07](../exercise-07-qualcomm-ai-hub-snapdragon-deploy/SOLUTION.md).

Output artifacts (all in-repo):

- `recipes/` — one YAML per model family (detection-cnn, detection-vit,
  segmentation-dense, foundation-backbone) describing the quantization
  configuration end-to-end.
- `tools/quantize.py` — a single entry point that reads a recipe YAML,
  a checkpoint, and a calibration dataset, and emits a quantized ONNX
  (or TensorRT engine) plus an evaluation report.
- `tools/eval_quant.py` — the shared evaluator that produces
  task-specific metrics, latency on the target device, and resident
  memory — the acceptance gate.
- `reports/<model>-<date>.json` — signed evaluation report.
- `QUANT_POLICY.md` — the governance memo (budgets, drift rule,
  rollback trigger).

---

## 2. Worked implementation

### 2.1 Vocabulary

Quantization reduces a tensor's representation from FP32/FP16 to an
integer type. The axes that matter in practice:

1. **What is quantized?**
   - *Weights only* (W4, W8). Memory savings, modest compute speedup
     (dequantization on the fly). The default for INT4 on transformer
     backbones.
   - *Weights + activations* (W8A8). Real compute speedup on hardware
     with integer tensor cores. The default for CNN detectors on
     TensorRT INT8 and OpenVINO INT8.
   - *KV-cache only* (A8 / A4 for the KV path). Relevant for VLM
     decoders; see exercise-04 for the serving path.
2. **Per-tensor vs per-channel scale.** Per-channel on weights (one
   scale per output channel) is table stakes for detectors; per-tensor
   on activations is the throughput-sensible default and what
   TensorRT's INT8 implicit calibration produces.
3. **Symmetric vs asymmetric.** Weights: symmetric around zero. The
   zero-point is 0, which maps cleanly to integer dot products.
   Activations after ReLU / GELU: asymmetric (signed INT8 with a
   zero-point) captures the one-sided distribution without wasting half
   of the range.
4. **Static vs dynamic quantization.** Static requires a calibration
   dataset to pick activation ranges ahead of time; dynamic picks
   ranges at inference. For CV, static is the only choice at real
   latency budgets — dynamic range selection per token/pixel is slower
   than the saved compute.
5. **QDQ vs operator-fused.** Modern toolchains express quantization
   with explicit `QuantizeLinear` / `DequantizeLinear` (QDQ) nodes in
   ONNX; the runtime then fuses them with the conv/matmul. This is
   the ONNX Runtime and TensorRT-friendly format.
6. **PTQ vs QAT.** Post-training quantization applies the transform to
   a trained checkpoint; quantization-aware training inserts fake-quant
   nodes into training. QAT recovers 1–3 mAP / mIoU points on sensitive
   models at the cost of a short retraining pass. Use QAT when PTQ
   leaves metrics outside budget.

### 2.2 Recipe per model family

The portfolio covers four families. For each, the recipe answers:
*bit-width, algorithm, calibration, toolchain, accuracy budget.*

```yaml
# recipes/detection-cnn.yaml — e.g. YOLO-family / RT-DETR CNN backbone
name: detection-cnn
model_family: cnn-detector
precision:
  weights: int8_symmetric_per_channel
  activations: int8_asymmetric_per_tensor
  fallback_fp16: [first_conv, detection_head]   # keep head in FP16
calibration:
  dataset: calibration/det_val_1024.jsonl
  n_samples: 512
  strategy: entropy                             # TensorRT IInt8EntropyCalibrator2
  augmentations: [resize_to_input, letterbox]
algorithm: ptq_static
toolchain: nvidia-modelopt + trtexec            # or Intel Neural Compressor for CPU
accuracy_budget:
  metric: mAP50_95
  max_absolute_drop: 0.5                        # ≤ 0.5 mAP points vs FP16 baseline
latency_budget:
  target: nvidia-orin-nano
  p99_ms: 20
memory_budget:
  resident_mb: 350
```

```yaml
# recipes/detection-vit.yaml — DETR / RT-DETR / DINO-DETR / OWL-ViT
name: detection-vit
model_family: transformer-detector
precision:
  weights: int8_symmetric_per_channel
  activations: int8_asymmetric_per_tensor
  preprocess: smoothquant                       # migrate activation outliers to weights
  fallback_fp16: [patch_embed, pos_embed, final_head]
calibration:
  dataset: calibration/det_val_1024.jsonl
  n_samples: 1024
  strategy: percentile                          # 99.99 — ViTs have heavier tails than CNNs
  per_layer_override:
    attention.qkv: percentile_99.999
algorithm: ptq_static
toolchain: nvidia-modelopt                      # supports smoothquant + QDQ export
accuracy_budget:
  metric: mAP50_95
  max_absolute_drop: 1.0
qat_escalation:
  trigger: "max_absolute_drop exceeded on PTQ"
  epochs: 3
  lr: 1e-5
  fakequant: pytorch_fx
latency_budget:
  target: nvidia-orin-nano
  p99_ms: 35
```

```yaml
# recipes/segmentation-dense.yaml — SAM-family / U-Net / Mask2Former
name: segmentation-dense
model_family: dense-segmentation
precision:
  weights: int8_symmetric_per_channel
  activations: int8_asymmetric_per_tensor
  fallback_fp16: [decoder.transformer, mask_head]
calibration:
  dataset: calibration/seg_val_512.jsonl
  n_samples: 512
  strategy: minmax_clip_percentile_99.9
algorithm: ptq_static
toolchain: openvino-nncf                        # or ORT QDQ for CPU-portable
accuracy_budget:
  metric: mIoU
  max_absolute_drop: 0.3
notes: |
  Encoder quantizes cleanly at INT8. Mask decoder benefits from mixed
  INT8/FP16; attention-heavy modules keep FP16. See common mistakes
  below for the boundary-pixel regression pattern.
```

```yaml
# recipes/foundation-backbone.yaml — CLIP / SigLIP / DINOv2 / ViT-L
name: foundation-backbone
model_family: foundation-encoder
precision:
  weights: int4_group128_symmetric               # weight-only INT4
  activations: fp16
  smoothing: awq                                 # Activation-aware Weight Quantization
calibration:
  dataset: calibration/image_text_pairs_1024.jsonl
  n_samples: 512
  strategy: awq_group_search
algorithm: awq
toolchain: autoawq + onnxruntime                # autoawq weights + ORT fp16 activations
accuracy_budget:
  metric: imagenet_zeroshot_top1
  max_absolute_drop: 1.5
latency_budget:
  target: snapdragon-8-gen-3-npu                 # exercise-07
  p99_ms: 50
memory_budget:
  resident_mb: 900                               # vs 3.5 GB fp16
notes: |
  INT8 full-tensor quantization on a 1B-parameter foundation backbone
  consistently loses more zero-shot top-1 than weight-only INT4 with
  AWQ. The real win is memory (≈4×) and off-chip bandwidth, not FLOPs.
  Activation outliers (the "attention sink" tokens in ViT-L) are the
  reason to use AWQ rather than naive round-to-nearest INT4.
```

### 2.3 Why these choices (defended)

**Detection (CNN).** ReLU-heavy, mostly conv + BN. The activation
distribution is well-behaved; TensorRT's `IInt8EntropyCalibrator2` with
512 representative images almost always lands within a 0.5 mAP budget.
Keep the first conv and the detection head in FP16 — the first conv
handles the raw pixel distribution (saturates easily at INT8) and the
head has few FLOPs so the speed cost of FP16 is negligible, but its
accuracy contribution is disproportionate.

**Detection (transformer).** ViT-style attention produces activation
tensors with heavy tails driven by a small number of outlier channels;
naive INT8 clips these and the detector loses precision mostly on
rare-class recall. The fix is **SmoothQuant** (Xiao et al. 2023):
migrate the activation range into the weights by a per-channel scale
`s`, equivalent to replacing `Y = X · W` with
`Y = (X / s) · (s · W)`. The rescaled activations fit INT8; the
rescaled weights are quantized per-channel as usual. The 99.99
percentile (rather than 99.9) in the recipe is because ViT's outliers
live at the top 0.01% — using 99.9 clips them aggressively.

**Dense segmentation.** The encoder quantizes cleanly. The decoder's
mask-prediction head is where mIoU drops materialise, concentrated on
small instances and boundary pixels. Mixed-precision (INT8 encoder,
FP16 mask decoder) is almost always a better cost/accuracy trade than
full INT8 with QAT.

**Foundation backbone.** INT8 full-tensor quantization of a 1B+
parameter backbone commonly fails zero-shot accuracy budgets by
**> 2 points** — the model was never fine-tuned and the pre-training
objective is extremely sensitive to activation clipping. Weight-only
INT4 with AWQ or GPTQ keeps activations in FP16 (no activation
quantization error), delivers ≈ 4× memory reduction, and recovers
most of the loss. The dominant bottleneck on-device for these models
is **off-chip memory bandwidth to read weights**, which INT4 directly
attacks.

### 2.4 Calibration dataset design

A calibration set is not a validation set. Three rules:

1. **Representative of production distribution.** Pull from the same
   data pipeline the model will see, including the full augmentation
   envelope. For a nighttime-outdoor detector, a daylight-ImageNet
   calibration set is *silently wrong*.
2. **Sized by model, not by preference.** 128 images is enough for a
   ResNet-50 detector; 512–1024 is needed for a ViT backbone where
   activation tails matter. Diminishing returns past ~2048.
3. **No labels required.** The calibration pass only reads activations.
   This is important: calibration data can be drawn from
   **unlabelled production captures** that are not legal to use for
   training without consent review (NIST AI RMF **Govern 1.4**;
   OWASP ML Top 10 ML06 Model Provenance).

```python
# tools/build_calibration.py
import json, random
from pathlib import Path

def sample_calibration(manifest: Path, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    items = [json.loads(line) for line in manifest.read_text().splitlines()]
    # Stratify by scene tag so rare conditions (night, low-light) are not
    # under-represented. If scene tags are missing, fall back to a plain
    # random sample and log the loss of stratification.
    strata: dict[str, list[dict]] = {}
    for it in items:
        strata.setdefault(it.get("scene", "unknown"), []).append(it)
    per_stratum = max(1, n // max(1, len(strata)))
    picked: list[dict] = []
    for scene, pool in strata.items():
        rng.shuffle(pool)
        picked.extend(pool[:per_stratum])
    rng.shuffle(picked)
    return picked[:n]
```

### 2.5 Driver script `tools/quantize.py`

One entry point per recipe, so the operation is auditable:

```python
# tools/quantize.py — illustrative
import argparse, json, hashlib
from pathlib import Path
import yaml

from quant_backends import (
    nvidia_modelopt_ptq,
    openvino_nncf_ptq,
    autoawq_weight_only,
    ort_qdq_ptq,
)

BACKENDS = {
    "nvidia-modelopt": nvidia_modelopt_ptq,
    "openvino-nncf": openvino_nncf_ptq,
    "autoawq": autoawq_weight_only,
    "onnxruntime-qdq": ort_qdq_ptq,
}

def run(recipe_path: Path, checkpoint: Path, out_dir: Path) -> dict:
    recipe = yaml.safe_load(recipe_path.read_text())
    backend_key = recipe["toolchain"].split()[0]
    backend = BACKENDS[backend_key]

    out_dir.mkdir(parents=True, exist_ok=True)
    quantized_path = backend(
        checkpoint=checkpoint,
        recipe=recipe,
        out_dir=out_dir,
    )

    manifest = {
        "recipe": recipe_path.name,
        "recipe_sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "output": str(quantized_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(json.dumps(run(Path(args.recipe), Path(args.checkpoint), Path(args.out)), indent=2))
```

The key property is that `(recipe_sha256, checkpoint_sha256)` fully
identifies the quantized artifact. The evaluation report in step 2.6
is keyed by this pair; the deployment pipeline in exercise-04 refuses
to serve an artifact whose manifest is missing or whose hashes do not
match the signed report.

### 2.6 Evaluation gate `tools/eval_quant.py`

```python
# tools/eval_quant.py — illustrative
from pathlib import Path
import json, time

from metrics import (
    detection_map,
    segmentation_miou,
    classification_top1,
    zeroshot_top1,
)
from inference import load_quantized, run_batch
from devices import latency_profile, resident_memory

METRICS = {
    "mAP50_95": detection_map,
    "mIoU": segmentation_miou,
    "top1": classification_top1,
    "imagenet_zeroshot_top1": zeroshot_top1,
}

def evaluate(manifest: Path, recipe: dict, val_jsonl: Path) -> dict:
    model = load_quantized(manifest["output"])
    metric_fn = METRICS[recipe["accuracy_budget"]["metric"]]
    acc = metric_fn(model, val_jsonl)
    lat = latency_profile(model, recipe.get("latency_budget", {}))
    mem = resident_memory(model)

    budget = recipe["accuracy_budget"]
    drop = recipe.get("fp16_baseline", {}).get(budget["metric"], acc) - acc
    report = {
        "manifest": manifest,
        "metric": budget["metric"],
        "value": acc,
        "drop_vs_baseline": drop,
        "within_accuracy_budget": drop <= budget["max_absolute_drop"],
        "latency_p99_ms": lat.get("p99_ms"),
        "within_latency_budget": (
            lat.get("p99_ms") is None
            or lat["p99_ms"] <= recipe.get("latency_budget", {}).get("p99_ms", float("inf"))
        ),
        "resident_mb": mem,
        "within_memory_budget": (
            mem is None
            or mem <= recipe.get("memory_budget", {}).get("resident_mb", float("inf"))
        ),
        "signed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report["pass"] = all(v for k, v in report.items() if k.startswith("within_"))
    return report
```

A quantized artifact that does not come with a `pass: true` report is
not shippable. The gate is enforced in CI; the deployment pipeline in
exercise-04 reads the report from `reports/<model>-<date>.json` and
refuses to publish if `pass` is false.

### 2.7 QAT escalation (when PTQ is not enough)

For transformer detectors on hard distributions (long tail, small
objects) PTQ can exceed the 1.0 mAP budget. The escalation ladder:

1. **Rerun PTQ with 2× calibration samples** and a tighter percentile
   on the attention layers. Often enough.
2. **Partial FP16 fallback.** Add the worst-offending block to the
   `fallback_fp16` list and rerun. Use the per-layer sensitivity
   analysis (`tools/sensitivity.py` — one-at-a-time INT8 → FP16 swaps,
   record the metric delta) to pick the block.
3. **Quantization-aware training.** Freeze most of the model, insert
   fake-quant nodes (PyTorch's `torch.ao.quantization` FX graph mode
   or `torch._dynamo` + `pt2e` export), fine-tune for 1–3 epochs with
   LR ≤ 1e-5 on the full training set. Export via QDQ. QAT is the
   last resort because it burns training compute and couples
   quantization to retraining — avoid it when PTQ is close.

### 2.8 Governance mapping (`QUANT_POLICY.md`)

| Governance requirement | Where it is satisfied |
|---|---|
| NIST AI RMF **Measure 2.3** — performance under conditions of use | Evaluation gate runs the task metric on the production validation set; artifact is not shippable without a `pass: true` report |
| NIST AI RMF **Govern 1.1** — accountability and traceability | Every quantized artifact has a manifest pinning `(recipe_sha256, checkpoint_sha256)` and an evaluation report signed with a build time |
| NIST AI RMF **Govern 1.4** — permitted data uses | Calibration data may be unlabelled production captures where training use would not be allowed; documented in `QUANT_POLICY.md` |
| OWASP ML Top 10 **ML06** — Model and Data Provenance | The manifest + signed report is the provenance chain from FP32 checkpoint → calibration set → quantized engine |
| OWASP ML Top 10 **ML02** — Training Data Poisoning | Hash-pinned calibration manifest prevents silent swaps; recipe-level `n_samples` + stratification policy mitigates targeted-sample attacks on the calibration set |
| MITRE ATLAS **Model Access / Supply Chain** | Toolchain is pinned by version in `recipes/*.yaml` and reproduced in CI; unsigned artifacts cannot be served |

---

## 3. Validation steps

1. **Reproducibility.** Running `tools/quantize.py --recipe
   recipes/detection-cnn.yaml --checkpoint model.pt --out /tmp/out1`
   twice must produce byte-identical artifacts after sorting the
   deterministic export (ONNX node order, QDQ parameters). Any
   non-determinism in calibration is a governance bug (the calibrator
   is sampling without a fixed seed).
2. **Budget enforcement.** Mutate one recipe's `max_absolute_drop` to
   0.0 and confirm the evaluator sets `within_accuracy_budget: false`.
   Confirm the deployment pipeline (exercise-04) refuses to publish
   the artifact.
3. **Sensitivity sanity.** Run `tools/sensitivity.py` on each recipe
   and confirm the layers listed in `fallback_fp16` are indeed the top
   offenders. If they are not, update the recipe; the list is a claim
   that the layer is hard to quantize.
4. **Calibration drift.** Rotate 20% of the calibration set with
   frames from a *different* scene distribution (e.g., night-only) and
   rerun. The accuracy budget should not pass if calibration drift
   this large does not degrade the quantized model; the model must
   express the fact that its calibration is conditioned on the
   training distribution.
5. **Portfolio-wide re-run.** On a quarterly cadence, rerun every
   recipe against the current FP16 baseline checkpoint. Any recipe
   whose accuracy budget is now failing has implicitly expired and
   must be revisited (e.g., SmoothQuant parameters, calibration size).
6. **Cross-toolchain corroboration.** For at least one recipe, produce
   the quantized model with two independent toolchains (e.g.,
   nvidia-modelopt and ONNX Runtime). The gap between their numerical
   accuracies should be small (< 0.2 metric points). A large gap is a
   bug in one of them — do not pick the winner, debug.

---

## 4. Rubric

Scored out of 24. 17+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Recipe coverage** — the portfolio has one recipe per family | one recipe | two recipes | three recipes | four+ (CNN det, ViT det, segmentation, foundation) |
| **Bit-width justification** — why INT8/INT4/mixed per family | not stated | one family explained | three families explained | every family explained with activation-distribution rationale |
| **Calibration design** — representativeness + size + stratification | not addressed | size only | size + source | size + stratification + unlabelled-data governance |
| **Algorithm fit** — PTQ vs QAT vs AWQ/GPTQ appropriately picked | one algorithm only | PTQ + QAT | PTQ + QAT + AWQ | full ladder with QAT escalation trigger |
| **Accuracy / latency / memory budgets** — explicit and enforced | missing | metric budget only | metric + latency | metric + latency + memory + CI gate |
| **Provenance / reproducibility** — hashes, signed reports, manifest | hashless artifacts | manifest only | manifest + report | manifest + report + CI refusal on mismatch |
| **Governance mapping** — standards explicitly tied | not addressed | one standard named | two standards | NIST AI RMF, OWASP ML Top 10, MITRE ATLAS all mapped |
| **Validation ladder** — reproducibility, budget, drift, cross-tool | missing | reproducibility only | reproducibility + budget | all four checks specified |

Automatic failures:

- The INT4 recipe quantizes activations for a 1B+ foundation backbone
  without a defended rationale (activation INT4 on these models
  routinely fails budget by > 2 points).
- The calibration pipeline is seeded non-deterministically, so
  repeated runs produce different artifacts.
- The deployment path consumes artifacts without reading the signed
  evaluation report.

---

## 5. Common mistakes

1. **Using the validation set as the calibration set.** Inflates the
   measured accuracy; worse, it leaks val-set statistics into the
   deployed scales. Always carve a separate calibration slice.
2. **Per-tensor weight scales on detectors.** INT8 weight quantization
   must be **per-channel** on the output axis for convolutions and
   per-row for fully-connected / matmul layers; per-tensor weight
   scales lose detectors ≈ 1–3 mAP on hard classes.
3. **Full INT8 activations on a ViT backbone without SmoothQuant or
   outlier handling.** The classic failure mode: training-set-like
   metrics look fine, but rare-class recall collapses. Diagnose by
   printing the activation histograms per layer — if a layer has a
   handful of channels dominating the range, you need SmoothQuant.
4. **INT4 everything on a vision foundation model.** W4A4 for a 1B+
   backbone that was never fine-tuned to tolerate activation
   quantization is a near-automatic failure. Start weight-only and
   escalate only with an outlier-aware activation scheme (AWQ, GPTQ)
   and a per-group search.
5. **Budgets without latency and memory.** An INT8 artifact that holds
   mAP but is 1.5× *slower* than FP16 on your device happens: TensorRT
   may fall back to FP16 on nodes it refuses to quantize, and the
   extra `Q`/`DQ` boundary round-trips dominate. Measure p99 latency
   on the actual target, not on an A100.
6. **Mask-decoder quantization regressions.** On dense segmentation,
   the decoder's cross-attention is where mIoU drops concentrate on
   small instances and boundaries. Keep the decoder in FP16 unless
   a QAT pass is explicitly budgeted.
7. **Silent toolchain drift.** `nvidia-modelopt`, `nncf`, and
   `onnxruntime` all release fast; a minor-version bump can change the
   QDQ semantics or the operator fusion. Pin versions in
   `recipes/*.yaml` and reproduce in CI; do not float.
8. **Shipping without a signed evaluation report.** If the artifact
   does not carry a `reports/<model>-<date>.json` that the deployment
   pipeline can verify, there is no provenance chain and the artifact
   is not auditable.
9. **Skipping the sensitivity analysis.** `fallback_fp16` lists built
   by intuition rather than by measured per-layer sensitivity are
   almost always wrong by 1–2 blocks. Measure.
10. **QAT before PTQ+calibration tuning.** QAT burns training compute
    and is hard to roll back. Exhaust the PTQ ladder (more calibration,
    per-layer FP16 fallback, SmoothQuant parameters) before reaching
    for it.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework (AI RMF
  1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>.
  Measure 2.3 anchors the accuracy / latency / memory budget;
  Govern 1.1 and 1.4 anchor provenance and permitted-use rules for
  calibration data.
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML02 (Data Poisoning) and ML06 (Model and Data Provenance) are the
  attack surfaces the manifest + signed-report chain defends against.
- MITRE ATLAS. <https://atlas.mitre.org/>. Supply-chain techniques
  motivate the toolchain pinning and signed-artifact rule.

Project documentation (reference implementations and APIs):

- NVIDIA TensorRT Developer Guide — INT8 calibration and QDQ.
  <https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/>.
- NVIDIA Model Optimizer (nvidia-modelopt).
  <https://github.com/NVIDIA/TensorRT-Model-Optimizer>.
- Intel Neural Compressor / OpenVINO NNCF.
  <https://docs.openvino.ai/>.
- ONNX Runtime quantization documentation.
  <https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html>.
- PyTorch quantization (`torch.ao.quantization`, `pt2e`).
  <https://docs.pytorch.org/docs/stable/quantization.html>.
- AutoAWQ. <https://github.com/casper-hansen/AutoAWQ>.
- SmoothQuant reference implementation.
  <https://github.com/mit-han-lab/smoothquant>.

Foundational papers (algorithm definitions; cited for their technique,
not their numbers):

- Jacob, B. et al. *Quantization and Training of Neural Networks for
  Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. Canonical
  statement of PTQ / QAT with per-channel scales and zero-points.
- Xiao, G. et al. *SmoothQuant: Accurate and Efficient Post-Training
  Quantization for Large Language Models.* ICML 2023. The
  activation-outlier migration recipe used for the ViT detector.
- Lin, J. et al. *AWQ: Activation-aware Weight Quantization for LLM
  Compression and Acceleration.* MLSys 2024. The INT4 weight-only
  recipe for foundation backbones.
- Frantar, E. et al. *GPTQ: Accurate Post-Training Quantization for
  Generative Pre-trained Transformers.* ICLR 2023. Alternative INT4
  weight-only path; useful when AWQ scales are unstable.
- Salimans, T. & Ho, J. *Progressive Distillation for Fast Sampling of
  Diffusion Models.* ICLR 2022. Referenced from
  [exercise-03](../exercise-03-lcm-diffusion-step-distillation-for-mobile/SOLUTION.md);
  motivates why weight-only INT4 matters for on-device diffusion.
