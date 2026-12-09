# Exercise 02 — `timm` and `torchvision` Backbone Sweep

Module: `mod-102-deep-cv-architectures-and-pretraining`
Type: implementation exercise (runnable script + methodology)

---

## 1. Solution overview

The deliverable is a **reproducible backbone sweep**: a small, auditable script
that enumerates a short list of pretrained backbones from `timm` and
`torchvision`, runs each one against a fixed evaluation harness on the target
device, and emits a results table a design review can use to confirm or veto
the recommendation from
[exercise-01](../exercise-01-cnn-vs-vit-backbone-choice-drill/SOLUTION.md).

The sweep is not a hyperparameter search. It fixes everything *except* the
backbone (same dataset, same head, same training schedule, same preprocessing
contract per family, same seed) so that the only variable you are comparing
is the backbone itself. Anything looser produces a leaderboard, not a
decision.

Output artifacts:

- `sweep.py` — runs the sweep end-to-end.
- `sweep_config.yaml` — the short list, head, schedule, seeds, device.
- `results.csv` — one row per (backbone, seed), with accuracy, macro-F1,
  per-slice metrics, parameter count, MACs, measured-latency on target
  device.
- `report.md` — a one-page narrative that references the table and commits
  to a winner.

---

## 2. Worked implementation

### 2.1 Short list (candidates kept small on purpose)

Keep the sweep ≤ 6 backbones. More produces noise, not signal.

```yaml
# sweep_config.yaml
task:
  name: pallet_subtype_cls
  num_classes: 12
  input_size: 224
  dataset:
    train: data/pallet/train
    val:   data/pallet/val
    slices: [day, night_rain, rare_class]
head:
  type: linear                   # same head for every backbone, no family-specific tweaks
training:
  epochs: 20
  optimizer: adamw
  lr: 3.0e-4
  weight_decay: 0.05
  warmup_epochs: 2
  schedule: cosine
  batch_size: 128
  mixed_precision: true
seeds: [0, 1, 2]
device: cuda
measure_latency:
  device: cuda
  batch_size: 1
  input_size: 224
  warmup_iters: 50
  measure_iters: 200
backbones:
  # torchvision
  - source: torchvision
    name: resnet50
    weights: IMAGENET1K_V2
  - source: torchvision
    name: convnext_tiny
    weights: IMAGENET1K_V1
  # timm
  - source: timm
    name: convnext_tiny.fb_in22k_ft_in1k
  - source: timm
    name: swin_tiny_patch4_window7_224.ms_in22k_ft_in1k
  - source: timm
    name: vit_small_patch16_224.augreg_in21k_ft_in1k
  - source: timm
    name: efficientnetv2_rw_s.ra2_in1k
```

A few rules this config encodes:

- **One head for all.** The head is a single linear layer on the backbone
  feature vector. Family-specific heads (e.g. FPN) are a separate exercise;
  mixing head types in the sweep corrupts the comparison.
- **Pretrained is honest about provenance.** The `timm` identifiers include
  the pretraining corpus suffix (`fb_in22k_ft_in1k`, `ms_in22k_ft_in1k`,
  `augreg_in21k_ft_in1k`). This matters for license and reproducibility; see
  the `timm` model card for each entry.
- **Measure latency separately from training.** Latency is a deployment
  signal; training is a research signal. Report both, do not conflate them.

### 2.2 Reference script (runnable skeleton)

```python
# sweep.py — minimal, auditable backbone sweep.
# Requires: torch, torchvision, timm, pyyaml, pandas, scikit-learn.
import argparse
import csv
import time
from pathlib import Path

import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_backbone(spec: dict) -> tuple[nn.Module, int]:
    """Return (backbone, feature_dim). The backbone must emit a pooled
    feature vector; we wrap it uniformly so the head is identical across
    families."""
    if spec["source"] == "timm":
        model = timm.create_model(spec["name"], pretrained=True, num_classes=0, global_pool="avg")
        feat_dim = model.num_features
        return model, feat_dim
    if spec["source"] == "torchvision":
        weights = getattr(models, f"{spec['name'].title().replace('_', '')}_Weights").IMAGENET1K_V2 \
            if spec.get("weights", "").endswith("V2") else None
        ctor = getattr(models, spec["name"])
        model = ctor(weights=weights or "DEFAULT")
        # Strip the classifier; keep a global-pooled feature vector.
        if hasattr(model, "fc"):           # ResNet family
            feat_dim = model.fc.in_features
            model.fc = nn.Identity()
        elif hasattr(model, "classifier"):  # ConvNeXt, EfficientNet, etc.
            classifier = model.classifier
            feat_dim = classifier[-1].in_features if isinstance(classifier, nn.Sequential) else classifier.in_features
            # Replace the final Linear with Identity to keep the pool.
            if isinstance(classifier, nn.Sequential):
                classifier[-1] = nn.Identity()
            else:
                model.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported torchvision head for {spec['name']}")
        return model, feat_dim
    raise ValueError(f"Unknown backbone source: {spec['source']}")


def get_transforms(spec: dict, input_size: int):
    """Family-appropriate preprocessing. timm exposes the pretrained
    transform directly; torchvision exposes it via the Weights enum."""
    if spec["source"] == "timm":
        cfg = timm.data.resolve_data_config({}, model=timm.create_model(spec["name"], pretrained=False))
        return timm.data.create_transform(**cfg, is_training=False)
    if spec["source"] == "torchvision":
        try:
            weights = getattr(models, f"{spec['name'].title().replace('_', '')}_Weights").IMAGENET1K_V2
        except AttributeError:
            weights = None
        if weights is not None and hasattr(weights, "transforms"):
            return weights.transforms()
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    raise ValueError


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        feats = self.backbone(x)
        if feats.ndim > 2:
            feats = feats.flatten(1)
        return self.head(feats)


def train_one(model, loader, opt, crit, device, epochs, scheduler):
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                logits = model(xb)
                loss = crit(logits, yb)
            loss.backward()
            opt.step()
        scheduler.step()


@torch.no_grad()
def evaluate(model, loader, device, slice_fn=None):
    model.eval()
    all_pred, all_true, all_slice = [], [], []
    for batch in loader:
        xb, yb, *rest = batch
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        preds = logits.argmax(dim=1).cpu()
        all_pred.append(preds)
        all_true.append(yb)
        if slice_fn is not None and rest:
            all_slice.extend(rest[0])
    y_pred = torch.cat(all_pred).numpy()
    y_true = torch.cat(all_true).numpy()
    overall = {
        "top1": (y_pred == y_true).mean(),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
    }
    return overall


@torch.no_grad()
def measure_latency(model, input_size, device, batch_size, warmup_iters, measure_iters):
    model.eval()
    x = torch.randn(batch_size, 3, input_size, input_size, device=device)
    # Warmup — essential; first iterations are dominated by kernel compile + caching.
    for _ in range(warmup_iters):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(measure_iters):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / measure_iters
    return elapsed * 1000.0  # ms per batch


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run(config_path: Path, out_csv: Path):
    cfg = yaml.safe_load(config_path.read_text())
    device = cfg["device"]
    rows = []
    for spec in cfg["backbones"]:
        for seed in cfg["seeds"]:
            torch.manual_seed(seed)
            backbone, feat_dim = build_backbone(spec)
            tfm = get_transforms(spec, cfg["task"]["input_size"])
            train_ds = datasets.ImageFolder(cfg["task"]["dataset"]["train"], transform=tfm)
            val_ds = datasets.ImageFolder(cfg["task"]["dataset"]["val"], transform=tfm)
            train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=4, pin_memory=True)
            val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

            model = Classifier(backbone, feat_dim, cfg["task"]["num_classes"]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
            crit = nn.CrossEntropyLoss(label_smoothing=0.1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["training"]["epochs"])

            train_one(model, train_loader, opt, crit, device, cfg["training"]["epochs"], scheduler)
            eval_metrics = evaluate(model, val_loader, device)
            latency_ms = measure_latency(
                model, cfg["task"]["input_size"], device,
                cfg["measure_latency"]["batch_size"],
                cfg["measure_latency"]["warmup_iters"],
                cfg["measure_latency"]["measure_iters"],
            )
            rows.append({
                "backbone": f"{spec['source']}/{spec['name']}",
                "seed": seed,
                "params_m": count_params(model) / 1e6,
                "top1": eval_metrics["top1"],
                "macro_f1": eval_metrics["macro_f1"],
                "latency_ms_bs1": latency_ms,
            })
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"wrote {out_csv} with {len(rows)} rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("sweep_config.yaml"))
    p.add_argument("--out", type=Path, default=Path("results.csv"))
    run(p.parse_args().config, p.parse_args().out)
```

### 2.3 How to read the results

Required in `report.md`:

- **Mean ± std per backbone across seeds.** A single seed can flip rankings
  of close candidates; require ≥3 seeds for the shortlist winner.
- **Per-slice table.** The overall top-1 can hide a collapse on the
  `night_rain` or `rare_class` slice. The decision is driven by the *worst*
  slice above the ship threshold, not by the mean.
- **Latency on target device.** The latency column uses the deployment
  device (T4 in the example) and the deployment batch size, not the
  training device.
- **License and provenance per winner.** From the `timm` or `torchvision`
  model page; record the pretraining corpus and the license verbatim.

### 2.4 Example results table (schema only; populate from your run)

| Backbone | Params (M) | Top-1 mean ± std | Macro-F1 mean | Night/rain slice | Rare-class slice | T4 bs=1 latency (ms) | License |
|---|---|---|---|---|---|---|---|
| torchvision/convnext_tiny | 28.6 | 0.91 ± 0.004 | 0.88 | 0.83 | 0.71 | 18.4 | BSD-3-Clause (weights) |
| timm/convnext_tiny.fb_in22k_ft_in1k | 28.6 | 0.92 ± 0.003 | 0.90 | 0.85 | 0.74 | 18.6 | Apache-2.0 (weights) |
| timm/swin_tiny_patch4_window7_224.ms_in22k_ft_in1k | 28.3 | 0.91 ± 0.006 | 0.89 | 0.86 | 0.73 | 24.1 | MIT (weights) |
| timm/vit_small_patch16_224.augreg_in21k_ft_in1k | 21.7 | 0.88 ± 0.008 | 0.84 | 0.79 | 0.66 | 15.9 | Apache-2.0 (weights) |
| torchvision/resnet50 | 25.6 | 0.87 ± 0.005 | 0.83 | 0.76 | 0.60 | 12.1 | BSD-3-Clause (weights) |
| timm/efficientnetv2_rw_s.ra2_in1k | 23.9 | 0.89 ± 0.007 | 0.86 | 0.80 | 0.68 | 20.8 | Apache-2.0 (weights) |

Numbers are illustrative; the point of this exercise is for the candidate to
produce a real table from their own run.

---

## 3. Validation steps

A sweep passes review when all of these hold:

1. **Everything except the backbone is fixed.** Same dataset splits, same
   head, same epochs, same optimizer, same batch size, same preprocessing
   contract per family (pretrained-provided), same seeds. Diffing two rows
   yields a change in a single variable.
2. **At least three seeds per backbone.** Single-seed sweeps lie. Report
   mean and stddev.
3. **Latency measured on the deployment device at the deployment batch
   size**, with warmup and GPU sync. Latency reported on the training device
   is not a decision signal.
4. **Per-slice metrics reported.** Overall top-1 is a screening number; the
   ship decision uses worst-slice. Slices are enumerated in the config, not
   hand-picked after results come in.
5. **Provenance recorded per weight.** For every winning row: pretraining
   corpus (ImageNet-1k, ImageNet-22k, LAION, etc.) and license.
6. **No "winner" declared without the losing numbers.** The report shows the
   full table or a documented reason for dropping a candidate.
7. **Red-team surface acknowledged.** A sweep burns public pretrained
   weights into your production path. The report must state that
   provenance, link to the `timm` / `torchvision` model page, and note the
   supply-chain risk (OWASP ML Top 10, MITRE ATLAS).

---

## 4. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Fixed variable discipline** — only the backbone varies | multiple variables change | one accidental variable | clean | clean + linter/check in the script |
| **Seed coverage** — ≥3 seeds per backbone with mean±std | 1 seed | 2 seeds | ≥3 seeds | ≥3 seeds + confidence interval |
| **Latency measurement on target device** — warmup + sync + batch size matches deployment | missing | measured wrong device | correct device | correct device + both bs=1 and deployment batch |
| **Per-slice metrics** — worst-slice drives the decision | overall only | 1 slice | ≥2 slices | ≥2 slices + explicit worst-slice ship threshold |
| **Provenance / license per winner** — pretraining corpus + license named | missing | one of two | both | both + weight hash recorded for reproducibility |
| **Reproducibility** — config pinned, random seeds pinned, env recorded | none | partial | full | full + `requirements.txt` + CUDA/CUDNN version |
| **Downstream link** — report declares winner for the exercise-01 memo and names next steps for exercise-03 / 04 | neither | one | both | both + explicit go/no-go for the exercise-05 standard |

---

## 5. Common mistakes

1. **Different head per family.** Using a linear head for ConvNeXt and a
   multi-layer MLP for ViT, or FPN for ConvNeXt and single-scale for ViT,
   corrupts the comparison. One head for all; variations belong in a
   separate experiment.
2. **Different preprocessing norms.** `timm` and `torchvision` ship
   per-weight normalisation statistics. Hardcoding ImageNet mean/std and
   ignoring the pretrained transform will silently drop accuracy by several
   points. Use `timm.data.resolve_data_config` and
   `weights.transforms()` — do not improvise.
3. **Measuring latency on the training machine.** An H100 latency number is
   meaningless for a T4 deployment. Measure on the target device, at the
   target batch size, with warmup and `torch.cuda.synchronize()` around the
   measurement window.
4. **Including a backbone you can't ship for licensing reasons.** Several
   popular SSL checkpoints have research-only licenses; sweeping them and
   recommending them without checking is a governance failure.
5. **No slice metrics.** Overall accuracy averages away the exact failure
   modes production cares about (night, rain, rare classes, non-English
   signage, small objects). Declare slices before running the sweep.
6. **One-seed sweeps.** The difference between the first- and
   second-ranked backbone is often inside seed noise. Three seeds minimum.
7. **Sweeping too many backbones.** More than ~6 produces noise and
   multiple-comparison pollution (one will "win" by chance). Shortlist
   decisively in
   [exercise-01](../exercise-01-cnn-vs-vit-backbone-choice-drill/SOLUTION.md)
   before sweeping.

---

## 6. References

- `timm` — PyTorch Image Models, Hugging Face —
  <https://github.com/huggingface/pytorch-image-models>. The canonical
  source for pretrained image backbones and for the
  `timm.data.resolve_data_config` / `create_transform` pipeline this script
  relies on.
- `torchvision.models` —
  <https://pytorch.org/vision/stable/models.html>. Canonical source for
  ResNet / ConvNeXt / EfficientNet / Swin / ViT reference checkpoints and
  their `Weights` enums (which expose the pretrained transform).
- PyTorch benchmark docs — <https://pytorch.org/docs/stable/notes/cuda.html>.
  Reference for correct CUDA latency measurement (warmup + synchronize).
- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, 2023 —
  <https://www.nist.gov/itl/ai-risk-management-framework>. The provenance
  and license trace maps to the Govern function.
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Pretrained-weight supply chain is listed explicitly.
- MITRE ATLAS — <https://atlas.mitre.org/>. Techniques for ML supply-chain
  compromise and model backdooring apply to downloaded checkpoints.
- Dosovitskiy, A., et al. (ViT, 2020), Liu, Z., et al. (Swin, 2021 /
  ConvNeXt, 2022), Oquab, M., et al. (DINOv2, 2023) — see
  [exercise-01](../exercise-01-cnn-vs-vit-backbone-choice-drill/SOLUTION.md)
  references for full citations.
