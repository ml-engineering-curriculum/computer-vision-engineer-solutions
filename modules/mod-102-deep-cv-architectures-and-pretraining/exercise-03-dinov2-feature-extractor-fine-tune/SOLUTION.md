# Exercise 03 — DINOv2 Feature-Extractor Fine-Tune

Module: `mod-102-deep-cv-architectures-and-pretraining`
Type: implementation exercise (runnable fine-tune + methodology)

---

## 1. Solution overview

The deliverable is a **DINOv2 feature-extractor fine-tune** for a downstream
task (classification, segmentation, or retrieval), configured in the
feature-extractor regime: the DINOv2 ViT is *frozen* and a small task head
is trained on top of its features. This is the regime DINOv2 is explicitly
designed for (Oquab et al., 2023) and where its advantage over
ImageNet-supervised backbones is largest — particularly on long-tail or
low-label slices.

The output is:

- `train_dinov2.py` — reproducible script that loads a DINOv2 backbone,
  freezes it, extracts features once (cached) or on-the-fly, and trains a
  head.
- `dinov2_config.yaml` — target backbone (`vits14`, `vitb14`, `vitl14`,
  `vitg14`), task head type, schedule.
- `eval.py` — reports top-1 or mIoU, per-slice, and the frozen-vs-unfrozen
  comparison.
- A short `report.md` that justifies the frozen regime and names the
  conditions under which you would unfreeze.

The classifier task in this reference uses the same `pallet_subtype_cls`
task framed in
[exercise-02](../exercise-02-timm-and-torchvision-backbone-sweep/SOLUTION.md)
so the result can be compared row-for-row against the sweep.

---

## 2. Worked implementation

### 2.1 Why frozen features first

DINOv2 is a self-supervised ViT trained on a curated 142M image dataset
(LVD-142M). Oquab et al. (2023) report that its *frozen* features match or
exceed weakly-supervised features (CLIP, OpenCLIP) on a wide span of
classification, segmentation, depth, and retrieval benchmarks. In other
words: the ceiling of a frozen DINOv2 + light head is high enough that you
should hit it before considering an unfreeze. Unfreezing:

- Multiplies training cost by ~10–50× depending on backbone size.
- Introduces catastrophic-forgetting risk — the SSL features that made
  DINOv2 strong on rare classes drift to fit the training distribution.
- Produces a bespoke artifact that is no longer reusable across tasks
  (whereas frozen features can serve multiple downstream heads).

If the frozen regime does not clear the ship bar, then — and only then —
move to adapter-based fine-tuning (LoRA on attention projections) and, as a
last resort, full unfreeze with a 10× smaller LR on the backbone. State the
reason in the report.

### 2.2 Reference script (classification head)

The simplest interface loads DINOv2 via `torch.hub` using the official
`facebookresearch/dinov2` repository. `timm` also exposes DINOv2 variants
if you prefer the uniform `timm.create_model` API.

```python
# train_dinov2.py — frozen-feature classifier on DINOv2.
# Requires: torch, torchvision, pyyaml, scikit-learn.
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_dinov2(name: str) -> tuple[nn.Module, int]:
    """Load the official DINOv2 ViT and return (backbone, feature_dim)."""
    assert name in {"dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14"}
    model = torch.hub.load("facebookresearch/dinov2", name)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    feat_dims = {
        "dinov2_vits14": 384,
        "dinov2_vitb14": 768,
        "dinov2_vitl14": 1024,
        "dinov2_vitg14": 1536,
    }
    return model, feat_dims[name]


def dinov2_transforms(input_size: int = 224):
    """Patch size is 14; input must be divisible by 14. 224 and 518 are canonical."""
    assert input_size % 14 == 0, "DINOv2 requires input_size % 14 == 0"
    return transforms.Compose([
        transforms.Resize(int(input_size * 256 / 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class LinearProbe(nn.Module):
    def __init__(self, backbone: nn.Module, feat_dim: int, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(feat_dim, num_classes)

    @torch.no_grad()
    def _features(self, x):
        return self.backbone(x)       # DINOv2 ViTs return a pooled feature vector by default

    def forward(self, x):
        with torch.no_grad():
            feats = self._features(x)
        return self.head(feats)


def train(cfg_path: Path):
    cfg = yaml.safe_load(cfg_path.read_text())
    device = cfg["device"]

    backbone, feat_dim = load_dinov2(cfg["backbone"])
    backbone = backbone.to(device)
    model = LinearProbe(backbone, feat_dim, cfg["task"]["num_classes"]).to(device)

    tfm = dinov2_transforms(cfg["task"]["input_size"])
    train_ds = datasets.ImageFolder(cfg["task"]["dataset"]["train"], transform=tfm)
    val_ds = datasets.ImageFolder(cfg["task"]["dataset"]["val"], transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=4, pin_memory=True)

    opt = torch.optim.AdamW(model.head.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["training"]["epochs"])

    best_top1 = 0.0
    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        model.backbone.eval()      # keep BN/norm stats frozen
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
        scheduler.step()

        # Eval
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                correct += (model(xb).argmax(1) == yb).sum().item()
                total += yb.numel()
        top1 = correct / max(total, 1)
        best_top1 = max(best_top1, top1)
        print(f"epoch {epoch}: val_top1={top1:.4f} (best={best_top1:.4f})")

    return best_top1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("dinov2_config.yaml"))
    train(p.parse_args().config)
```

### 2.3 Config

```yaml
# dinov2_config.yaml
device: cuda
backbone: dinov2_vits14          # options: vits14, vitb14, vitl14, vitg14
task:
  name: pallet_subtype_cls
  num_classes: 12
  input_size: 224                # must be divisible by 14
  dataset:
    train: data/pallet/train
    val:   data/pallet/val
training:
  epochs: 50                     # linear probe trains to convergence quickly; cost is tiny
  optimizer: adamw
  lr: 1.0e-3                     # head-only LR can be higher than full fine-tune LR
  weight_decay: 0.0
  batch_size: 128
```

### 2.4 Cached-features variant (cheap, recommended when disk is not the bottleneck)

If the dataset fits, extract features **once** and store them; training the
head then becomes a linear regression over tensors — no GPU inference in
the loop, no backbone memory, seconds per epoch instead of minutes.

```python
# extract_features.py — one-shot feature extraction, writes an .pt per split.
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from torchvision import datasets
from train_dinov2 import dinov2_transforms, load_dinov2

@torch.no_grad()
def extract(split_dir: Path, out_path: Path, backbone_name: str, batch_size: int = 128):
    backbone, feat_dim = load_dinov2(backbone_name)
    backbone = backbone.cuda().eval()
    ds = datasets.ImageFolder(str(split_dir), transform=dinov2_transforms(224))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    feats, labels = [], []
    for xb, yb in loader:
        feats.append(backbone(xb.cuda(non_blocking=True)).cpu())
        labels.append(yb)
    torch.save({"features": torch.cat(feats), "labels": torch.cat(labels), "classes": ds.classes}, out_path)
```

Training the head then is a standard linear fit on `features → labels`;
reproducibility is trivial because the features file is content-addressable
by hash.

### 2.5 Dense tasks (segmentation / depth)

For segmentation or depth, use the patch-token features, not the pooled
vector. DINOv2 exposes patch tokens via
`backbone.get_intermediate_layers(x, n=1, reshape=True)` (see the DINOv2
repo). Attach a small linear decoder (1×1 conv) or a lightweight FPN; Oquab
et al. (2023) report that even a linear decoder on frozen DINOv2 features
is competitive on ADE20k. Keep the decoder small — the point of the
exercise is the frozen regime.

### 2.6 When to unfreeze (criteria)

Unfreeze only when all three hold:

1. Frozen linear probe reaches a plateau well below the ship threshold on
   ≥2 declared slices (not just mean).
2. You have budget to run the full fine-tune for ≥3 seeds *and* a frozen
   control to measure the delta.
3. You have a clear hypothesis for what the frozen features cannot
   represent (e.g. domain-specific textures absent from LVD-142M). Write it
   down before unfreezing.

Progression when unfreezing:

1. First: unfreeze **only the last two blocks** with LR 10× smaller than the
   head LR. Measure the delta vs. frozen on all slices.
2. Next: adapters (LoRA on q/k/v projections of all blocks).
3. Last resort: full backbone fine-tune with LLRD (layer-wise LR decay,
   ~0.65/layer) and a long warmup.

Each step must beat the previous by a measured margin on the worst slice
or it rolls back.

---

## 3. Validation steps

A fine-tune passes review when all of these hold:

1. **Backbone is frozen in the default regime.** `requires_grad=False` on
   every backbone parameter; backbone in `eval()` during training to keep
   LayerNorm statistics stable.
2. **Input size divisible by 14.** DINOv2 uses patch size 14. Non-divisible
   inputs either pad or crash. Verify with an assertion.
3. **Normalisation matches DINOv2 training.** ImageNet mean/std at bicubic
   resize is the documented preprocessing.
4. **Frozen vs. ImageNet-supervised baseline reported.** The report
   includes a direct row-comparison with the sweep from
   [exercise-02](../exercise-02-timm-and-torchvision-backbone-sweep/SOLUTION.md).
   Frozen DINOv2 should at least match supervised ConvNeXt on long-tail
   slices; if it doesn't, your head capacity or your preprocessing is wrong.
5. **Per-slice metrics for the declared slices.** Mean is screening; slices
   decide.
6. **Unfreeze criteria are explicit.** If the report recommends unfreezing,
   it names the slice, the gap, and the hypothesis — not a vague "could be
   better".
7. **Weight license recorded.** DINOv2 weights are distributed under the
   DINOv2 license at the facebookresearch/dinov2 repository. Confirm the
   commercial-use terms in writing before shipping. Governance surface
   under NIST AI RMF **Govern**.

---

## 4. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Correct frozen setup** — `requires_grad=False`, `eval()` during train, no accidental updates | multiple leaks | one leak | clean | clean + unit test that asserts no backbone param moves after N steps |
| **Preprocessing fidelity** — divisible-by-14 input + ImageNet norm + bicubic resize | wrong | partially correct | correct | correct + asserted in code |
| **Head choice matches task** — linear/1×1 conv for classification/segmentation, FPN only when justified | wrong | plausible | correct | correct + head size justified against capacity/variance trade-off |
| **Slice reporting** — per-slice + worst-slice ship threshold | overall only | 1 slice | ≥2 slices | ≥2 slices + ship threshold declared ahead of time |
| **Baseline comparison** — frozen DINOv2 vs. supervised backbone row from exercise-02 | missing | mentioned | compared on overall | compared on overall + worst slice |
| **Unfreeze decision discipline** — if unfrozen, criteria explicit; if not, non-unfreeze justified | unprincipled unfreeze | unfreeze justified weakly | frozen + criteria stated | frozen + criteria + measured gap that would flip the decision |
| **Governance / licensing** — DINOv2 weight license recorded, pretraining corpus named | missing | one | both | both + mapped to NIST AI RMF Govern |

---

## 5. Common mistakes

1. **Accidentally training the backbone.** Passing `model.parameters()` to
   the optimiser trains everything; use `model.head.parameters()` and
   assert `requires_grad=False` elsewhere. A test that snapshots a backbone
   weight and asserts it hasn't moved is cheap insurance.
2. **Keeping backbone in `train()` mode.** Even with `requires_grad=False`,
   LayerNorm running stats drift unless the module is in `eval()`. This
   silently hurts validation accuracy.
3. **Wrong input size.** DINOv2 patch size is 14 (not 16). 224 and 518 are
   the canonical sizes; 256 crashes. Assert divisibility.
4. **Wrong normalisation.** Applying torchvision default ResNet
   normalisation is *correct* (ImageNet mean/std) — but applying no
   normalisation, or CLIP's OpenCLIP statistics, is not. Verify.
5. **Forgetting slice metrics.** The reason to use DINOv2 is strong
   features on rare and long-tail slices. If your report only shows the
   mean, you are hiding the single result that motivates the choice.
6. **Comparing DINOv2 to fully fine-tuned supervised baselines, not frozen
   supervised baselines.** The fair comparison is frozen SSL vs. frozen
   supervised, or full-fine-tune vs. full-fine-tune. Mixing regimes
   inflates the SSL advantage falsely.
7. **Using DINOv2 as a general-purpose ViT and retraining it from scratch.**
   The weights are the asset. If you retrain, you no longer have DINOv2;
   you have a smaller, worse ViT trained on your dataset. For domain
   pretraining use MAE —
   [exercise-04](../exercise-04-mae-pretraining-on-a-small-domain-corpus/SOLUTION.md).
8. **Ignoring the license.** The DINOv2 checkpoints have license terms
   that may constrain commercial deployment; verify with legal before
   shipping.

---

## 6. References

- Oquab, M., et al. *DINOv2: Learning Robust Visual Features without
  Supervision.* 2023 (arXiv:2304.07193). Primary reference for the frozen
  feature regime, patch size, preprocessing, and downstream recipes.
  Official repository and weights:
  <https://github.com/facebookresearch/dinov2>. The repo README includes
  the linear-probe recipe and the patch-token access API used in §2.5.
- `timm` DINOv2 model page —
  <https://github.com/huggingface/pytorch-image-models>. Alternative load
  path (`timm.create_model("vit_small_patch14_dinov2.lvd142m", ...)`).
- PyTorch Hub loader —
  <https://pytorch.org/hub/facebookresearch_dinov2_backbones/>. Canonical
  `torch.hub.load("facebookresearch/dinov2", ...)` entry points used in
  §2.2.
- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, 2023 —
  <https://www.nist.gov/itl/ai-risk-management-framework>. The weight
  license and pretraining-corpus trace maps to Govern.
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Pretrained-weight supply chain and model-reuse risks apply.
- MITRE ATLAS — <https://atlas.mitre.org/>. Technique catalog for supply-chain
  tampering of model weights applies directly to downloaded SSL checkpoints.
