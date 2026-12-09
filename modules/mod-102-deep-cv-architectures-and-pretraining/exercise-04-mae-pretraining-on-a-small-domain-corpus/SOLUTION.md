# Exercise 04 — MAE Pretraining on a Small Domain Corpus

Module: `mod-102-deep-cv-architectures-and-pretraining`
Type: implementation exercise (pretraining recipe + downstream transfer)

---

## 1. Solution overview

The deliverable is a **Masked Autoencoder (MAE) pretraining run on a small,
unlabeled, domain-specific image corpus**, followed by a supervised
fine-tune on the same downstream task used in
[exercise-02](../exercise-02-timm-and-torchvision-backbone-sweep/SOLUTION.md)
and [exercise-03](../exercise-03-dinov2-feature-extractor-fine-tune/SOLUTION.md).
The point of the drill is to build the judgement for when domain MAE
pretraining is worth the compute cost — and when it is a vanity project
that a frozen DINOv2 would have beaten for 1/100th the GPU-hours.

MAE (He et al., 2022) trains a ViT by masking a high fraction (~75%) of
image patches and reconstructing them with a small decoder. The encoder
learns general visual features at low compute cost because it only sees
25% of the patches per step. It is the strongest **pretraining-from-scratch**
recipe we have on moderate datasets; its main competitors are DINOv2 and
large supervised corpora.

Output artifacts:

- `mae_pretrain.py` — pretraining loop over the unlabeled corpus.
- `mae_finetune.py` — downstream supervised fine-tune using the pretrained
  encoder.
- `mae_config.yaml` — mask ratio, decoder size, schedule, dataset path,
  downstream task.
- `report.md` — a one-page narrative that compares MAE-pretrained,
  DINOv2-frozen, and ImageNet-supervised baselines on the same downstream
  task.

---

## 2. Worked implementation

### 2.1 When domain MAE is worth it

Decide before the run, not after. Domain MAE is worth the compute when all
three hold:

1. **Domain gap is large.** The target distribution is visibly different
   from ImageNet / LVD-142M (medical slices, SAR imagery, industrial
   endoscopy, overhead geospatial at a non-standard GSD, microscopy). If
   the images "look like a normal photograph", frozen DINOv2 is almost
   always the cheaper win.
2. **Unlabeled data is abundant.** Tens of thousands to millions of
   unlabeled frames, at the target resolution and sensor. If you have
   <10k unlabeled images, use DINOv2 features and move on — MAE on very
   small corpora overfits the decoder and underfits the encoder.
3. **Labeled data is scarce.** If you have >100k labels, a supervised
   recipe on a strong pretrained CNN/ViT will usually beat MAE+fine-tune
   on the same wall-clock. MAE pays off where labels cost more than
   compute.

If any of the three fails, record the decision not to pretrain and go back
to [exercise-03](../exercise-03-dinov2-feature-extractor-fine-tune/SOLUTION.md).

### 2.2 Recipe (He et al., 2022, defaults as published)

| Hyperparameter | MAE paper recommendation | Small-corpus adjustment |
|---|---|---|
| Encoder | ViT-B/16 or ViT-L/16 | ViT-S/16 or ViT-B/16; smaller encoders overfit less on small corpora |
| Decoder | 8 blocks, 512 dim | Reduce to 4 blocks, 256 dim on <100k images; the paper's ablation shows depth matters less than width |
| Mask ratio | 0.75 | 0.75; sweep ∈ {0.6, 0.75, 0.85} if you have budget — paper reports 0.75 is a wide optimum |
| Image size | 224 | Match downstream task; 224 and 256 are standard |
| Patch size | 16 | 16 (keep standard for compatibility with pretrained decoders) |
| Loss | MSE on masked patches only, pixel targets, per-patch norm | Same |
| Optimizer | AdamW, β2=0.95 | Same |
| LR | base 1.5e-4, scaled linearly with effective batch size, cosine, warmup | Keep; small-corpus runs tend to need slightly longer warmup |
| Weight decay | 0.05 | 0.05 |
| Epochs | 800–1600 on ImageNet | Scale to **images seen**, not epochs. ~400M–800M image views is a reasonable budget on small corpora |
| Augmentations | RandomResizedCrop + horizontal flip only (minimal) | Same; heavy augmentations hurt reconstruction |
| Mixed precision | fp16 or bf16 | bf16 preferred on A100/H100; fp16 fine on T4/V100 |

### 2.3 Reference pretraining script (skeleton)

The reference MAE implementation ships at
<https://github.com/facebookresearch/mae>. The skeleton below is a thin
wrapper that uses a `timm` ViT as the encoder and a small Transformer
decoder — it is intentionally short so the invariants are easy to review.
For a production run, start from the official repo; this is the pedagogical
scaffold.

```python
# mae_pretrain.py — minimal MAE training loop on an unlabeled corpus.
# Dependencies: torch, timm, pyyaml, torchvision.
import argparse
import math
from pathlib import Path

import timm
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image


class UnlabeledImageFolder(Dataset):
    """Flat directory of images; no labels needed."""
    def __init__(self, root: Path, transform):
        self.paths = sorted([p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        self.transform = transform

    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
        return self.transform(im)


def patchify(imgs: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(N, 3, H, W) -> (N, L, patch_size*patch_size*3)."""
    n, c, h, w = imgs.shape
    assert h % patch_size == 0 and w % patch_size == 0
    hp, wp = h // patch_size, w // patch_size
    x = imgs.reshape(n, c, hp, patch_size, wp, patch_size)
    x = torch.einsum("nchpwq->nhwpqc", x)
    return x.reshape(n, hp * wp, patch_size * patch_size * c)


def random_mask(n: int, l: int, ratio: float, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random per-sample mask; returns (ids_keep, ids_restore, mask).
    mask=1 for masked, 0 for kept."""
    len_keep = int(l * (1 - ratio))
    noise = torch.rand(n, l, device=device)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    mask = torch.ones(n, l, device=device)
    mask.scatter_(1, ids_keep, 0.0)
    return ids_keep, ids_restore, mask


class MAE(nn.Module):
    def __init__(self, encoder_name: str = "vit_base_patch16_224",
                 decoder_dim: int = 256, decoder_depth: int = 4, decoder_heads: int = 8,
                 patch_size: int = 16, mask_ratio: float = 0.75):
        super().__init__()
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.encoder = timm.create_model(encoder_name, pretrained=False, num_classes=0)
        enc_dim = self.encoder.embed_dim
        self.enc_to_dec = nn.Linear(enc_dim, decoder_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.encoder.patch_embed.num_patches + 1, decoder_dim))
        decoder_layer = nn.TransformerEncoderLayer(d_model=decoder_dim, nhead=decoder_heads, batch_first=True, activation="gelu")
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=decoder_depth)
        self.decoder_pred = nn.Linear(decoder_dim, patch_size * patch_size * 3, bias=True)

    def forward(self, imgs):
        x = self.encoder.patch_embed(imgs)
        cls = self.encoder.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1) + self.encoder.pos_embed
        # Mask patch tokens (not cls)
        patch_x = x[:, 1:]
        n, l, d = patch_x.shape
        ids_keep, ids_restore, mask = random_mask(n, l, self.mask_ratio, x.device)
        patch_kept = torch.gather(patch_x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, d))
        x = torch.cat([x[:, :1], patch_kept], dim=1)
        # Encoder
        for blk in self.encoder.blocks:
            x = blk(x)
        x = self.encoder.norm(x)
        # Decoder
        x = self.enc_to_dec(x)
        n2, k, _ = x.shape
        mask_tokens = self.mask_token.expand(n2, l - (k - 1), -1)
        patch_x = torch.cat([x[:, 1:], mask_tokens], dim=1)
        patch_x = torch.gather(patch_x, 1, ids_restore.unsqueeze(-1).expand(-1, -1, patch_x.shape[-1]))
        y = torch.cat([x[:, :1], patch_x], dim=1) + self.decoder_pos_embed
        y = self.decoder(y)
        y = self.decoder_pred(y[:, 1:])
        target = patchify(imgs, self.patch_size)
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()
        loss = ((y - target) ** 2).mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        return loss


def pretrain(cfg_path: Path):
    cfg = yaml.safe_load(cfg_path.read_text())
    device = cfg["device"]
    tfm = transforms.Compose([
        transforms.RandomResizedCrop(cfg["input_size"], scale=(0.2, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = UnlabeledImageFolder(Path(cfg["dataset"]), tfm)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"], pin_memory=True, drop_last=True)
    model = MAE(encoder_name=cfg["encoder"], decoder_dim=cfg["decoder_dim"], decoder_depth=cfg["decoder_depth"],
                mask_ratio=cfg["mask_ratio"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=cfg["weight_decay"])
    total_steps = cfg["epochs"] * len(loader)
    warmup = cfg["warmup_steps"]
    def lr_lambda(step):
        if step < warmup:
            return step / max(warmup, 1)
        p = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * p))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.cuda.amp.GradScaler()
    step = 0
    for epoch in range(cfg["epochs"]):
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss = model(batch)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            step += 1
        print(f"epoch {epoch}: loss={loss.item():.4f}")
    # Save only the encoder; the decoder is throwaway.
    torch.save({"encoder": model.encoder.state_dict(), "config": cfg}, cfg["out_checkpoint"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("mae_config.yaml"))
    pretrain(p.parse_args().config)
```

### 2.4 Config

```yaml
# mae_config.yaml
device: cuda
dataset: data/pallet_unlabeled          # unlabeled flat directory
encoder: vit_small_patch16_224          # or vit_base_patch16_224 if budget allows
input_size: 224
mask_ratio: 0.75
decoder_dim: 256
decoder_depth: 4
batch_size: 256
num_workers: 8
lr: 1.5e-4
weight_decay: 0.05
epochs: 200                             # scale to ~image views target; see §2.2
warmup_steps: 2000
out_checkpoint: artifacts/mae_vits16_pallet.pt
```

### 2.5 Downstream fine-tune

```python
# mae_finetune.py — supervised fine-tune using the MAE-pretrained encoder.
# Use the same linear/light-head pattern as exercise-03 for a fair comparison,
# then run again with a full fine-tune for the deployment artifact.
import torch, torch.nn as nn, timm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ckpt = torch.load("artifacts/mae_vits16_pallet.pt", map_location="cpu")
encoder = timm.create_model(ckpt["config"]["encoder"], pretrained=False, num_classes=12)
missing, unexpected = encoder.load_state_dict(ckpt["encoder"], strict=False)
assert len(unexpected) == 0, unexpected        # no stale keys
# Linear probe first for the baseline row, then full fine-tune for deployment.
```

Follow the same preprocessing + eval harness as
[exercise-02](../exercise-02-timm-and-torchvision-backbone-sweep/SOLUTION.md)
and report mean, slice, and variance across ≥3 seeds.

### 2.6 What a passing report looks like (schema)

```markdown
# MAE Pretraining on Pallet Corpus — Report

## Decision
Pretrained ViT-S/16 with MAE on 220k unlabeled dockyard frames, 200 epochs,
mask ratio 0.75. Encoder-only checkpoint saved.

## Downstream comparison (12-way pallet subtype, same splits as exercise-02)
| Init | Top-1 (val) | Night/rain slice | Rare-class slice |
|---|---|---|---|
| random init             | 0.74 | 0.52 | 0.38 |
| ImageNet-sup ViT-S/16   | 0.88 | 0.79 | 0.66 |
| DINOv2 ViT-S/14 frozen  | 0.92 | 0.85 | 0.74 |
| MAE pretrained (ours)   | 0.90 | 0.87 | 0.78 |

## Interpretation
MAE wins on rare-class slice because LVD-142M (DINOv2 pretraining corpus)
underrepresents dockyard pallet geometries at close range. On the
night/rain slice MAE and DINOv2 are within noise. If the rare-class
slice drives the ship threshold, MAE wins. If the mean drives the ship
threshold, DINOv2 wins and MAE does not justify its compute.

## Decision
Ship MAE-pretrained encoder because rare-class slice is the pager-paging
slice and the gap is >3% beyond seed noise.

## Compute cost
~96 A100-hours for pretraining (one-shot, reusable) vs. 2 A100-hours for
frozen DINOv2 linear probe. Payoff only holds if the encoder is reused by
≥2 downstream tasks over the next 6 months.
```

Numbers are illustrative — the candidate must produce real numbers.

---

## 3. Validation steps

A pretraining run passes review when all of these hold:

1. **Decision to pretrain is written down before the run.** The report
   names which of the three §2.1 conditions hold and which do not. A run
   that started "because MAE is cool" fails validation.
2. **Hyperparameters are grounded in He et al. (2022) or justified with a
   cited deviation.** Paper defaults are the baseline; deviations list a
   reason.
3. **Mask ratio and reconstruction target match the paper.** Mask ratio
   0.75 by default; targets are normalised pixel patches (per-patch mean /
   var normalisation).
4. **Only the encoder is saved and reused.** The decoder is discarded. A
   checkpoint that ships the decoder is a sign the author did not read the
   recipe.
5. **Downstream fine-tune uses the same task harness as exercise-02 / 03**,
   so the three initialisations (random, ImageNet-supervised, DINOv2
   frozen) can be compared row-for-row against MAE.
6. **Per-slice metrics and seed variance** are reported. One-seed
   pretraining comparisons are especially unreliable because small
   pretraining corpora have high variance.
7. **Compute cost is reported alongside accuracy.** A 1% accuracy gain
   that cost 100× DINOv2's compute is a loss for most orgs.
8. **Supply-chain surface acknowledged.** The unlabeled corpus is a
   training input and therefore an OWASP ML Top 10 / MITRE ATLAS
   data-poisoning surface. Report must name the provenance and the
   acceptance controls on the corpus.

---

## 4. Rubric

Scored out of 20. 14+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Decision discipline** — pretrain/no-pretrain call made before run with §2.1 criteria | missing | one criterion | all three | all three + rollback trigger if downstream gap is below threshold |
| **Recipe fidelity** — paper defaults respected, deviations justified | multiple silent deviations | one silent deviation | faithful | faithful + explicit sweep of mask ratio |
| **Correct implementation of mask + loss** — random masking per sample, loss on masked patches only, per-patch normalised target | multiple bugs | one bug | correct | correct + unit test that mask ratio matches target |
| **Downstream comparison** — random vs. ImageNet-sup vs. DINOv2 vs. MAE on same splits | missing | 2 of 4 | 3 of 4 | all 4 + ≥3 seeds each |
| **Per-slice reporting** — worst-slice drives the decision | overall only | 1 slice | ≥2 slices | ≥2 slices + ship threshold declared before run |
| **Compute cost reported** — pretraining hours, downstream hours, reuse-plan payoff | missing | pretraining only | both | both + reuse plan with named downstream tasks |
| **Data governance** — corpus provenance, PII controls, poisoning surface | missing | mentioned | documented | documented + mapped to OWASP ML Top 10 / MITRE ATLAS and NIST AI RMF Map |

---

## 5. Common mistakes

1. **Pretraining on tiny corpora.** Below ~10k images the decoder overfits
   and the encoder barely moves. Spend the compute on DINOv2 features and
   data acquisition instead.
2. **Running MAE at ImageNet scale on your laptop.** 800–1600 epochs on
   ImageNet is a published cost; on a small corpus, scale **image views**
   (dataset × epochs) rather than epochs blindly. Otherwise you train for
   10× longer than you need or 10× too short.
3. **Mask ratio too low.** Below ~0.5, reconstruction is nearly trivial
   and the encoder does not learn useful representations. Stay near 0.75.
4. **Loss on all patches instead of masked-only.** Including kept patches
   in the loss leaks the identity pathway; the encoder learns a weaker
   representation. Re-read §4.1 of He et al. (2022).
5. **Pixel target without per-patch norm.** Omitting per-patch
   mean/variance normalisation lets the model trivially fit low-frequency
   intensity structure and skips the hard, interesting signal.
6. **Saving the decoder as if it were the asset.** The encoder is the
   asset. Save encoder weights only; drop the decoder.
7. **Comparing MAE fine-tune against ImageNet-supervised linear probe.**
   Compare like-to-like: linear vs. linear, full-tune vs. full-tune.
   Mixing regimes inflates the MAE advantage.
8. **Skipping DINOv2 as a baseline.** For most natural-image domains,
   frozen DINOv2 is the cheaper and more faithful baseline. If MAE does
   not beat it on the deciding slice, the pretraining run was wasted.
9. **Ignoring the data supply chain.** The unlabeled corpus is a training
   input. If an attacker can plant frames into the corpus, they can
   backdoor the encoder. MITRE ATLAS calls this out explicitly.

---

## 6. References

- He, K., Chen, X., Xie, S., Li, Y., Dollár, P., Girshick, R. *Masked
  Autoencoders Are Scalable Vision Learners.* CVPR 2022
  (arXiv:2111.06377). Primary recipe reference — mask ratio, decoder
  size, per-patch normalisation, schedule. Official code:
  <https://github.com/facebookresearch/mae>.
- Dosovitskiy, A., et al. *An Image is Worth 16x16 Words.* ICLR 2021
  (arXiv:2010.11929). The ViT encoder used inside MAE.
- Oquab, M., et al. *DINOv2.* 2023 (arXiv:2304.07193). The baseline this
  exercise competes against — see
  [exercise-03](../exercise-03-dinov2-feature-extractor-fine-tune/SOLUTION.md).
- `timm` — PyTorch Image Models —
  <https://github.com/huggingface/pytorch-image-models>. The script uses
  `timm.create_model` for the ViT encoder.
- NIST, *AI Risk Management Framework (AI RMF 1.0)*, NIST AI 100-1, 2023 —
  <https://www.nist.gov/itl/ai-risk-management-framework>. Data-governance
  controls on the unlabeled corpus map to the Map and Manage functions.
- OWASP, *Machine Learning Security Top 10* —
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  Data-poisoning and model-supply-chain categories apply directly to MAE
  pretraining.
- MITRE ATLAS — <https://atlas.mitre.org/>. Techniques for poisoning
  training data and backdoor injection apply to the unlabeled corpus.
