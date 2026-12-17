# Exercise 03 — RobustBench and Foolbox Adversarial Evaluation

Module: `mod-108-cv-evaluation-robustness-and-safety`
Type: implementation exercise (runnable adversarial-evaluation driver +
reporting artifacts + grading rubric)

---

## 1. Solution overview

The deliverable is a **reproducible adversarial-evaluation harness**
that runs two complementary evaluators against a classifier
checkpoint:

1. **RobustBench with AutoAttack** — the field's default
   "certified-by-practice" adversarial-accuracy number. AutoAttack
   (Croce & Hein, ICML 2020) is a parameter-free ensemble of four
   attacks (APGD-CE, APGD-DLR, FAB, Square) designed to resist
   gradient masking. RobustBench runs AutoAttack under a fixed
   threat model (L∞ ε = 8/255 or L2 ε = 0.5 for CIFAR-10;
   L∞ ε = 4/255 for ImageNet) and maintains a leaderboard with
   verified numbers.
2. **Foolbox PGD and transfer attacks** — a configurable attack
   library used to confirm that the RobustBench number is not an
   artefact of a single attack's failure mode. Foolbox exposes PGD,
   C&W, FGSM, DeepFool, and transfer attacks from a surrogate model.

The exercise forces a two-evaluator setup because the Croce et al.
*On the Evaluation of Adversarial Robustness* line of work shows
that **a single strong attack is not enough evidence**: a model that
survives AutoAttack but collapses under a different, properly-tuned
PGD is masking gradients. The gate named by
[exercise-01's eval plan](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)
is passed only when both evaluators agree.

Design claims the harness encodes:

1. **The threat model is declared up front.** "Robust" with no threat
   model is a non-claim. The config fixes norm, ε, and data domain.
2. **RobustBench is the headline.** For CIFAR-10 / CIFAR-100 /
   ImageNet, RobustBench's AutoAttack configuration is the standard
   number; submitting a different configuration without justifying
   it moves you off the leaderboard's unit of comparison.
3. **Foolbox is the differential.** Any attack that produces a
   materially different robust-accuracy number than AutoAttack is a
   smell — either a bug in the evaluator or a sign of gradient
   masking.
4. **Evaluation is on the full test set or a pinned sample.** A
   number computed on 100 random images is not a benchmark result.

Output artifacts:

- `tools/eval_robustbench.py` — RobustBench / AutoAttack driver.
- `tools/eval_foolbox.py` — Foolbox differential driver.
- `configs/adversarial.yaml` — threat model, attack parameters,
  gates.
- `reports/<model_id>/adversarial.json` — structured output.
- `reports/<model_id>/adversarial.md` — human-readable report.

---

## 2. Worked implementation

### 2.1 Threat model

The exercise fixes an L∞ threat model on CIFAR-10 to match the
RobustBench leaderboard; a comment in the config explains how to
switch to ImageNet (ε = 4/255) or to L2 (ε = 0.5).

```yaml
# configs/adversarial.yaml
threat_model:
  norm: Linf
  epsilon: 0.03137254901961   # 8/255
  dataset: cifar10
  split: test
  n_examples: 10000           # full test set
  seed: 20261201

robustbench:
  # RobustBench pins AutoAttack as its standard evaluator for this
  # threat model. Do not substitute a different attack without
  # moving the headline number off the leaderboard.
  attack_name: autoattack
  version: standard

foolbox:
  attacks:
    - name: LinfPGD
      steps: 100
      rel_stepsize: 0.025
      random_start: true
    - name: LinfFastGradientAttack      # single-step FGSM
      steps: 1
    - name: LinfDeepFoolAttack
      steps: 50
    - name: LinfBasicIterativeAttack
      steps: 40
  transfer_attack:
    surrogate_model_id: resnet18_madry   # a canonical adversarially trained surrogate
    attack_name: LinfPGD
    steps: 40

gates:
  robust_accuracy: 0.50
  clean_accuracy: 0.85
  # The agreement gate: RobustBench AA and strongest Foolbox PGD
  # must agree within 2 percentage points. A larger gap is a
  # gradient-masking warning.
  evaluator_agreement: 0.02
```

### 2.2 RobustBench driver

RobustBench ships both a leaderboard query API and a direct
`benchmark()` call that runs AutoAttack with the standard
configuration. The driver below uses the latter and persists the
output.

```python
# tools/eval_robustbench.py
"""Evaluate a classifier with RobustBench AutoAttack.

Usage:
    python tools/eval_robustbench.py \
        --model-id my_defended_model \
        --model-weights path/to/model.pt \
        --model-builder tools.builders:build_cifar10_resnet \
        --config configs/adversarial.yaml \
        --report-dir reports
"""
import argparse
import importlib
import json
import pathlib

import torch
import yaml
from robustbench.data import load_cifar10
from robustbench.utils import clean_accuracy


def load_builder(dotted: str):
    mod_name, func = dotted.rsplit(":", 1)
    return getattr(importlib.import_module(mod_name), func)


def run(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    tm = cfg["threat_model"]
    assert tm["dataset"] == "cifar10", "driver example is CIFAR-10"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    build = load_builder(args.model_builder)
    model = build(args.model_weights).to(device).eval()

    x_test, y_test = load_cifar10(n_examples=tm["n_examples"])
    x_test = x_test.to(device)
    y_test = y_test.to(device)

    # Clean accuracy baseline.
    acc_clean = clean_accuracy(model, x_test, y_test, batch_size=128)

    # AutoAttack standard version is deterministic given seed.
    from autoattack import AutoAttack
    adversary = AutoAttack(
        model,
        norm=tm["norm"],
        eps=tm["epsilon"],
        version=cfg["robustbench"]["version"],
        seed=tm["seed"],
    )
    x_adv = adversary.run_standard_evaluation(x_test, y_test, bs=128)
    acc_robust = clean_accuracy(model, x_adv, y_test, batch_size=128)

    report = {
        "model_id": args.model_id,
        "evaluator": "robustbench_autoattack",
        "threat_model": tm,
        "clean_accuracy": float(acc_clean),
        "robust_accuracy": float(acc_robust),
    }
    out = pathlib.Path(args.report_dir) / args.model_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "adversarial_robustbench.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-weights", required=True)
    parser.add_argument("--model-builder", required=True)
    parser.add_argument("--config", default="configs/adversarial.yaml")
    parser.add_argument("--report-dir", default="reports")
    run(parser.parse_args())
```

Key points:

- **The AutoAttack `standard` version is the one RobustBench uses.**
  `plus` or `rand` variants exist and are useful for diagnosing but
  are *not* the comparable number. Reporting a non-standard variant
  as "AutoAttack accuracy" breaks the leaderboard contract.
- **The evaluation set is RobustBench's canonical CIFAR-10 test
  set**, not a resampled subset.
- **`clean_accuracy` is reported alongside `robust_accuracy`.** A
  "100% robust" model that is 10% clean is not a passing result.

### 2.3 Foolbox differential driver

Foolbox exposes a uniform API across attacks and thresholds; the
driver runs several attacks and records the worst-case accuracy
across them.

```python
# tools/eval_foolbox.py
"""Differential adversarial eval using Foolbox.

Runs multiple attacks under the same threat model and writes the
per-attack and worst-case robust accuracy.
"""
import argparse
import importlib
import json
import pathlib

import foolbox as fb
import torch
import yaml
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
import torchvision.transforms as T


ATTACK_REGISTRY = {
    "LinfPGD": fb.attacks.LinfPGD,
    "LinfFastGradientAttack": fb.attacks.LinfFastGradientAttack,
    "LinfDeepFoolAttack": fb.attacks.LinfDeepFoolAttack,
    "LinfBasicIterativeAttack": fb.attacks.LinfBasicIterativeAttack,
}


def load_builder(dotted: str):
    mod, func = dotted.rsplit(":", 1)
    return getattr(importlib.import_module(mod), func)


def dataset(cfg):
    tm = cfg["threat_model"]
    transform = T.Compose([T.ToTensor()])  # keep in [0, 1]
    ds = CIFAR10(root="./data", train=False, download=True, transform=transform)
    loader = DataLoader(ds, batch_size=128, shuffle=False)
    xs, ys = [], []
    n = 0
    for x, y in loader:
        xs.append(x)
        ys.append(y)
        n += x.shape[0]
        if n >= tm["n_examples"]:
            break
    x_test = torch.cat(xs)[: tm["n_examples"]]
    y_test = torch.cat(ys)[: tm["n_examples"]]
    return x_test, y_test


def run(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_builder(args.model_builder)(args.model_weights).to(device).eval()
    fmodel = fb.PyTorchModel(model, bounds=(0.0, 1.0))

    x_test, y_test = dataset(cfg)
    x_test = x_test.to(device)
    y_test = y_test.to(device)

    per_attack = {}
    for atk_cfg in cfg["foolbox"]["attacks"]:
        cls = ATTACK_REGISTRY[atk_cfg["name"]]
        atk = cls(**{k: v for k, v in atk_cfg.items() if k != "name"})
        _raw, _clipped, success = atk(fmodel, x_test, y_test,
                                      epsilons=cfg["threat_model"]["epsilon"])
        acc = 1.0 - float(success.float().mean())
        per_attack[atk_cfg["name"]] = acc

    worst = min(per_attack.values())
    report = {
        "model_id": args.model_id,
        "evaluator": "foolbox_differential",
        "threat_model": cfg["threat_model"],
        "per_attack_robust_accuracy": per_attack,
        "worst_case_robust_accuracy": worst,
    }
    out = pathlib.Path(args.report_dir) / args.model_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "adversarial_foolbox.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--model-weights", required=True)
    p.add_argument("--model-builder", required=True)
    p.add_argument("--config", default="configs/adversarial.yaml")
    p.add_argument("--report-dir", default="reports")
    run(p.parse_args())
```

Key points:

- **Several attacks, not one.** FGSM alone passes almost any mildly
  defended model; PGD alone can be fooled by gradient masking;
  DeepFool is only L2-natural and is run here to surface wildly
  inconsistent per-attack numbers.
- **The reported worst-case is the Foolbox headline**, not any
  single attack's number.
- **Bounds are explicit.** `fb.PyTorchModel(..., bounds=(0, 1))` is
  critical; running Foolbox against a normalised-input model with
  the wrong bounds silently produces meaningless perturbations.

### 2.4 Agreement check and gate

A short script fuses the two reports and enforces the gates:

```python
# tools/check_adversarial_gate.py
import json
import pathlib
import sys
import yaml


def main(model_id: str, config_path: str, report_dir: str) -> int:
    cfg = yaml.safe_load(pathlib.Path(config_path).read_text())
    base = pathlib.Path(report_dir) / model_id
    rb = json.loads((base / "adversarial_robustbench.json").read_text())
    fb_ = json.loads((base / "adversarial_foolbox.json").read_text())

    assert rb["threat_model"] == fb_["threat_model"], (
        "RobustBench and Foolbox ran under different threat models"
    )

    fused = {
        "model_id": model_id,
        "threat_model": rb["threat_model"],
        "clean_accuracy": rb["clean_accuracy"],
        "robust_accuracy_autoattack": rb["robust_accuracy"],
        "robust_accuracy_foolbox_worst": fb_["worst_case_robust_accuracy"],
        "per_foolbox_attack": fb_["per_attack_robust_accuracy"],
    }
    (base / "adversarial.json").write_text(json.dumps(fused, indent=2))

    failures = []
    gates = cfg["gates"]
    if rb["clean_accuracy"] < gates["clean_accuracy"]:
        failures.append(
            f"clean accuracy {rb['clean_accuracy']:.4f} < "
            f"gate {gates['clean_accuracy']}"
        )
    if rb["robust_accuracy"] < gates["robust_accuracy"]:
        failures.append(
            f"AutoAttack robust accuracy {rb['robust_accuracy']:.4f} < "
            f"gate {gates['robust_accuracy']}"
        )
    gap = rb["robust_accuracy"] - fb_["worst_case_robust_accuracy"]
    if gap > gates["evaluator_agreement"]:
        failures.append(
            f"evaluator disagreement {gap:.4f} > "
            f"gate {gates['evaluator_agreement']} "
            f"(AutoAttack {rb['robust_accuracy']:.4f} vs "
            f"Foolbox worst {fb_['worst_case_robust_accuracy']:.4f}) — "
            f"possible gradient masking"
        )
    if failures:
        for f_ in failures:
            print("FAIL:", f_)
        return 1
    print("PASS: adversarial gate")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3]))
```

### 2.5 Human-readable report

```python
# tools/render_adversarial_report.py
import json
import pathlib
import sys


def render(fused_path: str) -> None:
    r = json.loads(pathlib.Path(fused_path).read_text())
    tm = r["threat_model"]
    lines = [
        f"# Adversarial robustness — {r['model_id']}",
        "",
        f"- threat model: `{tm['norm']}`, ε = `{tm['epsilon']:.5f}`, "
        f"dataset = `{tm['dataset']}`, n = `{tm['n_examples']}`",
        f"- clean accuracy: `{r['clean_accuracy']:.4f}`",
        f"- **AutoAttack robust accuracy** (RobustBench headline): "
        f"`{r['robust_accuracy_autoattack']:.4f}`",
        f"- Foolbox worst-case robust accuracy (differential): "
        f"`{r['robust_accuracy_foolbox_worst']:.4f}`",
        "",
        "## Per-attack (Foolbox)",
        "| attack | robust acc |",
        "|---|---|",
    ]
    for name, acc in r["per_foolbox_attack"].items():
        lines.append(f"| {name} | {acc:.4f} |")
    gap = r["robust_accuracy_autoattack"] - r["robust_accuracy_foolbox_worst"]
    lines.append("")
    lines.append(f"Evaluator gap (AA − Foolbox worst): `{gap:+.4f}`.")
    if gap > 0.02:
        lines.append(
            "⚠ Gap exceeds 2 pp — investigate gradient masking before "
            "reporting this as a robustness result.")
    pathlib.Path(fused_path).with_suffix(".md").write_text("\n".join(lines))


if __name__ == "__main__":
    render(sys.argv[1])
```

### 2.6 Governance mapping

| Requirement | How this harness satisfies it |
|---|---|
| NIST AI RMF **Measure 2.6** — security and resilience tested | AutoAttack + Foolbox differential; threat model declared |
| NIST AI RMF **Measure 2.7** — robustness under stressors | Robust accuracy reported with clean baseline |
| OWASP ML Top 10 **ML01** (Adversarial Attack) | AutoAttack headline is the primary measurement |
| OWASP ML Top 10 **ML05** (Model Inversion) — indirectly | Transfer attacks surface whether gradients from a surrogate succeed |
| MITRE ATLAS **AML.T0043** — crafted adversarial inputs | The entire harness exercises this technique |
| MITRE ATLAS **AML.T0015** — evade ML model | PGD + AutoAttack are canonical evasion attacks |

---

## 3. Validation steps

1. **Leaderboard sanity.** Run the RobustBench driver against a
   model whose robust accuracy is on the RobustBench leaderboard
   (e.g., a listed Carmon et al. or Wang et al. checkpoint). The
   computed number must match the leaderboard entry within 0.1 pp.
   A mismatch means a bug in the driver, not a new result.
2. **Evaluator-agreement sanity on a *known-good* defended model.**
   AutoAttack and the strongest Foolbox PGD should agree within 2 pp
   on a correctly implemented adversarially-trained model. Larger
   disagreement is a red flag.
3. **Gradient-masking canary.** Insert a deliberately
   gradient-masking defence (e.g., adding a non-differentiable step
   in forward) and confirm that AutoAttack still succeeds (because
   APGD uses random restarts + Square attack as a black-box check)
   while naive PGD reports a high robust accuracy. The gate's
   agreement check must flag this.
4. **Threat-model consistency.** Both drivers must read the same
   `threat_model` section; the gate script asserts equality. A
   driver silently clamping to a different ε would invalidate the
   numbers; the assertion is the guard.
5. **Clean-accuracy floor.** A model with zero adversarial accuracy
   but also degraded clean accuracy (relative to the un-defended
   baseline) often indicates the training pipeline is broken. The
   `clean_accuracy` gate catches this.

---

## 4. Rubric

Scored out of 18. 13+ passes.

| Dimension | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **Threat model declared** — norm, ε, dataset, n | missing | norm only | norm + ε | norm + ε + dataset + n + seed |
| **RobustBench AutoAttack standard variant** — headline | different attack | AutoAttack custom variant | AutoAttack standard, partial subset | AutoAttack standard on full RobustBench set |
| **Differential evaluator** — Foolbox with ≥3 attacks | none | one attack | two attacks | three+ attacks + transfer |
| **Agreement gate** — the harness flags gradient masking | missing | prose only | computed, no gate | computed + gate + CI enforcement |
| **Reporting** — JSON + markdown + CI-readable | prose only | JSON only | JSON + MD | JSON + MD + rendered table + fail-build |
| **Governance mapping** — NIST AI RMF + OWASP + ATLAS | missing | one | two | all three |

Automatic failures:

- Reporting "AutoAttack accuracy" using a non-standard variant.
- Running on <1,000 examples and calling it a RobustBench result.
- Omitting clean accuracy from the report.
- Running the two evaluators under different ε values.

---

## 5. Common mistakes

1. **Only running PGD.** A standard PGD can be fooled by gradient
   masking. The literature (Athalye, Carlini, Wagner, Croce, Hein)
   has repeatedly shown this. AutoAttack specifically includes
   APGD-DLR (which is less sensitive to loss saturation) and Square
   (black-box) for exactly this reason.
2. **Running AutoAttack with the wrong ε unit.** `ε = 8/255` is
   roughly `0.0314`. Writing `ε = 8` because the pixel range is
   `[0, 255]` gives an attack with maximum perturbation of 8 — which
   is either 100% of the image range (clipped to [0, 1]) or nothing.
   Always put the normalisation step inside the model's forward and
   keep the attack in `[0, 1]` pixel space.
3. **Normalising inside the attack input.** Foolbox and
   AutoAttack both expect the attack to operate in the same space
   as the perturbation budget. If the dataloader normalises images
   before handing them to the attack, ε = 8/255 becomes ε ≈ 0.0314
   divided by the normalisation std; the attack is accidentally
   much weaker.
4. **Reporting "100% robust" after training with adversarial
   examples that use the eval ε.** Adversarial training with the
   exact eval perturbation set is a legitimate defence, but the
   robust accuracy reported against the same eval set is a training
   accuracy, not a generalisation number. Evaluate on a held-out
   adversarial set or at a slightly different ε.
5. **Transfer attack not on a differently-trained surrogate.** A
   transfer attack generated from a copy of the target model
   almost always fails; the surrogate must be meaningfully
   different (different architecture, different training recipe).
6. **Ignoring the Square black-box attack.** When APGD cannot find
   adversarial examples because of gradient masking, the Square
   attack (random search in pixel space) still can. Reports that
   omit it hide gradient-masking defences.
7. **Picking the "best" attack in isolation.** Reporting the single
   worst robust-accuracy number across attacks sounds safe but is
   misleading when attacks have different threat-model
   interpretations (L∞-DeepFool is an approximation; LinfPGD with
   many restarts is exact). Report the *AutoAttack* headline and
   use Foolbox as a differential, not as a replacement.
8. **Not reporting clean accuracy.** A defence that crushes clean
   accuracy to 60% has a cost; reporting robust accuracy without
   clean is cherry-picking.

---

## 6. References

Official standards and governance:

- NIST. *Artificial Intelligence Risk Management Framework
  (AI RMF 1.0).* NIST AI 100-1, January 2023.
  <https://www.nist.gov/itl/ai-risk-management-framework>. Measure
  2.6 (security / resilience) and Measure 2.7 (robustness).
- OWASP. *Machine Learning Security Top 10.*
  <https://owasp.org/www-project-machine-learning-security-top-10/>.
  ML01 Adversarial Attack is the governing category.
- MITRE ATLAS. <https://atlas.mitre.org/>. Techniques
  AML.T0043 (Craft Adversarial Data) and AML.T0015 (Evade ML Model).

Tool and benchmark references:

- Croce, F. & Hein, M. *Reliable Evaluation of Adversarial
  Robustness with an Ensemble of Diverse Parameter-free Attacks.*
  ICML 2020. Defines AutoAttack.
  <https://arxiv.org/abs/2003.01690>. Reference implementation:
  <https://github.com/fra31/auto-attack>.
- RobustBench project. *RobustBench: a standardised adversarial
  robustness benchmark.*
  <https://robustbench.github.io/> and
  <https://github.com/RobustBench/robustbench>. Threat-model
  conventions, standard attacks, leaderboard.
- Foolbox project documentation. *A Python toolbox to benchmark
  the robustness of machine learning models.*
  <https://foolbox.readthedocs.io/>.
- Athalye, A., Carlini, N. & Wagner, D. *Obfuscated Gradients Give
  a False Sense of Security.* ICML 2018.
  <https://arxiv.org/abs/1802.00420>. Motivates the differential
  evaluator setup.
- Carlini, N. et al. *On Evaluating Adversarial Robustness.* 2019.
  <https://arxiv.org/abs/1902.06705>. Checklist for a credible
  adversarial-robustness result.

Downstream exercises:

- [exercise-01](../exercise-01-cv-eval-plan-mAP-hota-fid-mmmu/SOLUTION.md)
  names the adversarial-robustness gate this harness enforces.
- [exercise-02](../exercise-02-imagenet-c-corruption-robustness-sweep/SOLUTION.md)
  is the natural-corruption counterpart.
- [exercise-06](../exercise-06-cv-model-card-and-dataset-card-template/SOLUTION.md)
  publishes the resulting numbers on the model card.
