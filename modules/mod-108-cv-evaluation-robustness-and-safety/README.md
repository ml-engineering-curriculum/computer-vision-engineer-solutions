# mod-108-cv-evaluation-robustness-and-safety: CV Evaluation, Robustness, and Safety — Solutions

Reference implementations and per-exercise walkthroughs for the
evaluation, robustness, and safety module.

The exercises in this module form a connected arc:

1. `exercise-01-cv-eval-plan-mAP-hota-fid-mmmu` — authors the
   evaluation plan that names the metrics, thresholds, and gates the
   rest of the module reports against.
2. `exercise-02-imagenet-c-corruption-robustness-sweep` — implements
   the corruption-robustness leg of the plan.
3. `exercise-03-robustbench-and-foolbox-adversarial-eval` — implements
   the adversarial-robustness leg.
4. `exercise-04-wilds-distribution-shift-walkthrough` — implements the
   distribution-shift leg.
5. `exercise-05-nist-frvt-demographic-audit-drill` — authors the
   demographic-audit leg against the NIST FRVT reporting conventions.
6. `exercise-06-cv-model-card-and-dataset-card-template` — binds the
   results into a model-card and dataset-card release package.

All exercises are explicitly mapped to the OWASP Machine Learning
Security Top 10, MITRE ATLAS, and the NIST AI Risk Management
Framework; the mapping lives in each exercise's governance section.

Run `aicg audit --repo <this-repo>` to see which exercises still need
solutions; `aicg org daily` plans and queues work items.
