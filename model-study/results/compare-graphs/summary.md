# compare-graphs

Kafka, older training PRs only: G1, the PDG with 2 layers, on the cut of compare-trial

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by pdg 4395, training PRs, cut again 2153, by split {'train': 1184, 'val': 323, 'test': 646}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

These are the dataset's training PRs only, cut again in time order: the oldest 38% train, the next 10% choose the epoch and the threshold, and the rest are held out and scored. No validation or test PR of the dataset is read.

## The held-out PRs and the rule

A candidate is selected when its mean held-out roc_auc beats every reference by at least -0.02.

| Cell | Role | Seeds | Held-out ROC-AUC | Held-out PR-AUC | Decision |
|---|---|---|---|---|---|
| labels-only | reference | 5 | 0.718 ± 0.011 | 0.773 ± 0.011 | reference |

Selected: none.

### Changes, and what the seeds' average keeps of them

| Comparison | Change in ROC-AUC | 95% interval | Change with the seeds' scores averaged |
|---|---|---|---|

The interval counts which PRs are held out and the training seeds.

## Code-input check (held-out)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| labels-only | 42 | 0.18084 | 0.78971 | 193 of 646 |
| labels-only | 43 | 0.12421 | 0.35111 | 167 of 646 |
| labels-only | 44 | 0.04350 | 0.10267 | 109 of 646 |
| labels-only | 45 | 0.17295 | 0.38907 | 315 of 646 |
| labels-only | 46 | 0.00730 | 0.04251 | 38 of 646 |

