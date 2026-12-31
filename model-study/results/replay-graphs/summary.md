# replay-graphs

Kafka, training PRs only: G1, the PDG with 2 layers, on the cut of M4's replay

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by pdg 4395, training PRs, cut again 3076, by split {'train': 1692, 'val': 461, 'test': 923}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

These are the dataset's training PRs only, cut again in time order: the oldest 55% train, the next 15% choose the epoch and the threshold, and the rest are held out and scored. No validation or test PR of the dataset is read.

## The held-out PRs and the rule

A candidate is selected when its mean held-out roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Held-out ROC-AUC | Held-out PR-AUC | Gain over m4 | Decision |
|---|---|---|---|---|---|---|
| pdg-per_type-2 | candidate | 10 | 0.783 ± 0.014 | 0.777 ± 0.021 | -0.007 | not selected |
| m4 | reference | 10 | 0.790 ± 0.009 | 0.789 ± 0.008 | | reference |

Selected: none.

### Changes, and what the seeds' average keeps of them

| Comparison | Change in ROC-AUC | 95% interval | Change with the seeds' scores averaged |
|---|---|---|---|
| pdg-per_type-2 - m4 | -0.007 | -0.020 to +0.007 | -0.003 |

The interval counts which PRs are held out and the training seeds.

## Code-input check (held-out)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| pdg-per_type-2 | 42 | 0.07554 | 0.47260 | 213 of 923 |
| pdg-per_type-2 | 43 | 0.08209 | 0.19411 | 215 of 923 |
| pdg-per_type-2 | 44 | 0.05350 | 0.34895 | 138 of 923 |
| pdg-per_type-2 | 45 | 0.15091 | 0.43717 | 356 of 923 |
| pdg-per_type-2 | 46 | 0.06436 | 0.33078 | 162 of 923 |
| pdg-per_type-2 | 47 | 0.05318 | 0.29944 | 96 of 923 |
| pdg-per_type-2 | 48 | 0.22774 | 0.69129 | 502 of 923 |
| pdg-per_type-2 | 49 | 0.10486 | 0.45031 | 117 of 923 |
| pdg-per_type-2 | 50 | 0.07825 | 0.39230 | 221 of 923 |
| pdg-per_type-2 | 51 | 0.07724 | 0.34276 | 177 of 923 |

