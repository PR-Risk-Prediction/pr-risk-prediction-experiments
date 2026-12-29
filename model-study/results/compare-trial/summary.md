# compare-trial

Kafka, older training PRs only: how M4 should learn from real fixes, and how much they should count

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by methods 4395, training PRs, cut again 2153, by split {'train': 1184, 'val': 323, 'test': 646}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

These are the dataset's training PRs only, cut again in time order: the oldest 38% train, the next 10% choose the epoch and the threshold, and the rest are held out and scored. No validation or test PR of the dataset is read.

## The held-out PRs and the rule

A candidate is selected when its mean held-out roc_auc beats every reference by at least -0.02.

| Cell | Role | Seeds | Held-out ROC-AUC | Held-out PR-AUC | Gain over labels-only | Decision |
|---|---|---|---|---|---|---|
| labels-only | reference | 5 | 0.728 ± 0.011 | 0.783 ± 0.009 | | reference |
| weight-0.3 | candidate | 5 | 0.710 ± 0.017 | 0.763 ± 0.016 | -0.017 | selected |
| weight-1 | candidate | 5 | 0.656 ± 0.034 | 0.701 ± 0.048 | -0.072 | not selected |
| weight-3 | candidate | 5 | 0.580 ± 0.036 | 0.613 ± 0.024 | -0.148 | not selected |
| after-30 | candidate | 5 | 0.710 ± 0.003 | 0.752 ± 0.004 | -0.018 | passes |
| after-10 | candidate | 5 | 0.706 ± 0.002 | 0.748 ± 0.006 | -0.021 | not selected |
| after-3 | candidate | 5 | 0.700 ± 0.005 | 0.743 ± 0.008 | -0.027 | not selected |

Selected: weight-0.3.

### Changes, and what the seeds' average keeps of them

| Comparison | Change in ROC-AUC | 95% interval | Change with the seeds' scores averaged |
|---|---|---|---|
| weight-0.3 - labels-only | -0.017 | -0.047 to +0.012 | -0.006 |
| weight-1 - labels-only | -0.072 | -0.120 to -0.024 | -0.064 |
| weight-3 - labels-only | -0.148 | -0.202 to -0.094 | -0.115 |
| after-30 - labels-only | -0.018 | -0.035 to +0.000 | -0.015 |
| after-10 - labels-only | -0.021 | -0.041 to -0.002 | -0.018 |
| after-3 - labels-only | -0.027 | -0.049 to -0.006 | -0.022 |

The interval counts which PRs are held out and the training seeds.

## Code-input check (held-out)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| labels-only | 42 | 0.03897 | 0.34409 | 22 of 646 |
| labels-only | 43 | 0.15802 | 0.52979 | 171 of 646 |
| labels-only | 44 | 0.04786 | 0.32401 | 76 of 646 |
| labels-only | 45 | 0.09665 | 0.52448 | 80 of 646 |
| labels-only | 46 | 0.13878 | 0.72740 | 209 of 646 |
| weight-0.3 | 42 | 0.00402 | 0.03254 | 9 of 646 |
| weight-0.3 | 43 | 0.18351 | 0.42005 | 275 of 646 |
| weight-0.3 | 44 | 0.04522 | 0.11534 | 83 of 646 |
| weight-0.3 | 45 | 0.05760 | 0.20874 | 160 of 646 |
| weight-0.3 | 46 | 0.00832 | 0.06158 | 11 of 646 |
| weight-1 | 42 | 0.01144 | 0.02545 | 32 of 646 |
| weight-1 | 43 | 0.01130 | 0.03204 | 51 of 646 |
| weight-1 | 44 | 0.11843 | 0.39634 | 383 of 646 |
| weight-1 | 45 | 0.11863 | 0.38311 | 300 of 646 |
| weight-1 | 46 | 0.06286 | 0.41036 | 207 of 646 |
| weight-3 | 42 | 0.10328 | 0.26377 | 174 of 646 |
| weight-3 | 43 | 0.27895 | 0.64808 | 83 of 646 |
| weight-3 | 44 | 0.23328 | 0.76643 | 102 of 646 |
| weight-3 | 45 | 0.01115 | 0.03245 | 93 of 646 |
| weight-3 | 46 | 0.13133 | 0.47347 | 103 of 646 |
| after-30 | 42 | 0.05731 | 0.42163 | 113 of 646 |
| after-30 | 43 | 0.15771 | 0.61748 | 193 of 646 |
| after-30 | 44 | 0.06129 | 0.45621 | 96 of 646 |
| after-30 | 45 | 0.10731 | 0.67989 | 138 of 646 |
| after-30 | 46 | 0.14834 | 0.73682 | 204 of 646 |
| after-10 | 42 | 0.06180 | 0.37023 | 122 of 646 |
| after-10 | 43 | 0.15912 | 0.56960 | 191 of 646 |
| after-10 | 44 | 0.06474 | 0.38445 | 108 of 646 |
| after-10 | 45 | 0.11009 | 0.63862 | 131 of 646 |
| after-10 | 46 | 0.15072 | 0.73150 | 211 of 646 |
| after-3 | 42 | 0.06869 | 0.49997 | 137 of 646 |
| after-3 | 43 | 0.16213 | 0.53867 | 146 of 646 |
| after-3 | 44 | 0.07066 | 0.46352 | 115 of 646 |
| after-3 | 45 | 0.11395 | 0.62373 | 137 of 646 |
| after-3 | 46 | 0.15326 | 0.73038 | 191 of 646 |

