# draft-fix

Kafka, training PRs only: the draft on M4 with a trainer that reads the numbers

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by methods 4395, training PRs, cut again 3076, by split {'train': 1692, 'val': 461, 'test': 923}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

These are the dataset's training PRs only, cut again in time order: the oldest 55% train, the next 15% choose the epoch and the threshold, and the rest are held out and scored. No validation or test PR of the dataset is read.

## The held-out PRs and the rule

A candidate is selected when its mean held-out roc_auc beats every reference by at least 0.0.

| Cell | Role | Seeds | Held-out ROC-AUC | Held-out PR-AUC | Gain over lr-draft | Gain over draft-before | Decision |
|---|---|---|---|---|---|---|---|
| lr-draft | reference | 1 | 0.791 | 0.775 | | | reference |
| draft | candidate | 10 | 0.790 ± 0.009 | 0.789 ± 0.008 | -0.001 | +0.079 | not selected |
| log-only | candidate | 5 | 0.720 ± 0.007 | 0.687 ± 0.014 | -0.071 | +0.009 | not selected |
| path-only | candidate | 5 | 0.782 ± 0.009 | 0.785 ± 0.011 | -0.009 | +0.071 | not selected |
| draft-before | reference | 10 | 0.711 ± 0.013 | 0.683 ± 0.022 | | | reference |

Selected: none.

### Changes, and what the seeds' average keeps of them

| Comparison | Change in ROC-AUC | 95% interval | Change with the seeds' scores averaged |
|---|---|---|---|
| draft - lr-draft | -0.001 | -0.022 to +0.020 | +0.010 |
| draft - draft-before | +0.079 | +0.057 to +0.100 | +0.072 |
| log-only - lr-draft | -0.071 | -0.104 to -0.039 | -0.058 |
| log-only - draft-before | +0.009 | -0.005 to +0.023 | +0.003 |
| path-only - lr-draft | -0.009 | -0.034 to +0.017 | -0.000 |
| path-only - draft-before | +0.071 | +0.049 to +0.093 | +0.061 |

The interval counts which PRs are held out and the training seeds.

## Code-input check (held-out)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| draft | 42 | 0.05364 | 0.35533 | 137 of 923 |
| draft | 43 | 0.06035 | 0.37226 | 139 of 923 |
| draft | 44 | 0.06134 | 0.34029 | 155 of 923 |
| draft | 45 | 0.11054 | 0.54930 | 215 of 923 |
| draft | 46 | 0.07371 | 0.46355 | 133 of 923 |
| draft | 47 | 0.07651 | 0.46889 | 124 of 923 |
| draft | 48 | 0.09197 | 0.54589 | 144 of 923 |
| draft | 49 | 0.00293 | 0.03349 | 14 of 923 |
| draft | 50 | 0.05824 | 0.33098 | 147 of 923 |
| draft | 51 | 0.07059 | 0.48730 | 104 of 923 |
| log-only | 42 | 0.15139 | 0.62933 | 294 of 923 |
| log-only | 43 | 0.12452 | 0.45537 | 332 of 923 |
| log-only | 44 | 0.12927 | 0.52646 | 455 of 923 |
| log-only | 45 | 0.17878 | 0.75248 | 306 of 923 |
| log-only | 46 | 0.09909 | 0.46323 | 289 of 923 |
| path-only | 42 | 0.07090 | 0.54027 | 163 of 923 |
| path-only | 43 | 0.11023 | 0.56405 | 116 of 923 |
| path-only | 44 | 0.05967 | 0.35514 | 152 of 923 |
| path-only | 45 | 0.09306 | 0.48786 | 225 of 923 |
| path-only | 46 | 0.08417 | 0.47430 | 126 of 923 |

