# draft-list

Kafka, training PRs only: one part of the inputs put back at a time, with a trainer that reads the numbers

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by methods 4395, training PRs, cut again 3076, by split {'train': 1692, 'val': 461, 'test': 923}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

These are the dataset's training PRs only, cut again in time order: the oldest 55% train, the next 15% choose the epoch and the threshold, and the rest are held out and scored. No validation or test PR of the dataset is read.

## The held-out PRs and the rule

A candidate is selected when its mean held-out roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Held-out ROC-AUC | Held-out PR-AUC | Gain over draft | Decision |
|---|---|---|---|---|---|---|
| author-timing-back | candidate | 10 | 0.796 ± 0.008 | 0.792 ± 0.008 | +0.006 | not selected |
| wording-back | candidate | 10 | 0.793 ± 0.010 | 0.790 ± 0.007 | +0.003 | not selected |
| repeats-back | candidate | 10 | 0.793 ± 0.011 | 0.794 ± 0.007 | +0.003 | not selected |
| code-only | candidate | 10 | 0.705 ± 0.016 | 0.683 ± 0.027 | -0.085 | not selected |
| draft | reference | 10 | 0.790 ± 0.009 | 0.789 ± 0.008 | | reference |

Selected: none.

### Changes, and what the seeds' average keeps of them

| Comparison | Change in ROC-AUC | 95% interval | Change with the seeds' scores averaged |
|---|---|---|---|
| author-timing-back - draft | +0.006 | -0.005 to +0.017 | +0.008 |
| wording-back - draft | +0.003 | -0.007 to +0.013 | +0.004 |
| repeats-back - draft | +0.003 | -0.007 to +0.013 | +0.004 |
| code-only - draft | -0.085 | -0.109 to -0.061 | -0.082 |

The interval counts which PRs are held out and the training seeds.

## Code-input check (held-out)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| author-timing-back | 42 | 0.10550 | 0.47799 | 275 of 923 |
| author-timing-back | 43 | 0.07315 | 0.40787 | 177 of 923 |
| author-timing-back | 44 | 0.08910 | 0.55860 | 125 of 923 |
| author-timing-back | 45 | 0.04903 | 0.32940 | 112 of 923 |
| author-timing-back | 46 | 0.05243 | 0.38137 | 89 of 923 |
| author-timing-back | 47 | 0.06430 | 0.31262 | 165 of 923 |
| author-timing-back | 48 | 0.01482 | 0.07359 | 54 of 923 |
| author-timing-back | 49 | 0.01033 | 0.09749 | 52 of 923 |
| author-timing-back | 50 | 0.07611 | 0.40041 | 228 of 923 |
| author-timing-back | 51 | 0.05073 | 0.16475 | 123 of 923 |
| wording-back | 42 | 0.07042 | 0.48811 | 132 of 923 |
| wording-back | 43 | 0.06452 | 0.31372 | 179 of 923 |
| wording-back | 44 | 0.03437 | 0.15405 | 100 of 923 |
| wording-back | 45 | 0.14083 | 0.73053 | 207 of 923 |
| wording-back | 46 | 0.05293 | 0.28762 | 154 of 923 |
| wording-back | 47 | 0.10305 | 0.54779 | 194 of 923 |
| wording-back | 48 | 0.09368 | 0.54519 | 156 of 923 |
| wording-back | 49 | 0.00277 | 0.02681 | 12 of 923 |
| wording-back | 50 | 0.05460 | 0.36422 | 142 of 923 |
| wording-back | 51 | 0.03384 | 0.21862 | 87 of 923 |
| repeats-back | 42 | 0.07441 | 0.53868 | 123 of 923 |
| repeats-back | 43 | 0.06635 | 0.36700 | 145 of 923 |
| repeats-back | 44 | 0.10351 | 0.59913 | 105 of 923 |
| repeats-back | 45 | 0.10699 | 0.57447 | 215 of 923 |
| repeats-back | 46 | 0.07482 | 0.52918 | 129 of 923 |
| repeats-back | 47 | 0.04722 | 0.26872 | 78 of 923 |
| repeats-back | 48 | 0.02798 | 0.29855 | 55 of 923 |
| repeats-back | 49 | 0.05561 | 0.35537 | 93 of 923 |
| repeats-back | 50 | 0.09398 | 0.59036 | 226 of 923 |
| repeats-back | 51 | 0.06210 | 0.35505 | 119 of 923 |
| code-only | 42 | 0.16426 | 0.58908 | 295 of 923 |
| code-only | 43 | 0.15848 | 0.39053 | 283 of 923 |
| code-only | 44 | 0.07031 | 0.18824 | 452 of 923 |
| code-only | 45 | 0.31599 | 0.66031 | 224 of 923 |
| code-only | 46 | 0.10164 | 0.48950 | 318 of 923 |
| code-only | 47 | 0.04958 | 0.28245 | 238 of 923 |
| code-only | 48 | 0.05207 | 0.36133 | 264 of 923 |
| code-only | 49 | 0.23685 | 0.61168 | 452 of 923 |
| code-only | 50 | 0.27829 | 0.64592 | 255 of 923 |
| code-only | 51 | 0.21534 | 0.62209 | 259 of 923 |

