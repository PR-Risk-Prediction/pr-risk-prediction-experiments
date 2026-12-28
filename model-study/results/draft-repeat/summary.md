# draft-repeat

Kafka, training PRs only: the draft with the author, the timing, or both put back

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by methods 4395, training PRs, cut again 3076, by split {'train': 1692, 'val': 461, 'test': 923}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

These are the dataset's training PRs only, cut again in time order: the oldest 55% train, the next 15% choose the epoch and the threshold, and the rest are held out and scored. No validation or test PR of the dataset is read.

## The held-out PRs and the rule

A candidate is selected when its mean held-out roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Held-out ROC-AUC | Held-out PR-AUC | Gain over draft | Decision |
|---|---|---|---|---|---|---|
| draft | reference | 10 | 0.711 ± 0.013 | 0.683 ± 0.022 | | reference |
| author-back | candidate | 10 | 0.713 ± 0.009 | 0.685 ± 0.017 | +0.002 | not selected |
| timing-back | candidate | 10 | 0.713 ± 0.010 | 0.686 ± 0.023 | +0.002 | not selected |
| author-timing-back | candidate | 10 | 0.742 ± 0.015 | 0.714 ± 0.025 | +0.031 | selected |

Selected: author-timing-back.

### Changes, and what the seeds' average keeps of them

| Comparison | Change in ROC-AUC | 95% interval | Change with the seeds' scores averaged |
|---|---|---|---|
| author-back - draft | +0.002 | -0.011 to +0.015 | +0.005 |
| timing-back - draft | +0.002 | -0.011 to +0.016 | +0.001 |
| author-timing-back - draft | +0.031 | +0.013 to +0.049 | +0.025 |

The interval counts which PRs are held out and the training seeds.

## Code-input check (held-out)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| draft | 42 | 0.21218 | 0.73532 | 316 of 923 |
| draft | 43 | 0.09058 | 0.33140 | 551 of 923 |
| draft | 44 | 0.07093 | 0.21422 | 512 of 923 |
| draft | 45 | 0.26578 | 0.95555 | 222 of 923 |
| draft | 46 | 0.16236 | 0.78741 | 316 of 923 |
| draft | 47 | 0.06479 | 0.32710 | 201 of 923 |
| draft | 48 | 0.01013 | 0.04920 | 513 of 923 |
| draft | 49 | 0.20360 | 0.86897 | 432 of 923 |
| draft | 50 | 0.26777 | 0.95425 | 270 of 923 |
| draft | 51 | 0.26887 | 0.97111 | 304 of 923 |
| author-back | 42 | 0.31453 | 0.98395 | 312 of 923 |
| author-back | 43 | 0.05904 | 0.31474 | 247 of 923 |
| author-back | 44 | 0.07926 | 0.30657 | 231 of 923 |
| author-back | 45 | 0.19845 | 0.94388 | 322 of 923 |
| author-back | 46 | 0.09826 | 0.32618 | 454 of 923 |
| author-back | 47 | 0.06777 | 0.30592 | 262 of 923 |
| author-back | 48 | 0.23535 | 0.91841 | 227 of 923 |
| author-back | 49 | 0.11115 | 0.46679 | 395 of 923 |
| author-back | 50 | 0.11018 | 0.30420 | 639 of 923 |
| author-back | 51 | 0.18827 | 0.76924 | 406 of 923 |
| timing-back | 42 | 0.14695 | 0.67470 | 326 of 923 |
| timing-back | 43 | 0.13714 | 0.46231 | 267 of 923 |
| timing-back | 44 | 0.12208 | 0.50765 | 406 of 923 |
| timing-back | 45 | 0.23285 | 0.93919 | 375 of 923 |
| timing-back | 46 | 0.10126 | 0.44089 | 312 of 923 |
| timing-back | 47 | 0.06129 | 0.32612 | 324 of 923 |
| timing-back | 48 | 0.06217 | 0.35753 | 358 of 923 |
| timing-back | 49 | 0.30603 | 0.99576 | 281 of 923 |
| timing-back | 50 | 0.12231 | 0.50957 | 196 of 923 |
| timing-back | 51 | 0.12335 | 0.50223 | 337 of 923 |
| author-timing-back | 42 | 0.09071 | 0.58917 | 267 of 923 |
| author-timing-back | 43 | 0.07739 | 0.45017 | 243 of 923 |
| author-timing-back | 44 | 0.07691 | 0.26986 | 225 of 923 |
| author-timing-back | 45 | 0.15917 | 0.86888 | 283 of 923 |
| author-timing-back | 46 | 0.07333 | 0.36314 | 286 of 923 |
| author-timing-back | 47 | 0.07799 | 0.47681 | 255 of 923 |
| author-timing-back | 48 | 0.08117 | 0.34515 | 255 of 923 |
| author-timing-back | 49 | 0.11446 | 0.64081 | 235 of 923 |
| author-timing-back | 50 | 0.11230 | 0.62166 | 313 of 923 |
| author-timing-back | 51 | 0.12904 | 0.73095 | 303 of 923 |

