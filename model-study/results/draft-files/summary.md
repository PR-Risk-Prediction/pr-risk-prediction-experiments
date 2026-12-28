# draft-files

Kafka: the file-diff models and the simple models with the draft feature list

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by files128 4395, after covered by files512 4395, by split {'train': 3076, 'val': 440, 'test': 879}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Gain over lr-draft | Gain over xgb-draft | Gain over size-only | Gain over lr-41 | Gain over xgb-41 | Gain over files128-pr_only | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lr-draft | reference | 1 | 0.758 | 0.695 | | | | | | | reference |
| xgb-draft | reference | 3 | 0.748 ± 0.001 | 0.700 ± 0.003 | | | | | | | reference |
| files128-pr_only-std | candidate | 3 | 0.754 ± 0.009 | 0.715 ± 0.008 | -0.003 | +0.006 | +0.017 | -0.012 | -0.007 | +0.001 | not selected |
| files512-pr_only-std | candidate | 3 | 0.768 ± 0.015 | 0.730 ± 0.013 | +0.010 | +0.019 | +0.031 | +0.002 | +0.006 | +0.014 | not selected |
| files128-per_type-std | candidate | 3 | 0.782 ± 0.005 | 0.749 ± 0.002 | +0.024 | +0.033 | +0.045 | +0.016 | +0.020 | +0.028 | not selected |
| files512-per_type-std | candidate | 3 | 0.782 ± 0.001 | 0.745 ± 0.002 | +0.025 | +0.034 | +0.046 | +0.016 | +0.021 | +0.029 | not selected |
| size-only | reference | 1 | 0.737 | 0.698 | | | | | | | reference |
| lr-41 | reference | 1 | 0.766 | 0.718 | | | | | | | reference |
| xgb-41 | reference | 3 | 0.762 ± 0.001 | 0.713 ± 0.004 | | | | | | | reference |
| files128-pr_only | reference | 3 | 0.754 ± 0.003 | 0.717 ± 0.005 | | | | | | | reference |

Selected: none.

## Code-input check (validation)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| files128-pr_only-std | 42 | 0.00001 | 0.00005 | 0 of 440 |
| files128-pr_only-std | 43 | 0.00000 | 0.00000 | 0 of 440 |
| files128-pr_only-std | 44 | 0.04493 | 0.22632 | 61 of 440 |
| files512-pr_only-std | 42 | 0.00000 | 0.00001 | 0 of 440 |
| files512-pr_only-std | 43 | 0.07292 | 0.22000 | 95 of 440 |
| files512-pr_only-std | 44 | 0.05100 | 0.26606 | 63 of 440 |
| files128-per_type-std | 42 | 0.07459 | 0.25926 | 100 of 440 |
| files128-per_type-std | 43 | 0.04646 | 0.23663 | 73 of 440 |
| files128-per_type-std | 44 | 0.11022 | 0.41382 | 120 of 440 |
| files512-per_type-std | 42 | 0.05014 | 0.20816 | 62 of 440 |
| files512-per_type-std | 43 | 0.04092 | 0.25496 | 58 of 440 |
| files512-per_type-std | 44 | 0.05433 | 0.24721 | 78 of 440 |

