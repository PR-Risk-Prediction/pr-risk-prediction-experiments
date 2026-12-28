# draft-methods

Kafka: the method-node models with the draft feature list

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by methods 4395, by split {'train': 3076, 'val': 440, 'test': 879}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Gain over size-only | Gain over lr-41 | Gain over xgb-41 | Gain over files128-pr_only | Gain over files512-per_type | Gain over files512-pr_only-std-41-before | Gain over files512-per_type-std-41-before | Gain over lr-draft | Gain over xgb-draft | Gain over files512-pr_only-std | Gain over files512-per_type-std | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| methods-pr_only-3 | candidate | 3 | 0.770 ± 0.009 | 0.731 ± 0.009 | +0.033 | +0.004 | +0.008 | +0.016 | +0.014 | -0.002 | -0.001 | +0.012 | +0.022 | +0.002 | -0.012 | not selected |
| methods-pr_only-4 | candidate | 3 | 0.770 ± 0.013 | 0.730 ± 0.014 | +0.033 | +0.004 | +0.009 | +0.017 | +0.014 | -0.001 | -0.001 | +0.013 | +0.022 | +0.003 | -0.012 | not selected |
| methods-per_type-2 | candidate | 3 | 0.773 ± 0.001 | 0.735 ± 0.005 | +0.036 | +0.007 | +0.011 | +0.020 | +0.017 | +0.001 | +0.002 | +0.015 | +0.025 | +0.005 | -0.009 | not selected |
| methods-per_type-3 | candidate | 3 | 0.779 ± 0.004 | 0.741 ± 0.001 | +0.042 | +0.013 | +0.017 | +0.026 | +0.023 | +0.007 | +0.008 | +0.021 | +0.031 | +0.011 | -0.003 | not selected |
| methods-per_type-3-41 | candidate | 3 | 0.758 ± 0.009 | 0.719 ± 0.010 | +0.021 | -0.008 | -0.003 | +0.005 | +0.002 | -0.013 | -0.013 | +0.001 | +0.010 | -0.009 | -0.024 | not selected |
| size-only | reference | 1 | 0.737 | 0.698 | | | | | | | | | | | | reference |
| lr-41 | reference | 1 | 0.766 | 0.718 | | | | | | | | | | | | reference |
| xgb-41 | reference | 3 | 0.762 ± 0.001 | 0.713 ± 0.004 | | | | | | | | | | | | reference |
| files128-pr_only | reference | 3 | 0.754 ± 0.003 | 0.717 ± 0.005 | | | | | | | | | | | | reference |
| files512-per_type | reference | 3 | 0.756 ± 0.002 | 0.717 ± 0.002 | | | | | | | | | | | | reference |
| files512-pr_only-std-41-before | reference | 3 | 0.772 ± 0.003 | 0.733 ± 0.004 | | | | | | | | | | | | reference |
| files512-per_type-std-41-before | reference | 3 | 0.771 ± 0.004 | 0.735 ± 0.006 | | | | | | | | | | | | reference |
| lr-draft | reference | 1 | 0.758 | 0.695 | | | | | | | | | | | | reference |
| xgb-draft | reference | 3 | 0.748 ± 0.001 | 0.700 ± 0.003 | | | | | | | | | | | | reference |
| files512-pr_only-std | reference | 3 | 0.768 ± 0.015 | 0.730 ± 0.013 | | | | | | | | | | | | reference |
| files512-per_type-std | reference | 3 | 0.782 ± 0.001 | 0.745 ± 0.002 | | | | | | | | | | | | reference |

Selected: none.

## Code-input check (validation)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| methods-pr_only-3 | 42 | 0.05881 | 0.24760 | 83 of 440 |
| methods-pr_only-3 | 43 | 0.05421 | 0.25709 | 69 of 440 |
| methods-pr_only-3 | 44 | 0.09060 | 0.35831 | 99 of 440 |
| methods-pr_only-4 | 42 | 0.06991 | 0.42712 | 83 of 440 |
| methods-pr_only-4 | 43 | 0.04201 | 0.21920 | 60 of 440 |
| methods-pr_only-4 | 44 | 0.00000 | 0.00000 | 0 of 440 |
| methods-per_type-2 | 42 | 0.04877 | 0.25916 | 73 of 440 |
| methods-per_type-2 | 43 | 0.08306 | 0.32392 | 103 of 440 |
| methods-per_type-2 | 44 | 0.11152 | 0.43268 | 115 of 440 |
| methods-per_type-3 | 42 | 0.06004 | 0.27485 | 96 of 440 |
| methods-per_type-3 | 43 | 0.07898 | 0.36341 | 99 of 440 |
| methods-per_type-3 | 44 | 0.06892 | 0.33513 | 94 of 440 |
| methods-per_type-3-41 | 42 | 0.00078 | 0.00483 | 0 of 440 |
| methods-per_type-3-41 | 43 | 0.08688 | 0.42342 | 94 of 440 |
| methods-per_type-3-41 | 44 | 0.03294 | 0.23667 | 46 of 440 |

