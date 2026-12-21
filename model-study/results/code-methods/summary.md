# code-methods

Kafka: method nodes with the embedding of their own 512-token diff, no AST, against the file-diff models

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by methods 4395, by split {'train': 3076, 'val': 440, 'test': 879}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Gain over size-only | Gain over lr-41 | Gain over xgb-41 | Gain over files128-pr_only | Gain over files512-per_type | Gain over files512-pr_only-std | Gain over files512-per_type-std | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| methods-pr_only-3 | candidate | 3 | 0.773 ± 0.005 | 0.732 ± 0.004 | +0.036 | +0.007 | +0.012 | +0.020 | +0.017 | +0.002 | +0.002 | not selected |
| methods-pr_only-4 | candidate | 3 | 0.771 ± 0.006 | 0.735 ± 0.007 | +0.034 | +0.005 | +0.010 | +0.018 | +0.015 | -0.000 | +0.000 | not selected |
| methods-per_type-2 | candidate | 3 | 0.768 ± 0.004 | 0.729 ± 0.005 | +0.031 | +0.002 | +0.007 | +0.015 | +0.012 | -0.003 | -0.003 | not selected |
| methods-per_type-3 | candidate | 3 | 0.779 ± 0.004 | 0.742 ± 0.002 | +0.042 | +0.013 | +0.017 | +0.026 | +0.023 | +0.007 | +0.008 | not selected |
| size-only | reference | 1 | 0.737 | 0.698 | | | | | | | | reference |
| lr-41 | reference | 1 | 0.766 | 0.718 | | | | | | | | reference |
| xgb-41 | reference | 3 | 0.762 ± 0.001 | 0.713 ± 0.004 | | | | | | | | reference |
| files128-pr_only | reference | 3 | 0.754 ± 0.003 | 0.717 ± 0.005 | | | | | | | | reference |
| files512-per_type | reference | 3 | 0.756 ± 0.002 | 0.717 ± 0.002 | | | | | | | | reference |
| files512-pr_only-std | reference | 3 | 0.772 ± 0.003 | 0.733 ± 0.004 | | | | | | | | reference |
| files512-per_type-std | reference | 3 | 0.771 ± 0.004 | 0.735 ± 0.006 | | | | | | | | reference |

Selected: none.

## Code-input check (validation)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| methods-pr_only-3 | 42 | 0.01543 | 0.06995 | 52 of 440 |
| methods-pr_only-3 | 43 | 0.01041 | 0.07334 | 25 of 440 |
| methods-pr_only-3 | 44 | 0.04407 | 0.18921 | 67 of 440 |
| methods-pr_only-4 | 42 | 0.04665 | 0.26088 | 65 of 440 |
| methods-pr_only-4 | 43 | 0.05091 | 0.19445 | 84 of 440 |
| methods-pr_only-4 | 44 | 0.05692 | 0.21287 | 71 of 440 |
| methods-per_type-2 | 42 | 0.07200 | 0.28766 | 112 of 440 |
| methods-per_type-2 | 43 | 0.02082 | 0.08861 | 36 of 440 |
| methods-per_type-2 | 44 | 0.06589 | 0.24537 | 100 of 440 |
| methods-per_type-3 | 42 | 0.06069 | 0.25812 | 71 of 440 |
| methods-per_type-3 | 43 | 0.05958 | 0.37441 | 52 of 440 |
| methods-per_type-3 | 44 | 0.04836 | 0.22806 | 63 of 440 |

