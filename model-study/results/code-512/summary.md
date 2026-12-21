# code-512

Kafka: a 512-token window on file diffs against 128, with both readouts, and with raw or standardised code embeddings

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by files128 4395, after covered by files512 4395, by split {'train': 3076, 'val': 440, 'test': 879}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Gain over size-only | Gain over lr-41 | Gain over xgb-41 | Gain over files128-pr_only | Decision |
|---|---|---|---|---|---|---|---|---|---|
| size-only | reference | 1 | 0.737 | 0.698 | | | | | reference |
| lr-41 | reference | 1 | 0.766 | 0.718 | | | | | reference |
| xgb-41 | reference | 3 | 0.762 ± 0.001 | 0.713 ± 0.004 | | | | | reference |
| files128-pr_only | reference | 3 | 0.754 ± 0.003 | 0.717 ± 0.005 | | | | | reference |
| files512-pr_only | candidate | 3 | 0.749 ± 0.003 | 0.715 ± 0.003 | +0.012 | -0.017 | -0.013 | -0.004 | not selected |
| files128-per_type | candidate | 3 | 0.754 ± 0.005 | 0.717 ± 0.002 | +0.017 | -0.012 | -0.008 | +0.000 | not selected |
| files512-per_type | candidate | 3 | 0.756 ± 0.002 | 0.717 ± 0.002 | +0.019 | -0.010 | -0.006 | +0.002 | not selected |
| files128-pr_only-std | candidate | 3 | 0.767 ± 0.005 | 0.727 ± 0.005 | +0.030 | +0.001 | +0.005 | +0.013 | not selected |
| files512-pr_only-std | candidate | 3 | 0.772 ± 0.003 | 0.733 ± 0.004 | +0.035 | +0.006 | +0.010 | +0.018 | not selected |
| files128-per_type-std | candidate | 3 | 0.767 ± 0.004 | 0.727 ± 0.005 | +0.030 | +0.000 | +0.005 | +0.013 | not selected |
| files512-per_type-std | candidate | 3 | 0.771 ± 0.004 | 0.735 ± 0.006 | +0.034 | +0.005 | +0.009 | +0.018 | not selected |

Selected: none.

## Code-input check (validation)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| files128-pr_only | 42 | 0.00001 | 0.00004 | 1 of 440 |
| files128-pr_only | 43 | 0.00000 | 0.00000 | 0 of 440 |
| files128-pr_only | 44 | 0.00000 | 0.00000 | 0 of 440 |
| files512-pr_only | 42 | 0.00001 | 0.00005 | 1 of 440 |
| files512-pr_only | 43 | 0.00000 | 0.00000 | 0 of 440 |
| files512-pr_only | 44 | 0.00000 | 0.00000 | 0 of 440 |
| files128-per_type | 42 | 0.00017 | 0.00051 | 2 of 440 |
| files128-per_type | 43 | 0.00000 | 0.00000 | 0 of 440 |
| files128-per_type | 44 | 0.00000 | 0.00000 | 0 of 440 |
| files512-per_type | 42 | 0.00018 | 0.00050 | 2 of 440 |
| files512-per_type | 43 | 0.00002 | 0.00006 | 0 of 440 |
| files512-per_type | 44 | 0.00000 | 0.00001 | 0 of 440 |
| files128-pr_only-std | 42 | 0.04111 | 0.26687 | 41 of 440 |
| files128-pr_only-std | 43 | 0.03081 | 0.20117 | 54 of 440 |
| files128-pr_only-std | 44 | 0.04641 | 0.28214 | 71 of 440 |
| files512-pr_only-std | 42 | 0.04141 | 0.18479 | 71 of 440 |
| files512-pr_only-std | 43 | 0.03434 | 0.17718 | 65 of 440 |
| files512-pr_only-std | 44 | 0.04724 | 0.21966 | 79 of 440 |
| files128-per_type-std | 42 | 0.05295 | 0.27792 | 55 of 440 |
| files128-per_type-std | 43 | 0.01259 | 0.06129 | 12 of 440 |
| files128-per_type-std | 44 | 0.04776 | 0.23458 | 69 of 440 |
| files512-per_type-std | 42 | 0.04383 | 0.20242 | 65 of 440 |
| files512-per_type-std | 43 | 0.03839 | 0.20669 | 81 of 440 |
| files512-per_type-std | 44 | 0.06372 | 0.29935 | 67 of 440 |

