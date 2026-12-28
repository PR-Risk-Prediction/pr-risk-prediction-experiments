# draft-graphs

Kafka: the PDG, DFG and CFG models with the draft feature list

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by pdg 4395, after covered by dfg 4395, after covered by cfg 4395, by split {'train': 3076, 'val': 440, 'test': 879}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Gain over size-only | Gain over lr-41 | Gain over xgb-41 | Gain over files128-pr_only | Gain over files512-per_type | Gain over files512-pr_only-std-41-before | Gain over files512-per_type-std-41-before | Gain over methods-per_type-2-41-before | Gain over methods-per_type-3-41-before | Gain over lr-draft | Gain over xgb-draft | Gain over files512-pr_only-std | Gain over files512-per_type-std | Gain over methods-per_type-2 | Gain over methods-per_type-3 | Gain over methods-per_type-3-41 | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dfg-per_type-2 | candidate | 3 | 0.776 ± 0.006 | 0.740 ± 0.008 | +0.039 | +0.010 | +0.014 | +0.023 | +0.020 | +0.004 | +0.005 | +0.008 | -0.003 | +0.018 | +0.028 | +0.008 | -0.006 | +0.003 | -0.003 | +0.018 | not selected |
| cfg-per_type-2 | candidate | 3 | 0.774 ± 0.011 | 0.739 ± 0.008 | +0.037 | +0.008 | +0.012 | +0.020 | +0.018 | +0.002 | +0.003 | +0.005 | -0.005 | +0.016 | +0.026 | +0.006 | -0.009 | +0.001 | -0.005 | +0.015 | not selected |
| pdg-per_type-2 | candidate | 3 | 0.780 ± 0.007 | 0.740 ± 0.010 | +0.043 | +0.014 | +0.018 | +0.026 | +0.024 | +0.008 | +0.009 | +0.011 | +0.000 | +0.022 | +0.031 | +0.012 | -0.003 | +0.006 | +0.001 | +0.021 | not selected |
| dfg-per_type-3 | candidate | 3 | 0.772 ± 0.003 | 0.736 ± 0.002 | +0.035 | +0.006 | +0.010 | +0.018 | +0.016 | +0.000 | +0.001 | +0.004 | -0.007 | +0.014 | +0.024 | +0.004 | -0.011 | -0.001 | -0.007 | +0.014 | not selected |
| cfg-per_type-3 | candidate | 3 | 0.770 ± 0.011 | 0.734 ± 0.015 | +0.033 | +0.004 | +0.009 | +0.017 | +0.015 | -0.001 | -0.001 | +0.002 | -0.009 | +0.013 | +0.022 | +0.003 | -0.012 | -0.003 | -0.009 | +0.012 | not selected |
| pdg-per_type-3 | candidate | 3 | 0.773 ± 0.015 | 0.734 ± 0.017 | +0.036 | +0.007 | +0.011 | +0.019 | +0.017 | +0.001 | +0.002 | +0.005 | -0.006 | +0.015 | +0.025 | +0.005 | -0.010 | -0.000 | -0.006 | +0.015 | not selected |
| cfg-per_type-2-41 | candidate | 3 | 0.761 ± 0.008 | 0.729 ± 0.008 | +0.024 | -0.005 | -0.001 | +0.008 | +0.005 | -0.011 | -0.010 | -0.007 | -0.018 | +0.004 | +0.013 | -0.006 | -0.021 | -0.012 | -0.018 | +0.003 | not selected |
| size-only | reference | 1 | 0.737 | 0.698 | | | | | | | | | | | | | | | | | reference |
| lr-41 | reference | 1 | 0.766 | 0.718 | | | | | | | | | | | | | | | | | reference |
| xgb-41 | reference | 3 | 0.762 ± 0.001 | 0.713 ± 0.004 | | | | | | | | | | | | | | | | | reference |
| files128-pr_only | reference | 3 | 0.754 ± 0.003 | 0.717 ± 0.005 | | | | | | | | | | | | | | | | | reference |
| files512-per_type | reference | 3 | 0.756 ± 0.002 | 0.717 ± 0.002 | | | | | | | | | | | | | | | | | reference |
| files512-pr_only-std-41-before | reference | 3 | 0.772 ± 0.003 | 0.733 ± 0.004 | | | | | | | | | | | | | | | | | reference |
| files512-per_type-std-41-before | reference | 3 | 0.771 ± 0.004 | 0.735 ± 0.006 | | | | | | | | | | | | | | | | | reference |
| methods-per_type-2-41-before | reference | 3 | 0.768 ± 0.004 | 0.729 ± 0.005 | | | | | | | | | | | | | | | | | reference |
| methods-per_type-3-41-before | reference | 3 | 0.779 ± 0.004 | 0.742 ± 0.002 | | | | | | | | | | | | | | | | | reference |
| lr-draft | reference | 1 | 0.758 | 0.695 | | | | | | | | | | | | | | | | | reference |
| xgb-draft | reference | 3 | 0.748 ± 0.001 | 0.700 ± 0.003 | | | | | | | | | | | | | | | | | reference |
| files512-pr_only-std | reference | 3 | 0.768 ± 0.015 | 0.730 ± 0.013 | | | | | | | | | | | | | | | | | reference |
| files512-per_type-std | reference | 3 | 0.782 ± 0.001 | 0.745 ± 0.002 | | | | | | | | | | | | | | | | | reference |
| methods-per_type-2 | reference | 3 | 0.773 ± 0.001 | 0.735 ± 0.005 | | | | | | | | | | | | | | | | | reference |
| methods-per_type-3 | reference | 3 | 0.779 ± 0.004 | 0.741 ± 0.001 | | | | | | | | | | | | | | | | | reference |
| methods-per_type-3-41 | reference | 3 | 0.758 ± 0.009 | 0.719 ± 0.010 | | | | | | | | | | | | | | | | | reference |

Selected: none.

## Code-input check (validation)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| dfg-per_type-2 | 42 | 0.04097 | 0.23198 | 53 of 440 |
| dfg-per_type-2 | 43 | 0.05091 | 0.22531 | 86 of 440 |
| dfg-per_type-2 | 44 | 0.04151 | 0.29132 | 61 of 440 |
| cfg-per_type-2 | 42 | 0.04437 | 0.22585 | 63 of 440 |
| cfg-per_type-2 | 43 | 0.04524 | 0.21200 | 66 of 440 |
| cfg-per_type-2 | 44 | 0.12802 | 0.54160 | 122 of 440 |
| pdg-per_type-2 | 42 | 0.04392 | 0.26052 | 77 of 440 |
| pdg-per_type-2 | 43 | 0.04745 | 0.21095 | 65 of 440 |
| pdg-per_type-2 | 44 | 0.04124 | 0.23071 | 57 of 440 |
| dfg-per_type-3 | 42 | 0.03610 | 0.21263 | 56 of 440 |
| dfg-per_type-3 | 43 | 0.10005 | 0.42390 | 121 of 440 |
| dfg-per_type-3 | 44 | 0.04808 | 0.20677 | 69 of 440 |
| cfg-per_type-3 | 42 | 0.07825 | 0.36480 | 90 of 440 |
| cfg-per_type-3 | 43 | 0.03907 | 0.18928 | 64 of 440 |
| cfg-per_type-3 | 44 | 0.00040 | 0.00181 | 1 of 440 |
| pdg-per_type-3 | 42 | 0.00091 | 0.00374 | 1 of 440 |
| pdg-per_type-3 | 43 | 0.05361 | 0.23878 | 67 of 440 |
| pdg-per_type-3 | 44 | 0.06209 | 0.26726 | 81 of 440 |
| cfg-per_type-2-41 | 42 | 0.07731 | 0.41727 | 80 of 440 |
| cfg-per_type-2-41 | 43 | 0.10628 | 0.45217 | 117 of 440 |
| cfg-per_type-2-41 | 44 | 0.05517 | 0.20759 | 39 of 440 |

