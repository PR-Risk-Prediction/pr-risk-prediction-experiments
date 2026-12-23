# code-graphs

Kafka: line nodes joined by PDG, DFG or CFG edges on top of the method graphs, against the method and file models

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by pdg 4395, after covered by dfg 4395, after covered by cfg 4395, by split {'train': 3076, 'val': 440, 'test': 879}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Gain over size-only | Gain over lr-41 | Gain over xgb-41 | Gain over files128-pr_only | Gain over files512-per_type | Gain over files512-pr_only-std | Gain over files512-per_type-std | Gain over methods-per_type-2 | Gain over methods-per_type-3 | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dfg-per_type-2 | candidate | 3 | 0.768 ± 0.005 | 0.725 ± 0.009 | +0.031 | +0.002 | +0.007 | +0.015 | +0.013 | -0.003 | -0.003 | +0.000 | -0.011 | not selected |
| cfg-per_type-2 | candidate | 3 | 0.781 ± 0.013 | 0.729 ± 0.022 | +0.044 | +0.015 | +0.019 | +0.027 | +0.025 | +0.009 | +0.010 | +0.012 | +0.002 | not selected |
| pdg-per_type-2 | candidate | 3 | 0.756 ± 0.001 | 0.705 ± 0.003 | +0.019 | -0.010 | -0.006 | +0.002 | -0.000 | -0.016 | -0.015 | -0.012 | -0.023 | not selected |
| dfg-per_type-3 | candidate | 3 | 0.761 ± 0.019 | 0.717 ± 0.027 | +0.024 | -0.005 | -0.000 | +0.008 | +0.005 | -0.010 | -0.010 | -0.007 | -0.018 | not selected |
| cfg-per_type-3 | candidate | 3 | 0.779 ± 0.006 | 0.737 ± 0.006 | +0.042 | +0.013 | +0.017 | +0.025 | +0.023 | +0.007 | +0.008 | +0.011 | -0.000 | not selected |
| pdg-per_type-3 | candidate | 3 | 0.775 ± 0.003 | 0.728 ± 0.009 | +0.038 | +0.008 | +0.013 | +0.021 | +0.019 | +0.003 | +0.004 | +0.006 | -0.005 | not selected |
| size-only | reference | 1 | 0.737 | 0.698 | | | | | | | | | | reference |
| lr-41 | reference | 1 | 0.766 | 0.718 | | | | | | | | | | reference |
| xgb-41 | reference | 3 | 0.762 ± 0.001 | 0.713 ± 0.004 | | | | | | | | | | reference |
| files128-pr_only | reference | 3 | 0.754 ± 0.003 | 0.717 ± 0.005 | | | | | | | | | | reference |
| files512-per_type | reference | 3 | 0.756 ± 0.002 | 0.717 ± 0.002 | | | | | | | | | | reference |
| files512-pr_only-std | reference | 3 | 0.772 ± 0.003 | 0.733 ± 0.004 | | | | | | | | | | reference |
| files512-per_type-std | reference | 3 | 0.771 ± 0.004 | 0.735 ± 0.006 | | | | | | | | | | reference |
| methods-per_type-2 | reference | 3 | 0.768 ± 0.004 | 0.729 ± 0.005 | | | | | | | | | | reference |
| methods-per_type-3 | reference | 3 | 0.779 ± 0.004 | 0.742 ± 0.002 | | | | | | | | | | reference |

Selected: none.

## Code-input check (validation)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| dfg-per_type-2 | 42 | 0.05354 | 0.21965 | 84 of 440 |
| dfg-per_type-2 | 43 | 0.05325 | 0.23647 | 102 of 440 |
| dfg-per_type-2 | 44 | 0.08663 | 0.28788 | 118 of 440 |
| cfg-per_type-2 | 42 | 0.09243 | 0.35142 | 106 of 440 |
| cfg-per_type-2 | 43 | 0.09444 | 0.34171 | 118 of 440 |
| cfg-per_type-2 | 44 | 0.09355 | 0.32014 | 147 of 440 |
| pdg-per_type-2 | 42 | 0.06771 | 0.30954 | 108 of 440 |
| pdg-per_type-2 | 43 | 0.06103 | 0.23057 | 97 of 440 |
| pdg-per_type-2 | 44 | 0.06928 | 0.28447 | 92 of 440 |
| dfg-per_type-3 | 42 | 0.06430 | 0.24344 | 90 of 440 |
| dfg-per_type-3 | 43 | 0.10637 | 0.51895 | 120 of 440 |
| dfg-per_type-3 | 44 | 0.05368 | 0.28237 | 90 of 440 |
| cfg-per_type-3 | 42 | 0.07251 | 0.25785 | 118 of 440 |
| cfg-per_type-3 | 43 | 0.05297 | 0.19378 | 79 of 440 |
| cfg-per_type-3 | 44 | 0.05216 | 0.22885 | 95 of 440 |
| pdg-per_type-3 | 42 | 0.10071 | 0.37704 | 117 of 440 |
| pdg-per_type-3 | 43 | 0.08152 | 0.37669 | 96 of 440 |
| pdg-per_type-3 | 44 | 0.07689 | 0.24891 | 114 of 440 |

