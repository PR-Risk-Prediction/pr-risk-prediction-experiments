# scale-probe

Scratch, exploratory: does the model use the code when the file embeddings are rescaled?

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by raw 4395, by split {'train': 3076, 'val': 440, 'test': 879}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

Runs missing or incomplete: lr-41/seed43, lr-41/seed44, block-pr_only/seed43, block-pr_only/seed44, block-per_type/seed43, block-per_type/seed44.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Gain over lr-41 | Decision |
|---|---|---|---|---|---|---|
| lr-41 | reference | 1 | 0.766 | 0.718 | | reference |
| raw-pr_only | candidate | 3 | 0.754 ± 0.003 | 0.717 ± 0.005 | -0.013 | not selected |
| block-pr_only | candidate | 1 | 0.750 | 0.712 | -0.017 | not selected |
| z-pr_only | candidate | 3 | 0.765 ± 0.008 | 0.726 ± 0.006 | -0.002 | not selected |
| block-per_type | candidate | 1 | 0.755 | 0.711 | -0.011 | not selected |

Selected: none.

## Code-input check (validation)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| raw-pr_only | 42 | 0.00001 | 0.00004 | 1 of 440 |
| raw-pr_only | 43 | 0.00000 | 0.00000 | 0 of 440 |
| raw-pr_only | 44 | 0.00000 | 0.00000 | 0 of 440 |
| block-pr_only | 42 | 0.00003 | 0.00022 | 0 of 440 |
| z-pr_only | 42 | 0.03887 | 0.23980 | 38 of 440 |
| z-pr_only | 43 | 0.00518 | 0.03446 | 8 of 440 |
| z-pr_only | 44 | 0.04686 | 0.32086 | 67 of 440 |
| block-per_type | 42 | 0.00036 | 0.00180 | 3 of 440 |

