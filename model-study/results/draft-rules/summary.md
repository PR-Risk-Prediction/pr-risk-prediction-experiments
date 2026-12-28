# draft-rules

Kafka: the draft feature list on M4, and the draft with one rule switched off at a time

Dataset prism-kafka, phase selection. Slice: export 4399, after covered by methods 4395, by split {'train': 3076, 'val': 440, 'test': 879}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Gain over draft | Decision |
|---|---|---|---|---|---|---|
| draft | reference | 3 | 0.748 ± 0.018 | 0.718 ± 0.018 | | reference |
| wording-back | candidate | 3 | 0.747 ± 0.019 | 0.720 ± 0.016 | -0.001 | not selected |
| author-timing-back | candidate | 3 | 0.775 ± 0.008 | 0.734 ± 0.006 | +0.027 | passes |
| repeats-back | candidate | 3 | 0.738 ± 0.020 | 0.709 ± 0.025 | -0.010 | not selected |
| code-only | candidate | 3 | 0.743 ± 0.024 | 0.716 ± 0.018 | -0.004 | not selected |
| inputs-41 | candidate | 3 | 0.779 ± 0.004 | 0.742 ± 0.002 | +0.031 | selected |

Selected: inputs-41.

## Code-input check (validation)

The model rescored with its code input zeroed. Few flips mean the model barely reads code.

| Cell | Seed | Mean change | Largest change | Flags flipped |
|---|---|---|---|---|
| draft | 42 | 0.09810 | 0.39703 | 159 of 440 |
| draft | 43 | 0.09322 | 0.37134 | 155 of 440 |
| draft | 44 | 0.06550 | 0.25445 | 161 of 440 |
| wording-back | 42 | 0.08955 | 0.40289 | 169 of 440 |
| wording-back | 43 | 0.06071 | 0.22747 | 144 of 440 |
| wording-back | 44 | 0.05772 | 0.24430 | 183 of 440 |
| author-timing-back | 42 | 0.07144 | 0.29431 | 88 of 440 |
| author-timing-back | 43 | 0.05211 | 0.29133 | 85 of 440 |
| author-timing-back | 44 | 0.04839 | 0.22194 | 68 of 440 |
| repeats-back | 42 | 0.08727 | 0.42066 | 185 of 440 |
| repeats-back | 43 | 0.09057 | 0.32551 | 165 of 440 |
| repeats-back | 44 | 0.07122 | 0.25451 | 192 of 440 |
| code-only | 42 | 0.09980 | 0.39127 | 60 of 440 |
| code-only | 43 | 0.10380 | 0.38461 | 156 of 440 |
| code-only | 44 | 0.06698 | 0.22762 | 229 of 440 |

