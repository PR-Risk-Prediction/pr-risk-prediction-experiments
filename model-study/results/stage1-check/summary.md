# stage1-check

Reproduce Stage 1's Kafka test ROC-AUC: size-only, logistic regression and XGBoost on the 41 inputs, GNNs A and B

Dataset prism-kafka, phase test. Slice: export 4399, after covered by stage1-41 4399, by split {'train': 3079, 'val': 440, 'test': 880}.

Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the standard deviation over seeds.

## Validation and the rule

A candidate is selected when its mean validation roc_auc beats every reference by at least 0.02.

| Cell | Role | Seeds | Validation ROC-AUC | Validation PR-AUC | Decision |
|---|---|---|---|---|---|
| size-only | reference | 1 | 0.737 | 0.698 | reference |
| lr-41 | reference | 1 | 0.763 | 0.717 | reference |
| xgb-41 | reference | 5 | 0.749 ± 0.003 | 0.698 ± 0.006 | reference |
| gnn-A | reference | 5 | 0.741 ± 0.003 | 0.707 ± 0.006 | reference |
| gnn-B | reference | 5 | 0.751 ± 0.003 | 0.715 ± 0.005 | reference |

Selected: none.

## Test

| Cell | Seeds | ROC-AUC [95% interval] | PR-AUC | MCC | Recall@20%Effort | Flag rate |
|---|---|---|---|---|---|---|
| size-only | 1 | 0.734 [0.695, 0.768] | 0.714 | 0.368 | 0.539 | 0.506 |
| lr-41 | 1 | 0.758 [0.722, 0.789] | 0.745 | 0.374 | 0.547 | 0.500 |
| xgb-41 | 5 | 0.748 ± 0.003 [0.712, 0.778] | 0.742 ± 0.002 | 0.373 ± 0.010 | 0.546 ± 0.002 | 0.417 ± 0.057 |
| gnn-A | 5 | 0.736 ± 0.006 [0.698, 0.766] | 0.728 ± 0.005 | 0.338 ± 0.034 | 0.545 ± 0.003 | 0.487 ± 0.113 |
| gnn-B | 5 | 0.738 ± 0.007 [0.702, 0.767] | 0.729 ± 0.006 | 0.361 ± 0.019 | 0.548 ± 0.002 | 0.452 ± 0.062 |

Intervals: 1000 paired bootstrap resamples of the test PRs, seed 0.

### Expected test ROC-AUC

| Cell | Expected | Got | Check |
|---|---|---|---|
| size-only | 0.734 | 0.7344 | pass |
| lr-41 | 0.758 | 0.7576 | pass |
| xgb-41 | 0.748 | 0.7481 | pass |
| gnn-A | 0.736 | 0.7362 | pass |
| gnn-B | 0.738 | 0.7379 | pass |

