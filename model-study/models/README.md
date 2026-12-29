# Models

A model trains on one or more representations of the slice and scores its PRs. Each folder is one trainer
with a `component.toml`, a `train.py` and a README.

| Model | Reads | Environment |
|---|---|---|
| [_template](_template/) | one column of a table: ranks PRs by it (a "rank by size" baseline too) | standard library |
| [logreg](logreg/) | tables: Stage 1's logistic regression (signed log, standardised, balanced) | PR_Risk_Main's, or `env/` |
| [xgboost](xgboost/) | tables: Stage 1's XGBoost, early-stopped on validation | PR_Risk_Main's, or `env/` |
| [hetero-gnn](hetero-gnn/) | a `prgraph` build: PR_Risk_Main's GNN trainer, with the cell's flags | PR_Risk_Main's |
| [hetero-gnn-compared](hetero-gnn-compared/) | graphs and a `fix-pairs` build of them: the same GNN, also trained to score a PR lower once its bug is fixed | PR_Risk_Main's |

The contract is in [docs/components.md](../docs/components.md): read the spec, train on the slice's train
PRs, and write `predictions.csv` (key, split, label, score) for every validation and test PR, plus
`run.json` with `"status": "finished"`. A model that reads code also writes `predictions_code_zeroed.csv`,
the same PRs scored with its code input zeroed, for the code-input check of
[docs/protocol.md](../docs/protocol.md).
