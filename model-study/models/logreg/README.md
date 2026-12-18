# logreg

Stage 1's logistic regression (`study/s2_tabular.py` `lr_model`): each column through the signed log, then
standardised, then a class-balanced logistic regression (5,000 iterations). It is fitted on the slice's
train PRs in (repository, PR number) order, as S2 did, so the Kafka check reproduces S2's predictions.

It reads any number of table inputs, joined on the PR key. With the `size` table it is Stage 1's size-only
model; with `stage1-table` it is "logistic regression on our GNN's 41 inputs". Both are references in every
experiment ([docs/protocol.md](../../docs/protocol.md)). `run.json` keeps the coefficients.

It runs in PR_Risk_Main's environment by default. On a machine without it, set `manager = "venv"` for this
component in local.toml and create the environment from `env/requirements.txt`.
