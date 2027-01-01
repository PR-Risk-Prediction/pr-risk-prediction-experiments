# Models

One folder per defect prediction model. Each holds its environment, its training, and an `api.py`
that loads a trained run and answers the harness ([docs/contract.md](../docs/contract.md)).

| Model | Level | Views | State |
|---|---|---|---|
| [pr-hetero-gnn](pr-hetero-gnn/) | PR | `graph` | ours, trained with PR_Risk_Main |
| [kg-commit](kg-commit/) | commit | `graph`, `code`, `text` | KG-Commit on eleven Apache projects, reproduced from git. The adapter gives the exact score of an edited commit |
| [jitgnn](jitgnn/) | commit | `graph`, `code` | JITGNN on ApacheJIT, a graph neural network on syntax trees. Graphs, training and the adapter are ready. Not trained yet |
| [_template](_template/) | toy | `features` | a working example to copy |

Which published models join comes from the shortlist. The candidates are in the team's sheet ("Defect
models" tab). None of them ships trained weights, so each one is trained here and its run folder is
kept under `runs/models/<model>/<run>/`.

To add one, follow [docs/setup.md](../docs/setup.md). Every model README says where the code came
from (repository, commit, licence), how to train it, what its views mean, and any change from the
original, such as a newer PyTorch.
