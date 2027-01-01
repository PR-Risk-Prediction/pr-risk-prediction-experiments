# Datasets

One folder per dataset. Each says how to prepare its `instances.jsonl`, the list of instances every
model and method in a pair reads ([docs/contract.md](../docs/contract.md), Instances). Prepared files
go to `data/<name>/`, which is not committed.

| Dataset | What | State |
|---|---|---|
| [prism-kafka](prism-kafka/) | our Kafka PRs (PRismBench), with the frozen Stage 1 split | ready. Other repositories later |
| [apachejit](apachejit/) | ApacheJIT: 106,674 commits of 15 Apache projects, with the commits that fixed each bug | ready |
| [apachejit-fixes](apachejit-fixes/) | the bug-inducing commits of ApacheJIT that can take their one known fix, with the fix and edits to compare it with | ready for the eleven projects of KG-Commit |
| [_toy](_toy/) | 30 made-up changes | for the templates and tests |

Other published datasets from the team's sheet are added when a model needs them. A
model's own preprocessing of a dataset belongs to the model's folder, not here.
