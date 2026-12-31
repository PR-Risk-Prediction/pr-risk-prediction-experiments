# Datasets

One folder per dataset. Each says how to prepare its `instances.jsonl`, the list of instances every
model and method in a pair reads ([docs/contract.md](../docs/contract.md), Instances). Prepared files
go to `data/<name>/`, which is not committed.

| Dataset | What | State |
|---|---|---|
| [prism-kafka](prism-kafka/) | our Kafka PRs (PRismBench), with the frozen Stage 1 split | ready. Other repositories later |
| [issta21-jit-dp](issta21-jit-dp/) | original DeepJIT Qt and OpenStack five-fold replication data | download/extraction script ready; archive required |
| [_toy](_toy/) | 30 made-up changes | for the templates and tests |

Published datasets (ApacheJIT and the others in the team's sheet) are added after the shortlist. A
model's own preprocessing of a dataset belongs to the model's folder, not here.
