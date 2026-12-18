# Datasets

One folder per corpus. A dataset holds no code: its `component.toml` says where the corpus is (the MongoDB
database, the split files and the git clone of each repository), and `python -m modelstudy export <name>`
writes its export with the kit's exporter ([kit/mskit/exporter.py](../kit/mskit/exporter.py)). The format is
in [docs/data.md](../docs/data.md).

| Dataset | Corpus | PRs | Where |
|---|---|---|---|
| [prism-kafka](prism-kafka/) | Kafka of Stages 1 and 2 (`prism_kafka_test`), the frozen split | 4,399 | laptop |
| [prrisk](prrisk/) | the six repositories of config E (`prrisk_*`), config E's splits | 24,874 | server |

The two Kafka corpora were collected separately (6,993 and 7,439 Kafka PRs), so Kafka numbers do not carry
from one to the other.

## Settings for this machine

The patterns in `component.toml` use `{owner}` and `{name}` of each repository and `{pr_risk_main}` from
`local.toml`. Anything that differs on a machine goes in `local.toml`:

```toml
[model-study.datasets.prrisk]
clone = "/home/cse_g2/FYP_PR_Risk/PR_Risk_Main/repos/{name}"     # replaces the pattern
clones = { kafka = "/home/cse_g2/FYP_PR_Risk/PR_Risk_Main/repos/kafka_repo" }   # one repository
```

The MongoDB address comes from the `MONGO_URI` environment variable (default `mongodb://localhost:27017/`).
