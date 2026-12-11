# prism-kafka

Our Kafka PRs from the PRismBench corpus, with the frozen split that every Stage 1 and Stage 2 run used
(`study/splits/apache_kafka/` in PR_Risk_Main): 3,079 training, 440 validation and 880 test PRs.

## Prepare

From `cf-study/`, with `[paths] pr_risk_main` set in `local.toml`:

```bash
python -m cfstudy exec datasets/prism-kafka -- python prepare.py
```

This writes `data/prism-kafka/instances.jsonl`, one line per PR:

```json
{"key": "apache/kafka#4455", "repo": "apache/kafka", "pr": 4455, "label": 1, "split": "test", "created_at": "..."}
```

The graphs are not copied. [pr-hetero-gnn](../../models/pr-hetero-gnn/) reads each PR's graph pickle
from the graph folder in PR_Risk_Main.

## Not yet

- **Other repositories.** Training on every repository needs their graphs built and a split for each
  repository. The keys already name the repository, so PR numbers cannot collide.
- **The answer key.** `fix_locations` (the lines a later fix changed) can come from the Stage 2 work on
  damaged lines in PR_Risk_Main. It is needed for fix proximity, not for running methods.
