# prrisk

The whole dataset of the Stage 3 CF study: the six repositories of the teammates' `prrisk_*` corpus with
enough bug-inducing PRs (kafka, camel, flink, beam, hbase and hadoop), about 25,600 PRs. Each repository
has its own split, made by PR_Risk_Main's `study/s0_freeze_split.py` with the Stage 1 rule: labelled PRs
with file data, ordered by creation time and cut 70/10/20. Config E trains one model on all six.

Its Kafka PRs are not the ones of [prism-kafka](../prism-kafka/): the two corpora were collected
separately (7,439 Kafka PRs with features here, 6,993 there), so Kafka numbers do not carry over.

## Prepare

The splits are made on the department server, where the corpus is (`study/splits_prrisk/` in
PR_Risk_Main, see its `study/README.md`, config E). From `cf-study/`, with `[paths] pr_risk_main` set
in `local.toml`:

```bash
python -m cfstudy exec datasets/prrisk -- python prepare.py
```

This writes `data/prrisk/instances.jsonl`, one line per PR, keyed by repository and PR number:

```json
{"key": "apache/camel#1234", "repo": "apache/camel", "pr": 1234, "label": 1, "split": "test", "created_at": "..."}
```

[pr-hetero-gnn](../../models/pr-hetero-gnn/) finds each PR's graph in its repository's sub-folder of
the run's graph folder, and its text in `prrisk_<repo>` (option `db_name = "prrisk_{name}"`).
