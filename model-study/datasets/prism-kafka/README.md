# prism-kafka

The Kafka corpus of Stages 1 and 2: the `prism_kafka_test` database, the frozen split in PR_Risk_Main's
`study/splits/apache_kafka/` (3,079 train, 440 validation and 880 test PRs) and the clone
`repos/kafka_repo`, which holds every PR head under `refs/prrisk/pr/<n>`.

It is the laptop's corpus, and the one whose numbers are known: Stage 1's logistic regression (test
ROC-AUC 0.758), size-only model (0.734), XGBoost (0.748) and GNNs A and B (0.736 and 0.738).
`experiments/stage1-check.toml` reproduces them, which shows the export, the slice and the scoring agree
with Stage 1.

```bash
python -m modelstudy export prism-kafka --limit 50    # a quick check first
python -m modelstudy export prism-kafka --force       # then all 4,399 PRs
```
