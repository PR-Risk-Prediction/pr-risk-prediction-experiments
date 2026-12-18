# prrisk

The whole dataset of Stage 3: the six repositories of the `prrisk_*` corpus with enough bug-inducing PRs
(kafka, camel, flink, beam, hbase and hadoop). Each has its own split in PR_Risk_Main's
`study/splits_prrisk/<owner>_<repo>/`, cut 70/10/20 by creation time, the split config E trained on
(24,874 PRs; Kafka keeps 6,689 of its 7,439).

The export runs on the department server, where the corpus and the clones are. Every clone needs the PR
heads under `refs/prrisk/pr/<n>` (PR_Risk_Main's `tools/fetch_pr_refs.py`). If a clone's folder is not
`repos/<name>`, name it in local.toml (see [../README.md](../README.md)).

```bash
python -m modelstudy export prrisk --limit 30 --force    # a quick check
python -m modelstudy export prrisk --force                # every PR, about an hour
```

The export is a few GB, so on the server local.toml points the data folder at the second disk:

```toml
[model-study]
data = "/disk2/cse_g2/model-study/data"
```
