# hetero-gnn

Our PR-level heterogeneous GNN, trained by PR_Risk_Main's own `graph_training/train_gnn.py` on a
[prgraph](../../representations/prgraph/) build. The wrapper does what `study/run_gnn.py` does for one run:

- it writes the slice as per-repository split files;
- it trains with `--split_strategy pr_csv --normalize train --early_stopping --deterministic` and the seed;
- it converts the predictions to the harness's keys.

Any other `train_gnn.py` option goes in the cell's `params`, without the dashes. Config E is:

```toml
[[cells]]
name = "gnn-E"
model = "hetero-gnn"
inputs = ["graphs-E"]
params = { readout = "pr_only", drop_groups = "method,ast,identifiers" }
```

`train_gnn.py` evaluates the test split itself and writes it to `gnn/run.json` and the log. In a
selection-phase experiment those numbers must not be read; the scorer reports validation only.

Existing runs (Stage 1's A and B, config E's five seeds) need no retraining: an experiment imports their
`predictions.csv` with `[[imports]]`.
