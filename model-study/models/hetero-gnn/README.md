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

**Features.** The experiment's `feature_spec` masks the inputs it removes (`train_gnn.py --feature_spec`). Stored
features it adds must already be on the PR nodes, so give the cell a `pr-extras` build.

**Code-input check.** After training, the wrapper reloads the model, checks that it repeats the run's own scores, and
scores every validation and test PR again with the embeddings of the code's text zeroed, into
`predictions_code_zeroed.csv`. Set `code_check = false` to skip it.

`train_gnn.py` evaluates the test split itself. In a selection-phase experiment the wrapper stops showing its
output there, and the numbers stay in `gnn/run.json` and `gnn/trainer.log`: do not read them, because the scorer
reports validation only.

Existing runs (Stage 1's A and B, config E's five seeds) need no retraining: an experiment imports their
`predictions.csv` with `[[imports]]`.

## Standardised code embeddings

`params = { ..., standardize_code_text = true }` puts each embedding column of the code's text (file diffs, method
diffs, code lines) on the scale of the other inputs: minus its mean, divided by its standard deviation, both from the
training PRs. Without it the model does not use the code. The evidence is in [decisions](../../docs/decisions.md), 12.

## Reading the numbers

`params = { ..., log_counts = true, number_path = true }` makes the model read its numbers. The first option puts the
PR's and the author's numbers on a log scale. The second lets every number reach the output directly, through a linear
layer beside the GNN's own layers. Without them the GNN can score below logistic regression on the same inputs. The
evidence is in [decisions](../../docs/decisions.md), 36 to 39, and the details are in PR_Risk_Main's
`graph_training/README.md`.
