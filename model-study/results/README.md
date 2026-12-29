# results

The scores of every finished experiment, one folder each. Git keeps them, while `runs/` stays on the machine that
trained the models.

| File | What it is |
|---|---|
| `summary.md`, `summary.json` | the scorer's tables and every number behind them |
| `runs.csv` | one row per run and split, with its threshold |
| `predictions/<cell>/seed<N>.csv` | each run's score per PR, for selection-phase experiments |

`python -m modelstudy score experiments/<file>.toml` writes the folder once every run of the experiment is there.
Commit it together with the refreshed tracker ([workbooks](../workbooks/README.md)).

**Using a model again.** A later experiment can import a reference instead of training it, so one model has one number
everywhere. From `model-study/`:

```toml
[[imports]]
name = "files128-pr_only"
runs = "results/code-512/predictions/files128-pr_only/seed{seed}.csv"
role = "reference"
```

**The test split.** The prediction files hold scores for validation and test PRs, because the harness checks both.
Do not compute test measures from them before a model is selected ([protocol](../docs/protocol.md)). An experiment with a
`[split]`, such as `draft-repeat`, is the exception: its `test` rows are training PRs that were held out.

`graph-inputs/moves.json` is not from the scorer either. [features/moves.py](../features/moves.py) writes it: how many real
fixes move each input of the graph.

`fix-replay/<experiment>.<cell>/` is not from the scorer. `python -m modelstudy replay` writes it: whether the cell's
models react when real fixes are put onto the PRs ([fix-replay](../tools/fix-replay/README.md)).

`scale-probe` is an exploratory check, not an experiment of the plan: see its README. `draft-rules/simple-models.json`
is not from the scorer either: [features/selection.py](../features/selection.py) writes it from the training PRs.
