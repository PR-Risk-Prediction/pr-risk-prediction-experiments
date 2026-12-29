# fix-pairs

The graphs of buggy training PRs before and after a later bug fix, and after other edits of about the same size.
[hetero-gnn-compared](../../models/hetero-gnn-compared/) trains on them.

```toml
[[representations]]
name = "fix-pairs"
builder = "fix-pairs"
params = { source = "@methods", cases = "@fix-cases" }
```

- **`source`** is the method graph build that the model trains on. Every version has to come from the same graphs.
- **`cases`** is a [fix-cases](../fix-cases/) build, which holds the edited files.

Each edited PR is built again from its files by the replay tool's own code
([rebuild.py](../../tools/fix-replay/rebuild.py), [scoring.py](../../tools/fix-replay/scoring.py)): the numbers of the PR,
its commits, files and methods, and the CodeBERT embeddings of the changed diffs. So a model is trained on the same kind
of graph that the replay later scores.

| File | What it holds |
|---|---|
| `versions.csv` | one row per graph: PR, fix, kind, the lines it adds and takes out, when an ordinary commit was made, and its file |
| `fixes.csv` | when each fix was made and which PRs it repaired, copied from fix-cases |
| `graphs/` | the graphs, one folder per PR |
| `index.csv` | the PRs. One whose rebuild without an edit is not its stored graph is left out, with the reason |

The kinds are `before` (the PR as it was), `real`, `random` and `ordinary`. The build holds every training PR. Which of
them a run may use depends on its split, and is decided when it trains.

It needs a GPU and the export, but no clone. `MS_WORKERS` sets how many processes rebuild graphs (4 by default, about
0.6 GB each).
