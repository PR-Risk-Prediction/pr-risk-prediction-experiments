# pr-hetero-gnn (our model)

Our PR-level heterogeneous graph neural network: the previous team's model, extended in Stage 2 (S9)
with method and ast nodes from each PR's real change. The code lives in PR_Risk_Main. This folder
trains it from here and passes a trained run to the methods.

| | |
|---|---|
| Level | pull request |
| Input | a version 6 graph per PR: pr, commit, file, author, method and ast nodes |
| Environment | `external`: PR_Risk_Main's own `.venv` (CUDA PyTorch, PyG), named in `local.toml` |
| Dataset | [prism-kafka](../../datasets/prism-kafka/) |
| Views | `graph` |

## Set up

In `local.toml` at the repository root:

```toml
[paths]
pr_risk_main = "../PR_Risk_Main"

[components."models/pr-hetero-gnn"]
python = "../PR_Risk_Main/.venv/Scripts/python.exe"     # Linux: .venv/bin/python
```

The graphs are PR_Risk_Main's `study/graphs/kafka_S9` (4,395 pickles), built there with
`build_all_graphs.py --code-nodes`. The `graph_dir` option points elsewhere.

## Train

From `cf-study/`:

```bash
python -m cfstudy exec models/pr-hetero-gnn -- python train.py --name kafka --setting D --seeds 42
```

`train.py` runs PR_Risk_Main's `study/run_gnn.py --config S9` with its output in
`runs/models/pr-hetero-gnn/kafka/S9/D/seed42/`. The settings, split and determinism are the Stage 2
ones, and `provenance.json` records the PR_Risk_Main commit. Add `--dry-run` to see the command first.
The loaded-dataset cache goes to `runs/models/pr-hetero-gnn/cache/`, which takes disk space.

A run trained earlier works as it is, because a run folder holds everything needed to reload it. An
experiment names such a run with a placeholder, `run = "{pr_risk_main}/study/outputs/gnn/S9/D/seed42"`,
which `local.toml` fills in.

## Check before use

```bash
python -m cfstudy exec models/pr-hetero-gnn -- python check.py --run <run folder> --limit 50
python -m cfstudy probe models/pr-hetero-gnn --dataset prism-kafka --run <run folder>
```

`check.py` rescores the run's test PRs through the adapter and requires them to match the run's
`predictions.csv`. It then drops one edge of each relation on one PR and prints the score change and
where each edge lands. `probe` does the same scoring through the protocol, as a method would see it.

Checked on 11 December 2026 against the Stage 2 run `study/outputs/gnn/S9/D/seed42` (laptop, CPU):

- `check.py --limit 10`: the 10 rescored test PRs differ from `predictions.csv` by at most 4.8e-07.
- Dropping an edge and its reverse gives the same score whichever of the two is named, and `locate`
  returns 1-based method and ast lines.
- `probe` through the protocol: the model was ready in 11.8 s with 4,395 graphs, and test PRs 11574
  and 11575 scored exactly as stored.

## The graph view

| Call | Gives |
|---|---|
| `instance(key, "graph")` | node counts per type, edge counts per relation (`"src,rel,dst"`), the changed files. `detail="full"` adds every edge list |
| `predict(key, "graph", edit_sets)` | scores after `{"op": "drop_edge", "relation": [src, rel, dst], "index": i}` edits. The edge joining the same two nodes the other way (the `rev_` relation, or the same relation for file to file and PR to PR) is dropped too |
| `locate(key, "graph", edits)` | the method, ast and file nodes the edges touch, as 1-based lines in their file. The `<file-scope>` method (a file's code outside its methods) and file nodes give the file without lines. PR, commit and author nodes are not code |

The threshold is the run's own: the best MCC on its validation split, as in every study script.

## Not yet

- **Other edits.** Removing nodes and changing node features, if the shortlisted graph methods need
  them.
- **Code edits.** A `change` view needs each edited PR's graph rebuilt from the edited source. The
  Stage 2 S12 engine in PR_Risk_Main does this for our controls, and can be wrapped here after the
  shortlist.
- **Every repository.** The run is trained on Kafka only. Training on all repositories needs their
  graphs, a split per repository and a check that PR numbers from two repositories cannot clash in one
  graph folder. The training split code already groups PRs by repository.
