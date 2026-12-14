# pr-hetero-gnn (our model)

Our PR-level heterogeneous graph neural network, from PR_Risk_Main. This folder trains it from here and
passes a trained run to the methods. It serves two kinds of run:

| Run | Graphs | Views |
|---|---|---|
| **E_kafka**, **E**: the previous team's code-embedding model (configuration B's encoders, their `pr_only` readout), without sibling PRs and without the Stage 2 nodes. Stage 3's main model | pr, commit, file and author nodes from each PR's real change. CodeBERT embeds the PR text, the commit messages and each file's own PR diff | `graph`, `code`, `text` |
| **S9**: the Stage 2 model with method and ast nodes | the same nodes plus method and ast nodes, no text embeddings | `graph` |

| | |
|---|---|
| Level | pull request |
| Environment | `external`: PR_Risk_Main's own `.venv` (CUDA PyTorch, PyG), named in `local.toml` |
| Dataset | [prism-kafka](../../datasets/prism-kafka/) (Kafka, the split of Stages 1 and 2), [prrisk](../../datasets/prrisk/) (six repositories) |

## Set up

In `local.toml` at the repository root:

```toml
[paths]
pr_risk_main = "../PR_Risk_Main"

[components."models/pr-hetero-gnn"]
python = "../PR_Risk_Main/.venv/Scripts/python.exe"     # Linux: .venv/bin/python
```

PR_Risk_Main must be on the branch with Stage 3's build (`feature/cf-embedding-build` until it is
merged). The adapter reads the graphs the run trained on, unless `graph_dir` names others. The code view
also needs the clones (`repos_dir`, default PR_Risk_Main's `repos/`, with the PR heads fetched), and the
text view needs the MongoDB that holds the PRs' `ML_Features` (`db_name`).

| Option | Default | Meaning |
|---|---|---|
| `graph_dir` | the folder the run trained on | `PR_<n>.pkl` files, or one `<owner>_<repo>/` sub-folder of them per repository |
| `repos_dir` | `<pr_risk_main>/repos` | the clones, `<repo>_repo`, with `refs/prrisk/pr/<n>` |
| `db_name` | `prism_{name}_test` | the database of the PRs' `ML_Features`. `{name}` is the repository name, so the whole dataset uses `prrisk_{name}` |
| `mongo_uri` | `MONGO_URI`, else `mongodb://localhost:27017/` | |
| `device` | `cpu` | the GNN's device. CodeBERT uses the GPU when there is one |
| `max_batch_nodes` | 100000 | nodes per scoring batch |

## Train

From `cf-study/`:

```bash
python -m cfstudy exec models/pr-hetero-gnn -- python train.py --name kafka --config E_kafka --seeds 42
python -m cfstudy exec models/pr-hetero-gnn -- python train.py --name kafka --setting D --seeds 42     # S9
```

`train.py` runs PR_Risk_Main's `study/run_gnn.py` with the configuration's settings, into
`runs/models/pr-hetero-gnn/<name>/<config>/<setting>/seed<N>/`. `provenance.json` records the
PR_Risk_Main commit. A run trained earlier works as it is: an experiment names it with a placeholder,
`run = "{pr_risk_main}/study/outputs/gnn/E_kafka/full/seed42"`, which `local.toml` fills in.

The Kafka development model is that run, trained on 13 December 2026 from the 4,395 graphs in
`study/graphs/kafka_E`: test AUC 0.747, average precision 0.739, F1 0.677 on 879 PRs. The whole-dataset
run (`--config E`) is trained on the department server.

## Check before use

```bash
python -m cfstudy exec models/pr-hetero-gnn -- python check.py --run <run folder> --limit 50
python -m cfstudy probe models/pr-hetero-gnn --dataset datasets/prism-kafka --run <run folder> --view code
```

`check.py` loads the adapter in its own process, as an in-process method does, and prints PASS or FAIL
for each check:

1. the run's test PRs, rescored, match its `predictions.csv`
2. dropping and adding edges, and where each edge lands
3. the mask hook: a mask of ones gives the unedited score, and zeros on a relation give the score of
   dropping its edges
4. the soft forward: edge weights of 1 give the unedited score, random 0/1 edge weights give the score of
   dropping the 0 edges, gradients reach the weights, and a 0 feature weight gives the score of the
   `mask_feature` edit, alone and with a dropped edge
5. the code view: every file re-embedded from the clone gives its stored embedding, every token sits on
   its head-file line, a token replaced by itself keeps the score, and an edited context line comes back
   as one removed and one added line
6. the text view: every PR's title and description, read from MongoDB, embed to the stored PR
   embedding, and its tokens sit in their fields

On 13 December 2026 every check passed on `E_kafka/full/seed42` (laptop): 50 test PRs rescored to within
5.1e-07, 402 files and 50 PR texts re-embedded exactly, 105 code tokens and 90 text tokens in place.
`probe` served the adapter through the protocol in 12 s with 4,395 instances. The soft forward matched
real edge drops on 96 random edge sets of 20 PRs to within 6e-08. PyG's own mask, on the same sets,
differed on 80 of them, by up to 0.008.

## The graph view

| Call | Gives |
|---|---|
| `instance(key, "graph")` | node counts per type, edge counts per relation (`"src,rel,dst"`), the changed files. `detail="full"` lists the edges of the editable relations below, and the feature units of each node type |
| `predict(key, "graph", edit_sets)` | scores after `{"op": "drop_edge", "relation": [src, rel, dst], "index": i}` and `{"op": "add_edge", "relation": [src, rel, dst], "endpoints": [i, j]}` edits. The edge joining the same two nodes the other way (the `rev_` relation, or the same relation for file to file and PR to PR) goes with each. `{"op": "mask_feature", "node_type": t, "node": i, "unit": u}` sets one input of one node to 0, see below |
| `locate(key, "graph", edits)` | the method, ast and file nodes the edges touch, as 1-based lines in their file. PR, commit and author nodes are not code. A masked input of a file node lands on the file |

**Feature units.** `instance(key, "graph", detail="full")["feature_units"]` lists, per PR-level node type,
the inputs a method may mask. Each numeric column is one unit, named as in PR_Risk_Main's
`node_encoders.py`, such as `prior_bug_rate` on the author node or `total_churn` on the PR node. Each
whole embedding is one unit too: `text_embedding` (PR), `message_embedding` (commit) and `code_embedding`
(file), 768 columns each. Every unit has:
- its columns, `start` to `end`;
- its feature group from `feature_groups.py` (author history, assembly timing, text, intent, tests,
  size, change shape, file type, or embeddings);
- its `kind`: `process` for the process groups and the PR and commit text, `code` for the rest.

The groups are labels for reporting only. A unit masks its own columns and nothing else. Groups the run
dropped are not listed. `mask_feature` sets a unit's columns to 0 in the model's input space. That is the
training mean for a numeric column, which is z-scored, and the encoding of empty text for an embedding.

The editable relations are declared in `info()` (`graph_domain = "typed_relations"` and `relations`,
the form [ofs-obs](../../explainers/ofs-obs/README.md) reads): file to commit, commit to PR, author to
commit and author to PR, each with its `rev_` store, and file to file and PR to PR, each mirrored in one
store. Method and ast relations are not editable: the seniors' model drops them, and an S9 run's syntax
tree is not something a PR chooses. All 4,395 Kafka dev graphs meet the declaration: no parallel edges,
every `rev_` store the exact transpose of its relation, and file to file always in both directions.

## The code view

The previous team's file encoder embeds each changed file's diff, cleaned (diff markers and headers
gone) and cut at 128 CodeBERT tokens. Here that diff is the file's own PR diff, from base to head. The
view shows that window token by token, and an edit changes the PR's final file:

| Call | Gives |
|---|---|
| `instance(key, "code")` | for each file: its path, status, whether it has text, whether the window was cut, and its tokens. A token has its subword (`piece`), `text`, line `kind` (added, context or removed), `head_line`, `base_line`, `start` and `end` columns, and `editable` |
| `predict(key, "code", edit_sets)` | scores after `{"op": "replace", "file": i, "line": L, "start": a, "end": b, "text": t}` edits on the head file. The adapter makes the file's diff again, cleans and embeds it with the previous team's own encoder, and rescores |
| `locate(key, "code", edits)` | the head-file line of each edit |

A token is `editable` when it sits on an added or context line (decision D6: code the PR adds and the
unchanged code around it are both in the final file) and is not only white space. An edit may not add a
line break. Editing a context line makes the new diff remove that line and add the edited one, as a real
change would.

## The text view

The previous team's PR encoder embeds the PR's title, cleaned (issue keys become `<ISSUE_ID>`, verbs
such as "fixed" become "fix", colons go), followed by its description, cut at 128 tokens.

| Call | Gives |
|---|---|
| `instance(key, "text")` | the cleaned title, the description, whether the window was cut, and its tokens, each with its `field` (title or description) and `start` and `end` characters in it |
| `predict(key, "text", edit_sets)` | scores after `{"op": "replace", "field": "title" or "description", "start": a, "end": b, "text": t}` edits. The encoder cleans the edited title as it always does |
| `locate(key, "text", edits)` | nothing: the PR's text is not code |

The `<ISSUE_ID>` the cleaning puts in place of an issue key is not editable: the author never wrote it.

## In-process methods

A method that needs the model itself (masks trained by gradient, as in CF-GNNExplainer and CF²) runs in
this environment with `coupling = "in-process"`, and finds the adapter as `model.handler`:

| Member | Is |
|---|---|
| `torch_model` | the run's PyTorch model (`HeteroGNN`), in evaluation mode |
| `graph_data(key)` | a copy of the PR's graph as the model reads it: `HeteroData`, normalised and masked as in training |
| `forward(data)` | the model's probability that the PR is defective, a tensor with gradients |
| `soft_forward(data, edge_weights, feature_weights=None)` | the same probability under soft edits: a weight in [0, 1] per edge of the given relations, and per feature unit of each node. A tensor with gradients |
| `feature_units(data)` | the feature units of each node type, as in the graph view |

**Use `soft_forward` for masks.** It is the mask that matches the graph view's edits:

```python
data = model.handler.graph_data(key)
weights = {r: torch.sigmoid(params[r]) for r in relations}     # one weight per edge, in edge_index order
score = model.handler.soft_forward(data, weights)              # backpropagate through score to params
```

- **How it matches the edits.** Each relation's mean divides by the kept weight: sum(w × message) /
  max(sum(w), 1). So a weight of 0 gives exactly the score of dropping that edge, and 1 the score of
  keeping it, for any mix of 0s and 1s. `check.py` tests this against `drop_edge`.
- **PyG's own mask** (`set_hetero_masks` with `forward`) multiplies the messages but still divides by
  every edge. A 0 then removes an edge's message without re-averaging the others, so the result can
  differ from the real edit (by up to 0.008 on the dev model).
- **Directions.** A weight applies to its own relation only. To remove a relationship, give its `rev_`
  relation the same weight, or the mirrored entry for file to file and PR to PR.
- **Feature weights.** `feature_weights` maps a node type to a `[nodes, units]` tensor over
  `feature_units(data)` of that type. A weight multiplies its unit's columns, so 0 gives exactly the
  score of `mask_feature`.
- **Aggregators.** It re-averages mean aggregators only, and refuses a relation whose aggregator is
  something else.

## What to expect from this model

The trained model barely uses the code. On the Kafka development model, setting every file's code
embedding to zero moves test scores by less than 0.00005 and flips none of the 313 flagged PRs, and
single-token edits through the code view move scores by less than 0.0001. The previous team's fully
trained checkpoints and our Stage 1 run of their model have their file-input weights at exactly zero:
the file signal reaches the PR node only through commits, two steps away, and weight decay removes it.
Links between files cannot reach the prediction at all with the `pr_only` readout. The PR's own text
matters more: setting its embedding to zero flips 133 of the 313. Code-edit methods are expected to
find few or no counterfactuals here, which is itself a result to report.

## Not yet

- **Other graph edits.** Removing nodes, and setting an input to a value other than 0 (its training
  mean), if the graph methods need them.
- **Code edits on S9 runs.** They need the edited file's method and ast nodes rebuilt, which Stage 2's
  S12 engine in PR_Risk_Main does.
