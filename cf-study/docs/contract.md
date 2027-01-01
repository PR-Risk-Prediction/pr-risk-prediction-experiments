# The contract between models and methods

Every defect model and every counterfactual (CF) method in the study follows this contract, so any
method can be paired with any model that offers the view it edits. The harness code is
[cfstudy/protocol.py](../cfstudy/protocol.py), and the working examples are
[models/_template](../models/_template/) and [explainers/_template](../explainers/_template/).

Protocol version: **1**. A change that breaks existing components raises the version.

## Components

A component is a folder with a `component.toml`. Its parent folder gives its kind.

| Kind | Folder | Provides |
|---|---|---|
| model | `models/<name>/` | an environment, training, and `api.py` (or a server command) that loads a trained run |
| explainer | `explainers/<name>/` | an environment and a command (`explain.py`) that explains instances |
| dataset | `datasets/<name>/` | how to prepare `instances.jsonl`, the list of instances every pair reads |

`component.toml` has three parts:

```toml
description = "one line for listings"

[env]                     # optional. Without it the component runs with the tooling interpreter
manager = "venv"          # venv, conda, external or current (environments.md)
python = "3.8"            # venv: the Python version
requirements = "env/requirements.txt"
file = "env/environment.yml"      # conda
java = "11"               # optional: a JDK, from the conda environment or local.toml [java]

[model]                   # for a model
api = "api.py"            # or serve = ["java", "-jar", "server.jar"] for a server written in another language
views = ["graph"]

[explainer]               # for an explainer
entry = ["python", "explain.py"]
view = "graph"            # the one view the method edits
coupling = "protocol"     # or "in-process"

[dataset]                 # for a dataset
instances = "data/<name>/instances.jsonl"     # relative to cf-study/
prepare = "prepare.py"
```

## Instances

A dataset's `instances.jsonl` has one JSON object per line:

| Field | Meaning |
|---|---|
| `key` | a string that names the instance, unique in the dataset (for example `apache/kafka#4455`) |
| `label` | 1 for defective (bug-inducing), 0 for clean |
| `split` | `train`, `val` or `test` |
| `fix_locations` | optional, the answer key: where the real fix changed the code, as locations (below) |
| anything else | what the models need to find their own inputs, such as a PR number or a commit hash |

Each model finds its own input for a key (a graph pickle, a diff, a row of metrics). The dataset only
names the instances.

## The model side

`api.py` has a function `load(run, instances, options)` that returns a handler. `run` is the trained run
folder, `instances` the dataset's `instances.jsonl` and `options` a dict from the experiment file.

| Method | Returns |
|---|---|
| `info()` | a dict with at least `name`, `views` and `threshold`. Add whatever helps a reader of the records |
| `keys()` | the keys the model can score. Other instances are skipped |
| `instance(key, view)` | the instance as that view shows it, as plain JSON, so a method can plan edits |
| `predict(key, view, edit_sets)` | a list with one score per edit set. An empty edit set means the instance unchanged |
| `locate(key, view, edits)` | optional. Where the edits land in the code, as a list of locations |
| `parses(key, view, edit_sets)` | optional. For each edit set, whether the edited code still parses as well as the original (`true` or `false`), or `null` when there is nothing to parse. Not counted as a model call |
| `close()` | optional. Called when the explainer is done |

A **score** is the model's probability that the instance is defective, from 0 to 1. An instance is
**flagged** when its score is at or above the threshold. A counterfactual **flips** a flagged instance
to a score below the threshold.

Return plain lists, numbers, strings and dicts. A NumPy array or a tensor is not JSON and fails.
A request the model cannot answer (an unknown view, an edit it does not support) should raise an
exception with a clear message. The method sees it as a `ModelError` for that request only.

## Views and edits

A view is a way of looking at an instance that a method can edit. A model lists the views it offers,
and a method edits exactly one. An edit is a JSON object with an `op` and its arguments. A model
rejects an op it does not support.

| View | Instance looks like | Edits | Offered by |
|---|---|---|---|
| `features` | `{name: number}` | `{"op": "set", "feature": name, "value": number}` | the template. Metric models such as Kamei-style ones |
| `graph` | node and edge counts per type, and with `detail = "full"` the edge lists and the feature units of each node type | `{"op": "drop_edge", "relation": [src, rel, dst], "index": i}`, `{"op": "add_edge", "relation": [src, rel, dst], "endpoints": [i, j]}`, `{"op": "mask_feature", "node_type": t, "node": i, "unit": u}` (one input of one node set to 0, its training mean) | [pr-hetero-gnn](../models/pr-hetero-gnn/), [kg-commit](../models/kg-commit/), [jitgnn](../models/jitgnn/) |
| `code` | for each changed file, the tokens of the code the model reads, each with its line kind (added, context or removed), its line and columns in the PR's final file, and whether a method may edit it | `{"op": "replace", "file": i, "line": L, "start": a, "end": b, "text": t}` on the final file, or `{"op": "rewrite", "file": i, "text": t}` for the whole final file (kg-commit, jitgnn) | [pr-hetero-gnn](../models/pr-hetero-gnn/), runs with text embeddings, [kg-commit](../models/kg-commit/), [jitgnn](../models/jitgnn/) |
| `text` | the PR's own text as the model reads it (title and description), token by token | `{"op": "replace", "field": "title" or "description", "start": a, "end": b, "text": t}` | [pr-hetero-gnn](../models/pr-hetero-gnn/), runs with text embeddings, and [kg-commit](../models/kg-commit/) for the commit message |

A graph model may also declare which relations a method may edit, in `info()`: `graph_domain` and a
`relations` list, each logical relationship once with the store that holds its other direction
(`reverse`) or with `storage = "mirrored"` when one store holds both. The form is the one
[ofs-obs](../explainers/ofs-obs/README.md) defines, and OFS/OBS needs it. With `detail = "full"`, the
instance then lists the edges of those relations only. `edit_ops` lists every op the model accepts, and
`view_ops` the ops of each view.

The `code` view lists the tokens per file, in `files`. A model that reads more of a file than one tokenizer window
holds lists them in `windows` instead: the same entries with a `part` number, several per file. With `detail = "full"`
a model may give each file's whole text `before` and `after` the change, for methods that write code.

A model whose threshold changes from instance to instance shifts its scores so that `info()`'s one threshold fits all,
and gives the unshifted `score` and `threshold` in the instance (kg-commit).

In the `code` view a method may edit only the tokens marked `editable`: code on added and context lines,
which the PR's final file holds. Removed code is gone from it. An edit may not add a line break, so line
numbers stay those of the final file. `code` edits land on their line, and `text` edits land on no code.

More views and ops are added when the shortlisted methods need them. Each one is written into this
table first, with the models that offer it.

## Locations

A location says where an edit lands in the code:

```json
{"file": "clients/src/main/java/Foo.java", "start_line": 120, "end_line": 134, "side": "after", "node": "method"}
```

`start_line` and `end_line` are `null` when an edit maps only to a whole file. An explanation
**lands on code** when at least one of its locations has lines. Edits that touch only a commit, an
author, a PR or a metric have no location. `side` is `after` for the code the change adds or keeps, and
`before` for code it removes.

## The protocol

When the model runs in its own environment it is served as a process:

```
python -m cfstudy.protocol serve --api api.py --run <run> --instances <instances.jsonl> --options <JSON>
```

1. The server writes one line first: `{"ready": true, "protocol": 1, "name": ..., "views": [...], "capabilities": [...]}`.
2. Each request is one line: `{"id": 7, "op": "predict", "args": {"key": ..., "view": ..., "edit_sets": [...]}}`.
3. Each response is one line: `{"id": 7, "ok": true, "result": [...]}`, or `{"id": 7, "ok": false, "error": "..."}`.
4. `{"op": "shutdown"}` ends the server, and so does closing its input.

Only protocol lines go to stdout. Everything else the model writes, including the output of programs it
starts, is moved to stderr, which ends up in the pair's `explainer.log`. A model written in another
language implements the same lines itself, gets `--run`, `--instances` and `--options` added to its
`serve` command, and must keep its stdout for protocol lines only.

Each `predict` call has a fixed cost when the model is a separate process, so a method should send its
candidates in batches.

## Couplings

| Coupling | Where the method runs | The model is | Use it for |
|---|---|---|---|
| `protocol` | the method's environment | a server in the model's environment | methods that only need scores: search, mutation, LLM rewrites |
| `in-process` | the model's environment | loaded into the method's process, `model.handler` is the adapter's object | methods that need the model itself: gradients, masks trained through the model |

In both couplings a method calls the same `model.instance`, `model.predict` and `model.locate`, and the
results pass through JSON, so it sees the same values. In-process, `model.handler` also gives what the
model's README lists for gradient methods, for pr-hetero-gnn `torch_model`, `graph_data(key)`,
`forward(data)` and `soft_forward(data, edge_weights, feature_weights)`. `soft_forward` is the soft
mask that matches the graph view's edits: a weight of 0 scores exactly as dropping the edge, or as
`mask_feature` on an input. CF² and CFExplainer need only `graph_data(key)` (with `edge_types`, `num_nodes` and
`data[relation].edge_index`) and `soft_forward`, which jitgnn has too. An in-process method needs its own packages
installed in the model's environment, and it usually needs a small adapter for each model it supports,
because every model exposes its internals differently. The experiment file can change the coupling of a
pair with `coupling = "in-process"`.

## The method side

The runner starts the method's `entry` with `--spec <spec.json>`. The spec holds the experiment and pair
names, the view, the keys to explain, the method's `params`, the output file, and how to reach the model.

A Python method passes one function to `run_explainer`:

```python
from cfstudy.protocol import run_explainer

def explain_one(model, key, ctx):
    # ctx.view, ctx.threshold, ctx.params, ctx.info (the model's info), ctx.original_score
    ...
    return {"found": True, "edits": [...], "final_score": 0.31}

if __name__ == "__main__":
    run_explainer(explain_one)
```

`run_explainer` connects to the model, skips instances that already have a record, and scores each
instance unchanged first. It explains only flagged instances unless `params` says
`only_flagged = false`, and records the rest as skipped. It catches a failure in one instance, records
it and goes on. It stops if the model process dies. When an explanation is found and the model offers
`locate`, it adds the locations.

Two rules keep results comparable. A random method takes its seed from `params["seed"]`. And the
original score's model call is not counted in the method's cost.

## Records

`explanations.jsonl` has one record per instance:

| Field | Set by | Meaning |
|---|---|---|
| `key`, `model`, `explainer`, `view` | harness | what was explained, by what |
| `threshold`, `original_score` | harness | the decision threshold and the unedited score |
| `found` | method | whether the method flipped the prediction |
| `edits` | method | the counterfactual: the edit set that was applied |
| `final_score` | method | the score after the edits |
| `calls`, `scored`, `seconds` | harness | the cost: predict requests, edited versions scored, wall-clock time |
| `locations` | harness | where the edits land, when found and the model can locate |
| `skipped` | harness | why an instance was not explained, for example `not flagged` |
| `error` | harness | why explaining an instance failed |
| anything else | method | extra detail, such as the number of search steps |

`python -m cfstudy summary` turns records into first numbers per pair: validity, the median number of
edits, the median score drop, the cost and the share of explanations that land on code. The other
measures in section 7 of the methods report (minimality, necessity and sufficiency, fix proximity,
plausibility, stability) need further model calls or the answer key, and come with the study's scoring
scripts.
