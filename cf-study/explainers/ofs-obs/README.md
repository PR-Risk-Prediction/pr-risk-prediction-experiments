# OFS/OBS with heterogeneous graph-domain compatibility

One black-box explainer runs Abrate and Bonchi's OFS followed by OBS against any compatible binary
graph classifier. It reads the graph and domain from the adapter, sends edit sets to `predict`, and
uses the model's own threshold. The same search runs on the paper's simple undirected graph space,
on directed graphs, and on heterogeneous graphs. The latter two extend the domain of eligible edges.
No model-specific code, packages or training artifacts are required. [Paper, §§3–5](https://arxiv.org/pdf/2106.08640)

## Source and fidelity review

The authors' repository was inspected at `bc171954d6f046325967c62df52129604d37fba9`. It contains
one notebook, `code/CS_ADHD_Contrast_SVM.ipynb`. The tree and notebook contain no express software
reuse grant and GitHub reports no license. We independently implemented the published pseudocode.
The notebook was inspected as source. No upstream code or datasets are distributed with this
component. [Pinned tree](https://github.com/carlo-abrate/CounterfactualGraphs/tree/bc171954d6f046325967c62df52129604d37fba9) · [Pinned notebook](https://github.com/carlo-abrate/CounterfactualGraphs/blob/bc171954d6f046325967c62df52129604d37fba9/code/CS_ADHD_Contrast_SVM.ipynb)

| Aspect | Paper and notebook | Behavior in this component |
|---|---|---|
| Graph space and distance | Section 3 uses one binary coordinate per unordered pair of distinct vertices. Distance is the size of the edge-set symmetric difference. Notebook cell 9 sums the absolute difference of the two adjacency matrices and divides by two. | The reference domain includes every unordered pair. The declared-schema extension counts one edit per differing logical typed edge. |
| OFS | Algorithm 1 chooses addition or removal with equal probability **for each edit**, draws uniformly from unused pairs of that kind and queries after each group of k changes. The notebook lists OFS but has no executable forward function. | OFS stops on a flip or after eta complete group queries. The study adds a stop when the coin selects an empty pool. |
| OBS | Algorithm 2 samples uniformly from the current difference pool and clamps k to its size. A flip accepts the trial, increases k and resets the pool. A rejected multi-edge trial decreases k. A rejected singleton leaves the pool until a later success. | Removed the shortcut at distance one. Every proposed graph is queried, including the original and repeated candidates. OBS stops on an empty pool or its own query limit and returns its last verified counterfactual. |
| Parameters | Section 5 uses k = 5 and eta = 2000 **per phase**, over five runs. | Each phase starts with the same k and a fresh eta. Removed the shared budget, forward edit cap and separate modes. |

Cell numbers are zero-based and include Markdown. Cells 42–43 and 48 initialize the notebook's
backward experiment from a dataset lookup. Cells 46–48 define and call `get_change_list` and
`bb`. That implementation shuffles a queue once, appends failed multi-edge groups to its tail,
adjusts the nominal group size, and also stops at distance one. Cells 55–58 implement a further
multi-pass variant (`k_back_search`, `k_backward`). Both drivers call defaults of 5 and 2000.
The notebook and Algorithm 2 can therefore make different queries. This reproduction follows the
paper consistently for both phases. [Notebook](https://github.com/carlo-abrate/CounterfactualGraphs/blob/bc171954d6f046325967c62df52129604d37fba9/code/CS_ADHD_Contrast_SVM.ipynb)

**Empty-pool rule (study adaptation).** Algorithm 1 leaves a draw from an empty pool undefined.
We stop as soon as the coin selects an exhausted pool, even if the other pool has edges left.
This preserves the coin distribution and the schedule of one query per complete group. OFS
discards any incomplete group and skips OBS. A stop during group 3 therefore costs two queries.

The record has `found=false`, `stop_reason="forward_pool_empty"` and `empty_pool` set to
`"addition"` or `"deletion"`. The returned edit list is empty and the final score is the baseline.
The summary counts this as an unsuccessful explanation. It establishes only that this trajectory
ended before a flip. Exhausting the query budget yields `forward_budget` with `empty_pool=null`.
In OBS, `backward_empty_pool` indicates that refinement finished with a verified counterfactual.

## What changes across domains

For each instance, let U be the universe of independently toggleable logical edges, and E the subset
present in the input. An OFS coin draw selects additions from U minus E or deletions from E. In either
pool only previously unused edges can be drawn. Conditional on the coin and a nonempty pool of m
edges, each has probability 1/m. Families with more remaining edges therefore receive more draws
in expectation. Sampling families uniformly first would give a different distribution. OBS operates
on the symmetric difference of two subsets of U. Its sampling, acceptance and retry rules are
identical across adapters.

| Declared relationship | Coordinates in U, before optional loops |
|---|---|
| One undirected relation on n vertices | All n(n−1)/2 distinct unordered pairs. This recovers the published domain. |
| Directed relation within one type | All n(n−1) ordered pairs. Opposite arcs can vary independently. |
| Relation between two distinct types | The Cartesian product of the two node sets. The triplet fixes the endpoint order on the wire, including for an undirected family. |
| Multiple relations | Each family has its own coordinates. Two relation labels can connect the same nodes independently. A declared paired inverse adds zero coordinates. |

Each enabled same-type loop contributes one coordinate per vertex. Unspecified relation types
contribute none. For example, when two authors have no supported author–author relation, their pair
cannot be sampled. Renumbering a typed graph as a single untyped vertex set would introduce such
impossible edges and could collapse separate relation labels or directions. The typed extension
uses the complete adapter-declared domain, including its currently absent edges. Consequently the
move probabilities and attainable counterfactuals can differ from the paper even with the same
coin, k and eta. The distance remains the cardinality of the symmetric difference, extended to
logical typed edges. Compare distances and budgets with the domain recorded for each model.

## Adapter interface

The shared transport already provides `info`, `instance`, `predict` and optional `locate`.
The following domain declarations, addition payload and atomic edit semantics were first a
component-local proposal exercised by the mock adapters. The shared contract has since adopted them
for the graph view, and [pr-hetero-gnn](../../models/pr-hetero-gnn/) implements them (see the handoff
below). [Shared contract](../../docs/contract.md)

### Declare the domain in `info()`

Keep `views = ["graph"]`, a finite probability `threshold`, and `edit_ops` including both
`add_edge` and `drop_edge`. These operations must apply independently to every coordinate in U.
Choose one of two declarations.

- `graph_domain = "simple_undirected"` is the existing compact declaration. The instance supplies
  one node type and one relation store, including an explicitly empty store for an edgeless graph.
  All distinct unordered pairs are eligible. Storage may contain either orientation or both.
- `graph_domain = "typed_relations"` supplies an exhaustive `relations` list. Declare each logical
  family once, even when it has no physical rows. This form also describes a homogeneous directed
  graph or a homogeneous undirected graph. The following example describes two families.

```json
{
  "name": "example",
  "views": ["graph"],
  "graph_domain": "typed_relations",
  "threshold": 0.7,
  "edit_ops": ["add_edge", "drop_edge"],
  "relations": [
    {"relation":["object","visits","place"], "directed":true,
     "reverse":["place","receives","object"]},
    {"relation":["object","neighbor","object"], "directed":false, "storage":"mirrored"}
  ]
}
```

A triplet is `[source_type, name, destination_type]`. `directed` is required. Optional `self_loops`
defaults to false and applies to same-type pairs. Optional `reverse` names a distinct physical
store that must always contain the exact transpose of the primary rows. The wrapper validates this
by endpoints, independent of row order. Two separately editable relations must be declared as two
families. Names such as `rev_` have no special meaning.

`storage` defaults to `"single"`, one row per logical edge in the primary store. For an undirected
same-type family, either orientation can represent that edge. Use `"mirrored"` when both directions
must be present in that store. A mirrored self-loop has one row. A cross-type undirected family uses
its primary triplet's endpoint order and can declare another store as its reverse. Unknown family
fields, parallel edges, duplicate store ownership and inconsistent inverse or mirror rows produce
errors. An adapter with additional legality constraints, independently mutable parallel edges or
required edits to features/nodes cannot advertise this interface as defined.

### Return a full instance

```json
{
  "nodes":{"object":2,"place":1},
  "node_ids":{"object":[100,20],"place":["north"]},
  "edges":{"object,visits,place":1,"place,receives,object":1},
  "edge_lists":{"object,visits,place":[[20,"north"]],"place,receives,object":[["north",20]]}
}
```

The wrapper requests `instance(key, "graph", detail="full")`. Include all declared endpoint types
in `nodes`, including zero counts. IDs are scoped by node type. Without `node_ids`, the IDs of each
type are the integers from zero through count−1. With `node_ids`, provide a stable ordered list of
unique string or integer IDs for every type. Edge rows and additions use those exact IDs.
Counts in `edges` and lists in `edge_lists` describe matching physical stores. In the typed form
an empty store may be omitted from both maps. The absent neighbor store above still contributes
one possible addition. Endpoints, metadata and counts are validated before the first candidate query.

### Apply and score edit sets

The wrapper sends the entire difference from the original in one `predict(key, "graph", [edits])`
request. For the example above, a possible edit set is

```json
[
  {"op":"drop_edge","relation":["object","visits","place"],"index":0},
  {"op":"add_edge","relation":["object","neighbor","object"],"endpoints":[100,20]}
]
```

A deletion uses the original physical row index in the primary store. For mirrored rows either
representative must delete the logical edge. The adapter applies all edits atomically, updating
mirrored and paired rows and any deterministic edge attributes together. Node identities, features
and target identity stay fixed. The adapter must score every declared candidate, including empty or
disconnected graphs, and return one finite probability per edit set. An empty edit set scores the
original. Optional `locate` may map both kinds of edits to files if such a mapping exists.

## Implementation and records

- `domain.py` constructs the universe from declared families and instance node IDs. Each search
  coordinate contains a primary relation and two type-local positions. It orders families by
  triplet and vertices by their adapter-supplied position. The iterator visits each coordinate
  once. OFS draws the unused additions without listing them, because a graph of 6,000 nodes has 18
  million. It draws what it would draw from the list.
- `perturbations.py` validates physical rows, canonicalizes logical edges and serializes additions
  and deletions. `search.py` consumes only an edge universe, an immutable original edge set, an RNG
  and a binary classification callback. Its original `ofs(order, ...)` reference entry delegates to
  the same forward search using unordered pairs.
- `explain.py` runs that pipeline for every adapter. The harness supplies baseline, timing and
  localization. Trials that tie the original model threshold are flagged. Successful records keep
  the last verified score. For completed searches, `graph_domain`, `eligible_edges` and
  `original_logical_edges` describe the search space, and `forward_scored`, `backward_scored`,
  `forward_distance` and final `distance` describe the search. The harness records incompatible
  inputs and prediction failures as errors.

Parameters are `k = 5` and `eta = 2000` by default, both positive integers. An optional integer
`seed` initializes one RNG per instance, continuous across phases. Reproduce a trajectory with the
same ordered node identities, primary relation definitions, model, parameters and Python version.
Five distinct pair names/seeds allow five repeated draws in the existing runner.

On graphs with thousands of links, run it inside the model's process (`coupling = "in-process"` in the
pair, as [jitgnn-ofs-obs.toml](../../experiments/jitgnn-ofs-obs.toml) does). Late trials carry thousands
of edits, and sending them to another process takes longer than scoring them. The results are the same.

## Independent verification

From the repository root with the tooling Python active, run

```sh
python -m pytest cf-study/tests/test_ofs_obs.py cf-study/tests/test_ofs_obs_domains.py
python -m ruff check .
cd cf-study
python -m cfstudy check
python -m cfstudy list
```

The five-model subprocess test uses the same entry point and settings (k = 2, eta = 1 per phase,
seed = 0). Every compatible mock flips only when a candidate contains both an addition and a
deletion. The following outcomes describe synthetic classifiers.

| Mock domain | Eligible logical edges | Original → final score | Forward / backward queries |
|---|---:|---|---|
| Homogeneous undirected | 10 | 0.7 → 0.6 | 1 / 1 |
| Homogeneous directed | 6 | 0.7 → 0.4 | 1 / 1 |
| Heterogeneous | 9 | 0.7 → 0.4 | 1 / 1 |
| Heterogeneous with a paired reverse store | 9 | 0.7 → 0.4 | 1 / 1 |
| Deletion-only adapter | — | Incompatible operation set | 0 candidate queries |

Reference tests cover the published homogeneous trajectories, per-phase limits and all 1,024
five-vertex undirected graphs. Additional tests exhaustively round-trip the directed and typed mock
domains, check the sampled pools, replay seeded queries and verify inverse/mirror consistency. In
a separate paired-reverse test, OBS reduced a four-edit forward flip to two edits. Replaying the
returned mixed edit set against the mock produced its reported score of 0.4.

## HeteroPR handoff

[pr-hetero-gnn](../../models/pr-hetero-gnn/) declares this interface. For a run of the previous team's
code-embedding model (PR_Risk_Main config E or E_kafka) it declares six families, each relationship
once: file to commit, commit to PR, author to commit and author to PR, each with its `rev_` store as
`reverse`, and file to file and PR to PR as `mirrored`. Method and ast relations are not declared. Node
IDs are the integer positions. All 4,395 Kafka dev graphs satisfy the declaration: no parallel edges,
every `rev_` store the exact transpose of its relation, and file to file links always in both
directions. The adapter accepts `endpoints` additions and applies each edit set atomically, reverse or
mirrored row included. We retain all six declared families, including file-to-file links. Although
these links cannot reach this model's `pr_only` readout in two layers, filtering by model internals
would change the sampling distribution and introduce architecture-specific knowledge.

In the first Kafka smoke run, before the empty-pool rule, 10 of the first 30 test PRs were flagged
(`E_kafka` seed 42, `experiments/ofs-obs-kafka-smoke.toml`, k = 5, eta = 2000, search seed 0).
Five yielded counterfactuals at distances 1, 1, 1, 2 and 4 in under two seconds each. All final edits
were removals. Three removed only the PR's author link, and a fourth also removed that link.
The other five raised `UndefinedForwardDraw` on three addition draws and two deletion draws.
Those historical records predate the new stop reason. [Original run and review](https://github.com/PR-Risk-Prediction/pr-risk-prediction-experiments/pull/4#issuecomment-7670448971)
