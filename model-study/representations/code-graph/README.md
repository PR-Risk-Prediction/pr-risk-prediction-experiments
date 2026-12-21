# code-graph

A graph build whose statement nodes are the source lines of the changed Java methods, joined by Joern's control flow,
control dependence and data flow edges. It is Phase 6 of the model study.

```toml
[[representations]]
name = "graphs-pdg"
builder = "code-graph"
params = { source = "@graphs-methods", edges = "pdg" }     # "dfg" or "cfg" for the other two
```

- **The source** is a graph build with method nodes (`graphs-methods`, the output of `method-diff`). The build adds a
  `stmt` node type, the relations `cdg`, `ddg` and `cfg` (the ones `edges` names, each also reversed) and `in_method` /
  `rev_in_method` to the method nodes. Nothing else in the graph changes.
- **Joern** runs on the head version of each changed Java file whose content is stored: `joern-parse --language javasrc`
  and `joern-export --repr=all --format=neo4jcsv` on batches of about 50 PRs (`batch_prs`). If Joern fails on a batch, the
  batch is halved until the failing file is alone; that file gets a `failed` status and its PR is left out of the build,
  with the file and the reason in `index.csv`. `files.csv` lists every file looked at: `ok`, `no methods`,
  `head version not stored`, or the failure.
- **The cache** keeps Joern's expression-level nodes and edges, one gzip JSON file per head version, named by the
  SHA-1 of the content, in `joern-cache/` beside the dataset's `reps/` folder (`cache` overrides it). The three edge
  choices, a rebuild with other `hops`, and a coarser or finer node all read it, so Joern runs once per file. Failures
  are not cached.
- **A line is a node** when Joern has an expression node on it that takes part in the control flow, the control
  dependence or the data flow of a method, or is the method's own signature. `granularity = "line"` is the only value
  (decisions.md, number 8); the cache is what would make another one cheap.
- **Which lines are kept:** the changed lines of the head version that have a node (distance 0) and every line within
  `hops` steps (2) of them over the union of the three edge kinds, each taken both ways. All edge choices share one set
  of nodes. Changed lines with no node (comments, imports, fields outside a method) are counted in
  `build.json` as `changed_lines_without_node`.
- **The edges:** `cfg` is control flow, `cdg` control dependence (Joern's CDG), `ddg` data dependence (Joern's
  REACHING_DEF). Only edges between different lines are kept. PDG is `cdg` and `ddg`, DFG is `ddg`, CFG is `cfg`.
  Edges to a method's return node are dropped: they would join every return to the signature.
- **What a node holds:** nine numbers (`linegraph.COLUMNS`) then the CodeBERT embedding of the line's text, 64 tokens:
  `changed` (distance 0), `added` and `modified` (a changed line in a block the diff replaced is modified, the rest
  added; approximate), `distance` (0, 1, 2) and the kind of the line, one of signature, control, return, assignment
  or call. A line of another kind has none of the five. The text is the physical line, trimmed.
- **Where it sits in the graph:** each line joins the method node of the source graph that owns it, the innermost whose
  head span holds the line, or the file's `<file-scope>` node. A line no node owns is dropped and counted
  (`lines_without_method`). `graph["stmt"]["lines"]` (the line in the head file) and `["method_index"]` are kept for the
  counterfactual step.
- **Needs** PR_Risk_Main's environment, the corpus export, `microsoft/codebert-base` in the Hugging Face cache, a JDK
  (`[java] "21"`) and Joern (`[tools] joern = <the joern-cli folder>` in local.toml). The harness gives the builder
  `JOERN_HOME`. If the export has methods but no data flow edge, the build stops: the data flow pass did not run.

`show.py` prints one PR's lines and edges as text, to check them by hand against the source.
