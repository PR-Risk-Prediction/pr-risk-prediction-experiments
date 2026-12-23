# graph-viewer: a PR's graph in every version an experiment builds

The viewer draws one PR's graph as each build of an experiment made it, in build order, as one HTML page. It shows
what each version adds to the one before it, every node type and edge type with its features, and, for Phase 6,
the lines of each method with their control-flow and dependence edges. A page holds its data and its drawing code, so
it opens in any browser and can be copied to another machine.

It replaces neither PR_Risk_Main's `graph_visualization/` nor its PNGs: that one draws PR_Risk_Main's own builds, and
its layout and ast trees are copied here (`graphview.py` says from where).

## Run it

From `model-study/`, with the tooling environment, as for every other command:

```bash
python -m modelstudy view experiments/code-512.toml --pr 10000                  # the versions of one experiment
python -m modelstudy view experiments/code-graphs.toml --pr 11311 --pr 10835    # several PRs, one page each
python -m modelstudy view --graphs ../../PR_Risk_Main/study/graphs/kafka_S9 --pr 10000   # any folder of graphs
```

- `--pr` takes a PR number, or `owner/name#number` in a dataset of several repositories.
- `--graphs` adds a folder of graphs to an experiment's versions, or draws it on its own.
- Pages go to `<runs>/views/<experiment>/PR_<n>.html`, or to `--out`. Open one in a browser.

The page draws the versions built on this machine and lists the others as not built. The Phase 6 builds are on the
department server, so draw those PRs there and copy the pages back:

```bash
# on the server, in ~/model-study-p6/pr-risk-prediction-experiments/model-study
~/model-study/venv-tools/bin/python -m modelstudy view experiments/code-graphs.toml --pr 11311
# on the laptop
scp cse-fyp:/disk2/cse_g2/model-study-p6/runs/views/code-graphs/PR_11311.html .
```

The viewer runs in an environment with numpy, as the graph pickles need. Name it in local.toml:

```toml
[model-study.components."tools/graph-viewer"]
python = "../PR_Risk_Main/.venv/Scripts/python.exe"      # on Linux: ../PR_Risk_Main/.venv/bin/python
```

It also reads the corpus export, for the code and the PR text, and PR_Risk_Main's `graph_schema.py`, for the names of
the columns. Without them the page still draws, without code text or with unnamed columns, and says so.

## What a page shows

- **Versions.** The builds as boxes in build order, an arrow from each build to the builds that read it. Two tables
  give each version's node types (this PR's count, then named numbers + embedding values per node) and edge types.
  The list below them says what each version adds to its source.
- **A tab per version**, with four views:
  - **Graph.** The PR and its authors, then commits, files and methods, in layers. A layer over 30 nodes per PR keeps
    its most connected nodes and folds the rest into one "+N" node. Click a node to see what it holds: its stored
    numbers by name (raw, before the trainer normalises them) and the text its embedding read (the PR title and body,
    a commit message, a file's diff, or a method's old and new lines). Tick edge types on and off.
  - **Lines** (Phase 6 versions). Per method, its code with the line nodes shaded by their steps from the change, `+`
    for an added line and `~` for a modified one, and an arc for each edge between two lines. The edge kinds this
    variant leaves out can be shown too, from the line build, to compare the variants. "Keep lines within" shows what
    a build with fewer hops would keep: the lines within that many steps and the edges between them, exactly. Click
    a line for its 21 numbers and its edges of each kind.
  - **AST trees** (Stage 2's S9 graphs). Per method, its ast nodes as a tree, coloured by edit action and marked
    `+ - ~ >`. A tree over 150 nodes folds its unchanged parts first.
  - **Node and edge types.** Every node type with its columns by name and what its embedding is, every edge type with
    its count, and which edge types are the `rev_` copies of others.
- **Save SVG** on every drawing writes a vector file with the page's colours, for reports and slides.

Authors are stored by e-mail address or login. The drawings call them author 1, author 2 and so on, so a saved figure
names nobody; only the details of a clicked author node show the identifier. A page holds that identifier, so share
saved figures rather than pages.

## The graph versions of the model study

`experiments/code-graphs.toml` builds every version of the study so far. Each one is the one before it plus one step:

| Version | Builder | Made from | What it adds |
|---|---|---|---|
| graphs-128 | `prgraph` | PR_Risk_Main's `study/graphs/kafka_E`, read in place | The seniors' graph, config E. PR, author, commit and file nodes. The PR, commit and file nodes carry 768 CodeBERT values of their text, read at 128 tokens |
| graphs-512 | `file-diff` | graphs-128 | The same graph with each file's diff embedded again at 512 tokens |
| kafka_S9 | (Stage 2, PR_Risk_Main) | built elsewhere, an input | Stage 2's graphs: method nodes with 39 numbers and their ast nodes, without any CodeBERT values. graphs-methods takes only its method nodes |
| graphs-methods | `method-diff` | graphs-512 and kafka_S9 | S9's method nodes, each with its 39 numbers and 768 CodeBERT values of its own diff at 512 tokens, and `method part_of file`. No ast nodes |
| lines | `code-lines` | graphs-methods | Not a graph: per PR, the line nodes Joern gives (below) with all three edge kinds, so Joern and CodeBERT run once for the three variants |
| graphs-pdg, -dfg, -cfg | `code-graph` | graphs-methods and lines | The line nodes (`stmt`), each with 21 numbers and 768 CodeBERT values of its text at 64 tokens, `stmt in_method method`, and one variant's line edges: PDG `cdg` and `ddg`, DFG `ddg`, CFG `cfg` |
| pdg, dfg, cfg | `pr-extras` | graphs-pdg, -dfg, -cfg | The same graph files, until a feature spec adds PR columns |

**Line nodes.** Joern reads the head version of each changed Java file. A changed line with a statement node is a line
node, and so is every line within two steps of one over control flow, control dependence and data dependence, both
ways. Its 21 numbers are `changed`, `added`, `modified`, its distance from the change (`distance_0` to `distance_2`)
and 15 statement kinds (`kind_call`, `kind_if` and so on). `docs/decisions.md` (14 to 23) gives the reasons, and the
tracker's Joern tab what Joern got wrong.

**Edges.** Every relation except `file relates_to file` and `pr similar_to pr` also has a `rev_` copy pointing the
other way, and the model reads each copy as a relation of its own.

**Standardised** models (S1 to S4, M1 to M4, G1 to G6) read the same graph files. The trainer standardises the
embedding columns when it loads them: it is a training setting, not a graph version.

PR 11311 (validation, label 1) in each version, as its page counts them. A cell is the number of nodes and, in
brackets, what each one carries: named numbers + embedding values.

| Node type | graphs-128 | graphs-512 | kafka_S9 | graphs-methods | graphs-pdg | graphs-dfg | graphs-cfg |
|---|---|---|---|---|---|---|---|
| PR | 1 (13 + 768) | 1 (13 + 768) | 1 (13) | 1 (13 + 768) | 1 (13 + 768) | 1 (13 + 768) | 1 (13 + 768) |
| author | 1 (8) | 1 (8) | 1 (8) | 1 (8) | 1 (8) | 1 (8) | 1 (8) |
| commit | 7 (10 + 768) | 7 (10 + 768) | 7 (10) | 7 (10 + 768) | 7 (10 + 768) | 7 (10 + 768) | 7 (10 + 768) |
| file | 6 (10 + 768) | 6 (10 + 768) | 6 (10) | 6 (10 + 768) | 6 (10 + 768) | 6 (10 + 768) | 6 (10 + 768) |
| method | | | 25 (39) | 25 (39 + 768) | 25 (39 + 768) | 25 (39 + 768) | 25 (39 + 768) |
| ast | | | 588 (10) | | | | |
| line (`stmt`) | | | | | 138 (21 + 768) | 138 (21 + 768) | 138 (21 + 768) |

| Edge type | graphs-128 | graphs-512 | kafka_S9 | graphs-methods | graphs-pdg | graphs-dfg | graphs-cfg |
|---|---|---|---|---|---|---|---|
| file modified_by commit | 10 | 10 | 10 | 10 | 10 | 10 | 10 |
| commit belongs_to pr | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| author authored commit | 7 | 7 | 7 | 7 | 7 | 7 | 7 |
| author created pr | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| ast child_of ast | | | 581 | | | | |
| ast in_method method | | | 588 | | | | |
| method part_of file | | | 25 | 25 | 25 | 25 | 25 |
| stmt cdg stmt | | | | | 7 | | |
| stmt ddg stmt | | | | | 142 | 142 | |
| stmt cfg stmt | | | | | | | 105 |
| stmt in_method method | | | | | 137 | 137 | 137 |

One of the 138 lines is in no method node, so it has no `in_method` edge. Every edge type in the table except
`file relates_to file` (none in this PR) also has its `rev_` copy.

## Files

| File | What it does |
|---|---|
| `view.py` | reads the spec `python -m modelstudy view` writes, finds each version's file for the PR, writes the pages |
| `graphview.py` | turns one graph into what the page draws: schema, layers, node details, line and ast views. numpy only |
| `page.py` | puts the styles, the drawing code and the data into one HTML file |
| `assets/` | the page: `viewer.html`, `viewer.css`, `viewer.js` (plain JavaScript, no library) |

Tests: `tests/test_ms_view_command.py` (the harness side) and `tests/test_ms_viewer.py` (a graph with every node type).

## Limits

- One PR per page. A PR with thousands of lines makes a page of a few MB.
- The code is the head version from the export, as Joern read it, so a removed method has no lines to show.
- The ast trees name their kinds only with PR_Risk_Main's `ast_pipeline/java_kinds.json` of the digest the graphs were
  built with. Otherwise they show kind numbers.
- The colours are the validated reference palette of the data-visualisation guide, in its fixed order. Every colour
  comes with a label or a symbol.
