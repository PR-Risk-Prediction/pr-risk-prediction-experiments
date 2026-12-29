# Representations

A representation turns the corpus export into what a model reads: a table, one graph per PR, token
sequences, anything. Each folder is one builder with a `component.toml`, a build script and a README.

| Builder | Writes | Environment |
|---|---|---|
| [_template](_template/) | a one-column table, the smallest working builder to copy | standard library |
| [table](table/) | stored features by feature set (size, every column known at review, ...) | standard library |
| [stage1-table](stage1-table/) | the 41 inputs of our GNN, flattened as Stage 1's S2 did | PR_Risk_Main's |
| [prgraph](prgraph/) | a pointer to graphs PR_Risk_Main already built (A, B, S9, E) | standard library |
| [file-diff](file-diff/) | a graph build with every file's diff embedded again at a longer CodeBERT window | PR_Risk_Main's |
| [code-lines](code-lines/) | one node per source line of the changed Java methods, with Joern's edges and CodeBERT text | PR_Risk_Main's, Java 21, Joern |
| [code-graph](code-graph/) | a method graph with those lines, joined by one variant's edges (PDG, DFG or CFG) | PR_Risk_Main's |
| [pr-extras](pr-extras/) | a graph build with a feature spec's extra stored columns on the PR node; the last step of every graph chain | PR_Risk_Main's |
| [fix-cases](fix-cases/) | the edited files of the buggy training PRs: with a later bug fix put in, and with other edits of its size | PR_Risk_Main's, and the clone |
| [fix-pairs](fix-pairs/) | the graphs of those PRs before and after each edit, for a model that learns from fixes | PR_Risk_Main's |
| [fix-lines](fix-lines/) | the same pairs with line nodes, for a model of a code graph | PR_Risk_Main's, with Joern |

A build can read another one: `params = { source = "@files512" }` names a representation of the same experiment.
The harness builds the source first, and a change in it makes a new build here. Graph builders read and write
pickles through [mskit/graphs.py](../kit/mskit/graphs.py), which keeps each graph's build record and declares what
was added, as PR_Risk_Main's loader requires.

New code structures (AST, CFG, PDG, DFG, a different PR graph) start from the kit's
[mskit/code.py](../kit/mskit/code.py): the changed files, lines and methods of each PR.

The contract is in [docs/components.md](../docs/components.md): read the spec, write your files plus
`index.csv` (one row per PR: key, status, file) and `build.json`. The harness names the build folder after
the builder's code, its params and the export, so a change makes a new build instead of a stale one.
