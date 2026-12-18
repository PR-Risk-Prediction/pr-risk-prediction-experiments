# Representations

A representation turns the corpus export into what a model reads: a table, one graph per PR, token
sequences, anything. Each folder is one builder with a `component.toml`, a build script and a README.

| Builder | Writes | Environment |
|---|---|---|
| [_template](_template/) | a one-column table, the smallest working builder to copy | standard library |
| [table](table/) | stored features by feature set (size, every column known at review, ...) | standard library |
| [stage1-table](stage1-table/) | the 41 inputs of our GNN, flattened as Stage 1's S2 did | PR_Risk_Main's |
| [prgraph](prgraph/) | a pointer to graphs PR_Risk_Main already built (A, B, S9, E) | standard library |

New code structures (AST, CFG, PDG, DFG, a different PR graph) start from the kit's
[mskit/code.py](../kit/mskit/code.py): the changed files, lines and methods of each PR.

The contract is in [docs/components.md](../docs/components.md): read the spec, write your files plus
`index.csv` (one row per PR: key, status, file) and `build.json`. The harness names the build folder after
the builder's code, its params and the export, so a change makes a new build instead of a stale one.
