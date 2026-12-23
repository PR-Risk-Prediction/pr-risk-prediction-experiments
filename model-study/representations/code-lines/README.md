# code-lines

One node per source line of the changed Java methods, from Joern: the extraction step of Phase 6. Joern and CodeBERT run
here once, and [code-graph](../code-graph/) makes the PDG, DFG and CFG graphs from the result.

```toml
[[representations]]
name = "lines"
builder = "code-lines"
params = { source = "@graphs-methods", hops = 2, granularity = "line", max_length = 64 }
```

**What Joern reads.** The head version of every changed Java file (the PR's new code), with the changed lines. A file
that the PR removes has no head, so deleted code is only in the method diffs.

**Which lines are nodes.** A line is a node when Joern has a statement node on it: a call, an identifier, a literal, a
local, a return, a control structure, a parameter and the like. Comments, braces, imports and annotations have none.
Joern's own entry, exit and output nodes are left out: they sit on a method's header line and get data edges from almost
every line, so they would join the whole method into one neighbourhood.

**Which lines are kept.** The changed lines and every line within `hops` steps of them, over the edges of all three kinds
and in both directions. The three graphs therefore share one set of lines and differ only in their edges.

**The edges**, lifted from Joern's nodes to lines, without self-loops:

| Kind | Joern edge | Means |
|---|---|---|
| `cfg` | CFG | control can go from one line to the next. It passes through the nodes Joern adds when it rewrites code (a for-each loop becomes iterator calls), so loops keep their back edge and exit |
| `cdg` | CDG | a line runs only if a control line (an `if`, a loop) decides so |
| `ddg` | REACHING_DEF | a value set on one line reaches a use on the other |

**What a line node holds**: 21 numbers and the CodeBERT embedding of its own text (`max_length` tokens).

| Columns | Meaning |
|---|---|
| `changed`, `added`, `modified` | changed in the PR; in a diff block that only adds lines, or that also removes some (git's grouping) |
| `distance_0`, `distance_1`, `distance_2` | steps from the nearest changed line |
| `kind_*` (15) | what Joern found on the line: parameter, local, assignment, call, return, if, loop, switch, try, throw, jump, literal, field, identifier, other |

**Its method** is the method node of the source graph whose head span holds the line (the innermost), else the file's
`<file-scope>` node, else none (`method_index = -1`, and no `in_method` edge).

**What it writes**: `lines/<owner>_<repo>/PR_<n>.pkl` per PR (`keys` as file index and line, `numbers`, `embedding`,
`method_index`, and `edges` of every kind as positions), `index.csv`, and `build.json` with the counts. Changed lines
without a statement node are counted by what they look like (comment, import, annotation, punctuation, blank, other).
Those that look like code are listed in `other_lines.csv`, to check by hand. `joern_invalid_cfg_methods` counts the
methods Joern warned have an invalid control-flow graph ("Found CDG edge starting at BLOCK node"), among the PRs Joern
read in this build. [The tracker's Joern tab](../../workbooks/experiments.toml) lists every problem met with Joern.

**Running it.** Java 21 and Joern 2.x: `local.toml` names the JDK under `[java] "21"` and the joern-cli folder under
`[env_vars] JOERN_HOME`. Joern runs in batches of about 300 files, `MS_JOERN_WORKERS` at a time (default 2, 6 GB of heap
each). What it exports is cached beside the corpus export (`data/<dataset>/joern-cache/<version>-<script digest>/`), so a
build that stops does not run Joern again. The cache keeps Joern's expression-level nodes and edges, so another grouping
than lines needs no new Joern run. `granularity` other than `"line"` stops with a pointer to the decision record.

The rules are in [lines.py](lines.py), the Joern side in [joern.py](joern.py) and [export.sc](export.sc). The tests run them
on a real Joern export of a small class (`tests/fixtures/code-lines/`).
