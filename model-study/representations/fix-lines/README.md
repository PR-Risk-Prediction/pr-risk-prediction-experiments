# fix-lines

The pairs of a code graph: the graphs of a [fix-pairs](../fix-pairs/) build with line nodes added, so that a model of a
PDG, DFG or CFG can learn from code before and after a bug fix.

```toml
[[representations]]
name = "fix-lines"
builder = "fix-lines"
params = { source = "@pdg", pairs = "@fix-pairs", cases = "@fix-cases" }
```

- **`source`** is the code graph build that the model trains on. Its lines and links say how the new ones are made.
- **`pairs`** has the method graphs of every version, and **`cases`** the edited files behind them.

Joern reads the Java files of every version again, because an edit moves lines and changes links. The work is done by
[line_nodes.py](../../tools/fix-replay/line_nodes.py), which the fix replay uses too, and both share Joern's cache.

**Joern needs the right company.** Some of its data links depend on whether it can see the method that a line calls, so
they change a little with the other files it reads at the same time. A batch therefore holds all changed Java files of a
PR, one version of each PR, and other PRs beside it, as in the build of the code graphs. Every PR's version without an
edit is compared with its stored graph. `build.json` says under `came_back` how many lines and links differ, and a PR
that loses more than 5% of its lines is left out.

It writes what fix-pairs writes, so [hetero-gnn-compared](../../models/hetero-gnn-compared/) takes either. It needs Joern,
Java 21 and a GPU, but no clone. `MS_JOERN_WORKERS` sets how many Joerns run at once (default 2, 6 GB of heap each).
