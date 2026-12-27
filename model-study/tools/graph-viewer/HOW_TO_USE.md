# How to use the graph viewer

The viewer draws one PR's graph as an HTML page that you open in a browser. The page shows that PR in every version
of the graph the model study has built: its node types and edge types, what each node holds, and, for the newest
versions, the lines of code and the edges between them.

Run the commands from the `model-study/` folder, in Git Bash. On Linux, write `../.venv/bin/python` where a command
says `../.venv/Scripts/python.exe`.

## 1. Check that it is ready

```bash
cd pr-risk-prediction-experiments/model-study
../.venv/Scripts/python.exe -m modelstudy list | grep graph-viewer
```

The line should say `ready`. If it does not, add this to `local.toml` in the root of the repository and run it again.
If you have no `local.toml`, copy `local.example.toml` first.

```toml
[model-study.components."tools/graph-viewer"]
python = "../PR_Risk_Main/.venv/Scripts/python.exe"      # on Linux: ../PR_Risk_Main/.venv/bin/python
```

## 2. Draw a PR and open its page

```bash
../.venv/Scripts/python.exe -m modelstudy view experiments/code-512.toml --pr 10000
start runs/views/code-512/PR_10000.html
```

`start` opens the page in your browser. On Linux use `xdg-open`, on a Mac `open`. The command also prints the number
of nodes in each version it drew.

The experiment you name decides which versions are on the page:

| Experiment | Versions of the graph |
|---|---|
| `experiments/code-512.toml` | the PR, author, commit and file nodes, with the file diffs read at 128 and at 512 tokens |
| `experiments/code-methods.toml` | those two, Stage 2's graphs with their AST trees, and the method nodes |
| `experiments/code-graphs.toml` | all of those, and the line nodes with PDG, DFG or CFG edges |

A page draws the versions that are built on the machine you run it on, and lists the others as "not built on this
machine". The method and line graphs are on the department server, so step 4 draws them there.

## 3. More examples

Several PRs at once, one page each:

```bash
../.venv/Scripts/python.exe -m modelstudy view experiments/code-512.toml --pr 10835 --pr 11311
```

An experiment's versions, and Stage 2's graphs with their AST trees beside them:

```bash
../.venv/Scripts/python.exe -m modelstudy view experiments/code-512.toml --pr 11311 --graphs ../../PR_Risk_Main/study/graphs/kafka_S9
```

One folder of graphs without an experiment. The page goes to `runs/views/graphs/`:

```bash
../.venv/Scripts/python.exe -m modelstudy view --graphs ../../PR_Risk_Main/study/graphs/kafka_E --pr 11311
```

Pages in a folder you choose:

```bash
../.venv/Scripts/python.exe -m modelstudy view experiments/code-512.toml --pr 11311 --out runs/views/for-the-meeting
```

`python -m modelstudy view --help` lists every option.

## 4. Draw the method and line graphs

These are on the department server, so draw the page there and copy it to your machine. Run all of this on your own
machine, connected to the campus network or the VPN. `cse-fyp` is the server's name in `~/.ssh/config`, so use the
name you gave it.

```bash
ssh cse-fyp 'cd ~/model-study-p6/pr-risk-prediction-experiments/model-study && ~/model-study/venv-tools/bin/python -m modelstudy view experiments/code-graphs.toml --pr 11311'
mkdir -p runs/views/code-graphs
scp cse-fyp:/disk2/cse_g2/model-study-p6/runs/views/code-graphs/PR_11311.html runs/views/code-graphs/
start runs/views/code-graphs/PR_11311.html
```

Use the clone in `~/model-study-p6` and not another one on the server. Its `local.toml` points at the folder on
`/disk2` that holds these builds.

## 5. Choose a PR

Three to start with:

| PR | Size | Methods | Line nodes |
|---|---|---|---|
| 10835 | small | 3 | 19 |
| 11311 | medium | 25 | 138 |
| 10000 | large | 113 | 1,011 |

To find others, change the conditions in this script. As written, it lists validation PRs that a later fix touched
(label 1) with 5 to 15 method nodes:

```bash
../.venv/Scripts/python.exe - <<'EOF'
import csv, json
index = {r["pr"]: r for r in csv.DictReader(open("data/prism-kafka/export/index.csv", encoding="utf-8"))}
log = open("../../PR_Risk_Main/study/graphs/kafka_S9/build_summary.jsonl", encoding="utf-8")
built = {str(r["pr_number"]): r["nodes"] for r in map(json.loads, log) if r["status"] == "built"}
found = [(built[pr]["method"], pr, r["files"]) for pr, r in index.items()
         if pr in built and r["split"] == "val" and r["label"] == "1" and 5 <= built[pr]["method"] <= 15]
for methods, pr, files in sorted(found)[:10]:
    print(f"PR {pr}: {methods} methods, {files} files")
EOF
```

- A PR that changes no Java file has no method or line nodes. That is 1,216 of the 4,395 PRs, 9441 for example.
- If what you see will change the design of a graph, look at training (`train`) and validation (`val`) PRs only. The
  test PRs are kept for the final check.

## 6. Read the page

| To see | Open |
|---|---|
| what each version adds to the one before it | the **Versions** tab, which opens first. Click a box to open that version |
| the PR as a graph | a version's **Graph** tab. Click a node for its numbers and the text its embedding read. Tick edge types on or off |
| the lines of a method and the edges between them | the **Lines** tab of `graphs-pdg`, `graphs-dfg` or `graphs-cfg`. Pick a method in the list, then click a line |
| how the PDG, DFG and CFG differ | the **Lines** tab: tick the edges marked "not in this graph" |
| what a smaller neighbourhood around the change would keep | the **Lines** tab: "Keep lines within" 0, 1 or 2 steps |
| a method's AST tree | the **AST trees** tab of `kafka_S9` |
| every column of every node type, by name | a version's **Node and edge types** tab |

In a graph or a tree, scroll to zoom, drag to move and double-click to reset. "Show all" fits the whole drawing.

The page's address follows the view you have open, for example `PR_11311.html#graphs-cfg/lines`. Copy the address to
come back to that view later.

The [README](README.md#what-a-page-shows) explains each view and [every version of the
graph](README.md#the-graph-versions-of-the-model-study) in detail.

## 7. Save a figure

Every drawing has a **Save SVG** button. The file goes to your browser's downloads folder with a name such as
`PR_11311_graphs-cfg_graph.svg`. An SVG stays sharp at any size, so it suits a report.

Share saved figures rather than pages. A page holds the authors' e-mail addresses or logins. A saved figure calls
them author 1, author 2 and so on.

## 8. When something goes wrong

| What you see | What to do |
|---|---|
| `tools/graph-viewer runs in an environment that already exists. Name its interpreter in local.toml` | Do step 1 |
| `error: give an experiment file, or --graphs with a folder of graphs` | Name an experiment, or a folder with `--graphs` |
| `error: give the PR as owner/name#number` | Check the number after `--pr`. For Kafka a plain number is enough |
| No node counts under the PR in the terminal, and "this PR is not in the build" on the page | The PR is not one of the study's Kafka PRs. Choose one from step 5 |
| "not built on this machine" | The graphs are on another machine. For the method and line graphs, do step 4 |
| "This machine has no corpus export, so the page shows no code and no PR text" | Copy the export to `data/prism-kafka/export/`, then draw the page again |
| Columns named `x0`, `x1` and so on | PR_Risk_Main was not found. Set `pr_risk_main` under `[paths]` in `local.toml` |

## The other visualizer, in PR_Risk_Main

PR_Risk_Main has a visualizer of its own for the graphs built there. The two do different jobs, so each has its guide
in its own repository.

| | This viewer | PR_Risk_Main's `graph_visualization/` |
|---|---|---|
| Use it to | compare the versions of a PR's graph, and read the line graphs | look at one graph from PR_Risk_Main's own builds, also straight from MongoDB |
| You get | a page to click through, and SVG figures | PNG pictures and a text summary |
| Guide | this file | "Visualisation" in PR_Risk_Main's `HeterogeneousGraphBuilding/README.md` |
