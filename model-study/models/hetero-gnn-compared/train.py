"""Train hetero-gnn and also show it PRs before and after a later bug fix (docs/decisions.md, 47 to 49).

    inputs:
      the graphs to train on, then a fix-pairs build of the same graphs
    params:
      comparison_weight   how much the comparisons together count, where 1 is as much as the labels together (default 1)
      comparison_margin   how much lower the fixed version has to score, before the softmax (default 0.5)
      ...                 any param of models/hetero-gnn

choose.py picks the comparisons this run may use and writes comparisons.csv. Then hetero-gnn's own train.py runs with
that file as one more option of PR_Risk_Main's train_gnn.py, whose graph_training/comparisons.py holds the loss.
run.json also gets the record of which fixes were used, and what was measured after each epoch.
"""

import csv
import json
import os
import subprocess
import sys

import choose

from mskit.outputs import write_json
from mskit.spec import load, read_csv

PAIRS = "fix-pairs"
HETERO_GNN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hetero-gnn")


def split_inputs(inputs):
    """(the graphs, the edited versions of them) from a cell's inputs, which name the graphs first."""
    pairs = [item for item in inputs if item["builder"] == PAIRS]
    graphs = [item for item in inputs if item["builder"] != PAIRS]
    if len(pairs) != 1 or len(graphs) != 1 or inputs[0]["builder"] == PAIRS:
        raise SystemExit(f'this model takes two inputs, the graphs and then a {PAIRS} build of them, for example '
                         f'inputs = ["methods", "fix-pairs"]')
    return graphs[0], pairs[0]


def main():
    spec = load()
    root = os.environ.get("PRRISK_MAIN")
    if not root or not os.path.isfile(os.path.join(root, "HeterogeneousGraphBuilding", "graph_training",
                                                   "comparisons.py")):
        raise SystemExit("this model needs a PR_Risk_Main whose train_gnn.py has --comparisons. Set [paths] "
                         "pr_risk_main in local.toml, or update that checkout.")
    graphs, pairs = split_inputs(spec.get("inputs") or [])
    rows, used = choose.choose(read_csv(os.path.join(pairs["dir"], "versions.csv")),
                               read_csv(os.path.join(pairs["dir"], "fixes.csv")), spec.slice_rows(),
                               spec.get("scored") or "val")
    if not used["train"]["used"]:
        raise SystemExit(f"no fix may be used for this slice: {used}")
    print(f"fixes to learn from: {used}", flush=True)
    listed = os.path.join(spec.out, "comparisons.csv")
    with open(listed, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=choose.FIELDS)
        writer.writeheader()
        writer.writerows({**row, "file": os.path.join(pairs["dir"], row["file"])} for row in rows)

    inner = os.path.join(spec.out, "gnn-spec.json")
    write_json(inner, {**spec, "inputs": [graphs], "params": {**spec.params, "comparisons": listed}})
    code = subprocess.run([sys.executable, "train.py", "--spec", inner], cwd=HETERO_GNN).returncode
    if code:
        raise SystemExit(f"hetero-gnn's train.py failed with exit code {code}")
    path = os.path.join(spec.out, "run.json")
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    with open(os.path.join(spec.out, "gnn", "run.json"), encoding="utf-8") as f:
        measured = json.load(f).get("comparisons")
    if not measured:
        raise SystemExit("train_gnn.py wrote no record of the comparisons, so it did not train on them")
    write_json(path, {**run, "fixes": used, "comparisons": measured})


if __name__ == "__main__":
    main()
