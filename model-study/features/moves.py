"""Which inputs of the graph move when the code changes? Measured on real bug fixes.

    python model-study/features/moves.py <fix-pairs build> <slice.csv> --pr-risk-main <clone>
                                         --save model-study/results/graph-inputs/moves.json

A fix-pairs build (representations/fix-pairs) holds pull requests before and after a later bug fix was put into their
files, each built again by the code that made the graphs. This script compares the two. An input moves when it changes
on at least one node that both graphs have. A fix that touches one more method adds a node for it, which is counted
apart, as "method:nodes". A relation moves when its links are not the same.

Only the PRs of the slice are read. Give it the slice of compare-trial (runs/compare-trial/slice.csv), which leaves the
held-out training PRs out. No label and no score is read.

The fixes stay inside the files a PR already changes, so an input that only a new or a removed file can move shows 0
here. The experiment tracker reads the saved file for its tab on the graph's inputs. It needs numpy, and PR_Risk_Main
for the names of the numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

EMBEDDED = ("file", "method")                   # nodes whose own diff is embedded
TOLERANCE = 1e-3                                # smaller differences between two embeddings are rounding
LINKS = (("commit", "belongs_to", "pr"), ("file", "modified_by", "commit"), ("file", "relates_to", "file"),
         ("method", "part_of", "file"))


def method_keys(graph: dict) -> list[tuple]:
    """A name for every method node: its file, its signature, and a count for a signature the file holds twice."""
    seen: Counter = Counter()
    keys = []
    for file, name in zip(graph["method"]["file_index"], graph["method"]["names"], strict=True):
        seen[(int(file), name)] += 1
        keys.append((int(file), name, seen[(int(file), name)]))
    return keys


def aligned(before: dict, after: dict, node_type: str) -> tuple[np.ndarray, np.ndarray]:
    """The features of the nodes that both graphs have, the same node in the same row. Only methods can come and go."""
    a, b = (np.asarray(g[node_type]["x"], dtype=np.float64) for g in (before, after))
    if node_type != "method":
        return a, b
    rows = [{key: i for i, key in enumerate(method_keys(graph))} for graph in (before, after)]
    both = [key for key in rows[0] if key in rows[1]]
    return a[[rows[0][key] for key in both]], b[[rows[1][key] for key in both]]


def moved(before: dict, after: dict, columns: dict[str, tuple]) -> set[str]:
    """What differs between two graphs of one PR: "node type:input", with "text" for the embedding of a diff,
    "method:nodes" for methods that come or go, and "link:<relation>"."""
    found = set()
    for node_type, names in columns.items():
        a, b = aligned(before, after, node_type)
        if len(a):
            differs = np.any(a[:, :len(names)] != b[:, :len(names)], axis=0)
            found |= {f"{node_type}:{name}" for name, yes in zip(names, differs, strict=True) if yes}
            if node_type in EMBEDDED and np.abs(a[:, len(names):] - b[:, len(names):]).max() > TOLERANCE:
                found.add(f"{node_type}:text")
    if sorted(method_keys(before)) != sorted(method_keys(after)):
        found.add("method:nodes")
    return found | {"link:" + " ".join(link) for link in LINKS
                    if not np.array_equal(before[link]["edge_index"], after[link]["edge_index"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", type=Path, help="a fix-pairs build")
    parser.add_argument("slice", type=Path, help="the slice whose PRs may be read")
    parser.add_argument("--pr-risk-main", type=Path, default=Path(__file__).resolve().parents[3] / "PR_Risk_Main")
    parser.add_argument("--save", type=Path, help="write the counts to this JSON file, for the tracker")
    args = parser.parse_args()
    sys.path.insert(0, str(args.pr_risk_main / "HeterogeneousGraphBuilding"))
    from graph_schema import numeric_columns

    columns = {t: names for t, names in numeric_columns().items() if t in ("pr", "commit", "file", "method")}
    with open(args.slice, newline="", encoding="utf-8") as f:
        allowed = {row["key"] for row in csv.DictReader(f)}
    with open(args.pairs / "versions.csv", newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["key"] in allowed]

    def read(name: str) -> dict:
        with open(args.pairs / name, "rb") as f:
            return pickle.load(f)

    counts, fixes, prs, before = Counter(), 0, set(), {}
    paths = {row["key"]: row["file"] for row in rows if row["kind"] == "before"}
    for row in rows:
        if row["kind"] != "real":
            continue
        if row["key"] not in before:
            before = {row["key"]: read(paths[row["key"]])}      # the rows of one PR follow each other
        counts.update(moved(before[row["key"]], read(row["file"]), columns))
        fixes += 1
        prs.add(row["key"])
    names = [f"{t}:{c}" for t in columns for c in (*columns[t], *(["text"] if t in EMBEDDED else []))]
    names += ["method:nodes", *("link:" + " ".join(link) for link in LINKS)]
    result = {"build": args.pairs.name, "slice": args.slice.parent.name, "fixes": fixes, "prs": len(prs),
              "moved": {name: counts[name] for name in names}}
    for name in names:
        print(f"{name:<34}{counts[name]:>5} of {fixes}  {counts[name] / max(fixes, 1):.0%}")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
