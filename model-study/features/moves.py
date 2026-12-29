"""Which inputs of the graph move when the code changes? Measured on real bug fixes.

    python model-study/features/moves.py <fix-pairs build> <slice.csv> --pr-risk-main <clone>
                                         --lines <fix-lines build> ... --stored <its code graphs> ...
                                         --code-lines <code-lines build>
                                         --save model-study/results/graph-inputs/moves.json

A fix-pairs build (representations/fix-pairs) holds pull requests before and after a later bug fix was put into their
files, each built again by the code that made the graphs. This script compares the two. An input moves when it changes
on at least one node that both graphs have. A fix that touches one more method adds a node for it, which is counted
apart, as "method:nodes". A relation moves when its links are not the same.

--lines does the same for the line nodes and links of code graphs (representations/fix-lines), one build per variant.
Lines come, go and shift with every edit, so none can be followed from one graph to the other. A line's flag moves when
the number of lines that have it changes, their text when the sum of its embeddings does, and a relation between lines
when the number of its links does. Some of Joern's links depend on the other PRs it reads at the same time, so --stored
names the code graphs behind each of these builds, and the script also counts the PRs whose links differ without any
edit. --code-lines adds how many lines the code graphs hold, from that build's record.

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


def moved_lines(before: dict, after: dict) -> set[str]:
    """What differs between the lines of two code graphs of one PR: "stmt:column", "stmt:text" and "link:<relation>"."""
    columns = before["build"]["extras"]["node_types"]["stmt"]["columns"]
    a, b = (np.asarray(g["stmt"]["x"], dtype=np.float64).sum(axis=0) for g in (before, after))
    found = {f"stmt:{name}" for name, x, y in zip(columns, a, b, strict=False) if x != y}
    if np.abs(a[len(columns):] - b[len(columns):]).max(initial=0) > TOLERANCE:
        found.add("stmt:text")
    links = [key for key in before if isinstance(key, tuple) and key[0] == "stmt" and not key[1].startswith("rev_")]
    return found | {"link:" + " ".join(link) for link in links
                    if before[link]["edge_index"].shape[1] != after[link]["edge_index"].shape[1]}


def compare(build: Path, allowed: set[str], differs) -> tuple[Counter, int, int, dict]:
    """How many real fixes of a build move each input: (the counts, fixes, PRs, one graph). `differs` compares two."""
    with open(build / "versions.csv", newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["key"] in allowed]

    def read(name: str) -> dict:
        with open(build / name, "rb") as f:
            return pickle.load(f)
    counts, fixes, prs, before = Counter(), 0, set(), {}
    paths = {row["key"]: row["file"] for row in rows if row["kind"] == "before"}
    for row in rows:
        if row["kind"] != "real":
            continue
        if row["key"] not in before:
            before = {row["key"]: read(paths[row["key"]])}      # the rows of one PR follow each other
        counts.update(differs(before[row["key"]], read(row["file"])))
        fixes += 1
        prs.add(row["key"])
    return counts, fixes, len(prs), next(iter(before.values()), {})


def without_an_edit(build: Path, stored: Path, allowed: set[str]) -> tuple[Counter, int]:
    """How many PRs come back from Joern with other lines or links although nothing was edited, and of how many PRs."""
    with open(stored / "index.csv", newline="", encoding="utf-8") as f:
        files = {row["key"]: stored / row["file"] for row in csv.DictReader(f) if row.get("file")}
    with open(build / "versions.csv", newline="", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["kind"] == "before" and row["key"] in allowed]
    counts: Counter = Counter()
    for row in rows:
        with open(files[row["key"]], "rb") as a, open(build / row["file"], "rb") as b:
            counts.update(moved_lines(pickle.load(a), pickle.load(b)))
    return counts, len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", type=Path, help="a fix-pairs build")
    parser.add_argument("slice", type=Path, help="the slice whose PRs may be read")
    parser.add_argument("--pr-risk-main", type=Path, default=Path(__file__).resolve().parents[3] / "PR_Risk_Main")
    parser.add_argument("--lines", type=Path, nargs="*", default=[], help="fix-lines builds, one per variant")
    parser.add_argument("--stored", type=Path, nargs="*", default=[], help="the code graphs of each of these builds")
    parser.add_argument("--code-lines", type=Path, help="the code-lines build behind them")
    parser.add_argument("--save", type=Path, help="write the counts to this JSON file, for the tracker")
    args = parser.parse_args()
    sys.path.insert(0, str(args.pr_risk_main / "HeterogeneousGraphBuilding"))
    from graph_schema import numeric_columns

    columns = {t: names for t, names in numeric_columns().items() if t in ("pr", "commit", "file", "method")}
    with open(args.slice, newline="", encoding="utf-8") as f:
        allowed = {row["key"] for row in csv.DictReader(f)}
    counts, fixes, prs, _ = compare(args.pairs, allowed, lambda a, b: moved(a, b, columns))
    names = [f"{t}:{c}" for t in columns for c in (*columns[t], *(["text"] if t in EMBEDDED else []))]
    names += ["method:nodes", *("link:" + " ".join(link) for link in LINKS)]
    result = {"build": args.pairs.name, "slice": args.slice.parent.name, "fixes": fixes, "prs": prs,
              "moved": {name: counts[name] for name in names}}
    if len(args.stored) not in (0, len(args.lines)):
        parser.error("--stored names one folder of code graphs for each build of --lines")
    found = {}
    for build in args.lines:
        counts, fixes, prs, graph = compare(build, allowed, moved_lines)
        flags = graph["build"]["extras"]["node_types"]["stmt"]["columns"]
        links = ["link:" + " ".join(key) for key in graph
                 if isinstance(key, tuple) and key[0] == "stmt" and not key[1].startswith("rev_")]
        found.setdefault("builds", []).append(build.name)
        found.update({"fixes": fixes, "prs": prs})
        names = [*(f"stmt:{c}" for c in flags), "stmt:text", *links]
        found.setdefault("moved", {}).update({name: counts[name] for name in names})
        if args.stored:
            counts, prs = without_an_edit(build, args.stored[args.lines.index(build)], allowed)
            unedited = found.setdefault("without_an_edit", {"prs": prs, "moved": {}})
            unedited["moved"].update({name: counts[name] for name in names})
    if found:
        result["lines"] = found
    if args.code_lines:
        with open(args.code_lines / "build.json", encoding="utf-8") as f:
            record = json.load(f)
        kept = ("prs", "java_files", "changed_lines", "changed_lines_with_node", "changed_lines_without_node", "lines",
                "edges")
        result["code_lines"] = {"build": args.code_lines.name, "hops": record["hops"],
                                **{name: record["stmt"][name] for name in kept}}
    for part in (result, found):
        for name, count in part.get("moved", {}).items():
            print(f"{name:<34}{count:>5} of {part['fixes']}  {count / max(part['fixes'], 1):.0%}")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
