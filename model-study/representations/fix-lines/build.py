"""The pairs of a code graph: the graphs of a fix-pairs build, with the line nodes that each version of the code has.

    params:
      source   the code graphs the model trains on, as "@<representation>" (a code-graph build, or pr-extras of one)
      pairs    the method graphs before and after each fix, as "@<representation>" (representations/fix-pairs)
      cases    the edited files they were made from, as "@<representation>" (representations/fix-cases)

Joern reads the Java files of every version, and their lines and links are made as the code graphs' own were
(tools/fix-replay/line_nodes.py). A PR whose version without an edit does not come back with its stored lines is left
out, with the reason in index.csv.

It writes what fix-pairs writes, so hetero-gnn-compared can train on either: versions.csv, fixes.csv and graphs/. It
needs Joern and a GPU, but no clone. MS_JOERN_WORKERS sets how many Joerns run at once (default 2, 6 GB of heap each).
Joern's output is cached beside the export, and the fix replay reads the same cache.
"""

import csv
import os
import pickle
import shutil
import sys
import time

from mskit.embed import CodeBert
from mskit.outputs import write_build, write_index
from mskit.spec import load, read_csv

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "fix-replay")
BEFORE, SAME = "before", "same"
VERSIONS_AT_ONCE = 400          # graphs held in memory together, a few PRs more or less


def chunks(rows, size):
    """The rows of versions.csv, about `size` at a time. A PR is never split."""
    group, last = [], None
    for row in rows:
        if len(group) >= size and row["key"] != last:
            yield group
            group = []
        group.append(row)
        last = row["key"]
    if group:
        yield group


def main():
    started = time.time()
    spec = load()
    source, pairs, cases = (spec.param(name) for name in ("source", "pairs", "cases"))
    if not source or not pairs or not cases:
        raise SystemExit('params: source, pairs and cases must name builds, for example source = "@pdg", '
                         'pairs = "@fix-pairs", cases = "@fix-cases"')
    sys.path.insert(0, os.path.abspath(TOOL))
    import line_nodes
    parts = line_nodes.origin(source)
    if parts is None:
        raise SystemExit(f"{source} holds no line nodes: fix-pairs is all a method graph needs")
    versions = read_csv(os.path.join(pairs, "versions.csv"))

    def named(row):
        return row["key"], row["fix"], SAME if row["kind"] == BEFORE else row["kind"], int(row["n"])
    edited = line_nodes.edited_texts(cases)
    maker = line_nodes.LineNodes({"graphs": source, "export": spec["export"], "java_home": os.environ.get("JAVA_HOME")},
                                 parts)
    maker.read({named(row): edited[named(row)] for row in versions})
    del edited

    bert, done, status = CodeBert(), [], {}
    for chunk in chunks(versions, VERSIONS_AT_ONCE):
        items = []
        for row in chunk:
            with open(os.path.join(pairs, row["file"]), "rb") as f:
                items.append({**dict(zip(("key", "fix", "kind", "n"), named(row))), "graph": pickle.load(f),
                              "problem": ""})
        maker.add(items)
        left_out = {item["key"]: item["problem"] for item in items if item["problem"]}
        kept = [(row, item) for row, item in zip(chunk, items) if item["key"] not in left_out]
        line_nodes.embed_lines([item for _, item in kept], bert)
        for row, item in kept:
            path = os.path.join(spec.out, row["file"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(item["graph"], f, protocol=pickle.HIGHEST_PROTOCOL)
            done.append(row)
        status.update({row["key"]: left_out.get(row["key"], "ok") for row in chunk})
        print(f"{len(status)} PRs, {len(done)} graphs, {time.time() - started:.0f} s", flush=True)

    with open(os.path.join(spec.out, "versions.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(versions[0]))
        writer.writeheader()
        writer.writerows(done)
    shutil.copyfile(os.path.join(pairs, "fixes.csv"), os.path.join(spec.out, "fixes.csv"))
    for row in read_csv(os.path.join(pairs, "index.csv")):      # why fix-pairs itself had left a PR out
        status.setdefault(row["key"], row["status"])
    counts = write_index(spec.out, [{"key": key, "status": why} for key, why in sorted(status.items())])
    kinds = {kind: sum(1 for row in done if row["kind"] == kind) for kind in (BEFORE, "real", "random", "ordinary")}
    write_build(spec.out, counts, started, versions=kinds, came_back=maker.report(), device=str(bert.device))
    print(f"{counts}, {kinds}", flush=True)


if __name__ == "__main__":
    main()
