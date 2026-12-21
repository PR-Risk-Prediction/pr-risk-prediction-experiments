"""Print one PR's statement graph as text, to check its lines and edges by hand against the source.

    python show.py --build <code-graph build folder> --export <export folder> --key apache/kafka#12345 [--method NAME]

For each method node it lists the kept lines with their distance, kind and text, then the edges among them. Run it in
PR_Risk_Main's environment with the kit on PYTHONPATH (python -m modelstudy exec representations/code-graph -- python
show.py ...). The first 20 PRs of the trial and five of their methods are the check the handover asks for.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import linegraph  # noqa: E402

from mskit.code import changed_files  # noqa: E402
from mskit.corpus import Export  # noqa: E402
from mskit.graphs import load_graph  # noqa: E402
from mskit.spec import read_csv  # noqa: E402

RELATIONS = ("cfg", "cdg", "ddg")


def missing(args):
    """The changed head lines that Joern gives no node, per file, with their text: what the count in build.json is."""
    import gzip
    import hashlib
    import json
    from collections import Counter

    with Export(args.export) as export:
        record = next(iter(export.records([args.key])))
        files = changed_files(export, record)[0]
    shapes = Counter()
    for f in files:
        if f.head is None:
            continue
        sha = hashlib.sha1(f.head).hexdigest()
        path = os.path.join(args.missing, sha[:2], sha + ".json.gz")
        if not os.path.isfile(path):
            print(f"{f.path}: not in the cache")
            continue
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            kinds, _ = linegraph.folded(json.load(handle))
        text = f.head.decode("utf-8", "replace").split("\n")
        lost = [n for n in sorted(f.changed_head) if n not in kinds]
        print(f"\n{f.path}: {len(lost)} of {len(f.changed_head)} changed lines have no node")
        for n in lost[:25]:
            source = text[n - 1].strip() if 0 < n <= len(text) else ""
            print(f"  line {n:>5}  {source[:90]}")
            shapes["blank" if not source else "comment" if source.startswith(("//", "/*", "*")) else
                   "import/package" if source.startswith(("import ", "package ")) else
                   "brace" if source in ("{", "}", "};", "});") else
                   "annotation" if source.startswith("@") else "other"] += 1
    print("\nshapes (first 25 per file):", dict(shapes))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", required=True)
    parser.add_argument("--export", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--method", help="only the method nodes whose name contains this")
    parser.add_argument("--missing", help="the Joern cache folder: list the changed lines that have no node, "
                                          "with their text, instead of the graph")
    args = parser.parse_args()
    if args.missing:
        return missing(args)

    row = next((r for r in read_csv(os.path.join(args.build, "index.csv")) if r["key"] == args.key), None)
    if row is None or not row["file"]:
        raise SystemExit(f"{args.key} has no graph in this build" + (f": {row['status']}" if row else ""))
    graph = load_graph(os.path.join(args.build, row["file"]))
    stmt, method = graph["stmt"], graph["method"]
    kept = [relation for relation in RELATIONS if ("stmt", relation, "stmt") in graph]
    with Export(args.export) as export:
        record = next(iter(export.records([args.key])))
        heads = {f.path: f.head for f in changed_files(export, record)[0] if f.head is not None}
    names = list(graph["file"]["filenames"])
    print(f"{args.key}: {stmt['num_nodes']} lines, edges {kept}")
    for m in range(method["num_nodes"]):
        mine = [i for i in range(stmt["num_nodes"]) if int(stmt["method_index"][i]) == m]
        if not mine or (args.method and args.method not in str(method["names"][m])):
            continue
        path = names[int(method["file_index"][m])]
        text = heads.get(path, b"").decode("utf-8", "replace").split("\n")
        print(f"\n{method['names'][m]}  ({path}, lines {int(method['span'][m][0])} to {int(method['span'][m][1])})")
        for i in mine:
            x = stmt["x"][i]
            kind = next((k for k, name in enumerate(linegraph.KINDS) if x[4 + k] == 1), None)
            flags = "".join(c for c, v in zip("cam", x[:3]) if v == 1) or "-"
            line = int(stmt["lines"][i])
            source = text[line - 1].strip() if 0 < line <= len(text) else ""
            label = linegraph.KINDS[kind] if kind is not None else ""
            print(f"  [{i}] line {line:>5}  d{int(x[3])}  {flags:<3} {label:<10} {source[:70]}")
        for relation in kept:
            edge = graph[("stmt", relation, "stmt")]["edge_index"]
            pairs = [(int(a), int(b)) for a, b in zip(edge[0], edge[1]) if a in mine and b in mine]
            shown = ", ".join(f"{stmt['lines'][a]}->{stmt['lines'][b]}" for a, b in pairs)
            print(f"  {relation}: {shown or 'none'}")


if __name__ == "__main__":
    main()
