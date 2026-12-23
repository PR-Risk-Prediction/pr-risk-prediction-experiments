"""A method graph with line nodes: the code-lines build turned into graphs with the edges of one variant.

    params:
      source   a graph build with method nodes, as "@<representation>" (graphs-methods)
      lines    the code-lines build made from that source, as "@<representation>"
      edges    the line edges the model sees: ["cdg", "ddg"] for a PDG, ["ddg"] for a DFG, ["cfg"] for a CFG

Every graph gets a `stmt` node per kept line, whatever the variant: its numbers (code-lines' columns) and the CodeBERT
embedding of its text. Each chosen edge kind is a relation of its own, with its reverse, and every line with a method
node is joined to it by `stmt in_method method` and `method rev_in_method stmt`. A PR without lines gets zero rows,
as PR_Risk_Main's loader needs. The build record declares all of it (graph_schema.extras).
"""

import os
import pickle
import time

import numpy as np

from mskit.graphs import GraphWriter, build_record, index_rows, load_graph, record_texts, source_graphs
from mskit.outputs import write_build, write_index
from mskit.spec import load

KNOWN = ("cfg", "cdg", "ddg")


def relations(kinds):
    found = []
    for kind in kinds:
        found += [["stmt", kind, "stmt"], ["stmt", f"rev_{kind}", "stmt"]]
    return found + [["stmt", "in_method", "method"], ["method", "rev_in_method", "stmt"]]


def add_lines(graph, store, kinds, width):
    """The graph with its line nodes and the chosen edges."""
    n = len(store["method_index"])
    x = np.concatenate([store["numbers"], store["embedding"]], axis=1).astype(np.float32) if n else \
        np.zeros((0, width), dtype=np.float32)
    graph["stmt"] = {"x": x, "num_nodes": n, "lines": store["keys"][:, 1].astype(np.int64),
                     "method_index": store["method_index"].astype(np.int64)}
    for kind in kinds:
        edge = store["edges"][kind].astype(np.int64).reshape(2, -1)
        graph[("stmt", kind, "stmt")] = {"edge_index": edge}
        graph[("stmt", f"rev_{kind}", "stmt")] = {"edge_index": edge[::-1].copy()}
    owned = np.nonzero(store["method_index"] >= 0)[0]
    belongs = np.stack([owned, store["method_index"][owned]]).astype(np.int64).reshape(2, -1)
    graph[("stmt", "in_method", "method")] = {"edge_index": belongs}
    graph[("method", "rev_in_method", "stmt")] = {"edge_index": belongs[::-1].copy()}
    return graph


def main():
    started = time.time()
    spec = load()
    source, lines, kinds = spec.param("source"), spec.param("lines"), list(spec.param("edges") or [])
    if not source or not lines or not kinds or set(kinds) - set(KNOWN) or len(set(kinds)) != len(kinds):
        raise SystemExit(f'params: source and lines must name builds, and edges must list some of {KNOWN}, for example '
                         'source = "@graphs-methods", lines = "@lines", edges = ["cdg", "ddg"]')
    files, missing = source_graphs(source)
    stores, _ = source_graphs(lines)
    made = build_record(lines)
    columns, width = list(made["columns"]), len(made["columns"]) + int(made["embedding"])
    extras = {"node_types": {"stmt": {"columns": columns, "embedding": int(made["embedding"])}},
              "edge_types": relations(kinds)}
    writer = GraphWriter(spec.out, "code-graph", extras, note={"edges": kinds, "lines": os.path.basename(lines)})
    done, left_out, counts = [], [], {"prs": 0, "lines": 0, "edges": {kind: 0 for kind in kinds}, "in_method": 0}
    for key in sorted(files):
        if key not in stores:
            left_out.append({"key": key, "status": "no lines"})
            continue
        with open(stores[key], "rb") as f:
            store = pickle.load(f)
        graph = add_lines(load_graph(files[key]), store, kinds, width)
        if len(store["method_index"]) and int(store["method_index"].max()) >= int(graph["method"]["num_nodes"]):
            raise SystemExit(f"{key}: a line points at a method node the source graph does not have")
        graph["build"] = record_texts(graph["build"], stmt_max_length=int(made["max_length"]))
        done.append(writer.write(key, graph))
        counts["prs"] += 1
        counts["lines"] += graph["stmt"]["num_nodes"]
        counts["in_method"] += graph[("stmt", "in_method", "method")]["edge_index"].shape[1]
        for kind in kinds:
            counts["edges"][kind] += graph[("stmt", kind, "stmt")]["edge_index"].shape[1]
    os.makedirs(writer.folder, exist_ok=True)
    writer.record(build_record(source))
    write_build(spec.out, write_index(spec.out, index_rows(done, [*missing, *left_out])), started,
                graphs=os.path.abspath(writer.folder), graph_builds=build_record(source).get("graph_builds"),
                edges=kinds, stmt=counts, left_out=len(left_out))


if __name__ == "__main__":
    main()
