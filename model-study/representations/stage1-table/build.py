"""The 41 inputs of our GNN as one row per PR, flattened exactly as Stage 1's S2 baselines were.

    params:
      graphs   a PR_Risk_Main graph folder: PR_<n>.pkl files, or one <owner>_<repo>/ sub-folder of them per
               repository (for example {pr_risk_main}/study/graphs/kafka_A, or .../prrisk_E)

The flattening is PR_Risk_Main's own: study/s2_tabular.py flatten() and its column names, imported, not
copied. The 13 PR numbers, the PR author's 8, and the commit and file numbers summed over the PR (commit
timing averaged, the file extension as the most common). Graphs with text or code embeddings (B, E) carry
the same numbers first, so only those columns are kept. E graphs log-scale the commit and file sizes where A
graphs keep them raw, so a table from E is not the same numbers as one from A.

A PR whose graph has no file nodes gets the status "no file nodes", because S2 left those out.
"""

import csv
import json
import os
import pickle
import sys
import time

import numpy as np

from mskit.outputs import write_build, write_index
from mskit.spec import load


def s2_module():
    root = os.environ.get("PRRISK_MAIN")
    if not root:
        raise SystemExit("PRRISK_MAIN is not set. Set [paths] pr_risk_main in local.toml.")
    sys.path.insert(0, os.path.join(root, "study"))
    import s2_tabular  # noqa: E402 (PR_Risk_Main's study code)
    return s2_tabular


def locate(graphs, repo, pr):
    owner, name = repo.split("/")
    nested = os.path.join(graphs, f"{owner}_{name}", f"PR_{pr}.pkl")
    if os.path.isfile(nested):
        return nested, True
    flat = os.path.join(graphs, f"PR_{pr}.pkl")
    return (flat, False) if os.path.isfile(flat) else (None, False)


def numbers_only(graph, names):
    """The graph with each node type's features cut to its numeric block (B and E graphs append embeddings)."""
    g = dict(graph)
    for node_type, columns in names.items():
        store = dict(g[node_type])
        x = np.asarray(store["x"], dtype=float)
        if x.ndim == 2 and x.shape[1] > len(columns):
            store["x"] = x[:, :len(columns)]
        g[node_type] = store
    return g


def graph_builds(graphs):
    """The build_config.json of the graph folder and of each repository's sub-folder, when they exist."""
    found = {}
    for folder in [graphs] + [os.path.join(graphs, d) for d in sorted(os.listdir(graphs))
                              if os.path.isdir(os.path.join(graphs, d))]:
        path = os.path.join(folder, "build_config.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                found[os.path.relpath(folder, graphs)] = json.load(f)
    return found


def main():
    started = time.time()
    spec = load()
    graphs = spec.param("graphs")
    if not graphs or not os.path.isdir(graphs):
        raise SystemExit(f"params.graphs = {graphs!r} is not a folder")
    s2 = s2_module()
    names = [name for _, _, name in s2.COLUMNS]
    rows, index = [], []
    for row in spec.key_rows():
        path, nested = locate(graphs, row["repo"], row["pr"])
        if path is None:
            index.append({"key": row["key"], "status": "no graph"})
            continue
        with open(path, "rb") as f:
            graph = pickle.load(f)
        owner, name = row["repo"].split("/")
        if not nested and (graph.get("repo_owner"), graph.get("repo_name")) not in ((owner, name), (None, None)):
            index.append({"key": row["key"], "status": "graph of another repository"})
            continue
        if not graph["file"]["num_nodes"]:
            index.append({"key": row["key"], "status": "no file nodes"})
            continue
        values = s2.flatten(numbers_only(graph, s2.NAMES))
        rows.append({"key": row["key"], **{n: repr(float(v)) for n, v in zip(names, values)}})
        index.append({"key": row["key"], "status": "ok", "file": "table.csv"})
    with open(os.path.join(spec.out, "table.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", *names])
        writer.writeheader()
        writer.writerows(rows)
    write_build(spec.out, write_index(spec.out, index), started, graphs=graphs,
                columns={n: g for n, g in zip(names, s2.COLUMN_GROUP)}, graph_builds=graph_builds(graphs))


if __name__ == "__main__":
    main()
