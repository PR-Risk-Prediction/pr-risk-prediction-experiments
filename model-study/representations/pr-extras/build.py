"""The last step of a graph build: the stored features a feature spec adds, appended to the PR node.

    params:
      source         a graph build, as "@<representation>"
      feature_spec   a feature spec (features/specs/): only its [add] pr list is read here

Each column goes after the PR node's 13 numbers and before its text embedding, with the value the corpus export
stores (booleans as 0 or 1, missing as 0.0, as the graph builders treat the 13). The trainer normalises them with
the others. The build record says they are there (PR_Risk_Main graph_schema.extras).

Only numbers known while the PR is open may be added (the export's columns.json). A spec that adds nothing
passes the source through, so a run that only removes features needs no new graphs. Keep this builder last:
changing the spec then never redoes an embedding.
"""

import os
import time

import numpy as np

from mskit.corpus import Export, numeric
from mskit.graphs import GraphWriter, build_record, index_rows, load_graph, source_graphs
from mskit.outputs import write_build, write_index
from mskit.spec import load

# The PR node's own numbers, which the extras follow (PR_Risk_Main graph_schema.PR_COLUMNS).
N_PR = 13


def check_columns(names, known):
    """Refuse a column that is not stored, not a number, or not known at review."""
    wrong = []
    for name in names:
        info = known.get(name)
        if info is None:
            wrong.append(f"{name} is not stored")
        elif info["type"] not in ("number", "bool"):
            wrong.append(f"{name} holds {info['type']}")
        elif info["known_at"] != "review":
            wrong.append(f"{name} is known only at {info['known_at']} ({info['note']})")
    if wrong:
        raise SystemExit("the feature spec cannot add: " + "; ".join(wrong))


def append_columns(x, values, numbers=N_PR):
    """The PR node's features with the extra columns after its `numbers` numeric ones, before any embedding."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 1 or x.shape[1] < numbers:
        raise ValueError(f"expected one PR row of at least {numbers} numbers, got {x.shape}")
    extra = np.asarray([values], dtype=np.float32)
    return np.concatenate([x[:, :numbers], extra, x[:, numbers:]], axis=1)


def main():
    started = time.time()
    spec = load()
    source = spec.param("source")
    if not source:
        raise SystemExit('params.source must name a graph build, for example source = "@files512"')
    names = list((spec.param("feature_spec") or {}).get("add", {}).get("pr", []))
    files, missing = source_graphs(source)
    record = build_record(source)
    if not names:
        rows = [{"key": key, "status": "ok", "file": path} for key, path in files.items()]
        write_build(spec.out, write_index(spec.out, index_rows(rows, missing)), started, graphs=record["graphs"],
                    graph_builds=record.get("graph_builds"), pr_columns=[], note="the spec adds no columns")
        return

    writer = GraphWriter(spec.out, "pr-extras", {"pr_columns": names})
    done = []
    with Export(spec["export"]) as export:
        check_columns(names, export.columns)
        for row in export.records(files):
            values = [numeric(row["features"].get(name)) or 0.0 for name in names]
            graph = load_graph(files[row["key"]])
            already = len(((graph.get("build") or {}).get("extras") or {}).get("pr_columns") or [])
            graph["pr"]["x"] = append_columns(graph["pr"]["x"], values, N_PR + already)
            done.append(writer.write(row["key"], graph))
    lost = sorted(set(files) - {r["key"] for r in done})
    missing += [{"key": key, "status": "not in the export"} for key in lost]
    writer.record(record)
    write_build(spec.out, write_index(spec.out, index_rows(done, missing)), started,
                graphs=os.path.abspath(writer.folder), graph_builds=record.get("graph_builds"), pr_columns=names)


if __name__ == "__main__":
    main()
