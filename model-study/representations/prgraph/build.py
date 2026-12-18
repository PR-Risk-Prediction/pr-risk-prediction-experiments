"""Point at a PR_Risk_Main graph folder: which PRs have a graph, and the folder's build records.

    params:
      graphs   PR_<n>.pkl files, or one <owner>_<repo>/ sub-folder of them per repository

Nothing is rebuilt and nothing is unpickled: the graphs stay where PR_Risk_Main built them, and the
hetero-gnn model reads them from there. index.csv names each PR's pickle, and build.json keeps every
build_config.json found, so a run can be traced to the graph code that made its inputs.
"""

import json
import os
import time

from mskit.outputs import write_build, write_index
from mskit.spec import load


def main():
    started = time.time()
    spec = load()
    graphs = spec.param("graphs")
    if not graphs or not os.path.isdir(graphs):
        raise SystemExit(f"params.graphs = {graphs!r} is not a folder")
    index, layouts = [], set()
    for row in spec.key_rows():
        owner, name = row["repo"].split("/")
        nested = os.path.join(graphs, f"{owner}_{name}", f"PR_{row['pr']}.pkl")
        flat = os.path.join(graphs, f"PR_{row['pr']}.pkl")
        path = nested if os.path.isfile(nested) else flat if os.path.isfile(flat) else None
        if path is None:
            index.append({"key": row["key"], "status": "no graph"})
            continue
        layouts.add("per repository" if path == nested else "flat")
        index.append({"key": row["key"], "status": "ok", "file": path})
    builds = {}
    for folder in [graphs] + [os.path.join(graphs, d) for d in sorted(os.listdir(graphs))
                              if os.path.isdir(os.path.join(graphs, d))]:
        path = os.path.join(folder, "build_config.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                builds[os.path.relpath(folder, graphs)] = json.load(f)
    write_build(spec.out, write_index(spec.out, index), started, graphs=graphs, layout=sorted(layouts),
                graph_builds=builds)


if __name__ == "__main__":
    main()
