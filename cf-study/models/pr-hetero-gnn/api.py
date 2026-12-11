"""Adapter for our PR GNN, trained with PR_Risk_Main on version 6 graphs (method and ast nodes).

load() reloads a run folder with PR_Risk_Main's own TrainedRun, so every graph gets the run's
normalisation, token ids and dropped groups exactly as in training. Graphs are read and converted the
way graph_training/score_pr.py does it. The adapter runs in PR_Risk_Main's environment and finds its
code through PRRISK_MAIN, which cfstudy sets from local.toml.

Options (an experiment pair's options table):
    graph_dir         folder of PR_<number>.pkl (default <PRRISK_MAIN>/study/graphs/kafka_S9)
    device            "cpu" (default) or "cuda"
    max_batch_nodes   nodes per scoring batch (default 100000, the training limit)

The "graph" view:
    instance(key, "graph", detail="summary")  node counts per type, edge counts per relation and the
                                              changed files. detail="full" adds every edge list
    predict(key, "graph", edit_sets)          edit {"op": "drop_edge", "relation": [src, rel, dst],
                                              "index": i}. The edge that joins the same two nodes the
                                              other way is dropped too, as removing the relationship
                                              would do
    locate(key, "graph", edits)               the method, ast and file nodes each edit touches, as
                                              1-based lines in their file (docs/contract.md)
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

NAME = "pr-hetero-gnn"
EDIT_OPS = ("drop_edge",)
FILE_SCOPE = "<file-scope>"       # the method node that holds a file's code outside its methods


def _main_repo() -> Path:
    root = os.environ.get("PRRISK_MAIN")
    if not root:
        raise RuntimeError("PRRISK_MAIN is not set. Set [paths] pr_risk_main in local.toml.")
    return Path(root)


def _use_main_code(root: Path) -> None:
    """The import path score_pr.py runs with: its own folder first, the package folders after."""
    package = root / "HeterogeneousGraphBuilding"
    sys.path.insert(0, str(package / "graph_training"))
    for folder in (package, package / "graph_building"):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))


def load(run, instances, options):
    return PRGraphModel(run, instances, options)


def relation_of(value) -> tuple:
    """A relation given as [src, rel, dst] or as "src,rel,dst"."""
    parts = value.split(",") if isinstance(value, str) else list(value)
    if len(parts) != 3:
        raise ValueError(f"a relation is [source type, relation, target type], not {value!r}")
    return tuple(parts)


def reverse_of(relation: tuple) -> tuple:
    src, rel, dst = relation
    return (dst, rel[4:], src) if rel.startswith("rev_") else (dst, "rev_" + rel, src)


class PRGraphModel:
    def __init__(self, run, instances, options):
        root = _main_repo()
        _use_main_code(root)
        import torch
        from code_graph_data import build_info_of, code_graph_to_hetero_data
        from graph_schema import CODE_GRAPH_VERSION, is_code_graph
        from score_pr import compare_builds
        from trained_run import TrainedRun

        self.torch = torch
        self._to_data = code_graph_to_hetero_data
        self._is_code_graph = is_code_graph
        self._check_build = lambda graph: compare_builds(self.run_info, build_info_of(graph))
        if not run:
            raise ValueError("give the trained run folder (the pair's run in the experiment file)")
        self.run = TrainedRun(Path(run), torch.device(options.get("device", "cpu")))
        if self.run.record.get("graph_version") != CODE_GRAPH_VERSION:
            raise ValueError(f"{run} was not trained on version 6 graphs")
        self.run_info = self.run.record.get("build_info") or {}
        self.graph_dir = Path(options.get("graph_dir") or root / "study" / "graphs" / "kafka_S9")
        self.max_nodes = int(options.get("max_batch_nodes", 100_000))
        self.paths = {}
        with open(instances, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    self.paths[row["key"]] = self.graph_dir / f"PR_{int(row['pr'])}.pkl"
        self._cache = {}
        self._warned = False

    # ----------------------------------------------------------------- the handler's methods
    def info(self):
        return {"name": NAME, "views": ["graph"], "threshold": float(self.run.threshold),
                "run": str(self.run.path), "seed": self.run.seed, "dropped_groups": self.run.dropped,
                "graph_version": self.run.record.get("graph_version"), "graph_dir": str(self.graph_dir),
                "code_commit": self.run_info.get("code_commit"), "edit_ops": list(EDIT_OPS)}

    def keys(self):
        return [key for key, path in self.paths.items() if path.is_file()]

    def instance(self, key, view, detail="summary"):
        self._check_view(view)
        graph, data = self._prepared(key)
        shown = {
            "key": key,
            "nodes": {t: int(data[t].num_nodes) for t in data.node_types},
            "edges": {",".join(r): int(data[r].edge_index.size(1)) for r in data.edge_types},
            "files": list(graph["file"].get("filenames", [])),
        }
        if detail == "full":
            shown["edge_lists"] = {",".join(r): data[r].edge_index.t().tolist() for r in data.edge_types}
            shown["methods"] = list(graph["method"].get("names", []))
        return shown

    def predict(self, key, view, edit_sets):
        self._check_view(view)
        _, data = self._prepared(key)
        per_batch = max(1, self.max_nodes // max(1, int(data.num_nodes)))
        scores = []
        for start in range(0, len(edit_sets), per_batch):
            batch = [self._edited(data, edits) for edits in edit_sets[start:start + per_batch]]
            scores += [float(p) for p in self.run.score(batch, batch_size=len(batch))]
        return scores

    def locate(self, key, view, edits):
        self._check_view(view)
        graph, data = self._prepared(key)
        found = []
        for edit in edits:
            relation, index = self._edge(data, edit)
            src, dst = (int(v) for v in data[relation].edge_index[:, index])
            for node_type, node in ((relation[0], src), (relation[2], dst)):
                location = self._location(graph, node_type, node)
                if location and location not in found:
                    found.append(location)
        return found

    # ----------------------------------------------------------------- internals
    @staticmethod
    def _check_view(view):
        if view != "graph":
            raise ValueError(f"this model has only the 'graph' view, not {view!r}")

    def _prepared(self, key):
        """The PR's graph dict and its prepared HeteroData, cached for the PR being explained."""
        if key in self._cache:
            return self._cache[key]
        path = self.paths.get(key)
        if path is None:
            raise KeyError(f"{key} is not in the dataset")
        if not path.is_file():
            raise FileNotFoundError(f"no graph for {key}: {path}")
        with open(path, "rb") as f:
            graph = pickle.load(f)
        if not self._is_code_graph(graph):
            raise ValueError(f"{path} is not a version 6 graph")
        warnings = self._check_build(graph)
        if warnings and not self._warned:
            print(f"{NAME}: the graphs and the run differ in: {warnings}", file=sys.stderr)
            self._warned = True
        data = self._to_data(graph)
        if data is None:
            raise ValueError(f"{key} has no changed files, so the model cannot score it")
        self.run.prepare([data])
        self._cache = {key: (graph, data)}
        return graph, data

    def _edge(self, data, edit):
        if edit.get("op") not in EDIT_OPS:
            raise ValueError(f"unsupported edit {edit!r}. The graph view allows {list(EDIT_OPS)}")
        relation = relation_of(edit["relation"])
        if relation not in data.edge_types:
            raise ValueError(f"this graph has no relation {list(relation)}")
        index = int(edit["index"])
        if not 0 <= index < data[relation].edge_index.size(1):
            raise ValueError(f"edge {index} is out of range for {list(relation)}")
        return relation, index

    def _edited(self, data, edits):
        """A copy of the prepared graph with the edges removed. No edits: the graph itself."""
        if not edits:
            return data
        torch = self.torch
        drop = {}
        for edit in edits:
            relation, index = self._edge(data, edit)
            drop.setdefault(relation, set()).add(index)
            src, dst = data[relation].edge_index[:, index]
            other = reverse_of(relation)
            if other not in data.edge_types and relation[0] == relation[2]:
                other = relation              # a relation within one node type stores both directions
            if other in data.edge_types:
                edges = data[other].edge_index
                matches = ((edges[0] == dst) & (edges[1] == src)).nonzero().flatten().tolist()
                drop.setdefault(other, set()).update(matches)
        copy = data.clone()
        for relation, indices in drop.items():
            store = copy[relation]
            keep = torch.ones(store.edge_index.size(1), dtype=torch.bool)
            keep[sorted(indices)] = False
            for name, value in list(store.items()):
                if name == "edge_index":
                    store[name] = value[:, keep]
                elif torch.is_tensor(value) and value.dim() > 0 and value.size(0) == keep.numel():
                    store[name] = value[keep]
        return copy

    @staticmethod
    def _location(graph, node_type, node):
        files = list(graph["file"].get("filenames", []))
        if node_type == "file":
            status = list(graph["file"].get("status", []))
            side = "before" if node < len(status) and status[node] == "removed" else "after"
            return {"file": files[node], "start_line": None, "end_line": None, "side": side, "node": "file"}
        if node_type not in ("method", "ast"):
            return None                       # a PR, commit or author node is not code
        store = graph[node_type]
        if node_type == "method" and list(store.get("names", []))[node:node + 1] == [FILE_SCOPE]:
            # The placeholder method for everything outside methods spans the whole file: no lines.
            return {"file": files[int(store["file_index"][node])], "start_line": None, "end_line": None,
                    "side": "after", "node": "file-scope"}
        after = store["span" if node_type == "method" else "after_span"][node]
        before = store["before_span"][node]
        span, side = (after, "after") if after[0] >= 0 else (before, "before")
        location = {"file": files[int(store["file_index"][node])], "start_line": None, "end_line": None,
                    "side": side, "node": node_type}
        if span[0] >= 0:
            location.update(start_line=int(span[0]), end_line=int(span[1]))
        return location
