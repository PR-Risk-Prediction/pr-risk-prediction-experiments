"""Graph builds: PR graphs in PR_Risk_Main's pickle format, made here or pointed at.

A graph build writes index.csv (each PR's pickle, or why it has none) and build.json, whose "graphs" is the
folder graph_training/train_gnn.py reads: PR_<n>.pkl files, or one <owner>_<repo>/ sub-folder of them per
repository. A builder that changes graphs reads them from a source build with `source_graphs` and writes its own
with `GraphWriter`, which keeps the source's build record and says what was added (graph_schema.extras in
PR_Risk_Main).

Builders that touch the pickles run in PR_Risk_Main's environment: the graphs hold numpy arrays.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from typing import Dict, Iterable, List, Optional, Tuple

from mskit.outputs import write_json
from mskit.spec import read_csv


def source_graphs(folder: str) -> Tuple[Dict[str, str], List[Dict[str, str]]]:
    """(key -> pickle path, the PRs the source could not give with their status) of a graph build."""
    files, missing = {}, []
    for row in read_csv(os.path.join(folder, "index.csv")):
        if row["status"] == "ok" and row["file"]:
            files[row["key"]] = row["file"] if os.path.isabs(row["file"]) else os.path.join(folder, row["file"])
        else:
            missing.append({"key": row["key"], "status": row["status"]})
    return files, missing


def build_record(folder: str) -> dict:
    with open(os.path.join(folder, "build.json"), encoding="utf-8") as f:
        return json.load(f)


def load_graph(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


class GraphWriter:
    """Writes graphs into <out>/graphs/<owner>_<repo>/PR_<n>.pkl and adds the declared extras to their build
    records. Every graph of a build gets the same extras, as PR_Risk_Main's loader requires."""

    def __init__(self, out: str, step: str, extras: Optional[dict] = None, note: Optional[dict] = None):
        self.folder = os.path.join(out, "graphs")
        self.step = step
        self.extras = extras or {}
        self.note = note or {}
        self.out = out

    def path(self, key: str) -> str:
        repo, _, pr = key.partition("#")
        folder = os.path.join(self.folder, repo.replace("/", "_"))
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, f"PR_{pr}.pkl")

    def write(self, key: str, graph: dict) -> Dict[str, str]:
        """The index.csv row of the graph. Its file is named relative to the build folder."""
        build = dict(graph.get("build") or {})
        build["extras"] = merge_extras(build.get("extras"), self.extras)
        build["model_study"] = [*(build.get("model_study") or []), {"step": self.step, **self.note}]
        graph["build"] = build
        path = self.path(key)
        with open(path, "wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
        return {"key": key, "status": "ok", "file": os.path.relpath(path, self.out).replace(os.sep, "/")}

    def record(self, source: dict) -> None:
        """graphs/build_config.json: the source's, with this step, as PR_Risk_Main's builds write one."""
        content = {"model_study": [*(source.get("model_study") or []), {"step": self.step, **self.note}],
                   "source_builds": source.get("graph_builds") or {}, "extras": self.extras}
        # In every repository's folder: the trainer's dataset cache looks for it beside the pickles.
        for folder in [self.folder, *(os.path.join(self.folder, d) for d in sorted(os.listdir(self.folder))
                                      if os.path.isdir(os.path.join(self.folder, d)))]:
            write_json(os.path.join(folder, "build_config.json"), content)


def record_texts(build: dict, **changes) -> dict:
    """
    A graph's build record after its text embeddings changed. The trainer, its dataset cache and score_pr.py tell
    builds apart by this record, so it changes in both places PR_Risk_Main keeps it, and the digest of the config is
    made again as graph_building/pr_graph.py makes it. Graphs with other texts then never pass for the source's.
    """
    texts = {**(build.get("text_embeddings") or {}), **changes}
    config = {**(build.get("config") or {}), "text_embeddings": texts}
    digest = hashlib.sha256(repr(sorted(config.items())).encode()).hexdigest()[:16]
    return {**build, "text_embeddings": texts, "config": config, "config_digest": digest}


def merge_extras(old: Optional[dict], new: Optional[dict]) -> dict:
    """The extras of a graph that gains some: PR columns appended, node and edge types joined."""
    old, new = old or {}, new or {}
    clash = set(old.get("pr_columns") or []) & set(new.get("pr_columns") or [])
    clash |= set(old.get("node_types") or {}) & set(new.get("node_types") or {})
    if clash:
        raise SystemExit(f"the source graphs already hold {sorted(clash)}")
    if old.get("method_embedding_dim") and new.get("method_embedding_dim"):
        raise SystemExit("the source graphs already hold method embeddings")
    merged = {
        "pr_columns": [*(old.get("pr_columns") or []), *(new.get("pr_columns") or [])],
        "method_embedding_dim": old.get("method_embedding_dim") or new.get("method_embedding_dim") or 0,
        "node_types": {**(old.get("node_types") or {}), **(new.get("node_types") or {})},
        "edge_types": [*(old.get("edge_types") or []), *(new.get("edge_types") or [])],
    }
    return {k: v for k, v in merged.items() if v}


def index_rows(done: Iterable[Dict[str, str]], missing: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    """Every PR of the source in one index: what was written, and what the source or this step could not give."""
    rows = [*done, *missing]
    return sorted(rows, key=lambda r: r["key"])
