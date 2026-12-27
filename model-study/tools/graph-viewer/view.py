"""
Draws one PR's graph in every version a spec names: one HTML page per PR.

    python view.py --spec <view-spec.json>

`python -m modelstudy view` writes the spec and runs this in the component's environment (any Python with numpy, for
example PR_Risk_Main's .venv). The spec names the PRs and their pages, the experiment's builds in build order, the
corpus export (for the code text) and PR_Risk_Main (for the column names and the ast kinds). A page holds its data and
its drawing code, so it opens in any browser, also on another machine.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import pickle
import sys
from typing import Dict, List, Optional, Tuple

import graphview as gv
import page

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED_TEXT = 400              # texts longer than this are stored once per page and shared by the versions


# --------------------------------------------------------------------------- what is at hand
def load_schema(pr_risk_main: Optional[str]):
    """PR_Risk_Main's graph_schema, which names every node type's columns, or None."""
    folder = os.path.join(pr_risk_main or "", "HeterogeneousGraphBuilding")
    if not pr_risk_main or not os.path.isfile(os.path.join(folder, "graph_schema.py")):
        return None
    if folder not in sys.path:
        sys.path.append(folder)
    try:
        import graph_schema
    except Exception as exc:  # noqa: BLE001 - the page then says the columns are unnamed
        print(f"graph_schema could not be imported from {folder}: {exc}")
        return None
    return graph_schema


def load_vocabulary(pr_risk_main: Optional[str]) -> Optional[dict]:
    """PR_Risk_Main's names of the ast kinds."""
    path = os.path.join(pr_risk_main or "", "HeterogeneousGraphBuilding", "ast_pipeline", "java_kinds.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def same(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


class Folders:
    """Finds a PR's file in a build folder (by its index.csv) or in a plain folder of graphs."""

    def __init__(self):
        self.indexes: Dict[str, Optional[Dict[str, dict]]] = {}

    def index(self, folder: str) -> Optional[Dict[str, dict]]:
        if folder not in self.indexes:
            path = os.path.join(folder, "index.csv")
            if os.path.isfile(path):
                with open(path, newline="", encoding="utf-8") as f:
                    self.indexes[folder] = {row["key"]: row for row in csv.DictReader(f)}
            else:
                self.indexes[folder] = None
        return self.indexes[folder]

    def find(self, folder: str, key: str) -> Tuple[Optional[str], str]:
        """(the PR's file, or None, and why not)."""
        repo, _, number = key.partition("#")
        rows = self.index(folder)
        if rows is not None:
            row = rows.get(key)
            if row is None:
                return None, "this PR is not in the build"
            if row.get("status") != "ok" or not row.get("file"):
                return None, f"the build has no graph for this PR: {row.get('status')}"
            path = row["file"] if os.path.isabs(row["file"]) else os.path.join(folder, row["file"])
            return (path, "") if os.path.isfile(path) else (None, f"its file is not on this machine: {path}")
        for path in (os.path.join(folder, f"PR_{number}.pkl"),
                     os.path.join(folder, repo.replace("/", "_"), f"PR_{number}.pkl")):
            if os.path.isfile(path):
                return path, ""
        return None, "the folder has no graph for this PR"


class Sources:
    """A PR's record and file contents from the corpus export, by the graph's file nodes."""

    def __init__(self, export, record: Optional[dict], filenames: List[str]):
        self.export, self.record = export, record
        rows = {row["path"]: row for row in ((record or {}).get("change") or {}).get("files") or []}
        self.rows = [rows.get(str(name)) for name in filenames]
        self.cache: Dict[Tuple[int, str], Optional[List[str]]] = {}

    def text(self, f: int, side: str) -> Optional[List[str]]:
        if self.export is None or not 0 <= f < len(self.rows) or self.rows[f] is None:
            return None
        if (f, side) not in self.cache:
            row = self.rows[f]
            data = self.export.blob(row.get(f"{side}_blob")) if row.get(f"{side}_stored") else None
            lines = None
            if data is not None:
                lines = data.decode("utf-8", "replace").split("\n")
                if lines and lines[-1] == "":
                    lines = lines[:-1]                       # as S9 counts lines: none after the last newline
            self.cache[(f, side)] = lines
        return self.cache[(f, side)]

    def head(self, f: int) -> Optional[List[str]]:
        return self.text(f, "head")

    def base(self, f: int) -> Optional[List[str]]:
        return self.text(f, "base")


def open_export(folder: Optional[str]):
    if not folder or not os.path.isfile(os.path.join(folder, "manifest.json")):
        return None
    from mskit.corpus import Export
    return Export(folder)


# --------------------------------------------------------------------------- one version of one PR
def build_steps(graph: dict) -> List[str]:
    """How the graph was made, from its build record, in words."""
    build = graph.get("build") or {}
    config = build.get("config") or {}
    out = []
    if build:
        version = build.get("graph_version") or graph.get("graph_version", "?")
        made = f"PR_Risk_Main's graph builder, graph version {version}"
        if config.get("inherited_build"):
            made += f": {config['inherited_build']}"
        out.append(made)
    for step in build.get("model_study") or []:
        rest = ", ".join(f"{k} {v}" for k, v in step.items() if k != "step")
        out.append(f"model-study {step.get('step')}" + (f": {rest}" if rest else ""))
    return out


def lines_store(folders: Folders, graph_file: str, graph: dict, key: str) -> Optional[dict]:
    """The code-lines store a code-graph build was made from, when its folder sits beside the build."""
    for step in reversed((graph.get("build") or {}).get("model_study") or []):
        name = step.get("lines")
        if not name:
            continue
        reps = graph_file
        for _ in range(5):                                     # <reps>/<build>/graphs/<repo>/PR_n.pkl
            reps = os.path.dirname(reps)
            folder = os.path.join(reps, name)
            if os.path.isfile(os.path.join(folder, "index.csv")):
                path, _ = folders.find(folder, key)
                if path:
                    with open(path, "rb") as f:
                        return pickle.load(f)
                return None
    return None


def draw_version(entry: dict, graph: dict, graph_file: str, schema_module, vocabulary, sources, store) -> dict:
    names = gv.columns(graph, schema_module)
    build = graph.get("build") or {}
    overview = gv.overview(graph, names)
    details = {n["id"]: gv.node_details(graph, names, n["type"], n["index"], sources)
               for n in overview["nodes"] if n["index"] >= 0}
    kinds, why = gv.kind_names(vocabulary, build)
    lines = gv.line_view(graph, names, store, sources)
    ast = gv.ast_view(graph, names, kinds) if gv.node_count(graph, "ast") else None
    # A method may be opened from the line or ast panel without being drawn in the overview.
    wanted = {g["method"] for g in (lines or {}).get("groups", []) if g["method"] >= 0}
    wanted |= {t["method"] for t in (ast or {}).get("methods", [])}
    for m in sorted(wanted):
        details.setdefault(gv.node_id("method", m), gv.node_details(graph, names, "method", m, sources))
    notes = []
    if schema_module is None:
        notes.append("PR_Risk_Main's graph_schema was not found, so most columns are unnamed (x0, x1, ...)")
    if ast is not None and why:
        notes.append(f"ast kinds are shown as numbers: {why}")
    if lines is not None and not lines["from_store"] and lines["count"]:
        notes.append("the line build this graph was made from is not on this machine, so only this variant's edge "
                     "kinds are shown, and lines in no method node have no file")
    return {**entry, "state": "drawn", "file": graph_file, "steps": build_steps(graph),
            "texts": build.get("text_embeddings") or {}, "schema": gv.schema(graph, names), "overview": overview,
            "details": details, "lines": lines, "ast": ast, "notes": notes, "graph_version": graph.get("graph_version")}


# --------------------------------------------------------------------------- one PR
def chain_entries(spec: dict) -> List[dict]:
    """The spec's builds, with the graph folders their params read from elsewhere (PR_Risk_Main's study/graphs) added
    as inputs before the build that reads them."""
    out, seen = [], []
    for v in spec["versions"]:
        for param, path in (v.get("inputs") or {}).items():
            graphs = v.get("graphs") or ""
            if (graphs and same(path, graphs.split("#")[0])) or any(same(path, p) for p in seen):
                continue
            seen.append(path)
            out.append({"name": os.path.basename(os.path.normpath(path)), "builder": "", "kind": "input",
                        "about": f"graphs built elsewhere, read by {v['name']} as its {param}", "folder": path,
                        "built": True, "graphs": path, "sources": [], "params": {}})
        names = [os.path.basename(os.path.normpath(p)) for p in (v.get("inputs") or {}).values()
                 if not (v.get("graphs") and same(p, v["graphs"].split("#")[0]))]
        out.append({**v, "kind": v.get("kind") or "build", "sources": list(v.get("sources") or []) + names})
    return out


def intern(details: dict, texts: Dict[str, int], table: List[str]) -> None:
    """Long texts go into the page's shared table once, and a node names them by their place in it."""
    for d in details.values():
        text = d.get("text")
        if text and len(text.get("body") or "") > SHARED_TEXT:
            body = text.pop("body")
            digest = hashlib.sha1(body.encode("utf-8", "replace")).hexdigest()
            if digest not in texts:
                texts[digest] = len(table)
                table.append(body)
            text["ref"] = texts[digest]


def draw_pr(spec: dict, key: str, export, folders: Folders, schema_module, vocabulary) -> dict:
    record = next(export.records([key]), None) if export is not None else None
    entries = chain_entries(spec)
    versions, loaded, texts, table = [], {}, {}, []
    for entry in entries:
        name = entry["name"]
        if not entry.get("built"):
            versions.append({**entry, "state": "not built", "why": "not built on this machine"})
            continue
        if not entry.get("graphs"):
            versions.append({**entry, "state": "not a graph",
                             "why": "line stores, read by the code-graph builds" if entry.get("builder") == "code-lines"
                             else "a table or other build, not a graph"})
            continue
        path, why = folders.find(entry["folder"], key)
        if path is not None and not path.endswith(".pkl"):
            # A table build also names the graphs it read, but its rows point at its table.
            versions.append({**entry, "state": "not a graph", "why": f"its rows point at {os.path.basename(path)}, not "
                                                                    "at graphs"})
            continue
        if path is None:
            versions.append({**entry, "state": "missing", "why": why})
            continue
        twin = next((n for n, p in loaded.items() if same(p, path)), None)
        if twin is not None:
            versions.append({**entry, "state": "same", "same_as": twin,
                             "why": f"the same graph file as {twin}: this step added nothing to it"})
            continue
        with open(path, "rb") as f:
            graph = pickle.load(f)
        sources = Sources(export, record, gv.values(graph, "file", "filenames"))
        store = lines_store(folders, path, graph, key) if "stmt" in graph else None
        drawn = draw_version(entry, graph, path, schema_module, vocabulary, sources, store)
        intern(drawn["details"], texts, table)
        versions.append(drawn)
        loaded[name] = path
        print(f"  {name}: {', '.join(f'{n} {t}' for t, n in drawn['overview']['counts'].items() if n)}")
    by_name = {v["name"]: v for v in versions}
    for v in versions:
        if v["state"] != "drawn":
            continue
        # Compared with the first source drawn, or with the version a source only passed on.
        sources = [by_name[s] for s in v.get("sources") or [] if s in by_name]
        source = next((s for s in sources if s["state"] == "drawn"), None)
        if source is None:
            twin_of = next((s for s in sources if s["state"] == "same"), None)
            source = by_name.get(twin_of["same_as"]) if twin_of else None
        v["changes"] = gv.changes(source["schema"], v["schema"]) if source else []
        v["compared_with"] = source["name"] if source else None
    repo, _, number = key.partition("#")
    title = ((record or {}).get("text") or {}).get("title") or ""
    pr = {"key": key, "repo": repo, "number": int(number) if number.isdigit() else number, "title": title,
          "label": (record or {}).get("label"), "split": (record or {}).get("split"),
          "created_at": (record or {}).get("created_at")}
    return {"pr": pr, "experiment": spec.get("experiment"), "made": dt.date.today().isoformat(),
            "export": bool(export), "versions": versions, "texts": table,
            "title": f"PR #{number} in {repo}: its graph in every version"
                     + (f" of {spec['experiment']['name']}" if spec.get("experiment") else "")}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True, help="the view spec python -m modelstudy view writes")
    args = parser.parse_args(argv)
    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)
    schema_module = load_schema(spec.get("pr_risk_main"))
    vocabulary = load_vocabulary(spec.get("pr_risk_main"))
    export = open_export(spec.get("export"))
    if export is None:
        print("No corpus export here, so the page shows no code text and no PR text.")
    folders = Folders()
    try:
        for item in spec["prs"]:
            print(f"{item['key']}:")
            data = draw_pr(spec, item["key"], export, folders, schema_module, vocabulary)
            os.makedirs(os.path.dirname(os.path.abspath(item["out"])), exist_ok=True)
            page.write(item["out"], data)
            print(f"  wrote {item['out']}")
    finally:
        if export is not None:
            export.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
