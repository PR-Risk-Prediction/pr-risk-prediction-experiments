"""
Line nodes for edited pull requests, so that a model of a code graph (PDG, DFG or CFG) can be replayed too.

The method graph of an edited PR is rebuilt first, as for every other model (rebuild.py, scoring.py). Then Joern reads
the PR's Java files as the edit leaves them, and the lines and links are made by the code that made the stored ones
(representations/code-lines and code-graph).

What Joern links depends a little on the other files it reads at the same time: a data link can come or go with whether
it sees the method that a line calls. So Joern gets all of a PR's changed Java files, and a batch holds one version of a
PR beside other PRs, as in the build of the stored graphs. Two versions of one PR in a batch would confuse it.

A PR without an edit goes through Joern as well. It has to come back with its stored lines, and with a score that is off
by no more than scoring.py allows. Otherwise it is left out. The share of links that differ is reported.

    into(scoring, spec)     makes scoring.run work on graphs with line nodes. replay.py calls it when it meets them

Joern's output is kept beside the export, one entry per version of a PR, so scoring another model of the same edits does
not run it again. Needs Joern (JOERN_HOME) and its Java, which the harness names in the spec. scoring.py itself knows
nothing of this: finished builds of representations/fix-pairs name it as their code.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cases as making
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPRESENTATIONS = os.path.join(HERE, os.pardir, os.pardir, "representations")
LINE = "stmt"
FILES_PER_BATCH = 300           # Java files given to Joern at once, as in code-lines
EDITS = "edits"                 # the folder of the Joern cache that holds edited PRs
LINES_OFF = 0.05                # the share of a PR's lines that may differ from the stored ones


def _module(name: str, *path: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPRESENTATIONS, *path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lines = _module("code_lines_rules", "code-lines", "lines.py")
joern = _module("code_lines_joern", "code-lines", "joern.py")


def origin(graphs: str) -> Optional[dict]:
    """The builds behind a folder of code graphs: {methods, lines, edges}. None for graphs without line nodes."""
    while True:
        path = os.path.join(graphs, "spec.json")
        if not os.path.isfile(path):
            return None
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        params = spec.get("params") or {}
        if spec.get("builder") == "code-graph":
            return {"methods": params["source"], "lines": params["lines"], "edges": list(params["edges"])}
        if spec.get("builder") != "pr-extras":
            return None
        graphs = params["source"]


# --------------------------------------------------------------------------- one version of a PR
@dataclass(frozen=True)
class JavaFile:
    """A changed Java file of a PR: its file node, its text, and the lines the PR changed, as git groups them."""
    node: int
    path: str
    text: bytes
    marks: Tuple[Tuple[int, str], ...]          # (line, "added" or "modified")

    @property
    def changed(self) -> Set[int]:
        return {line for line, _ in self.marks}


def version_key(files: Sequence[JavaFile]) -> str:
    """Names a version of a PR in the cache and in Joern's files, as "<repository>#<PR>" does for a PR."""
    listed = [(f.node, f.path, hashlib.sha256(f.text).hexdigest(), sorted(f.changed)) for f in files]
    return f"{EDITS}#{hashlib.sha256(json.dumps(listed).encode()).hexdigest()[:24]}"


def marks_of(base: bytes, text: bytes) -> Tuple[Tuple[int, str], ...]:
    """The lines of `text` that differ from `base`, as the export's own diff (git diff -U3) marks them."""
    if base == text:
        return ()
    with tempfile.TemporaryDirectory(prefix="line-nodes-") as folder:
        for side, blob in (("a", base), ("b", text)):
            with open(os.path.join(folder, side), "wb") as f:
                f.write(blob)
        done = subprocess.run(["git", "-c", "core.autocrlf=false", "diff", "--no-index", "-U3", "--no-color",
                               "--no-ext-diff", "a", "b"], cwd=folder, capture_output=True)
    if done.returncode not in (0, 1):
        raise RuntimeError(f"git diff failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    found = lines.change_kinds(done.stdout.decode("utf-8", "replace"))
    return tuple(sorted(next(iter(found.values()), {}).items()))


# --------------------------------------------------------------------------- the lines of one PR
def store_of(found: dict, embedding: int) -> dict:
    """What lines.pr_lines found, as code-lines stores it. The embeddings are still zeros."""
    n = len(found["keys"])
    return {"keys": np.asarray(found["keys"], dtype=np.int64).reshape(n, 2),
            "numbers": np.asarray(found["numbers"], dtype=np.float32).reshape(n, len(lines.COLUMNS)),
            "embedding": np.zeros((n, embedding), dtype=np.float32),
            "method_index": np.asarray(found["method_index"], dtype=np.int64),
            "edges": {kind: np.asarray(found["edges"][kind], dtype=np.int64).reshape(-1, 2).T.copy()
                      for kind in lines.EDGE_KINDS}}


def differences(stored: dict, made: dict, kinds: Sequence[str]) -> Tuple[float, float]:
    """The shares of a PR's lines and of its links (of these kinds) that differ between the stored ones and the ones
    made again without an edit. A line differs when only one of the two has it, or when its numbers or method do."""
    def of(each: dict) -> Tuple[set, set]:
        keys = [tuple(key) for key in each["keys"].tolist()]
        nodes = {(key, *row, int(method)) for key, row, method in zip(keys, each["numbers"].tolist(),
                                                                      each["method_index"])}
        links = {(kind, keys[a], keys[b]) for kind in kinds for a, b in each["edges"][kind].reshape(2, -1).T.tolist()}
        return nodes, links
    pairs = list(zip(of(stored), of(made)))
    return tuple(len(a ^ b) / max(1, len(a | b)) for a, b in pairs)


def rounds(versions: Sequence[Tuple[str, str, list]], files_per_batch: int) -> List[List[Tuple[str, list]]]:
    """
    Batches for Joern with one version of a PR at most. versions: [(PR, version key, files)]. PRs with about as many
    versions share their batches, so few batches stay small.
    """
    by_pr: Dict[str, List[Tuple[str, list]]] = {}
    for pr, key, files in versions:
        by_pr.setdefault(pr, []).append((key, files))
    made, group, count = [], [], 0

    def close():
        for k in range(max(map(len, group), default=0)):
            made.append([each[k] for each in group if k < len(each)])
    for each in sorted(by_pr.values(), key=len, reverse=True):
        if group and count + len(each[0][1]) > files_per_batch:
            close()
            group, count = [], 0
        group.append(each)
        count += len(each[0][1])
    close()
    return made


# --------------------------------------------------------------------------- every edited PR
class LineNodes:
    """Turns edited method graphs into code graphs: `read` has Joern read every version first, `add` makes the lines."""

    def __init__(self, spec: dict, parts: dict):
        from mskit.corpus import Export
        from mskit.graphs import build_record, load_graph, source_graphs
        made = build_record(parts["lines"])
        self.load_graph = load_graph
        self.add_lines = _module("code_graph_build", "code-graph", "build.py").add_lines
        self.edges, self.hops, self.embedding = parts["edges"], int(made["hops"]), int(made["embedding"])
        self.width = len(made["columns"]) + self.embedding
        self.stores, _ = source_graphs(parts["lines"])
        self.graphs, _ = source_graphs(spec["graphs"])
        self.export, self.export_folder = Export(spec["export"]), spec["export"]
        self.java_home = spec.get("java_home")
        self.files: Dict[tuple, List[JavaFile]] = {}        # of each version that was read
        self.off: Dict[str, Tuple[float, float]] = {}       # what differs in each PR without an edit: lines, links

    # ----------------------------------------------------------------------- what Joern has to read
    def versions(self, texts: Dict[tuple, Dict[str, bytes]]) -> Dict[tuple, List[JavaFile]]:
        """{a version: the PR's Java files as it leaves them}, for the files that code-lines gives Joern."""
        nodes = {key: {name: i for i, name in enumerate(self.load_graph(self.graphs[key])["file"]["filenames"])}
                 for key in {name[0] for name in texts}}
        prs: Dict[str, dict] = {}
        with self.export as export:
            for record in export.records(set(nodes)):
                key, marks = record["key"], lines.change_kinds(export.patch(record["key"]) or "")
                prs[key] = {}
                for row in record["change"]["files"]:
                    if row["path"] not in nodes[key] or row.get("language") != "java" or row["status"] == "removed" \
                            or not row.get("head_stored"):
                        continue
                    base = export.blob(row["base_blob"]) if row["status"] != "added" else b""
                    changed = lines.lines_of(row.get("changed_head") or [])
                    own = marks.get(row["path"], {})
                    prs[key][row["path"]] = (base or b"", export.blob(row["head_blob"]) or b"",
                                             tuple(sorted((line, own.get(line, "")) for line in changed)))
        jobs = sorted({(prs[name[0]][path][0], text) for name, edited in texts.items() for path, text in edited.items()
                       if path in prs[name[0]] and text != prs[name[0]][path][1]})
        with ThreadPoolExecutor(8) as pool:
            marked = dict(zip(jobs, pool.map(lambda job: marks_of(*job), jobs)))
        found = {}
        for name, edited in texts.items():
            files = []
            for path, (base, head, marks) in prs[name[0]].items():
                text = edited.get(path, head)
                files.append(JavaFile(nodes[name[0]][path], path, text,
                                      marks if text == head else marked[(base, text)]))
            found[name] = sorted((f for f in files if f.marks), key=lambda f: f.node)
        return found

    def read(self, texts: Dict[tuple, Dict[str, bytes]]) -> None:
        """Have Joern read every version it has not read yet. texts: {a version: {path: the file as it leaves it}}."""
        home = os.environ.get("JOERN_HOME")
        if not home:
            raise SystemExit("JOERN_HOME is not set. Name the joern-cli folder in local.toml: [env_vars] JOERN_HOME")
        self.cache, started = joern.cache_folder(self.export_folder, home), time.time()
        self.files = self.versions(texts)
        wanted = {version_key(files): (name[0], files) for name, files in self.files.items() if files}
        todo = [(pr, key, [(f.node, f.path, f.text, f.changed) for f in files]) for key, (pr, files) in wanted.items()
                if joern.cached(self.cache, key, key) is None]
        print(f"{len(wanted)} versions of the PRs' Java files. Joern still has to read {len(todo)}, "
              f"{sum(len(files) for _, _, files in todo)} files", flush=True)
        if not todo:
            return
        with tempfile.TemporaryDirectory(prefix="joern-work-", dir=os.path.dirname(self.cache)) as work, \
                ThreadPoolExecutor(int(os.environ.get("MS_JOERN_WORKERS", "2"))) as pool:
            jobs = [pool.submit(self._read_batch, batch, home, work) for batch in rounds(todo, FILES_PER_BATCH)]
            for done, job in enumerate(jobs, 1):
                job.result()
                if done % 10 == 0 or done == len(jobs):
                    print(f"Joern: {done} of {len(jobs)} batches, {time.time() - started:.0f} s", flush=True)

    def _read_batch(self, batch: list, home: str, work: str) -> None:
        for key, rows in joern.run_batch(batch, home, self.java_home, work)[0].items():
            joern.keep(self.cache, key, key, rows)          # at once, so that a stopped run loses little

    # ----------------------------------------------------------------------- the graphs
    def add(self, items: List[dict]) -> None:
        """Turn the method graph of each item into a code graph. A PR whose lines do not come back gets a problem."""
        for item in items:
            if item["problem"]:
                continue
            files, method = self.files[name_of(item)], item["graph"]["method"]
            key = version_key(files)
            by_name = lines.read_export(joern.cached(self.cache, key, key) or [] if files else [])
            exported = {f.node: by_name.get(joern.joern_name(key, f.node, f.path)) for f in files}
            sources = {f.node: {"text": f.text.decode("utf-8", "replace").split("\n"), "changed": f.changed,
                                "marks": dict(f.marks)} for f in files}
            made = lines.pr_lines({node: data for node, data in exported.items() if data}, sources,
                                  lines.owner_table(method), self.hops)
            store = store_of(made, self.embedding)
            if item["kind"] == "same":
                with open(self.stores[item["key"]], "rb") as f:
                    self.off[item["key"]] = differences(pickle.load(f), store, self.edges)
                if self.off[item["key"]][0] > LINES_OFF:
                    item["problem"] = f"{self.off[item['key']][0]:.1%} of its lines differ"
            item["line_texts"], item["line_keys"] = list(enumerate(made["texts"])), store["keys"]
            item["graph"] = self.add_lines(item["graph"], store, self.edges, self.width)
            item["graph"]["build"] = self.load_graph(self.graphs[item["key"]])["build"]

    def embedding_difference(self, item: dict) -> float:
        """The largest difference between a PR's line embeddings and the stored ones, over the lines that both have."""
        with open(self.stores[item["key"]], "rb") as f:
            stored = pickle.load(f)
        row = {tuple(key): i for i, key in enumerate(stored["keys"].tolist())}
        both = [(i, row[tuple(key)]) for i, key in enumerate(item["line_keys"].tolist()) if tuple(key) in row]
        if not both:
            return 0.0
        mine, theirs = map(list, zip(*both))
        made = item["graph"][LINE]["x"][mine, -self.embedding:]
        return float(np.abs(made - stored["embedding"][theirs]).max())

    def report(self) -> dict:
        """How closely the PRs without an edit came back: for the log and the build's record."""
        off = np.array(list(self.off.values()) or [(0.0, 0.0)])
        found = {}
        for i, what in enumerate(("lines", "links")):
            found[what] = {"prs": len(off), "exactly_the_stored_ones": int((off[:, i] == 0).sum()),
                           "mean_share_that_differs": round(float(off[:, i].mean()), 5),
                           "largest_share_that_differs": round(float(off[:, i].max()), 5)}
            print(f"{what} of the {len(off)} PRs without an edit: {found[what]['exactly_the_stored_ones']} PRs have "
                  f"exactly the stored ones, on average {off[:, i].mean():.2%} differ, at most {off[:, i].max():.1%}",
                  flush=True)
        return found


def embed_lines(items: Sequence[dict], bert) -> int:
    """Fill in the embeddings of the items' lines. Equal lines are embedded once. Returns how many there are."""
    from mskit.embed import DIM
    texts = sorted({text for item in items for _, text in item["line_texts"]})
    if texts:
        window = int(items[0]["graph"]["build"]["text_embeddings"]["stmt_max_length"])
        vectors = dict(zip(texts, bert.embed(bert.tokens(texts, window))))
        for item in items:
            for row, text in item["line_texts"]:
                item["graph"][LINE]["x"][row, -DIM:] = vectors[text]
    return len(texts)


def name_of(item: dict) -> tuple:
    return item["key"], item["fix"], item["kind"], int(item["n"])


def edited_texts(folder: str) -> Dict[tuple, Dict[str, bytes]]:
    """{a case: {path: the file as the case leaves it}}."""
    return {name_of(case): {f["path"]: f["text"].encode("utf-8", "surrogateescape") for f in case["files"]}
            for _, group in making.read(folder) for case in group}


# --------------------------------------------------------------------------- scoring.py, for code graphs
def into(scoring, spec: dict) -> None:
    """Make `scoring.run(spec, ...)` rebuild, embed and check line nodes as well."""
    parts = origin(spec["graphs"])
    if parts is None:
        raise SystemExit(f"{spec['graphs']} holds no line nodes")
    embed, difference, part_of = scoring.embed, scoring.embedding_difference, scoring.part_of
    maker = LineNodes(spec, parts)

    def rebuilt_with_lines(given: dict, folder: str, workers: int) -> List[dict]:
        from mskit.graphs import source_graphs
        files, _ = source_graphs(parts["methods"])
        groups = dict(making.read(folder))
        missing = sorted(set(groups) - set(files))
        if missing:
            raise SystemExit(f"{len(missing)} PRs have no graph in {parts['methods']}, for example {missing[0]}")
        items = [item for made in scoring.rebuilt_prs(given["export"], given["pr_risk_main"], groups, files, workers)
                 for item in made]
        texts = edited_texts(folder)
        maker.read({name_of(item): texts[name_of(item)] for item in items if not item["problem"]})
        maker.add(items)
        maker.report()
        return items

    def embed_with_lines(items: Sequence[dict], bert=None) -> Tuple[int, str]:
        from mskit.embed import CodeBert
        bert = bert or CodeBert()
        count, device = embed(items, bert)
        return count + embed_lines(items, bert), device

    def difference_with_lines(item: dict, graph_path: str) -> float:
        return max(difference(item, graph_path), maker.embedding_difference(item))

    scoring.rebuilt, scoring.embed = rebuilt_with_lines, embed_with_lines
    scoring.embedding_difference = difference_with_lines
    # A line's numbers say what stands on it, so they belong with the counts of ifs and calls.
    scoring.part_of = lambda node_type, column: scoring.CODE if node_type == LINE else part_of(node_type, column)
