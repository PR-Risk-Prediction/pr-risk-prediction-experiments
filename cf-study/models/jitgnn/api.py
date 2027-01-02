"""Adapter for JITGNN (docs/contract.md). The run is a run folder of train.py.

A commit is read from its project's git clone, and its graphs are built as for training (AstDiff.java). Scores come
without the authors' dropout (jitgnn.py).

The clones' folders come from the option clones, or from JITGNN_CLONES in the environment (local.toml, README.md).
Other options (an experiment pair's options table):
    edit         "after" (default): the graph view offers the links of the tree after the commit, the part that a change
                 of code can still change. "all": also those of the tree before it
    tokenizer    the Hugging Face tokenizer whose tokens the code view lists, for example "microsoft/codebert-base"
    trained_on   true: also serve the commits the model was trained on. They are left out by default
    threads      files that GumTree compares at the same time (default 1). Worth it for thousands of edits
    device       "cpu" (default) or "cuda"
    cores        PyTorch's threads (default 1). A commit is small, and more threads only wait for each other. To go
                 faster, run several pairs side by side

The "graph" view, the kept nodes of the syntax trees before and after the commit (trees.py):
    instance(key, "graph", detail="summary")  how many nodes and links, and the files. detail="full" adds the links
                                              (edge_lists), the nodes' labels and the other parts of the input
                                              (feature_units)
    predict(key, "graph", edit_sets)          {"op": "drop_edge", "relation": ["after", "parent_of", "after"],
                                              "index": i}, {"op": "add_edge", "relation": [...], "endpoints": [a, b]},
                                              and {"op": "mask_feature", "node_type": "commit", "node": 0, "unit": u},
                                              which leaves out a part of the input: the words or the change marks of
                                              all nodes of a tree, or a group of metrics
    locate(key, "graph", edits)               the code of the nodes at a link's ends
    graph_data, soft_forward                  for CF2 and CFExplainer, which learn a weight for every link

The "code" view, the commit's Java files:
    instance(key, "code", detail="summary")   each Java file with its diff. detail="full" adds the file before and
                                              after. With a tokenizer, windows lists the tokens around the changes, the
                                              same ones as KG-Commit's adapter
    predict(key, "code", edit_sets)           {"op": "replace", "file": i, "line": L, "start": a, "end": b, "text": t}
                                              changes the commit's final file, {"op": "rewrite", "file": i, "text": t}
                                              replaces all of it. The graphs are then built again from the edited files
    locate, parses                            the edited lines, and whether the edited files have no new syntax error

Of the 12 metrics only the added and deleted lines follow a rewrite. A replaced token leaves them as they are.
"""
import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

NAME = "jitgnn"
VIEW_OPS = {"graph": ["drop_edge", "add_edge", "mask_feature"], "code": ["replace", "rewrite"]}
EDIT = ("after", "all")


def load(run, instances, options):
    return JITGNN(run, instances, options or {})


def neighbour(name, file):
    """A module of another model's adapter. Both of these need the standard library only."""
    spec = importlib.util.spec_from_file_location(f"jitgnn_{file}", HERE.parent / name / f"{file}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class File(NamedTuple):
    path: str
    before: str
    after: str
    status: str                                     # A, M or D


class JITGNN:
    def __init__(self, run, instances, options):
        if not run:
            raise ValueError("give a run folder of train.py (the pair's run in the experiment file)")
        self.edit = options.get("edit", "after")
        if self.edit not in EDIT:
            raise ValueError(f"edit is after or all, not {self.edit!r}")
        from graphs import AstDiff, clone_folders
        from jitgnn import Trained
        self.run, self.instances, self.options = Path(run), instances, options
        self.folders = clone_folders(options.get("clones"))
        self.trained = Trained(run, options.get("device", "cpu"), int(options.get("cores", 1)))
        self.astdiff = AstDiff(int(options.get("threads", 1)))
        # The reading of lines and tokens is shared, so that all models are asked about the same tokens of a commit.
        self.codeview, self.kg_commit = neighbour("pr-hetero-gnn", "codeview"), neighbour("kg-commit", "api")
        self.tokenizer_name, self._tokenizer = options.get("tokenizer"), None
        self.projects, self.metrics = {}, {}

    # ----------------------------------------------------------------- the handler's methods
    def info(self):
        return {"name": NAME, "views": list(VIEW_OPS), "threshold": 0.5, "run": str(self.run), "edit": self.edit,
                "epoch": self.trained.epoch, "edit_ops": sorted({op for ops in VIEW_OPS.values() for op in ops}),
                "view_ops": VIEW_OPS, "graph_domain": "typed_relations",
                "relations": [{"relation": list(r), "directed": False} for r in self._offered()]}

    def keys(self):
        """The commits of the projects that have a clone, without those the model has seen in training."""
        from graphs import find_clones
        with open(self.instances, encoding="utf-8") as f:
            found = [json.loads(line) for line in f]
        served = {p for p in {i["project"] for i in found} if find_clones(self.folders, p)}
        seen = set()
        if not self.options.get("trained_on"):
            sets = self._data() / "sets" / "balanced_train.txt"
            seen = set(sets.read_text(encoding="utf-8").split())
        return [i["key"] for i in found if i["project"] in served and i["key"] not in seen]

    def instance(self, key, view, detail="summary"):
        self._check(view)
        return {"key": key, **(self._show_graph if view == "graph" else self._show_code)(key, detail)}

    def predict(self, key, view, edit_sets):
        self._check(view)
        if view == "graph":
            commit = self._commit(key)
            return [self.trained.score(commit, commit.edit(edits, self._offered())) for edits in edit_sets]
        files, original, scores = self._read(key), self._sides(key), []
        texts = [self._edited(files, edits) for edits in edit_sets]
        new = iter(self.astdiff.many([(files[n].before, text) for changed in texts for n, text in changed.items()]))
        for edits, changed in zip(edit_sets, texts, strict=True):
            sides = list(original)
            for n in changed:
                sides[n] = next(new)
            metrics = self._metrics_after(key, files, edits, changed)
            scores.append(self.trained.score(self.trained.open(sides, metrics)))
        return scores

    def locate(self, key, view, edits):
        self._check(view)
        files, found = self._read(key), []
        if view == "code":
            for n, file_edits in self._by_file(files, edits).items():
                lines = set()
                for e in file_edits:
                    lines |= {int(e["line"])} if e["op"] == "replace" else \
                        self.kg_commit.rewritten(files[n].after, e["text"])
                found += self.kg_commit.locations(files[n].path, "after", lines, "line")
        else:
            commit = self._commit(key)
            for edit in edits:
                found += self._places(files, commit, edit) if edit["op"] != "mask_feature" else []
        return [place for n, place in enumerate(found) if place not in found[:n]]

    def parses(self, key, view, edit_sets):
        """For each edit set, whether no edited file has more syntax errors than the commit's own version. An edit can
        break a file so badly that the parser itself fails. That file does not parse either."""
        if view != "code":
            raise ValueError("only the code view edits files that can be parsed")
        from graphs import ERRORS
        files, verdicts = self._read(key), []
        for edits in edit_sets:
            texts = self._edited(files, edits)
            errors = self.astdiff.many([(files[n].after, text) for n, text in texts.items()], ERRORS)
            verdicts.append(all(found is not None and found[1] <= found[0] for found in errors) if errors else None)
        return verdicts

    def close(self):
        self.astdiff.close()
        for project in self.projects.values():
            project.close()

    # ----------------------------------------------------------------- in-process, for methods that need gradients
    def graph_data(self, key):
        """The commit's links: data.edge_types, data[relation].edge_index (parent, child) and data.num_nodes."""
        from jitgnn import GraphData
        return GraphData(self._commit(key), self._offered())

    def soft_forward(self, data, edge_weights=None, feature_weights=None):
        """The score as a tensor that carries gradients, with a weight from 0 to 1 for every link. At 0 a link is
        dropped and at 1 it is untouched, exactly as with drop_edge."""
        if feature_weights:
            raise ValueError("this model has no soft weights for inputs, only for links")
        return self.trained.soft_score(data.commit, {tuple(r): w for r, w in (edge_weights or {}).items()})

    # ----------------------------------------------------------------- a commit
    def _check(self, view):
        if view not in VIEW_OPS:
            raise ValueError(f"this model has the views {list(VIEW_OPS)}, not {view!r}")

    def _offered(self):
        from trees import RELATIONS
        return RELATIONS if self.edit == "all" else RELATIONS[1:]

    def _data(self):
        """data/apachejit/, also when the instances are those of another dataset made from it."""
        here = Path(self.instances).resolve().parent
        return next((f for f in (here, here.parent / "apachejit") if (f / "sets").is_dir()), here)

    def _project(self, name):
        from graphs import Project, find_clones
        if name not in self.projects:
            clones = find_clones(self.folders, name)
            if not clones:
                raise ValueError(f"no clone of {name} in {[str(f) for f in self.folders]}")
            self.projects[name] = Project(clones)
        return self.projects[name]

    @lru_cache(maxsize=4)                                                   # noqa: B019  (the adapter lives all along)
    def _read(self, key):
        name, commit = key.removeprefix("apache/").split("@")
        project = self._project(name)
        if commit not in (changes := project.changes([commit])):
            raise ValueError(f"no clone of {name} has the commit {commit}")
        return [File(path, project.text(old), project.text(new), "D" if not new.strip("0") else
                     "A" if not old.strip("0") else "M") for path, old, new in changes[commit]]

    @lru_cache(maxsize=4)                                                   # noqa: B019
    def _sides(self, key):
        return self.astdiff.many([(f.before, f.after) for f in self._read(key)])

    @lru_cache(maxsize=4)                                                   # noqa: B019
    def _commit(self, key):
        return self.trained.open(self._sides(key), self._metrics_of(key))

    def _metrics_of(self, key):
        from inputs import read_metrics
        project, commit = key.removeprefix("apache/").split("@")
        if project not in self.metrics:
            self.metrics[project] = read_metrics(self._data() / "projects", [project])
        return list(self.metrics[project][commit][1])

    def _metrics_after(self, key, files, edits, texts):
        """The commit's metrics, with the added and deleted lines that a rewrite leads to (the first two)."""
        metrics = self._metrics_of(key)
        for n in {int(e["file"]) for e in edits if e["op"] == "rewrite"}:
            old, new = (line_counts(files[n].before, text) for text in (files[n].after, texts[n]))
            metrics[:2] = [max(0, metrics[i] + new[i] - old[i]) for i in (0, 1)]
        return metrics

    # ----------------------------------------------------------------- the graph view
    def _show_graph(self, key, detail):
        from trees import RELATIONS, UNITS, VERSIONS
        commit = self._commit(key)
        links = {",".join(r): commit.links[RELATIONS.index(r)].T.tolist() for r in self._offered()}
        nodes = {v: len(graph.label) for v, graph in zip(VERSIONS, commit.graphs, strict=True)}
        shown = {"nodes": {**nodes, "commit": 1}, "edges": {r: len(pairs) for r, pairs in links.items()},
                 "files": [f.path for f in self._read(key)]}
        if detail == "full":
            labels = {v: [commit.label(i, node) for node in range(nodes[v])] for i, v in enumerate(VERSIONS)}
            shown.update(edge_lists=links, labels=labels, feature_units={"commit": UNITS})
        return shown

    def _places(self, files, commit, edit):
        """Where the nodes at the ends of a link stand."""
        from trees import RELATIONS, VERSIONS, relation_of
        version = RELATIONS.index(relation_of(edit))
        ends = commit.links[version][:, int(edit["index"])][1:] if edit["op"] == "drop_edge" else edit["endpoints"]
        for node in map(int, ends):                                         # a link belongs to its child
            n, start, end = (int(x) for x in commit.places[version][node])
            if start >= 0:
                text = getattr(files[n], VERSIONS[version])
                lines = range(line_at(text, start), line_at(text, max(start, end - 1)) + 1)
                label = commit.label(version, node)
                yield from self.kg_commit.locations(files[n].path, VERSIONS[version], lines, label)

    # ----------------------------------------------------------------- the code view
    def _show_code(self, key, detail):
        files, diffs = self._read(key), self._diffs(key)
        shown = {"files": [{"file": n, "path": f.path, "status": f.status, "editable": f.status != "D",
                            "diff": diffs.get(f.path, "")} for n, f in enumerate(files)]}
        if detail == "full":
            for entry, f in zip(shown["files"], files, strict=True):
                entry.update(before=f.before, after=f.after)
        if self.tokenizer_name:
            windows = self.kg_commit.KGCommit._windows
            shown["windows"] = [w for n, f in enumerate(files) if f.status != "D"
                                for w in windows(self, n, f, diffs.get(f.path, ""))]
        return shown

    def tokenizer(self):
        return self.kg_commit.KGCommit.tokenizer(self)

    def _diffs(self, key):
        name, commit = key.removeprefix("apache/").split("@")
        found = {}
        for diff in re.split(r"(?m)^(?=diff --git )", self._project(name).show(commit)):
            path = re.search(r"(?m)^\+\+\+ b/(.*?)\t?$", diff) or re.search(r"(?m)^--- a/(.*?)\t?$", diff)
            if path:
                found[path[1]] = diff
        return found

    @staticmethod
    def _by_file(files, edits):
        found = {}
        for edit in edits:
            n = int(edit["file"])
            if not 0 <= n < len(files) or files[n].status == "D":
                raise ValueError(f"the commit has {len(files)} Java files, and file {n} cannot be edited")
            found.setdefault(n, []).append(edit)
        return found

    def _edited(self, files, edits):
        """{file number: its text with the edits made}"""
        texts = {}
        for n, file_edits in self._by_file(files, edits).items():
            ops = {edit["op"] for edit in file_edits}
            if ops == {"replace"}:
                texts[n] = self.codeview.apply_edits(files[n].after, file_edits)
            elif ops == {"rewrite"} and len(file_edits) == 1:
                texts[n] = str(file_edits[0]["text"])
            else:
                raise ValueError("a file takes either replace edits or one rewrite")
        return texts


def line_counts(before, after):
    """(added, deleted) lines between two versions of a file."""
    import difflib
    steps = difflib.SequenceMatcher(None, before.splitlines(), after.splitlines(), autojunk=False).get_opcodes()
    changed = [s for s in steps if s[0] != "equal"]
    return sum(s[4] - s[3] for s in changed), sum(s[2] - s[1] for s in changed)


def line_at(text, position):
    """The line, from 1, of a position that Java counted. Java counts some characters, such as emoji, as two."""
    if not text.isascii() and max(text) > "\uffff":
        return text.encode("utf-16-le")[:2 * position].decode("utf-16-le", "ignore").count("\n") + 1
    return text.count("\n", 0, position) + 1


if __name__ == "__main__":
    print(json.dumps(load(sys.argv[1], sys.argv[2], {}).info(), indent=1))
