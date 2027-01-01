"""Adapter for JITGNN (docs/contract.md). The run is a run folder of train.py.

A commit is read from its project's git clone. An edit changes the commit's final files, and the graphs are then built
again from the edited files, as for any commit (AstDiff.java). Scores come without the authors' dropout (jitgnn.py).

The clones' folders come from the option clones, or from JITGNN_CLONES in the environment (local.toml, README.md).
Other options:
    trained_on   true: also serve the commits the model was trained on. They are left out by default
    threads      files compared at the same time (default 1)
    device       "cpu" (default) or "cuda"

The "code" view, the commit's Java files:
    instance(key, "code", detail="summary")   each Java file with its diff. detail="full" adds the file before and after
    predict(key, "code", edit_sets)           {"op": "replace", "file": i, "line": L, "start": a, "end": b, "text": t}
                                              changes the commit's final file, {"op": "rewrite", "file": i, "text": t}
                                              replaces all of it
    locate, parses                            the edited lines, and whether GumTree can still read the edited files

Of the 12 metrics only the added and deleted lines follow a rewrite. A replaced token leaves them as they are.
"""
import importlib.util
import json
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

NAME = "jitgnn"
OPS = ["replace", "rewrite"]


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
    deleted: bool


class JITGNN:
    def __init__(self, run, instances, options):
        from graphs import AstDiff, clone_folders
        from jitgnn import Trained
        if not run:
            raise ValueError("give a run folder of train.py (the pair's run in the experiment file)")
        self.run, self.instances, self.options = Path(run), instances, options
        self.folders = clone_folders(options.get("clones"))
        self.trained = Trained(run, options.get("device", "cpu"))
        self.astdiff = AstDiff(int(options.get("threads", 1)))
        self.codeview, self.lines = neighbour("pr-hetero-gnn", "codeview"), neighbour("kg-commit", "api")
        self.clones, self.metrics = {}, {}

    def info(self):
        return {"name": NAME, "views": ["code"], "threshold": 0.5, "run": str(self.run), "edit_ops": OPS,
                "view_ops": {"code": OPS}, "epoch": self.trained.epoch}

    def keys(self):
        """The commits of the projects that have a clone, without those the model has seen in training."""
        from graphs import find_clone
        with open(self.instances, encoding="utf-8") as f:
            found = [json.loads(line) for line in f]
        served = {p for p in {i["project"] for i in found} if find_clone(self.folders, p)}
        seen = set()
        if not self.options.get("trained_on"):
            sets = Path(self.instances).parent / "sets" / "balanced_train.txt"
            seen = set(sets.read_text(encoding="utf-8").split())
        return [i["key"] for i in found if i["project"] in served and i["key"] not in seen]

    def instance(self, key, view, detail="summary"):
        files = self._files(key, view)
        diffs = self._diffs(key)
        shown = [{"file": n, "path": f.path, "editable": not f.deleted, "diff": diffs.get(f.path, "")}
                 for n, f in enumerate(files)]
        if detail == "full":
            for entry, f in zip(shown, files, strict=True):
                entry.update(before=f.before, after=f.after)
        return {"key": key, "files": shown}

    def predict(self, key, view, edit_sets):
        files, scores = self._files(key, view), []
        original = self._graphs(key)
        texts = [self._edited(files, edits) for edits in edit_sets]
        edited = [(files[n].before, text) for changes in texts for n, text in changes.items()]
        new = iter(self.astdiff.many(edited))
        for edits, changes in zip(edit_sets, texts, strict=True):
            graphs = list(original)
            for n in changes:
                graphs[n] = next(new)
            metrics = self._metrics_after(key, files, edits, changes)
            scores.append(self.trained.score_files(graphs, metrics))
        return scores

    def locate(self, key, view, edits):
        files, found = self._files(key, view), []
        for n, file_edits in self._by_file(files, edits).items():
            lines = set()
            for e in file_edits:
                lines |= {int(e["line"])} if e["op"] == "replace" else self.lines.rewritten(files[n].after, e["text"])
            found += self.lines.locations(files[n].path, "after", lines, "line")
        return found

    def parses(self, key, view, edit_sets):
        """For each edit set, whether GumTree reads every edited file, unless it cannot read the commit's own either."""
        files, verdicts = self._files(key, view), []
        for edits in edit_sets:
            texts = self._edited(files, edits)
            ok = [graph is not None or self._graphs(key)[n] is None for n, graph in
                  zip(texts, self.astdiff.many([(files[n].before, t) for n, t in texts.items()]), strict=True)]
            verdicts.append(all(ok) if ok else None)
        return verdicts

    def close(self):
        self.astdiff.close()
        for clone in self.clones.values():
            clone.close()

    # ----------------------------------------------------------------- a commit
    def _clone(self, project):
        from graphs import Clone, find_clone
        if project not in self.clones:
            folder = find_clone(self.folders, project)
            if folder is None:
                raise ValueError(f"no clone of {project} in {[str(f) for f in self.folders]}")
            self.clones[project] = Clone(folder)
        return self.clones[project]

    @lru_cache(maxsize=8)                                                   # noqa: B019  (the adapter lives all along)
    def _read(self, key):
        project, commit = key.removeprefix("apache/").split("@")
        clone = self._clone(project)
        if commit not in (changes := clone.changes([commit])):
            raise ValueError(f"the clone of {project} has no commit {commit}")
        return [File(path, clone.text(old), clone.text(new), not new.strip("0")) for path, old, new in changes[commit]]

    def _files(self, key, view):
        if view != "code":
            raise ValueError(f"this model has the view code, not {view!r}")
        return self._read(key)

    @lru_cache(maxsize=8)                                                   # noqa: B019
    def _graphs(self, key):
        return list(self.astdiff.many([(f.before, f.after) for f in self._read(key)]))

    def _diffs(self, key):
        project, commit = key.removeprefix("apache/").split("@")
        shown = subprocess.run([*self._clone(project).git, "show", "--format=", "-M", "--no-color", commit],
                               capture_output=True, check=True).stdout.decode("utf-8", "replace")
        found = {}
        for diff in re.split(r"(?m)^(?=diff --git )", shown):
            name = re.search(r"(?m)^\+\+\+ b/(.*?)\t?$", diff) or re.search(r"(?m)^--- a/(.*?)\t?$", diff)
            if name:
                found[name[1]] = diff
        return found

    def _metrics_after(self, key, files, edits, texts):
        """The commit's metrics, with the added and deleted lines that a rewrite leads to."""
        from inputs import METRICS, read_metrics
        project, commit = key.removeprefix("apache/").split("@")
        if project not in self.metrics:
            self.metrics[project] = read_metrics(Path(self.instances).parent / "projects", [project])
        metrics = dict(zip(METRICS, self.metrics[project][commit][1], strict=True))
        for n in {int(e["file"]) for e in edits if e["op"] == "rewrite"}:
            old, new = (line_counts(files[n].before, text) for text in (files[n].after, texts[n]))
            metrics["la"] = max(0, metrics["la"] + new[0] - old[0])
            metrics["ld"] = max(0, metrics["ld"] + new[1] - old[1])
        return list(metrics.values())

    # ----------------------------------------------------------------- edits
    @staticmethod
    def _by_file(files, edits):
        found = {}
        for edit in edits:
            n = int(edit["file"])
            if not 0 <= n < len(files) or files[n].deleted:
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


if __name__ == "__main__":
    print(json.dumps(load(sys.argv[1], sys.argv[2], {}).info(), indent=1))
