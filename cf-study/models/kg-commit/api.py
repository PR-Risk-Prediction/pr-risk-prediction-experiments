"""Adapter for KG-Commit (docs/contract.md). The run is the work folder of train.py, with its projects scored.

The model learns along the way, so each commit is scored by the model as it stood at that moment (moment.py), and only
the commit itself is edited. Its decision threshold moves too. The contract knows one threshold for all, so the scores
here are shifted: 0.5 is the threshold of the commit's own moment, and a shifted score is at or above 0.5 exactly when
the model flags the commit. The model's own score and threshold are in every instance (score, threshold).

Options (an experiment pair's options table):
    projects    the projects to serve, for example ["kafka"] (default: all that are scored)
    edit        "code" (default): the graph view offers only links that a change of code can change, the kinds of code
                change and the words that only the code says. "all": also the files, the author and every word
    tokenizer   the Hugging Face tokenizer whose tokens the code and text views list, for example
                "microsoft/codebert-base". Without it the code view has no tokens and there is no text view
    batch       versions of a commit scored together (default 32)
    workers     processes that read edited files (default 1, Linux only). Worth it for thousands of edits

The "graph" view, one commit and what it is linked to:
    instance(key, "graph", detail="summary")  how many links of each kind, and the changed files. detail="full" adds
                                              the links (edge_lists), their names (node_ids) and the other parts of
                                              the input (feature_units)
    predict(key, "graph", edit_sets)          {"op": "drop_edge", "relation": [...], "index": i} takes a link away. A
                                              word also leaves the text the model reads, and a kind of change the
                                              counts it compares with the message. {"op": "add_edge", "relation":
                                              ["commit", "makes", "change"], "endpoints": [commit, kind]} adds one more
                                              change of a kind that earlier commits made. {"op": "mask_feature",
                                              "node_type": "commit", "node": 0, "unit": u} leaves out a part of the
                                              input: history, message, time or code_text (the code's words)
    locate(key, "graph", edits)               the changed lines that make a link: where a kind of change happens, or
                                              where a word stands

The "code" view, the commit's Java files:
    instance(key, "code", detail="summary")   each Java file with its diff. detail="full" adds the whole file before
                                              and after. With a tokenizer, windows lists the tokens around the changes
    predict(key, "code", edit_sets)           {"op": "replace", "file": i, "line": L, "start": a, "end": b, "text": t}
                                              changes the commit's final file, {"op": "rewrite", "file": i, "text": t}
                                              replaces all of it. The kinds of change and the words are then read
                                              again from the edited files, as for any commit
    locate, parses                            the edited lines, and whether the edited files still parse

The "text" view, the commit message (with a tokenizer):
    edits {"op": "replace", "field": "title" or "description", "start": a, "end": b, "text": t}
"""
import difflib
import importlib.util
import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

NAME = "kg-commit"
MAKES, MENTIONS = ("commit", "makes", "change"), ("commit", "mentions", "word")
TOUCHES, MADE_BY = ("commit", "touches", "file"), ("commit", "made_by", "author")
PREFIX = {MAKES: "Tast:", MENTIONS: "S:", TOUCHES: "F:", MADE_BY: "D:"}
OFFERED = {"code": (MAKES, MENTIONS), "all": (MAKES, MENTIONS, TOUCHES, MADE_BY)}
# The parts of the input that are not links. kind and group are what the attribution methods report by.
UNITS = [{"unit": "code_text", "kind": "code", "group": "code"},
         {"unit": "history", "kind": "process", "group": "history"},
         {"unit": "message", "kind": "process", "group": "wording"},
         {"unit": "time", "kind": "process", "group": "time"}]
VIEW_OPS = {"graph": ["drop_edge", "add_edge", "mask_feature"], "code": ["replace", "rewrite"], "text": ["replace"]}
WINDOW = 512                                                                # CodeBERT's tokens, <s> and </s> included


def load(run, instances, options):
    return KGCommit(run, options or {})


def shifted(score, threshold):
    """The score moved so that the threshold is at 0.5: the same distance to it, measured in log-odds."""
    def log_odds(p):
        p = min(max(float(p), 1e-12), 1 - 1e-12)
        return math.log(p / (1 - p))
    return 1 / (1 + math.exp(-(log_odds(score) - log_odds(threshold))))


def our_code_view():
    """The reading of lines and tokens that our own model's code view uses. It needs only the standard library."""
    spec = importlib.util.spec_from_file_location("codeview", HERE.parent / "pr-hetero-gnn" / "codeview.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["codeview"] = module
    spec.loader.exec_module(module)
    return module


class KGCommit:
    def __init__(self, run, options):
        if not run:
            raise ValueError("give the work folder of train.py (the pair's run in the experiment file)")
        self.work = Path(run).resolve()
        scored = sorted(p.parent.name for p in (self.work / "outputs").glob("*/text.npz"))
        self.projects = list(options.get("projects") or scored)
        missing = sorted(set(self.projects) - set(scored))
        if missing or not scored:
            raise ValueError(f"not scored in {self.work}: {missing or 'any project'}. Run train.py score first")
        self.edit = options.get("edit", "code")
        if self.edit not in OFFERED:
            raise ValueError(f"edit is code or all, not {self.edit!r}")
        self.batch, self.workers = int(options.get("batch", 32)), int(options.get("workers", 1))
        self.tokenizer_name, self._tokenizer = options.get("tokenizer"), None
        self.codeview = our_code_view()
        import train
        train.authors(self.work, self.projects[0])
        self._opened = self._pool = None

    # ----------------------------------------------------------------- the handler's methods
    def info(self):
        views = ["graph", "code"] + (["text"] if self.tokenizer_name else [])
        return {"name": NAME, "views": views, "threshold": 0.5, "run": str(self.work), "projects": self.projects,
                "edit": self.edit, "edit_ops": sorted({op for v in views for op in VIEW_OPS[v]}),
                "view_ops": {v: VIEW_OPS[v] for v in views}, "graph_domain": "typed_relations",
                "relations": [{"relation": list(r), "directed": True} for r in OFFERED[self.edit]]}

    def keys(self):
        """Every scored commit. The first ones of a project only start the model up, so they have no score."""
        found = []
        for name in self.projects:
            with open(self.work / "outputs" / name / "scores.csv", encoding="utf-8") as f:
                next(f)
                found += [f"apache/{name}@{line.split(',', 1)[0]}" for line in f]
        return found

    def instance(self, key, view, detail="summary"):
        project, _, commit = self._open(key, view)
        shown = {"key": key, "score": project.saved_score(commit.i), "threshold": float(project.threshold(commit.i))}
        return {**shown, **getattr(self, f"_show_{view}")(project, commit, detail)}

    def predict(self, key, view, edit_sets):
        project, _, commit = self._open(key, view)
        scores, limit = [], project.threshold(commit.i)
        for start in range(0, len(edit_sets), self.batch):
            versions = self._versions(project, commit, view, edit_sets[start:start + self.batch])
            scores += [shifted(s, limit) for s in project.score(commit.i, versions)]
        return scores

    def locate(self, key, view, edits):
        project, _, commit = self._open(key, view)
        found = []
        if view == "code":
            for n, file_edits in self._by_file(commit, edits).items():
                file, lines = commit.files[n], set()
                for edit in file_edits:
                    lines |= {int(edit["line"])} if edit["op"] == "replace" else rewritten(file.after, edit["text"])
                found += locations(file.path, "after", lines, "line")
        elif view == "graph":
            for edit in edits:
                if edit["op"] == "drop_edge":
                    relation = relation_of(edit)
                    name = self._links(project, commit, relation)[int(edit["index"])]
                    places = {MAKES: commit.lines_with_kind, MENTIONS: lambda w: commit.lines_with_word(word_of(w)),
                              TOUCHES: lambda path: {(path, "after"): None}}.get(relation, lambda _: {})(name)
                    for (path, side), lines in places.items():
                        found += locations(path, side, lines, relation[2])
        return [place for n, place in enumerate(found) if place not in found[:n]]

    def parses(self, key, view, edit_sets):
        """For each edit set, whether every edited file parses, unless the commit's own version does not either."""
        if view != "code":
            raise ValueError("only the code view edits files that can be parsed")
        _, _, commit = self._open(key, view)
        verdicts = []
        for edits in edit_sets:
            texts = self._edited_files(commit, edits)
            ok = [commit.files[n].parses(text) or not commit.files[n].parses(commit.files[n].after)
                  for n, text in texts.items()]
            verdicts.append(all(ok) if ok else None)
        return verdicts

    def close(self):
        self._stop_workers()
        if self._opened:
            self._opened[1].close()

    # ----------------------------------------------------------------- opening a commit
    def _open(self, key, view):
        if view not in VIEW_OPS or view == "text" and not self.tokenizer_name:
            raise ValueError(f"this run has the views {self.info()['views']}, not {view!r}")
        name, _, commit = key.partition("@")
        name = name.removeprefix("apache/")
        if name not in self.projects:
            raise ValueError(f"{key} is not in one of the projects {self.projects}")
        if self._opened is None or self._opened[0].name != name:            # one project at a time fits in memory
            from content import Reader
            from moment import Project
            self.close()
            project = Project(self.work, name)
            self._opened = project, Reader(self.work, project)
        project, reader = self._opened
        if commit not in project.place or project.place[commit] < project.begin:
            raise ValueError(f"{key} has no score: the model starts up with the first {project.begin} commits")
        return project, reader, reader.commit(project.place[commit])

    # ----------------------------------------------------------------- the graph view
    def _links(self, project, commit, relation):
        """The names of a commit's links of one relation, in a fixed order."""
        prefix = PREFIX[relation]
        names = [hub[len(prefix):] for hub in commit.original.links if hub.startswith(prefix)]
        if relation == MENTIONS and self.edit == "code":
            written = {word for source, _, word in commit.original.said if source == "m"}
            names = [name for name in names if word_of(name) not in written]
        return names

    @lru_cache(maxsize=64)                                                  # noqa: B019  (the adapter lives all along)
    def _kinds_so_far(self, name, i):
        project = self._opened[0]
        return sorted({kind for c in project.cids[:i] for kind, _ in project.changes.get(c, ())})

    def _show_graph(self, project, commit, detail):
        links = {r: self._links(project, commit, r) for r in OFFERED[self.edit]}
        shown = {"nodes": {"commit": 1, **{r[2]: len(names) for r, names in links.items()}},
                 "edges": {",".join(r): len(names) for r, names in links.items()},
                 "files": [file.path for file in commit.files]}
        if detail == "full":
            kinds = links[MAKES]
            ids = {"commit": [commit.name], **{r[2]: names for r, names in links.items()}}
            ids["change"] = kinds + [k for k in self._kinds_so_far(project.name, commit.i) if k not in set(kinds)]
            lists = {",".join(r): [[commit.name, name] for name in names] for r, names in links.items()}
            shown.update(node_ids=ids, nodes={t: len(names) for t, names in ids.items()}, edge_lists=lists,
                         feature_units={"commit": UNITS})
        return shown

    def _edited_graph(self, project, commit, edits):
        original = commit.original
        links, gone, without = original.links.copy(), set(), set()
        for edit in edits:
            if edit["op"] == "mask_feature":
                if edit.get("node_type") != "commit" or edit.get("unit") not in {u["unit"] for u in UNITS}:
                    raise ValueError(f"the commit has the units {[u['unit'] for u in UNITS]}, not {edit!r}")
                without.add(edit["unit"])
                continue
            relation = relation_of(edit)
            if relation not in OFFERED[self.edit]:
                raise ValueError(f"with edit = {self.edit!r} the graph view does not offer {relation}")
            if edit["op"] == "drop_edge":
                name = self._links(project, commit, relation)[int(edit["index"])]
                links.pop(PREFIX[relation] + name, None)
                if relation == MENTIONS:
                    gone.add(word_of(name))
            elif edit["op"] == "add_edge" and relation == MAKES:
                links[PREFIX[MAKES] + str(edit["endpoints"][1])] += 1.0
            else:
                raise ValueError(f"the graph view can add a kind of change only, not {edit!r}")
        said = [w for w in original.said if w[2] not in gone] if gone else original.said
        return original.changed(links=links, said=said, without=frozenset(without))

    # ----------------------------------------------------------------- the code and text views
    def _versions(self, project, commit, view, edit_sets):
        if view == "graph":
            return [self._edited_graph(project, commit, edits) for edits in edit_sets]
        if view == "text":
            title, rest = commit.message
            return [commit.version(message=self.codeview.apply_text_edits(title, rest, edits)) if edits
                    else commit.original for edits in edit_sets]
        texts = [self._edited_files(commit, edits) for edits in edit_sets]
        if self.workers > 1 and len(texts) > 4:
            return self._workers_for(commit).versions(texts)
        return [commit.version(files=t) for t in texts]

    def _workers_for(self, commit):
        from content import Workers
        if self._pool is None or self._pool.commit is not commit:
            self._stop_workers()
            self._pool = Workers(commit, self.workers)
        return self._pool

    def _stop_workers(self):
        if self._pool is not None:
            self._pool.close()
        self._pool = None

    @staticmethod
    def _by_file(commit, edits):
        found = {}
        for edit in edits:
            n = int(edit["file"])
            if not 0 <= n < len(commit.files):
                raise ValueError(f"the commit has {len(commit.files)} Java files, not a file {n}")
            found.setdefault(n, []).append(edit)
        return found

    def _edited_files(self, commit, edits):
        """{file number: its text with the edits made}"""
        texts = {}
        for n, file_edits in self._by_file(commit, edits).items():
            ops = {edit["op"] for edit in file_edits}
            if ops == {"replace"}:
                texts[n] = self.codeview.apply_edits(commit.files[n].after, file_edits)
            elif ops == {"rewrite"} and len(file_edits) == 1:
                texts[n] = str(file_edits[0]["text"])
            else:
                raise ValueError("a file takes either replace edits or one rewrite")
        return texts

    def _show_code(self, project, commit, detail):
        files, diffs = [], dict(commit.sections)
        for n, file in enumerate(commit.files):
            files.append({"file": n, "path": file.path, "status": file.status, "editable": file.status != "D",
                          "diff": diffs.get(file.path, "")})
            if detail == "full":
                files[-1].update(before=file.before, after=file.after)
        shown = {"message": "\n\n".join(part for part in commit.message if part), "files": files}
        if self.tokenizer_name:
            shown["windows"] = [window for n, file in enumerate(commit.files) if file.status != "D"
                                for window in self._windows(n, file, diffs.get(file.path, ""))]
        return shown

    def _windows(self, n, file, diff):
        """The lines of a file's diff as tokens, in as many windows as CodeBERT needs."""
        tokenizer, view = self.tokenizer(), self.codeview
        parts, room = [[]], 0
        for line in diff_lines(diff, view.Line):
            size = len(tokenizer(line.text, add_special_tokens=False)["input_ids"]) + 1
            if room + size > WINDOW - 2 and parts[-1]:
                parts.append([])
                room = 0
            parts[-1].append(line)
            room += size
        for part, lines in enumerate(parts):
            tokens = view.window_tokens(lines, tokenizer, WINDOW)[0] if lines else []
            if tokens:
                yield {"file": n, "part": part, "path": file.path, "tokens": [t.as_dict() for t in tokens]}

    def _show_text(self, project, commit, detail):
        title, rest = commit.message
        tokens, cut = self.codeview.text_tokens(title, rest, self.tokenizer(), WINDOW)
        return {"title": title, "description": rest, "tokens": [t.as_dict() for t in tokens], "truncated": cut}

    def tokenizer(self):
        if self._tokenizer is None:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)
        return self._tokenizer


def relation_of(edit):
    relation = edit.get("relation")
    parts = tuple(relation.split(",") if isinstance(relation, str) else relation or ())
    if parts not in PREFIX:
        raise ValueError(f"the links are {[list(r) for r in PREFIX]}, not {relation!r}")
    return parts


def word_of(name):
    return name.split(":", 1)[1]                                            # "bug:null" is the word null


def diff_lines(diff, line_type):
    """The lines of a diff with their kind and numbers, for the code view's tokens."""
    import re
    old = new = 0
    for raw in diff.splitlines():
        hunk = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", raw)
        if hunk:
            old, new = int(hunk[1]), int(hunk[2])
        elif old or new:
            text = raw[1:]
            if raw.startswith("+"):
                yield line_type("added", new, None, text)
                new += 1
            elif raw.startswith("-"):
                yield line_type("removed", None, old, text)
                old += 1
            elif raw.startswith(" "):
                yield line_type("context", new, old, text)
                old, new = old + 1, new + 1


def rewritten(before, after):
    """The lines of the first text that a rewrite changes. Where lines are only added, the line they follow."""
    a, b, lines = before.splitlines(), after.splitlines(), set()
    for op, start, end, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            lines |= set(range(start + 1, end + 1)) or {max(start, 1)}
    return lines


def locations(path, side, lines, node):
    """Locations of docs/contract.md, neighbouring lines together. None for lines means the whole file."""
    if lines is None:
        return [{"file": path, "start_line": None, "end_line": None, "side": side, "node": node}]
    found = []
    for line in sorted(lines):
        if found and found[-1]["end_line"] == line - 1:
            found[-1]["end_line"] = line
        else:
            found.append({"file": path, "start_line": line, "end_line": line, "side": side, "node": node})
    return found


if __name__ == "__main__":
    print(json.dumps(load(sys.argv[1], None, {}).info(), indent=1))
