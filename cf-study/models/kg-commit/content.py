"""A commit's Java files and text, and what an edit does to them.

A Reader belongs to one project. commit() opens one commit: its Java files before and after, and its text. version()
turns edited files or an edited message into what the model would have read: the kinds of code change come from the
authors' differ and the words from their reader, in the same way as for every other commit (changes.py, words.py).
"""
import json
import multiprocessing
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict
from functools import cached_property, lru_cache
from pathlib import Path

import changes
import imports
import words
from moment import Version
from surroundings import Surroundings

SECTION = re.compile(r"(?m)^(?=diff --git )")
NEW_NAME = re.compile(r"(?m)^(?:\+\+\+ b/|rename to )(.*?)\t?$")
OLD_NAME = re.compile(r"(?m)^(?:--- a/|rename from )(.*?)\t?$")


def sections_of(text):
    """(the message part, [(path, diff)]) of a `git show` text. A deleted file goes by its old path."""
    head, *diffs = SECTION.split(text)
    found = []
    for diff in diffs:
        names = diff.split("\n@@ ", 1)[0]
        name = NEW_NAME.search(names) or OLD_NAME.search(names)
        first = names.split("\n", 1)[0]
        half = first[len("diff --git "):]
        found.append((name[1] if name else half[2:len(half) // 2], diff))
    return head, found


def changed_lines(diff):
    """(added, removed) lines of a diff as the authors read them: without the +++ and --- lines of the file names."""
    lines = diff.splitlines()
    return [x[1:] for x in lines if x.startswith("+") and not x.startswith("+++")], \
           [x[1:] for x in lines if x.startswith("-") and not x.startswith("---")]


class File:
    """One Java file of a commit."""

    def __init__(self, reader, commit, path, status, old_path=None):
        self.reader, self.commit, self.path, self.status = reader, commit, path, status
        self.old_path = old_path or path

    @cached_property
    def before(self):
        """The file before the commit, as text. Empty for a new file."""
        if self.status == "A":
            return ""
        return (self.reader.blobs.get(f"{self.commit}^1", self.old_path) or b"").decode("utf-8", "replace")

    @cached_property
    def after(self):
        """The file as the commit leaves it, as text. Empty for a deleted file."""
        if self.status == "D":
            return ""
        return (self.reader.blobs.get(self.commit, self.path) or b"").decode("utf-8", "replace")

    @cached_property
    def compared_with(self):
        """The tree the model compares the file with: the last labelled version, not always the parent's."""
        return self.reader.state_before(self.commit, self.path) if self.status == "M" else None

    @cached_property
    def removed(self):
        """What the model sees go: everything in a deleted file, and in the old file of a renamed one."""
        tree = self.reader.state_before(self.commit, self.old_path, False) if self.status in "DR" else None
        return self.reader.differ.compare(tree, None) if tree else []

    def put_back(self, text):
        """Whether the commit would leave this file alone if it ended as this text."""
        return text == self.before and self.old_path == self.path

    def made(self, text):
        """Every single change that leads to this text, as changes.Differ.compare lists them."""
        tree = self.reader.differ.tree(text.encode("utf-8"), self.path) if text and self.status != "D" else None
        if tree is None or (self.status == "M" and self.compared_with is None):
            return self.removed                                             # the model skips empty and broken files
        return self.removed + (self.reader.differ.compare(self.compared_with, tree) or [])

    @cached_property
    def made_now(self):
        return self.made(self.after)

    def parses(self, text):
        return self.reader.differ.tree(text.encode("utf-8"), self.path) is not None


class Commit:
    def __init__(self, reader, i):
        project = reader.project
        self.reader, self.i, self.name = reader, i, project.cids[i]
        self.text = words.commit_texts(reader.clone, [self.name])[0]
        self.head, self.sections = sections_of(self.text)
        self.files = [File(reader, self.name, *found) for found in reader.files_of(self.name)]
        about = project.commits[self.name]
        said, weights = words.spoken_by(self.text)
        self.original = Version(links=Counter(dict(self._links())), said=said, weights=weights,
                                message=about["message"], added=float(about["la"]), deleted=float(about["ld"]))

    def _links(self):
        found = Counter()
        for hub, n in self.reader.project.entries(self.name):
            found[hub] += n
        return found

    @property
    def message(self):
        """(title, description) of the commit message."""
        lines = self.head.split("\n\n", 1)[-1].split("\n")
        title, _, rest = "\n".join(line.removeprefix("    ") for line in lines).strip("\n").partition("\n")
        return title, rest.strip("\n")

    def version(self, files=None, message=None):
        """What the model would read if these files ended as {file number: text}, or the message were (title, rest)."""
        files = {n: text for n, text in (files or {}).items() if text != self.files[n].after}
        if not files and message in (None, self.message):
            return self.original
        links, diffs = self.original.links.copy(), dict(self.sections)
        added, deleted = self.original.added, self.original.deleted
        context, alone = None, {self.files[n].path for n, text in files.items() if self.files[n].put_back(text)}
        if alone:                                                           # the commit touches fewer files now
            for path in alone:
                links.pop("F:" + path, None)
            still = [path for path in self.reader.project.files[self.name] if path not in alone]
            context = self.reader.surroundings.row(self.i, still)
        for n, text in files.items():
            file = self.files[n]
            if file.status == "D":
                raise ValueError(f"{file.path} is deleted by the commit, so it has no final version to edit")
            kinds = Counter() if file.path in alone else changes.count(file.made(text))
            kinds.subtract(changes.count(file.made_now))
            for kind, more in kinds.items():
                links["Tast:" + kind] += more
            old = changed_lines(diffs.get(file.path, ""))
            diffs[file.path] = self.reader.diff(file.before, text)
            new = changed_lines(diffs[file.path])
            added, deleted = added + len(new[0]) - len(old[0]), deleted + len(new[1]) - len(old[1])
        head, title = self.head, self.original.message
        if message not in (None, self.message):
            subject, rest = message
            whole = subject + ("\n\n" + rest if rest else "")
            body = "\n".join("    " + line for line in whole.split("\n"))
            head, title = head.split("\n\n", 1)[0] + "\n\n" + body + "\n\n", subject.split("|")[0].strip()
        said, weights = words.spoken_by(head + "".join(diffs.values()))
        links = Counter({hub: n for hub, n in links.items() if n > 0 and not hub.startswith("S:")})
        vocabulary = self.reader.project.vocabulary
        links.update({"S:" + word: 1.0 for word in vocabulary.best(words.weights_of(vocabulary.known(said)))})
        return Version(links=links, said=said, weights=weights, message=title, added=max(added, 0.0),
                       deleted=max(deleted, 0.0), context=context)

    # ------------------------------------------------------------- where things are
    def lines_with_kind(self, kind):
        """{(path, side): lines} of the changes of one kind. side is before or after: the old or the new file."""
        found = defaultdict(set)
        for file in self.files:
            for name, tree, node in file.made_now:
                if name == kind:
                    line = changes.line_of(tree, node)
                    if line:
                        found[file.path, "before" if kind.startswith("REMOVES:") else "after"].add(line)
        return found

    def lines_with_word(self, word):
        """{(path, side): lines} of the changed lines that say a word."""
        found = defaultdict(set)
        for path, diff in self.sections:
            for side, number, text in numbered(diff):
                if any(w == word for _, w in words.tokens_of(text)):
                    found[path, side].add(number)
        return found


def numbered(diff):
    """(side, line number, text) of every added (after) and removed (before) line of a diff."""
    old = new = 0
    for line in diff.splitlines():
        hunk = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
        if hunk:
            old, new = int(hunk[1]), int(hunk[2])
        elif old or new:
            if line.startswith("+"):
                yield "after", new, line[1:]
                new += 1
            elif line.startswith("-"):
                yield "before", old, line[1:]
                old += 1
            elif line.startswith(" "):
                old, new = old + 1, new + 1


class Reader:
    def __init__(self, work, project):
        self.project, self.code = project, work / "kg-commit"
        self.clone = (work / "repos" / "apache" / project.name).resolve()
        words.start(self.code)
        self.differ, self.blobs = changes.Differ(self.code), changes.Blobs(self.clone)
        history = history_of(work, project)
        self.base, self.snapshot = history["base"], set(history["snapshot"])
        self.order, self.steps = {c: n for n, c in enumerate(history["order"])}, defaultdict(list)
        for commit, touched in zip(history["order"], history["touched"], strict=True):
            for status, path in touched:
                self.steps[path].append((commit, status))
        self.imported = history["imports"]
        self.folder = tempfile.TemporaryDirectory(prefix="kg-commit-")

    def close(self):
        self.blobs.close()
        self.folder.cleanup()

    @cached_property
    def surroundings(self):
        return Surroundings(self.project, self.imported)

    @lru_cache(maxsize=32)                                                  # noqa: B019
    def commit(self, i):
        return Commit(self, i)

    def files_of(self, commit):
        """(path, status, old path) of the Java files of a commit. In a renamed file (R) all code counts as new."""
        git = ["git", "--no-optional-locks", "-C", str(self.clone)]
        out = subprocess.run([*git, "diff", "--name-status", "-M", f"{commit}^1", commit], capture_output=True)
        if out.returncode:                                                  # the very first commit has no parent
            return [(path, "A", None) for _, path in changes.touched_java(self.clone, commit)]
        found = []
        for line in out.stdout.decode("utf-8", "replace").splitlines():
            status, *paths = line.split("\t")
            if paths[-1].endswith(".java"):
                found.append((paths[-1], status[0], paths[0] if status[0] == "R" else None))
            elif status[0] == "R" and paths[0].endswith(".java"):
                found.append((paths[0], "D", None))
        return found

    def state_before(self, commit, path, or_parent=True):
        now = self.order[commit]
        earlier = [step for step in self.steps[path] if self.order[step[0]] < now]
        base = self.base if path in self.snapshot else None
        tree = changes.state_before(self.differ, self.blobs, path, earlier, base)
        if tree is None and or_parent:                                      # first seen now: start from the parent
            source = self.blobs.get(f"{commit}^1", path)
            tree = self.differ.tree(source, path) if source else None
        return tree

    def diff(self, before, after):
        """The diff between two texts as `git show` would print it. Only the lines with + and - are read."""
        if before == after:
            return ""
        names = [Path(self.folder.name) / f"{name}-{os.getpid()}" for name in ("before", "after")]
        for name, text in zip(names, (before, after), strict=True):
            name.write_bytes(text.encode("utf-8"))
        git = ["git", "diff", "--no-index", "--no-color", "--", *map(str, names)]
        return subprocess.run(git, capture_output=True).stdout.decode("utf-8", "replace")


class Workers:
    """Processes that already hold one commit, so that only the edited texts travel. They need fork, so not Windows."""

    held = None

    def __init__(self, commit, processes):
        for file in commit.files:                                           # read once, before the processes split off
            file.before, file.after, file.made_now, file.compared_with      # noqa: B018
        self.commit = Workers.held = commit
        self.pool = multiprocessing.get_context("fork").Pool(processes)

    def versions(self, texts):
        return self.pool.map(version_of_held, texts, chunksize=1)

    def close(self):
        self.pool.terminate()
        self.pool.join()


def version_of_held(texts):
    return Workers.held.version(files=texts)


def history_of(work, project):
    """The Java files every labelled commit touches, the starting snapshot and the import links. Read once and saved."""
    path = project.out / "history.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if "imports" not in saved:
        clone = (work / "repos" / "apache" / project.name).resolve()
        order = sorted(project.commits, key=lambda c: (project.commits[c]["ts"], c))
        base = changes.starting_snapshot(clone, order)
        git = ["git", "--no-optional-locks", "-C", str(clone), "ls-tree", "-r", "--name-only", str(base)]
        listed = subprocess.run(git, capture_output=True).stdout.decode("utf-8", "replace").splitlines() if base else []
        saved = {"base": base, "snapshot": [p for p in listed if p.endswith(".java")], "order": order,
                 "touched": changes.touched_by_all(clone, order),
                 "imports": imports.project_imports(clone, order, base)}
        part = path.with_suffix(".part")
        part.write_text(json.dumps(saved), encoding="utf-8")
        part.replace(path)
    return saved
