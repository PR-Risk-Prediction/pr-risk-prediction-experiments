"""Rebuild JITGNN's graphs from the projects' git clones.

    python -m cfstudy exec models/jitgnn -- python graphs.py [--clones <folder> ...] [--threads 8]

The authors published no graphs. Their script compares every changed Java file before and after the commit with GumTree
and keeps the changed part of the syntax tree: the changed nodes, their children, their parents and their parents'
other children. AstDiff.java does the same much faster (check.py compares the two).

It reads which commits to take from data/apachejit/sets/ (datasets/apachejit/prepare.py) and writes
data/jitgnn/<project>/, 200 commits to a part. Run it again after a stop: finished parts are kept.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from fetch_upstream import GUMTREE

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
SETS = ("balanced_train", "small_test")
PART = 200                                          # commits
GOOD, SYNTAX_ERROR, FAILED, NO_MEMORY = range(4)    # as in AstDiff.java
GRAPHS, ERRORS = range(2)                           # its two tasks


class Side(NamedTuple):
    """One version of a file: the kept nodes of its syntax tree, parents before children."""
    labels: list            # "SimpleName: offset", cut at 30 characters as GumTree prints them
    parent: np.ndarray      # the place of the parent among these nodes, or -1
    start: np.ndarray       # where the node's text starts and ends in the file, in characters
    end: np.ndarray
    changed: np.ndarray     # 1 when the other version has no partner for the node


def java():
    home = os.environ.get("JAVA_HOME")              # the harness sets it, from local.toml
    return str(Path(home) / "bin" / "java") if home else "java"


class AstDiff:
    """AstDiff.java, running. Use many() for a few files at a time, or stream() once for a long row of them."""

    def __init__(self, threads=1, memory=4):
        """memory: GB for Java. A generated file of 6 MB needs 3. A Java that waits gives its memory back (from Java 12
        on), because several methods run side by side."""
        if not GUMTREE.is_file():
            raise SystemExit("GumTree is not there yet. Run fetch_upstream.py first.")
        give_back = ["-XX:+IgnoreUnrecognizedVMOptions", "-XX:G1PeriodicGCInterval=10000",
                     "-XX:MinHeapFreeRatio=10", "-XX:MaxHeapFreeRatio=30"]
        self.command = [java(), f"-Xmx{memory}g", *give_back, "-cp", str(GUMTREE), str(HERE / "AstDiff.java"),
                        str(threads)]
        self.start()

    def start(self):
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def _ask(self, number, before, after, task=GRAPHS):
        before, after = before.encode("utf-8", "replace"), after.encode("utf-8", "replace")
        self.process.stdin.write(struct.pack(">ibi", number, task, len(before)) + before)
        self.process.stdin.write(struct.pack(">i", len(after)) + after)

    def _read(self, n):
        data = self.process.stdout.read(n)
        if len(data) != n:
            raise RuntimeError("AstDiff.java stopped too early. The lines above say why.")
        return data

    def _side(self):
        n, = struct.unpack(">i", self._read(4))
        parent, start, end = np.frombuffer(self._read(12 * n), ">i4").reshape(3, n).astype(np.int32)
        changed = np.frombuffer(self._read(n), np.uint8)
        text = self._read(struct.unpack(">i", self._read(4))[0]).decode("utf-8")
        return Side(text.split("\n") if n else [], parent, start, end, changed)

    def _answer(self, head, task=GRAPHS):
        number, = struct.unpack(">i", head)
        status = self._read(1)[0]
        if status != GOOD:
            return number, status, None, None
        found = struct.unpack(">ii", self._read(8)) if task == ERRORS else (self._side(), self._side())
        return number, status, *found

    def many(self, pairs, task=GRAPHS):
        """For each pair of texts (before, after) as sides, or None when GumTree cannot read one of them. With the task
        ERRORS the numbers of syntax errors instead."""
        if self.process.poll() is not None:             # it died, and the commit before failed. Go on with the others
            self.start()

        def ask_all():
            for number, pair in enumerate(pairs):
                self._ask(number, *pair, task)
            self.process.stdin.flush()

        asking = threading.Thread(target=ask_all, daemon=True)      # answers may fill the pipe before all is asked
        asking.start()
        found = [None] * len(pairs)
        for _ in pairs:
            number, status, *sides = self._answer(self._read(4), task)
            if status == NO_MEMORY:
                raise MemoryError("GumTree needs more memory for a file of this commit")
            found[number] = sides if status == GOOD else None
        asking.join()
        return found

    def stream(self, pairs):
        """Yield (number, status, before, after) for pairs of texts, as they get ready. Ends the process."""
        failed = []

        def ask_all():
            try:
                for number, pair in enumerate(pairs):
                    self._ask(number, *pair)
            except BaseException as e:
                failed.append(e)
            finally:
                self.process.stdin.close()

        asking = threading.Thread(target=ask_all, daemon=True)
        asking.start()
        while head := self.process.stdout.read(4):
            yield self._answer(head)
        asking.join()
        if failed or self.process.wait():
            raise failed[0] if failed else RuntimeError("AstDiff.java failed. The lines above say why.")

    def close(self):
        self.process.stdin.close()
        self.process.wait()


# --------------------------------------------------------------------------- the commits' files
class Project:
    """What a commit does to its project's Java files, as PyDriller gives it to the authors: compared with the first
    parent, renames found, and nothing for a merge. A project may have several clones (find_clones)."""

    def __init__(self, clones):
        self.gits = [["git", "--no-optional-locks", "-c", "core.quotePath=false", "-C", str(c)] for c in clones]
        self.blobs = [subprocess.Popen([*git, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                      for git in self.gits]

    @staticmethod
    def _run(git, *args, lines):
        return subprocess.run([*git, *args], input="".join(f"{x}\n" for x in lines).encode(), check=True,
                              stdout=subprocess.PIPE).stdout.decode("utf-8", "replace").split("\n")

    def changes(self, commits):
        """{commit: [(path, blob before, blob after)]}. A commit that no clone has is left out."""
        found = {}
        for git in self.gits:
            left = [c for c in commits if c not in found]
            kinds = self._run(git, "cat-file", "--batch-check=%(objecttype)", lines=left)
            here = {c: [] for c, kind in zip(left, kinds, strict=False) if kind == "commit"}
            now = None
            for line in self._run(git, "diff-tree", "--stdin", "--root", "-r", "-M", "--abbrev=40", lines=here):
                if line.startswith(":"):
                    about, *paths = line.split("\t")
                    if paths[-1].endswith(".java"):
                        here[now].append((paths[-1], *about.split(" ")[2:4]))
                elif line:
                    now = line
            found.update(here)
        return found

    def text(self, blob):
        if blob.strip("0"):
            for process in self.blobs:
                process.stdin.write(blob.encode() + b"\n")
                process.stdin.flush()
                head = process.stdout.readline().split()
                if head[1:2] == [b"blob"]:          # not missing, and not a submodule
                    data = process.stdout.read(int(head[2]) + 1)[:-1]
                    return data.decode("utf-8", "ignore")               # as PyDriller reads it
        return ""

    def show(self, commit):
        """The commit's diff, as `git show` prints it."""
        for git in self.gits:
            shown = subprocess.run([*git, "show", "--format=", "-M", "--no-color", commit], capture_output=True)
            if shown.returncode == 0:
                return shown.stdout.decode("utf-8", "replace")
        raise ValueError(f"no clone has the commit {commit}")

    def close(self):
        for process in self.blobs:
            process.stdin.close()
            process.wait()


def clone_folders(given=None):
    """The folders with the projects' clones: as given, or JITGNN_CLONES from the environment (local.toml)."""
    folders = [Path(f) for f in given or os.environ.get("JITGNN_CLONES", "").split(os.pathsep) if str(f)]
    if not folders:
        raise SystemExit("Say where the projects' git clones are: --clones <folder> or JITGNN_CLONES in local.toml.")
    return folders


def find_clones(folders, project):
    """The project's clone. hadoop-hdfs and hadoop-mapreduce had repositories of their own until 2011, and moved to the
    repository hadoop then, so they have two."""
    found = []
    for name in dict.fromkeys((project, project.split("-")[0])):
        forms = [folder / form for folder in folders for form in (name, f"{name}.git", f"{name}_repo")]
        found += [f for f in forms if f.is_dir()][:1]
    return found


# --------------------------------------------------------------------------- the parts
def as_bytes(value):
    return np.frombuffer(json.dumps(value).encode(), np.uint8)


def write_part(path, commits, missing, files):
    """files: (place of the commit, path, status, before, after) in the commits' order."""
    sides = [side for *_, before, after in files for side in (before, after)]
    place, labels = {}, []
    for side in sides:
        labels.append(np.fromiter((place.setdefault(x, len(place)) for x in side.labels), np.int32, len(side.labels))
                      if side else np.empty(0, np.int32))
    whole = [side for side in sides if side]

    def joined(name, kind):
        return np.concatenate([getattr(s, name) for s in whole]).astype(kind) if whole else np.empty(0, kind)

    part = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(part, commits=as_bytes(commits), missing=as_bytes(missing), labels=as_bytes(list(place)),
                        paths=as_bytes([f[1] for f in files]), commit=np.array([f[0] for f in files], np.int32),
                        status=np.array([f[2] for f in files], np.uint8),
                        side_ends=np.cumsum([len(x) for x in labels], dtype=np.int64),
                        label=np.concatenate(labels) if labels else np.empty(0, np.int32),
                        parent=joined("parent", np.int32), changed=joined("changed", np.uint8),
                        start=joined("start", np.int32), end=joined("end", np.int32))
    part.replace(path)


def build(commits, clones, out, threads, memory, say=print):
    """Write one project's parts. Returns counts of what happened. A part with a file that needs more memory is left
    for the next run."""
    out.mkdir(parents=True, exist_ok=True)
    parts = [(out / f"{i // PART:04d}.npz", commits[i:i + PART]) for i in range(0, len(commits), PART)]
    todo = [(path, ids) for path, ids in parts if not path.is_file()]
    counts = Counter(kept=len(parts) - len(todo))
    if not todo:
        return counts
    project, open_parts, asked = Project(clones), {}, []

    def pairs():
        for path, ids in todo:
            found = project.changes(ids)
            files = [(ids.index(c), name, old, new) for c, listed in found.items() for name, old, new in listed]
            open_parts[path] = {"ids": ids, "missing": [c for c in ids if c not in found], "files": [None] * len(files),
                                "left": len(files)}
            for i, (place, name, old, new) in enumerate(files):
                asked.append((path, i, place, name))
                yield project.text(old), project.text(new)

    def finish_ready():
        for path in [p for p, part in list(open_parts.items()) if not part["left"]]:
            part = open_parts.pop(path)
            if any(f[2] == NO_MEMORY for f in part["files"]):
                counts["parts left for another run"] += 1
                continue
            write_part(path, part["ids"], part["missing"], part["files"])
            counts.update(parts=1, commits=len(part["ids"]), missing=len(part["missing"]), files=len(part["files"]))
            say(f"  {out.name}: {counts['kept'] + counts['parts']} of {len(parts)} parts, {counts['files']:,} files",
                flush=True)

    for number, status, before, after in AstDiff(threads, memory).stream(pairs()):
        path, i, place, name = asked[number]
        asked[number] = None
        open_parts[path]["files"][i] = (place, name, status, before, after)
        open_parts[path]["left"] -= 1
        counts[("good", "syntax errors", "failed", "needed more memory")[status]] += 1
        if not open_parts[path]["left"]:
            finish_ready()
    finish_ready()                                  # parts without any Java file
    project.close()
    return counts


def read_set(folder, name):
    """[(project, commit)] of a published set, in its order."""
    lines = (folder / f"{name}.txt").read_text(encoding="utf-8").split()
    return [tuple(line.removeprefix("apache/").split("@")) for line in lines]


def read_sets(folder, names, limit=None):
    """{project: its commits, set after set}. limit: the first commits of each set and project only."""
    found = defaultdict(list)
    for name in names:
        in_set = defaultdict(list)
        for project, commit in read_set(folder, name):
            in_set[project].append(commit)
        for project, commits in in_set.items():
            found[project] += commits[:limit]
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clones", type=Path, nargs="+",
                        help="folders with the projects' git clones. Default: JITGNN_CLONES from local.toml")
    parser.add_argument("--projects", nargs="+", help="only these")
    parser.add_argument("--sets", nargs="+", default=SETS, help="files of data/apachejit/sets/, without .txt")
    parser.add_argument("--data", type=Path, default=STUDY / "data" / "apachejit")
    parser.add_argument("--out", type=Path, default=STUDY / "data" / "jitgnn")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory", type=int, default=8, help="GB for Java")
    parser.add_argument("--limit", type=int, help="commits per project and set, for a smoke run with its own --out")
    args = parser.parse_args(argv)
    wanted = read_sets(args.data / "sets", args.sets, args.limit)
    folders = clone_folders(args.clones)
    clones = {p: find_clones(folders, p) for p in args.projects or sorted(wanted)}
    if lost := [p for p, found in clones.items() if not found or p not in wanted]:
        parser.error(f"no clone, or no commits, for {', '.join(lost)}")
    left = 0
    for project, found in clones.items():
        began = time.time()
        counts = build(wanted[project], found, args.out / project, args.threads, args.memory)
        left += counts["parts left for another run"]
        print(f"{project}: {dict(counts)} in {(time.time() - began) / 60:.1f} min", flush=True)
    print(f"{left} parts are left. Run it again with fewer --threads or more --memory." if left else
          "All graphs are built.")
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
