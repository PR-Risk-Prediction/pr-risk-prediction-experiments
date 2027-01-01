"""Put known bug fixes onto the commits that caused the bugs, and make edits to compare them with.

    python prepare.py --clones <folder with the projects' clones> [--projects kafka zookeeper] [--workers 16]

It takes every bug-inducing commit of datasets/apachejit that has exactly one known fix, and makes these versions of
the Java source files that the commit leaves behind:

    real       with the fix's changes to them in it
    random     up to five random edits as big as the fix
    ordinary   up to five later commits to the same files that fixed no bug and are about as big as the fix
    undo       the commit's own change taken back where the fix touches it

All files that the commit and the fix share must take the fix without a conflict and still parse. Otherwise the commit
is left out, and cohort.csv has the reason. Test files stay as they are. Nothing here knows about a model, so every
model is asked about the same edits.

Writes to data/apachejit-fixes/ (or --out): edits/<project>.jsonl.xz, cohort/<project>.csv, and over all projects made
so far instances.jsonl (the commits that have edits, docs/contract.md) and cohort.csv. A line of the edits:

    {"key": "apache/kafka@642d...", "fix": "f704...", "files": {path: the text the commit leaves behind},
     "versions": [{"kind": "real", "n": 0, "source": "f704...", "size": [4, 1, 0],
                   "files": {path: [[from line, to line, [the lines that stand there now]], ...]}}, ...]}

size counts the lines put in, the commit's own lines taken out and older lines taken out. Lines count from 0, without
the end (edits.patched).
"""
import argparse
import csv
import json
import lzma
import math
import multiprocessing
import re
import subprocess
import sys
import tempfile
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import edits
from java import Java

STUDY = Path(__file__).resolve().parents[2]
RANDOM_EDITS = ORDINARY_EDITS = 5
LATER_COMMITS = 60              # later commits to a file that are tried, the earliest first
ABOUT_LINES, ABOUT_FACTOR = 5, 2        # "about as big": every line count within 5 lines, or within a factor of 2
FIX_WORDS = re.compile(r"\b(fix|fixes|fixed|fixing|bug|bugs|hotfix|revert|reverts|reverted|flaky)\b", re.IGNORECASE)
ISSUE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b")
TESTS = ("/test/", "/tests/", "/testing/", "test_", "_test.", "test.java")
REPLAYED = "replayed"
COHORT = ["key", "fix", "status", "detail", "files", "other_files", "random", "ordinary", "undo", "lines_added",
          "own_lines_removed", "older_lines_removed"]


def is_source(path):
    return path.endswith(".java") and not any(mark in path.lower() for mark in TESTS)


# --------------------------------------------------------------------------- git
def git(clone, *args, check=True):
    command = ["git", "--no-optional-locks", "-c", "core.quotepath=off", "-C", str(clone), *args]
    done = subprocess.run(command, capture_output=True)
    if check and done.returncode:
        raise RuntimeError(f"git {args[0]} failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout.decode("utf-8", "replace") if done.returncode == 0 else None


class Texts:
    """Reads file versions from one long-running git process."""

    def __init__(self, clone):
        self.git = subprocess.Popen(["git", "--no-optional-locks", "-C", str(clone), "cat-file", "--batch"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def get(self, ref, path):
        self.git.stdin.write(f"{ref}:{path}\n".encode())
        self.git.stdin.flush()
        head = self.git.stdout.readline().split()
        if len(head) != 3 or head[1] != b"blob":
            return None
        data = self.git.stdout.read(int(head[2]))
        self.git.stdout.read(1)
        return data.decode("utf-8", "replace")

    def close(self):
        self.git.stdin.close()
        self.git.wait()


def changed_files(clone, commit, *options):
    """[(status, old path, path)] against the first parent, or None when the commit is not there."""
    listed = git(clone, "diff", "--name-status", *options, f"{commit}^1", commit, check=False)
    if listed is None:                                                      # the first commit of all has no parent
        listed = git(clone, "diff-tree", "--root", "-r", "--no-commit-id", "--name-status", commit, check=False)
    return None if listed is None else [(s[0], paths[0], paths[-1]) for s, *paths in
                                        (line.split("\t") for line in listed.splitlines())]


class History:
    """Which later commits change a Java file and fix no known bug, from one reading of the project's log."""

    def __init__(self, clone, known_fixes):
        self.steps, wanted = defaultdict(list), False
        command = ["git", "--no-optional-locks", "-c", "core.quotepath=off", "-C", str(clone), "log", "HEAD",
                   "--no-merges", "--no-renames", "--name-status", "--format=%x01%H%x02%ct%x02%s", "--", "*.java"]
        with subprocess.Popen(command, stdout=subprocess.PIPE) as log:
            for line in log.stdout:
                text = line.decode("utf-8", "replace").rstrip("\n")
                if text.startswith("\x01"):
                    commit, when, subject = text[1:].split("\x02", 2)
                    wanted = commit not in known_fixes and not FIX_WORDS.search(subject)
                    step = int(when), commit, tuple(ISSUE.findall(subject))
                elif wanted and text.startswith("M\t"):
                    self.steps[text[2:]].append(step)
        for steps in self.steps.values():
            steps.sort()

    def after(self, path, when, issues):
        """The commits to a file after a moment, the earliest first, without those of the same issue."""
        steps = self.steps.get(path, [])
        later = steps[bisect_right(steps, (when, "~")):]
        return [commit for _, commit, about in later if not set(about) & set(issues)][:LATER_COMMITS]


# --------------------------------------------------------------------------- one commit
class LeftOut(Exception):
    """Why a commit gets no edits."""

    def __init__(self, status, detail=""):
        self.status, self.detail = status, detail
        super().__init__(status)


class File:
    """One of the commit's files: before it, after it, and the lines that the commit added."""

    def __init__(self, before, after):
        self.before, self.text, self.parsed = before, after, Java(after)
        stretches = edits.blocks(edits.to_lines(before), edits.to_lines(after))
        self.own = {n for _, _, start, end in stretches for n in range(start + 1, end + 1)}

    def read(self, text):
        version = Java(text)
        return version if version.reads_as_well_as(self.parsed) else None

    def size(self, text, version):
        return edits.size_of(edits.to_lines(self.text), edits.to_lines(text), self.parsed.methods, version.methods,
                             self.own)


def about_as_big(a, b):
    return all(abs(x - y) <= ABOUT_LINES or max(x, y) <= ABOUT_FACTOR * min(x, y) for x, y in zip(a, b, strict=True))


def distance(a, b):
    """How far two edits' sizes are apart, on a log scale."""
    return sum(abs(math.log1p(x) - math.log1p(y)) for x, y in zip(a, b, strict=True))


class Maker:
    def __init__(self, clone, history):
        self.clone, self.history, self.texts = clone, history, Texts(clone)

    def make(self, row):
        """(the commit's line of the edits or None, its row of the cohort)"""
        fix = row["fixed_by"][0]
        note = {"key": row["key"], "fix": fix, "status": REPLAYED}
        try:
            with tempfile.TemporaryDirectory(prefix="fixes-", ignore_cleanup_errors=True) as folder:
                files, versions = self.versions(row["commit"], fix, note, Path(folder))
        except LeftOut as reason:
            return None, {**note, "status": reason.status, "detail": reason.detail}
        shown = [{**v, "files": {p: edits.hunks(files[p].text, t) for p, t in sorted(v["files"].items())}}
                 for v in versions]
        return {"key": row["key"], "fix": fix, "files": {p: f.text for p, f in sorted(files.items())},
                "versions": shown}, note

    def shared_files(self, commit, fix, note):
        """{path: File} of the source files that both the commit and the fix change."""
        mine = {path: (status, old) for status, old, path in changed_files(self.clone, commit, "-M") or ()
                if status in "AMR" and is_source(path)}
        if not mine:
            raise LeftOut("the commit leaves no Java source file behind")
        theirs = changed_files(self.clone, fix, "--no-renames")
        if theirs is None:
            raise LeftOut("the fix is not in the clone")
        theirs = {path: status for status, _, path in theirs if is_source(path)}
        found = sorted(set(mine) & set(theirs))
        note.update(files=len(found), other_files=len(theirs) - len(found))
        if not found:
            raise LeftOut("the fix changes none of its source files")
        files = {}
        for path in found:
            if theirs[path] != "M":
                raise LeftOut("the fix removes or adds the file", path)
            status, old = mine[path]
            files[path] = File("" if status == "A" else self.texts.get(f"{commit}^1", old) or "",
                               self.texts.get(commit, path) or "")
        return files

    def versions(self, commit, fix, note, folder):
        files, real = self.shared_files(commit, fix, note), {}
        for path, file in files.items():
            text = edits.merged(file.text, self.texts.get(f"{fix}^1", path), self.texts.get(fix, path), folder)
            if text is None:
                raise LeftOut("conflict", path)
            if text == file.text:
                raise LeftOut("the commit's version has the fix already", path)
            version = file.read(text)
            if version is None:
                raise LeftOut("the fixed file does not parse", path)
            real[path] = text, file.size(text, version)
        found = [self.version("real", 0, real, fix)]
        found += [self.version("random", n, v) for n, v in enumerate(self.random(fix, files, real))]
        when, subject = git(self.clone, "log", "-1", "--format=%ct%x02%s", commit).rstrip("\n").split("\x02", 1)
        pools = [self.ordinary(path, file, int(when), ISSUE.findall(subject), *real[path], folder)
                 for path, file in files.items()]
        for n, picked in enumerate(zip(*pools, strict=False)):              # the nth nearest in size of every file
            if n < ORDINARY_EDITS:
                found.append(self.version("ordinary", n, {path: (text, size) for path, (_, _, text, size) in
                                                          zip(files, picked, strict=True)},
                                          " ".join(sorted({source for _, source, _, _ in picked}))))
        back = self.undone(files, real)
        found += [self.version("undo", 0, back)] if back else []
        kinds = Counter(v["kind"] for v in found)
        note.update({k: kinds[k] for k in ("random", "ordinary", "undo")},
                    **dict(zip(COHORT[-3:], found[0]["size"], strict=True)))
        return files, found

    @staticmethod
    def version(kind, n, made, source=""):
        sizes = [size.totals() for _, size in made.values()]
        return {"kind": kind, "n": n, "source": source, "size": [sum(part) for part in zip(*sizes, strict=True)],
                "files": {path: text for path, (text, _) in made.items()}}

    @staticmethod
    def random(fix, files, real):
        """Up to RANDOM_EDITS different edits of the fix's size in the same files, and at least one."""
        found, used = [], {path: [text] for path, (text, _) in real.items()}
        for n in range(RANDOM_EDITS):
            made = {}
            for path, file in files.items():
                got = edits.random_edit(file.text, file.parsed, real[path][1], file.own, file.read,
                                        f"{fix} {path} {n}", used[path])
                if got is None:
                    if n == 0:
                        raise LeftOut("no random edit of its size", path)
                    return found
                made[path] = got
                used[path].append(got[0])
            found.append(made)
        return found

    def ordinary(self, path, file, when, issues, real, size, folder):
        """[(distance in size, commit, text, size)] of the later commits that can go onto a file, the nearest first."""
        found, seen = [], {file.text, real}
        for commit in self.history.after(path, when, issues):
            before, after = self.texts.get(f"{commit}^1", path), self.texts.get(commit, path)
            text = None if before is None or after is None else edits.merged(file.text, before, after, folder)
            if text is None or text in seen:
                continue
            seen.add(text)
            version = file.read(text)
            if version is not None:
                got = file.size(text, version)
                if about_as_big(size.totals(), got.totals()):
                    found.append((distance(size.totals(), got.totals()), commit, text, got))
        return sorted(found, key=lambda each: each[:2])

    @staticmethod
    def undone(files, real):
        """The commit's own change taken back where the fix touches it, unless a file would lose all of its change."""
        back = {}
        for path, file in files.items():
            text = edits.undone(file.before, file.text, real[path][0])
            version = file.read(text)
            if text == file.before or version is None:
                return None
            if text != file.text:
                back[path] = text, file.size(text, version)
        return back


# --------------------------------------------------------------------------- a project
def _start(clone, history):
    global MAKER
    MAKER = Maker(clone, history)


def _make(row):
    return MAKER.make(row)


def make_project(project, rows, clone, known_fixes, out, workers):
    """Write a project's edits and its part of the cohort."""
    started, notes, made = time.time(), [], 0
    history = History(clone, known_fixes)
    target = out / "edits" / f"{project}.jsonl.xz"
    part = target.with_suffix(".part")
    pool = multiprocessing.Pool(workers, _start, (clone, history)) if workers > 1 else None
    try:
        if pool is None:
            _start(clone, history)
        with lzma.open(part, "wt", encoding="utf-8", preset=2) as f:
            for line, note in (pool.imap(_make, rows, chunksize=4) if pool else map(_make, rows)):
                notes.append(note)
                if line is not None:
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                    made += 1
    finally:
        if pool:
            pool.terminate()
            pool.join()
        else:
            MAKER.texts.close()
    with open(out / "cohort" / f"{project}.csv", "w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, COHORT, restval="", lineterminator="\n")
        table.writeheader()
        table.writerows(notes)
    part.replace(target)
    print(f"{project:<10} {len(rows):5,} commits with one known fix, {made:5,} can take it, "
          f"{time.time() - started:.0f} s", flush=True)


def collect(out, rows):
    """instances.jsonl and cohort.csv over the projects that are made."""
    notes = []
    for path in sorted((out / "cohort").glob("*.csv")):
        with open(path, encoding="utf-8", newline="") as f:
            notes += list(csv.DictReader(f))
    replayed = {note["key"] for note in notes if note["status"] == REPLAYED}
    with open(out / "instances.jsonl", "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows if row["key"] in replayed)
    with open(out / "cohort.csv", "w", encoding="utf-8", newline="") as f:
        table = csv.DictWriter(f, COHORT, lineterminator="\n")
        table.writeheader()
        table.writerows(notes)
    for status, n in Counter(note["status"] for note in notes).most_common():
        print(f"{n:6,}  {status}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apachejit", type=Path, default=STUDY / "data" / "apachejit")
    parser.add_argument("--out", type=Path, default=STUDY / "data" / "apachejit-fixes")
    parser.add_argument("--clones", type=Path, required=True, help="the folder with a git clone per project")
    parser.add_argument("--projects", nargs="+", help="default: every project that has a clone there")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="only so many commits per project, spread over its history")
    args = parser.parse_args(argv)
    with open(args.apachejit / "instances.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    there = [p for p in dict.fromkeys(row["project"] for row in rows) if (args.clones / p).is_dir()]
    projects = args.projects or there
    if set(projects) - set(there):
        parser.error(f"no clone in {args.clones} for {sorted(set(projects) - set(there))}")
    for name in ("edits", "cohort"):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    for project in projects:
        if (args.out / "edits" / f"{project}.jsonl.xz").exists():
            print(f"{project}: made already")
            continue
        mine = [row for row in rows if row["project"] == project]
        with open(args.apachejit / "projects" / f"apache_{project}.csv", encoding="utf-8", newline="") as f:
            known = {row["commit_id"] for row in csv.DictReader(f) if row["fix"] == "True"}
        known |= {fix for row in mine for fix in row.get("fixed_by", ())}
        wanted = [row for row in mine if len(row.get("fixed_by", ())) == 1]
        if args.limit and args.limit < len(wanted):
            wanted = [wanted[int((n + 0.5) * len(wanted) / args.limit)] for n in range(args.limit)]
        make_project(project, wanted, args.clones / project, known, args.out, args.workers)
    collect(args.out, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
