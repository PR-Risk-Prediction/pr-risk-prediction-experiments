"""
The edited versions of each PR's files, which the replay then scores.

    real       a later bug fix, put onto the PR's version of its files
    random     up to five random edits as big as the fix (edits.random_edit). A tiny file has fewer
    ordinary   up to five later commits to the same files that fixed no bug and are about as big as the fix
    undo       the PR's own change taken back where the fix touches it
    same       the files as they are: the rebuild has to give the PR's stored graph again

The fixes come from PR_Risk_Main's table of damaged lines (study/s10_damaged_lines.py): each row is a line that a PR
added and a later bug fix changed. A fix is put onto every Java source file of the PR that it changes, also where it
changes none of the PR's own lines. Tests are left as they are. Every such file has to merge without a conflict and
still parse, otherwise the fix is left out, with the reason in cohort.csv.

This step needs git, the repository's clone and the corpus export. It reads no graph, no model and no score.
"""

from __future__ import annotations

import csv
import gzip
import json
import lzma
import math
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import edits

RANDOM_EDITS = 5
ORDINARY_EDITS = 5
NEAREST_COMMITS = 60            # later commits to a file that are tried, the earliest first
ABOUT_LINES, ABOUT_FACTOR = 5, 2        # "about as big": every line count within 5 lines, or within a factor of 2
FIX_WORDS = re.compile(r"\b(fix|fixes|fixed|fixing|bug|bugs|hotfix|revert|reverts|reverted|flaky)\b", re.IGNORECASE)
REPLAYED = "replayed"
COHORT_FIELDS = ["key", "fix", "status", "detail", "files", "damaged_files", "random", "ordinary", "undo",
                 "lines_added", "own_lines_removed", "older_lines_removed"]


# --------------------------------------------------------------------------- git
def git(clone: str, *args: str) -> bytes:
    done = subprocess.run(["git", "-C", clone, *args], capture_output=True)
    if done.returncode:
        raise RuntimeError(f"git {args[0]} failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout


def line_counts(pairs: Sequence[Tuple[bytes, bytes]], folder: str) -> List[Tuple[int, int]]:
    """git's added and deleted lines for each (old, new) pair of contents, all in one git process."""
    for side in ("a", "b"):
        os.makedirs(os.path.join(folder, side), exist_ok=True)
    try:
        for i, contents in enumerate(pairs):
            for side, blob in zip(("a", "b"), contents):
                with open(os.path.join(folder, side, str(i)), "wb") as f:
                    f.write(blob)
        done = subprocess.run(["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "diff", "--no-index",
                               "--numstat", "--text", "a", "b"], cwd=folder, capture_output=True)
        if done.returncode not in (0, 1):
            raise RuntimeError(f"git diff failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    finally:
        for i in range(len(pairs)):
            for side in ("a", "b"):
                path = os.path.join(folder, side, str(i))
                if os.path.exists(path):
                    os.remove(path)
    counts = [(0, 0)] * len(pairs)
    for row in done.stdout.decode("utf-8", "replace").splitlines():
        added, deleted, name = row.split("\t", 2)
        counts[int(re.search(r"(\d+)\D*$", name).group(1))] = (int(added), int(deleted))
    return counts


# --------------------------------------------------------------------------- what to replay
def load_links(table: str, prs: Set[int], is_source) -> Tuple[Dict[Tuple[int, str], Dict[str, Set[str]]], Set[str]]:
    """{(PR, fix): {the file's path in the PR: its paths in the fix's parent}} for source files, and every fix."""
    links: Dict[Tuple[int, str], Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    fixes = set()
    with gzip.open(table, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fixes.add(row["bug_fixing_commit"])
            if int(row["pr_number"]) in prs and is_source(row["path"]) and row["origin_path"].endswith(".java"):
                links[(int(row["pr_number"]), row["bug_fixing_commit"])][row["path"]].add(row["origin_path"])
    return {pair: dict(files) for pair, files in links.items()}, fixes


def later_commits(clone: str, tip: str, pr: int, since: str, names: Sequence[str], fixes: Set[str],
                  limit: int = NEAREST_COMMITS) -> List[Tuple[str, str]]:
    """(commit, path) of the later commits that change one of the names and are no bug fix, the earliest first."""
    log = git(clone, "log", tip, "--no-merges", "--no-renames", f"--since={since}", "--format=%x01%H%x02%s",
              "--name-status", "--", *names).decode("utf-8", "replace")
    found = []
    for block in log.split("\x01")[1:]:
        head, _, rest = block.partition("\n")
        sha, _, subject = head.partition("\x02")
        if sha in fixes or FIX_WORDS.search(subject) or f"(#{pr})" in subject:
            continue
        found += [(sha, row.split("\t")[-1]) for row in rest.splitlines() if row.startswith("M\t")]
    return found[::-1][:limit]


def about_as_big(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> bool:
    """Whether an ordinary edit is near enough to a fix in size to be compared with it."""
    return all(abs(x - y) <= ABOUT_LINES or max(x, y) <= ABOUT_FACTOR * min(x, y) for x, y in zip(a, b))


def distance(a: Tuple[int, int, int], b: Tuple[int, int, int]) -> float:
    """How far two edits' sizes are apart: the added, own removed and older removed lines, on a log scale."""
    return sum(abs(math.log1p(x) - math.log1p(y)) for x, y in zip(a, b))


# --------------------------------------------------------------------------- one PR (runs in a worker process)
class NotReplayed(Exception):
    """Why a fix is left out."""

    def __init__(self, status: str, detail: str = ""):
        self.status, self.detail = status, detail
        super().__init__(status)


class Maker:
    """Makes the cases of one PR at a time. Each worker process has one."""

    def __init__(self, spec: dict, fixes: Set[str]):
        from mskit.code import MethodFinder
        from mskit.corpus import Export
        from mskit.exporter import GitObjects
        self.clone, self.fixes = spec["clone"], fixes
        self.export = Export(spec["export"])
        self.objects = GitObjects(self.clone)
        self.parser = MethodFinder().parser
        self.tip = "trunk" if self.objects.info("trunk")[0] else "origin/HEAD"
        self.is_source = source_rule(spec["pr_risk_main"])

    def content(self, name: str) -> Optional[bytes]:
        return self.objects.read(name) if self.objects.info(name)[0] == "blob" else None

    def with_other_files(self, fix: str, linked: Dict[str, Set[str]], rows: Dict[str, dict]) -> Dict[str, Set[str]]:
        """The linked files, and the PR's other source files that the fix changes. Both keep the names the fix uses."""
        names = git(self.clone, "diff-tree", "-r", "-z", "--no-renames", "--name-only", f"{fix}^", fix)
        known = {name for used in linked.values() for name in used}
        others = {name: {name} for name in names.decode("utf-8", "surrogateescape").split("\0")
                  if name in rows and name not in linked and name not in known and self.is_source(name)
                  and rows[name]["status"] != "removed"}
        return {**linked, **others}

    def methods_like(self, head):
        """The methods of a version that parses at least as well as the PR's own, or None."""
        def methods(blob: bytes):
            parsed = self.parser.parse(blob)
            worse = parsed.error_count > head.error_count or (parsed.has_error and not head.has_error)
            return None if worse or not parsed.parse_ok else parsed.methods()
        return methods

    def file(self, row: dict) -> dict:
        """One file of the PR: both versions, its parse and the lines the PR added."""
        from mskit.code import lines_of
        base = self.export.blob(row["base_blob"]) if row["status"] != "added" else b""
        head = self.export.blob(row["head_blob"])
        if base is None or head is None:
            raise NotReplayed("the file's contents are not stored", row["path"])
        return {"path": row["path"], "base": base, "head": head, "parsed": self.parser.parse(head, row["path"]),
                "own": lines_of(row["changed_head"]), "counts": (row["additions"], row["deletions"])}

    def fixed(self, data: dict, fix: str, origins: Set[str], folder: str) -> Tuple[bytes, edits.Size]:
        """The PR's version of a file with the fix in it."""
        if len(origins) != 1:
            raise NotReplayed("the file has two names in the fix", data["path"])
        origin = next(iter(origins))
        before, after = self.content(f"{fix}^:{origin}"), self.content(f"{fix}:{origin}")
        if before is None or after is None:
            raise NotReplayed("the fix removes, adds or renames the file", data["path"])
        new = edits.merged(data["head"], before, after, folder)
        if new is None:
            raise NotReplayed("conflict", data["path"])
        if new == data["head"]:
            raise NotReplayed("the PR's version has the fix already", data["path"])
        methods = self.methods_like(data["parsed"])(new)
        if methods is None:
            raise NotReplayed("the fixed file does not parse", data["path"])
        return new, self.size(data, new, methods)

    def size(self, data: dict, new: bytes, methods) -> edits.Size:
        return edits.size_of(edits.to_lines(data["head"]), edits.to_lines(new), data["parsed"].methods(), methods,
                             data["own"])

    def ordinary(self, data: dict, names: Sequence[str], pr: int, since: str, folder: str) -> List[tuple]:
        """(size, commit, new version) of the later commits to a file that merge onto it and are no bug fix."""
        found, seen = [], {data["head"]}
        methods_of = self.methods_like(data["parsed"])
        for sha, name in later_commits(self.clone, self.tip, pr, since, names, self.fixes):
            before, after = self.content(f"{sha}^:{name}"), self.content(f"{sha}:{name}")
            if before is None or after is None:
                continue
            new = edits.merged(data["head"], before, after, folder)
            if new is None or new in seen:
                continue
            seen.add(new)
            methods = methods_of(new)
            if methods is not None:
                found.append((self.size(data, new, methods).totals(), sha, new))
        return found

    def cases(self, record: dict, wanted: Dict[str, Dict[str, Set[str]]]) -> Tuple[List[dict], List[dict]]:
        """(cases, one cohort row per fix) of a PR. `wanted` is {fix: {path in the PR: its paths in the fix}}."""
        key, pr = record["key"], record["pr"]
        rows = {row["path"]: row for row in (record.get("change") or {}).get("files") or []}
        cases, cohort, contents = [], [], []
        files: Dict[str, dict] = {}
        others: Dict[str, List[tuple]] = {}
        since = git(self.clone, "log", "-1", "--format=%cI", f"refs/prrisk/pr/{pr}").decode().strip()

        def add(fix: str, kind: str, n: int, versions: Dict[str, bytes], sizes: Sequence[Tuple[int, int, int]],
                source: str = "") -> None:
            total = [sum(part) for part in zip(*sizes)]
            case = {"key": key, "fix": fix, "kind": kind, "n": n, "source": source, "size": total, "files": []}
            for path, blob in sorted(versions.items()):
                contents.append((files[path]["base"], blob))
                case["files"].append({"path": path, "text": blob.decode("utf-8", "surrogateescape")})
            cases.append(case)

        with tempfile.TemporaryDirectory(prefix="fix-replay-") as folder:
            for fix, linked in sorted(wanted.items()):
                out = {"key": key, "fix": fix, "status": REPLAYED, "detail": "", "damaged_files": len(linked)}
                cohort.append(out)
                try:
                    if self.objects.info(f"{fix}^")[0] != "commit":
                        raise NotReplayed("the fix is not in the clone")
                    linked = self.with_other_files(fix, linked, rows)
                    out["files"] = len(linked)
                    for path in sorted(linked):
                        if path not in rows or rows[path]["status"] == "removed":
                            raise NotReplayed("the file is not in the PR's change", path)
                        if path not in files:
                            files[path] = self.file(rows[path])
                    done = {path: self.fixed(files[path], fix, linked[path], folder) for path in sorted(linked)}
                    real = {path: new for path, (new, _) in done.items()}
                    drawn = self.random(fix, {path: files[path] for path in linked}, done)
                except NotReplayed as reason:
                    out.update(status=reason.status, detail=reason.detail)
                    continue
                sizes = {path: size.totals() for path, (_, size) in done.items()}
                add(fix, "real", 0, real, list(sizes.values()))
                for n, (versions, totals) in enumerate(drawn):
                    add(fix, "random", n, versions, totals)
                pools = []
                for path in sorted(linked):
                    if path not in others:
                        names = sorted({path, *(o for by in wanted.values() for o in by.get(path, ()))})
                        others[path] = self.ordinary(files[path], names, pr, since, folder)
                    pools.append((path, sorted((distance(sizes[path], totals), sha, totals, new)
                                               for totals, sha, new in others[path]
                                               if new != real[path] and about_as_big(sizes[path], totals))))
                near = min(ORDINARY_EDITS, *(len(pool) for _, pool in pools))
                for n in range(near):
                    picked = {path: pool[n] for path, pool in pools}
                    add(fix, "ordinary", n, {path: new for path, (_, _, _, new) in picked.items()},
                        [totals for _, _, totals, _ in picked.values()],
                        " ".join(sorted({sha for _, sha, _, _ in picked.values()})))
                back = {path: edits.undone(files[path]["base"], files[path]["head"], real[path]) for path in linked}
                back = {path: new for path, new in back.items() if new != files[path]["head"]}
                whole = any(new == files[path]["base"] for path, new in back.items())
                if back and not whole and all(self.methods_like(files[path]["parsed"])(new) is not None
                                              for path, new in back.items()):
                    add(fix, "undo", 0, back, [self.size(files[path], new, self.parser.parse(new).methods()).totals()
                                               for path, new in back.items()])
                    out["undo"] = 1
                total = [sum(part) for part in zip(*sizes.values())]
                out.update(random=len(drawn), ordinary=near, undo=out.get("undo", 0), lines_added=total[0],
                           own_lines_removed=total[1], older_lines_removed=total[2])
            if cases:
                add("", "same", 0, {path: data["head"] for path, data in files.items()}, [(0, 0, 0)])
            counts = iter(line_counts(contents, folder))
        for case in cases:
            for item in case["files"]:
                item["additions"], item["deletions"] = next(counts)
        for item in cases[-1]["files"] if cases else ():
            stored = files[item["path"]]["counts"]
            if (item["additions"], item["deletions"]) != tuple(stored):
                raise RuntimeError(f"{key} {item['path']}: git counts {item['additions']} and {item['deletions']} "
                                   f"lines, the export {stored}. Was the export made by another version of git?")
        return cases, cohort

    def random(self, fix: str, files: Dict[str, dict], done: Dict[str, Tuple[bytes, edits.Size]]) -> List[tuple]:
        """Up to RANDOM_EDITS different edits of the fix's size, in the same files, and at least one."""
        drawn: List[tuple] = []
        used = {path: [new] for path, (new, _) in done.items()}
        for n in range(RANDOM_EDITS):
            versions, totals = {}, []
            for path in sorted(files):
                got = edits.random_edit(files[path]["head"], files[path]["parsed"], done[path][1], files[path]["own"],
                                        self.methods_like(files[path]["parsed"]), f"{fix} {path} {n}", used[path])
                if got is None:
                    if n == 0:
                        raise NotReplayed("no random edit of its size", path)
                    return drawn
                versions[path] = got[0]
                used[path].append(got[0])
                totals.append(got[1].totals())
            drawn.append((versions, totals))
        return drawn


_maker: Optional[Maker] = None


def _start(spec: dict, fixes: Set[str]) -> None:
    global _maker
    _maker = Maker(spec, fixes)


def _one(task: tuple) -> tuple:
    return _maker.cases(*task)


# --------------------------------------------------------------------------- every PR
def source_rule(prrisk_main: str):
    """PR_Risk_Main's rule for test files, which the file nodes' flags come from."""
    folder = os.path.join(prrisk_main, "HeterogeneousGraphBuilding")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from utils import is_test_file
    return lambda path: path.endswith(".java") and not is_test_file(path)


def make(spec: dict, out: str, workers: int) -> dict:
    """Write cases.jsonl.xz, cohort.csv and cases.json into `out`."""
    from mskit.corpus import Export
    started = time.time()
    with Export(spec["export"]) as export:
        splits = {row["key"]: row["split"] for row in export.index()}
        held = [key for key in spec["prs"] if splits.get(key) == "test"]
        if held:
            raise SystemExit(f"{len(held)} of the PRs are in the dataset's test split, for example {held[0]}")
        numbers = {int(key.split("#")[1]): key for key in spec["prs"]}
        links, fixes = load_links(spec["fixes"], set(numbers), source_rule(spec["pr_risk_main"]))
        by_pr: Dict[str, dict] = defaultdict(dict)
        for (pr, fix), files in links.items():
            by_pr[numbers[pr]][fix] = files
        records = {record["key"]: {name: record[name] for name in ("key", "pr", "change")}
                   for record in export.records(by_pr)}
    tasks = [(records[key], by_pr[key]) for key in sorted(by_pr)]
    print(f"{len(spec['prs'])} PRs, of which {len(tasks)} have a later fix to their source files: {len(links)} fixes",
          flush=True)
    os.makedirs(out, exist_ok=True)
    cohort, kinds = [], Counter()
    with multiprocessing.get_context("spawn").Pool(workers, _start, (spec, fixes)) as pool, \
            lzma.open(os.path.join(out, "cases.jsonl.xz"), "wt", encoding="utf-8", preset=2) as f:
        for done, (cases, rows) in enumerate(pool.imap(_one, tasks), 1):
            cohort += rows
            for case in cases:
                kinds[case["kind"]] += 1
                f.write(json.dumps(case) + "\n")
            if done % 40 == 0 or done == len(tasks):
                print(f"{done} of {len(tasks)} PRs, {time.time() - started:.0f} s", flush=True)
    return _record(out, len(spec["prs"]), cohort, kinds, git=git(spec["clone"], "version").decode().strip(),
                   seconds=round(time.time() - started, 1))


def _record(out: str, prs: int, cohort: Sequence[dict], kinds: Dict[str, int], **extra) -> dict:
    """Write cohort.csv, one row per fix, and cases.json, the counts."""
    with open(os.path.join(out, "cohort.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COHORT_FIELDS, restval="")
        writer.writeheader()
        writer.writerows(cohort)
    info = {"prs": prs, "prs_with_a_fix": len({row["key"] for row in cohort}), "fixes": len(cohort),
            "status": dict(Counter(row["status"] for row in cohort).most_common()),
            "replayed_prs": len({row["key"] for row in cohort if row["status"] == REPLAYED}), "cases": dict(kinds),
            **extra}
    with open(os.path.join(out, "cases.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return info


def take(built: str, prs: Sequence[str], out: str) -> dict:
    """
    The cases of some PRs out of a build that holds every training PR's (representations/fix-cases), which needs no
    clone. They are the ones `make` gives: a PR's edits depend on the PR and its fixes alone.
    """
    wanted, kinds = set(prs), Counter()
    os.makedirs(out, exist_ok=True)
    with lzma.open(os.path.join(built, "cases.jsonl.xz"), "rt", encoding="utf-8") as source, \
            lzma.open(os.path.join(out, "cases.jsonl.xz"), "wt", encoding="utf-8", preset=2) as f:
        for line in source:
            case = json.loads(line)
            if case["key"] in wanted:
                kinds[case["kind"]] += 1
                f.write(line)
    with open(os.path.join(built, "cohort.csv"), encoding="utf-8", newline="") as f:
        cohort = [row for row in csv.DictReader(f) if row["key"] in wanted]
    with open(os.path.join(built, "cases.json"), encoding="utf-8") as f:
        made_with = json.load(f).get("git")
    return _record(out, len(prs), cohort, kinds, git=made_with, taken_from=os.path.basename(os.path.normpath(built)))


def read(folder: str):
    """The cases, PR by PR: (key, [cases])."""
    key, group = None, []
    with lzma.open(os.path.join(folder, "cases.jsonl.xz"), "rt", encoding="utf-8") as f:
        for line in f:
            case = json.loads(line)
            if case["key"] != key and group:
                yield key, group
                group = []
            key = case["key"]
            group.append(case)
    if group:
        yield key, group
