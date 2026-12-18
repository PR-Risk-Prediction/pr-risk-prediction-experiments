"""Write a corpus export: every PR of a dataset's splits, with its features, text, commits and real change,
and the contents of its changed files (docs/data.md).

    python -m modelstudy export prism-kafka            the harness starts this module in the dataset's
                                                       environment, which needs pymongo and PR_Risk_Main

The real change and the commit rows come from PR_Risk_Main's own code, so an export agrees with the graphs
built there: ast_pipeline/source_provider.py PRClone (base and head from the clone's refs/prrisk/pr heads,
the changed files git reports) and graph_building/real_change.py clean_pr_documents (merge commits keep
only rows of real-change files). The MongoDB documents are read with graph_building/pr_documents.py.
Labels, splits and creation times come from the split files, as every Stage 1 to 3 model used them.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from mskit import FORMAT, columns
from mskit.outputs import write_json
from mskit.spec import load

ZERO_OID = "0" * 40
SPLITS = ("train", "val", "test")
LANGUAGES = {
    ".java": "java", ".scala": "scala", ".kt": "kotlin", ".py": "python", ".groovy": "groovy", ".js": "javascript",
    ".ts": "typescript", ".go": "go", ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
    ".xml": "xml", ".gradle": "gradle", ".properties": "properties", ".json": "json", ".yml": "yaml",
    ".yaml": "yaml", ".md": "markdown", ".txt": "text", ".sh": "shell", ".html": "html", ".css": "css",
    ".sql": "sql", ".proto": "proto", ".avsc": "avro", ".jj": "javacc",
}
INDEX_FIELDS = ["key", "repo", "pr", "split", "label", "created_at", "change_status", "files", "total_churn",
                "num_commits", "stored_files"]
HUNK = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


# --------------------------------------------------------------------------- PR_Risk_Main
def use_pr_risk_main() -> str:
    """Put PR_Risk_Main's graph-building folders on the path, as its own build driver does."""
    root = os.environ.get("PRRISK_MAIN")
    if not root or not os.path.isdir(root):
        sys.exit("PRRISK_MAIN is not set or does not exist. Set [paths] pr_risk_main in local.toml.")
    package = os.path.join(root, "HeterogeneousGraphBuilding")
    for folder in (package, os.path.join(package, "graph_building")):
        if folder not in sys.path:
            sys.path.insert(0, folder)
    return root


def git_text(repo: str, *args: str) -> Optional[str]:
    done = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    return done.stdout.decode("utf-8", "replace").strip() if done.returncode == 0 else None


# --------------------------------------------------------------------------- git objects
class GitObjects:
    """Two long-lived `git cat-file` processes: sizes first, so big files are never read."""

    def __init__(self, repo: str):
        self.check = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch-check"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.batch = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def info(self, oid: str) -> Tuple[Optional[str], int]:
        """(type, size), or (None, 0) when the clone lacks the object."""
        self.check.stdin.write(oid.encode() + b"\n")
        self.check.stdin.flush()
        parts = self.check.stdout.readline().split()
        if len(parts) != 3:
            return None, 0
        return parts[1].decode(), int(parts[2])

    def read(self, oid: str) -> bytes:
        self.batch.stdin.write(oid.encode() + b"\n")
        self.batch.stdin.flush()
        header = self.batch.stdout.readline().split()
        size = int(header[2])
        data = self.batch.stdout.read(size)
        self.batch.stdout.read(1)                     # the newline after the content
        return data

    def close(self) -> None:
        for proc in (self.check, self.batch):
            try:
                proc.stdin.close()
                proc.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()


def raw_entries(repo: str, base: str, head: str) -> Dict[str, dict]:
    """Blob ids and modes of each changed file, keyed by its path after the change (its old path if removed)."""
    done = subprocess.run(["git", "-C", repo, "diff", "--raw", "-z", "--no-abbrev", "-M", base, head],
                          capture_output=True)
    if done.returncode:
        raise RuntimeError("git diff --raw failed")
    fields = [f for f in done.stdout.decode("utf-8", "replace").split("\0") if f != ""]
    entries, i = {}, 0
    while i < len(fields):
        meta = fields[i].lstrip(":").split()
        status = meta[4]
        if status[0] in "RC":
            old, path, i = fields[i + 1], fields[i + 2], i + 3
        else:
            old, path, i = None, fields[i + 1], i + 2
        entries[path] = {"old_mode": meta[0], "new_mode": meta[1], "base": meta[2], "head": meta[3], "old": old}
    return entries


def ranges(lines: Sequence[int]) -> List[List[int]]:
    """Sorted line numbers as [first, last] runs."""
    runs: List[List[int]] = []
    for n in sorted(set(lines)):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return runs


def header_paths(line: bytes) -> Tuple[Optional[str], Optional[str]]:
    """(old, new) from "diff --git a/<old> b/<new>". A file that keeps its name splits where both halves agree;
    otherwise at the last " b/"."""
    rest = line[len(b"diff --git "):].decode("utf-8", "replace")
    if not rest.startswith("a/"):
        return None, None
    for i in range(len(rest)):
        if rest.startswith(" b/", i) and rest[2:i] == rest[i + 3:]:
            return rest[2:i], rest[i + 3:]
    cut = rest.rfind(" b/")
    return (rest[2:cut], rest[cut + 3:]) if cut > 0 else (None, None)


def split_patch(patch: bytes) -> Iterator[Tuple[Optional[str], Optional[str], bool, List[int], List[int]]]:
    """Per file of a unified diff: (old path, new path, binary, changed base lines, changed head lines). The
    paths come from the ---/+++ lines; files without them (binary, empty, renamed only) use the header."""
    sections = re.split(rb"(?m)^(?=diff --git )", patch)
    for section in sections:
        if not section.startswith(b"diff --git "):
            continue
        old, new = header_paths(section.split(b"\n", 1)[0])
        if re.search(rb"(?m)^new file mode", section):
            old = None
        if re.search(rb"(?m)^deleted file mode", section):
            new = None
        binary = False
        base_lines: List[int] = []
        head_lines: List[int] = []
        in_hunk = False
        base_no = head_no = 0
        for line in section.split(b"\n"):
            if not in_hunk:
                if line.startswith(b"--- "):
                    old = None if line[4:] == b"/dev/null" else line[6:].decode("utf-8", "replace")
                elif line.startswith(b"+++ "):
                    new = None if line[4:] == b"/dev/null" else line[6:].decode("utf-8", "replace")
                elif line.startswith(b"rename from "):
                    old = line[12:].decode("utf-8", "replace")
                elif line.startswith(b"rename to "):
                    new = line[10:].decode("utf-8", "replace")
                elif line.startswith(b"Binary files ") or line.startswith(b"GIT binary patch"):
                    binary = True
            match = HUNK.match(line)
            if match:
                in_hunk = True
                base_no, head_no = int(match.group(1)), int(match.group(3))
                continue
            if not in_hunk or not line:
                continue
            marker = line[:1]
            if marker == b"-":
                base_lines.append(base_no)
                base_no += 1
            elif marker == b"+":
                head_lines.append(head_no)
                head_no += 1
            elif marker == b" ":
                base_no += 1
                head_no += 1
        yield old, new, binary, base_lines, head_lines


def language_of(path: str) -> str:
    return LANGUAGES.get(os.path.splitext(path)[1].lower(), "other")


# --------------------------------------------------------------------------- storage
class Store:
    """blobs.sqlite: file contents by blob id, and each PR's diff."""

    def __init__(self, path: str):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS blobs (oid TEXT PRIMARY KEY, size INTEGER, data BLOB)")
        self.db.execute("CREATE TABLE IF NOT EXISTS patches (key TEXT PRIMARY KEY, data BLOB)")
        self.known = set()

    def has(self, oid: str) -> bool:
        return oid in self.known

    def put_blob(self, oid: str, data: bytes) -> None:
        self.db.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?, ?)", (oid, len(data), zlib.compress(data, 6)))
        self.known.add(oid)

    def put_patch(self, key: str, patch: bytes) -> None:
        self.db.execute("INSERT OR REPLACE INTO patches VALUES (?, ?)", (key, zlib.compress(patch, 6)))

    def commit(self) -> None:
        self.db.commit()

    def close(self) -> None:
        self.db.commit()
        self.db.close()


# --------------------------------------------------------------------------- one PR
def read_splits(folder: str) -> List[dict]:
    rows = []
    for split in SPLITS:
        path = os.path.join(folder, split + ".csv")
        if not os.path.isfile(path):
            sys.exit(f"{path} is missing. Make the split first (PR_Risk_Main study/s0_freeze_split.py).")
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.append({"pr": int(row["pr_number"]), "split": split, "label": int(row["label"]),
                             "created_at": row["created_at"]})
    return sorted(rows, key=lambda r: r["pr"])


def sample(rows: List[dict], limit: Optional[int]) -> List[dict]:
    """Evenly spaced PRs, so a small export still holds every split (the splits are cut by time)."""
    if not limit or limit >= len(rows):
        return rows
    step = len(rows) / limit
    return [rows[int(i * step)] for i in range(limit)]


def commit_rows(commits: Sequence[dict], merges) -> List[dict]:
    keep = ("sha", "message", "date", "author_name", "additions", "deletions", "total")
    out = []
    for c in commits:
        row = {k: c.get(k) for k in keep}
        row["merge"] = c.get("sha") in merges
        row["files"] = [{k: f.get(k) for k in ("filename", "status", "additions", "deletions", "changes")}
                        for f in c.get("files") or []]
        out.append(row)
    return out


def file_rows(repo: str, key: str, change, objects: GitObjects, store: Store, max_bytes: int,
              tally: Dict[str, int]) -> List[dict]:
    entries = raw_entries(repo, change.base, change.head)
    done = subprocess.run(["git", "-C", repo, "-c", "core.quotepath=false", "diff", "-M", "-U3", "--no-color",
                           "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/", change.base, change.head],
                          capture_output=True)
    if done.returncode:
        raise RuntimeError("git diff failed")
    store.put_patch(key, done.stdout)
    hunks = {}
    for old, new, binary, base_lines, head_lines in split_patch(done.stdout):
        hunks[new or old] = (binary, base_lines, head_lines)

    rows = []
    for f in change.files:
        entry = entries.get(f.path, {})
        binary, base_lines, head_lines = hunks.get(f.path, (False, [], []))
        row = {"path": f.path, "old_path": f.old_path, "status": f.status, "additions": f.additions,
               "deletions": f.deletions, "language": language_of(f.path), "binary": binary,
               "changed_base": ranges(base_lines), "changed_head": ranges(head_lines),
               "hunks_found": f.path in hunks}
        for side, mode_key in (("base", "old_mode"), ("head", "new_mode")):
            oid = entry.get(side)
            row[f"{side}_blob"] = None
            row[f"{side}_size"] = None
            row[f"{side}_stored"] = False
            if not oid or oid == ZERO_OID:
                continue
            row[f"{side}_blob"] = oid
            if entry.get(mode_key) == "160000":
                tally["submodule"] += 1
                continue
            if store.has(oid):
                row[f"{side}_stored"] = True
                continue
            kind, size = objects.info(oid)
            row[f"{side}_size"] = size
            if kind != "blob":
                tally["missing"] += 1
                continue
            if size > max_bytes:
                tally["too_big"] += 1
                continue
            data = objects.read(oid)
            if b"\0" in data[:8000]:
                row["binary"] = True
                tally["binary"] += 1
                continue
            store.put_blob(oid, data)
            row[f"{side}_stored"] = True
            tally["stored"] += 1
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- the export
def digest_of_files(paths: Sequence[str]) -> str:
    h = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def main(argv=None) -> int:
    spec = load(argv)
    root = use_pr_risk_main()
    from ast_pipeline.source_provider import PRClone, Unresolved  # noqa: E402
    from pr_documents import CollectionNames, iter_pr_documents  # noqa: E402
    from pymongo import MongoClient  # noqa: E402 (the env has it)
    from real_change import clean_pr_documents  # noqa: E402

    out = spec.out
    started = time.time()
    max_bytes = int(spec.get("max_blob_bytes") or 1_000_000)
    client = MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"), serverSelectionTimeoutMS=10000)
    store = Store(os.path.join(out, "blobs.sqlite"))
    tally = {"stored": 0, "binary": 0, "too_big": 0, "submodule": 0, "missing": 0}
    statuses: Dict[str, int] = {}
    column_values: Dict[str, object] = {}
    label_mismatches = 0
    sources = []
    by_split = {s: 0 for s in SPLITS}
    by_label = {"0": 0, "1": 0}

    with gzip.open(os.path.join(out, "prs.jsonl.gz"), "wt", encoding="utf-8") as records, \
            open(os.path.join(out, "index.csv"), "w", newline="", encoding="utf-8") as index_file:
        index = csv.DictWriter(index_file, fieldnames=INDEX_FIELDS)
        index.writeheader()
        for source in spec["sources"]:
            repo = source["repo"]
            owner, name = repo.split("/")
            split_rows = sample(read_splits(source["splits"]), spec.get("limit"))
            db = client[source["db"]]
            names = CollectionNames.for_repo(db, owner, name)
            clone = PRClone(source["clone"])
            objects = GitObjects(source["clone"])
            split_info = {row["pr"]: row for row in split_rows}
            print(f"{repo}: {len(split_rows)} PRs from {source['db']} and {source['clone']}", flush=True)
            sources.append({
                "repo": repo, "db": source["db"], "collections": names.as_dict(), "clone": source["clone"],
                "clone_head": git_text(source["clone"], "rev-parse", "HEAD"),
                "splits": {s: digest_of_files([os.path.join(source["splits"], s + ".csv")]) for s in SPLITS},
                "prs": len(split_rows)})
            done = 0
            for pr, docs, reason in iter_pr_documents(db, [r["pr"] for r in split_rows], names):
                info = split_info[pr]
                key = f"{repo}#{pr}"
                record = {"key": key, "repo": repo, "pr": pr, "split": info["split"], "label": info["label"],
                          "created_at": info["created_at"]}
                index_row = {k: record[k] for k in ("key", "repo", "pr", "split", "label", "created_at")}
                if docs is None:
                    record.update({"features": {}, "text": {}, "commits": [],
                                   "change": {"status": reason}})
                    status = reason
                else:
                    ml, raw = docs.ml, docs.raw
                    if isinstance(ml.get("is_buggy"), bool) and int(ml["is_buggy"]) != info["label"]:
                        label_mismatches += 1
                    features = {k: v for k, v in ml.items()
                                if k not in columns.LABELS and k not in columns.NOT_FEATURES}
                    stored_files = len(raw.get("files") or [])
                    features["stored_files"] = stored_files            # Stage 1's n_files (study/s0)
                    for k, v in features.items():
                        if column_values.get(k) is None:
                            column_values[k] = v
                    record["features"] = features
                    record["text"] = {"title": ml.get("pr_title") or raw.get("title") or "",
                                      "body": ml.get("pr_description") or raw.get("body") or ""}
                    try:
                        change = clone.resolve(pr, docs.commit_shas)
                        cleaned = clean_pr_documents(raw, change.files, change.merges, change.renames)
                        record["commits"] = commit_rows(cleaned.raw.get("commits") or [], change.merges)
                        record["change"] = {
                            "status": "ok", "base": change.base, "head": change.head,
                            "merges": sorted(change.merges), "renames": [list(p) for p in change.renames],
                            "aliases": cleaned.aliases,
                            "files": file_rows(source["clone"], key, change, objects, store, max_bytes, tally)}
                        status = "ok"
                    except Unresolved as exc:
                        record["commits"] = commit_rows(raw.get("commits") or [], ())
                        record["change"] = {"status": f"unresolved: {exc}"}
                        status = "unresolved"
                    except Exception as exc:                              # one PR never stops the export
                        record["commits"] = commit_rows(raw.get("commits") or [], ())
                        record["change"] = {"status": f"error: {type(exc).__name__}: {exc}"}
                        status = "error"
                    index_row.update({"total_churn": ml.get("total_churn"), "num_commits": ml.get("num_commits"),
                                      "stored_files": stored_files})
                index_row["change_status"] = record["change"]["status"]
                index_row["files"] = len(record["change"].get("files") or []) if status == "ok" else ""
                records.write(json.dumps(record, default=str) + "\n")
                index.writerow(index_row)
                statuses[status] = statuses.get(status, 0) + 1
                by_split[info["split"]] += 1
                by_label[str(info["label"])] += 1
                done += 1
                if done % 200 == 0:
                    store.commit()
                    print(f"  {done}/{len(split_rows)} PRs, {time.time() - started:.0f} s", flush=True)
            objects.close()
            store.commit()
    store.close()

    column_table = {name: columns.describe(name, value) for name, value in sorted(column_values.items())}
    column_table["stored_files"] = {**columns.describe("stored_files", 0),
                                    "note": "files in the stored PRs_With_Files list (Stage 1's n_files)"}
    write_json(os.path.join(out, "columns.json"), column_table)
    here = os.path.dirname(os.path.abspath(__file__))
    write_json(os.path.join(out, "manifest.json"), {
        "format": FORMAT, "dataset": spec["dataset"],
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "limit": spec.get("limit"), "max_blob_bytes": max_bytes,
        "pr_risk_main": {"commit": git_text(root, "rev-parse", "HEAD"),
                         "uncommitted_changes": bool(git_text(root, "status", "--porcelain", "--untracked-files=no"))},
        "exporter_digest": digest_of_files([os.path.join(here, n) for n in ("exporter.py", "columns.py")]),
        "git": git_text(root, "--version"), "python": sys.version.split()[0],
        "sources": sources,
        "counts": {"prs": sum(statuses.values()), "by_split": by_split, "by_label": by_label,
                   "by_change_status": statuses, "blobs": tally, "label_mismatches": label_mismatches},
        "seconds": round(time.time() - started, 1)})
    print(f"exported {sum(statuses.values())} PRs in {time.time() - started:.0f} s: {statuses}, blobs {tally}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
