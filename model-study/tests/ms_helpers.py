"""A tiny corpus export and a temporary machine, so the harness can run end to end in the tooling environment."""

from __future__ import annotations

import csv
import gzip
import json
import sqlite3
import zlib
from pathlib import Path

from modelstudy.config import Local
from mskit.columns import describe

FIELDS = ["key", "repo", "pr", "split", "label", "created_at", "change_status", "files", "total_churn",
          "num_commits", "stored_files"]
BASE = b"class A {\n  int f() {\n    return 1;\n  }\n}\n"
HEAD = b"class A {\n  int f() {\n    int x = 2;\n    return x;\n  }\n}\n"


def split_of(i: int, n: int) -> str:
    return "train" if i < 0.6 * n else "val" if i < 0.8 * n else "test"


def make_export(data_root: Path, n: int = 60, dataset: str = "prism-kafka") -> Path:
    """data_root/<dataset>/export with n PRs. Bigger PRs are buggier, so AUCs are defined and above 0.5."""
    out = data_root / dataset / "export"
    out.mkdir(parents=True, exist_ok=True)
    rows, records = [], []
    for i in range(n):
        pr = 1000 + i
        churn = (i * 37) % 500 + 1
        label = 1 if (churn + (i % 7) * 40) > 300 else 0
        key = f"apache/kafka#{pr}"
        features = {"total_churn": churn, "stored_files": 1 + i % 5, "num_commits": 1 + i % 3,
                    "pr_merged_at": "2021-01-01T00:00:00Z", "author_followers": i, "bug_fix": bool(i % 2)}
        change = {"status": "ok", "base": "b" * 40, "head": "c" * 40, "merges": [], "renames": [], "aliases": {},
                  "files": [{"path": "src/A.java", "old_path": None, "status": "modified", "additions": 2,
                             "deletions": 1, "language": "java", "binary": False, "changed_base": [[3, 3]],
                             "changed_head": [[3, 4]], "hunks_found": True, "base_blob": "1" * 40,
                             "head_blob": "2" * 40, "base_size": len(BASE), "head_size": len(HEAD),
                             "base_stored": True, "head_stored": True}]}
        if i == 5:
            change = {"status": "unresolved: no head ref in the clone"}
        records.append({"key": key, "repo": "apache/kafka", "pr": pr, "split": split_of(i, n), "label": label,
                        "created_at": f"2021-01-{1 + i % 28:02d}T00:00:00Z", "features": features,
                        "text": {"title": "t", "body": "b"}, "commits": [], "change": change})
        rows.append({"key": key, "repo": "apache/kafka", "pr": pr, "split": split_of(i, n), "label": label,
                     "created_at": records[-1]["created_at"], "change_status": change["status"],
                     "files": 1 if change["status"] == "ok" else "", "total_churn": churn,
                     "num_commits": features["num_commits"], "stored_files": features["stored_files"]})
    with open(out / "index.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with gzip.open(out / "prs.jsonl.gz", "wt", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    columns = {name: describe(name, value) for name, value in records[0]["features"].items()}
    (out / "columns.json").write_text(json.dumps(columns), encoding="utf-8")
    db = sqlite3.connect(out / "blobs.sqlite")
    db.execute("CREATE TABLE blobs (oid TEXT PRIMARY KEY, size INTEGER, data BLOB)")
    db.execute("CREATE TABLE patches (key TEXT PRIMARY KEY, data BLOB)")
    db.execute("INSERT INTO blobs VALUES (?, ?, ?)", ("1" * 40, len(BASE), zlib.compress(BASE)))
    db.execute("INSERT INTO blobs VALUES (?, ?, ?)", ("2" * 40, len(HEAD), zlib.compress(HEAD)))
    for row in rows:
        db.execute("INSERT INTO patches VALUES (?, ?)", (row["key"], zlib.compress(b"diff --git a/x b/x\n")))
    db.commit()
    db.close()
    (out / "manifest.json").write_text(json.dumps({"format": 1, "dataset": dataset, "counts": {"prs": n}}),
                                       encoding="utf-8")
    return out


def local_for(tmp: Path) -> Local:
    return Local({"model-study": {"data": str(tmp / "data"), "runs": str(tmp / "runs")}}, root=tmp, source=None)


EXPERIMENT = """
description = "a test"
dataset = "prism-kafka"
phase = "{phase}"
seeds = [42]

[filter]
change = "resolved"

[[representations]]
name = "size"
builder = "table"
params = {{ features = "size" }}

[[representations]]
name = "churn"
builder = "_template"
params = {{ column = "total_churn" }}

[[cells]]
name = "by-size"
model = "_template"
inputs = ["size"]
role = "reference"
params = {{ column = "total_churn" }}

[[cells]]
name = "smallest-first"
model = "_template"
inputs = ["churn"]
role = "candidate"
params = {{ column = "total_churn", sign = {sign} }}
"""


def write_experiment(tmp: Path, phase: str = "test", sign: int = -1, name: str = "exp") -> Path:
    path = tmp / f"{name}.toml"
    path.write_text(EXPERIMENT.format(phase=phase, sign=sign), encoding="utf-8")
    return path
