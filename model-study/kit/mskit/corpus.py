"""Read a corpus export (docs/data.md has the full format).

    data/<dataset>/export/
        manifest.json    where it came from, counts, digests
        index.csv        one row per PR: key, repo, pr, split, label, created_at, change_status, files,
                         total_churn, num_commits, stored_files
        prs.jsonl.gz     one record per PR: features, text, commits and the real change
        columns.json     every stored feature: type, group, when it is known
        blobs.sqlite     file contents by git blob id, and each PR's git diff, compressed

    from mskit.corpus import Export
    with Export(path) as export:
        for record in export.records():
            for f in record["change"]["files"]:
                head = export.blob(f["head_blob"])
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import sqlite3
import zlib
from typing import Dict, Iterable, Iterator, List, Optional


class Export:
    def __init__(self, folder: str):
        self.folder = folder
        if not os.path.isfile(os.path.join(folder, "manifest.json")):
            raise FileNotFoundError(f"{folder} holds no export (manifest.json is missing)")
        self._db: Optional[sqlite3.Connection] = None

    # ------------------------------------------------------------------ small files
    def path(self, name: str) -> str:
        return os.path.join(self.folder, name)

    @property
    def manifest(self) -> dict:
        with open(self.path("manifest.json"), encoding="utf-8") as f:
            return json.load(f)

    @property
    def columns(self) -> Dict[str, dict]:
        with open(self.path("columns.json"), encoding="utf-8") as f:
            return json.load(f)

    def index(self) -> List[Dict[str, str]]:
        with open(self.path("index.csv"), newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    # ------------------------------------------------------------------ records
    def records(self, keys: Optional[Iterable[str]] = None) -> Iterator[dict]:
        """Every PR record in file order, or only the given keys."""
        wanted = set(keys) if keys is not None else None
        with gzip.open(self.path("prs.jsonl.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                if wanted is not None:
                    # The key leads each line, so most lines are skipped without parsing them.
                    start = line.find('"key": "') + 8
                    if line[start:line.find('"', start)] not in wanted:
                        continue
                yield json.loads(line)

    # ------------------------------------------------------------------ contents
    def _connect(self) -> sqlite3.Connection:
        if self._db is None:
            self._db = sqlite3.connect(f"file:{self.path('blobs.sqlite')}?mode=ro", uri=True)
        return self._db

    def blob(self, oid: Optional[str]) -> Optional[bytes]:
        """A file's bytes by git blob id, or None when the export holds no content for it."""
        if not oid:
            return None
        row = self._connect().execute("SELECT data FROM blobs WHERE oid = ?", (oid,)).fetchone()
        return zlib.decompress(row[0]) if row and row[0] is not None else None

    def patch(self, key: str) -> Optional[str]:
        """The PR's `git diff -M base head` (3 lines of context), as text."""
        row = self._connect().execute("SELECT data FROM patches WHERE key = ?", (key,)).fetchone()
        return zlib.decompress(row[0]).decode("utf-8", "replace") if row else None

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self) -> "Export":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def numeric(value) -> Optional[float]:
    """A stored feature as a number: booleans as 0 or 1, missing and text as None."""
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    return None
