"""Write what the harness checks after a component finishes.

A builder writes index.csv (key, status, file) and build.json. A trainer writes predictions.csv (key, split,
label, score) for every PR of the slice's validation and test splits, and run.json. The harness refuses a
run whose predictions miss a PR or disagree with the slice's labels.
"""

from __future__ import annotations

import csv
import json
import math
import os
import platform
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence


def write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=False, default=str)


def write_index(out: str, rows: Iterable[Dict[str, str]]) -> Dict[str, int]:
    """index.csv of a build: one row per PR with its status ("ok" or why not) and its file, if it has one."""
    counts: Dict[str, int] = {}
    with open(os.path.join(out, "index.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "status", "file"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"key": row["key"], "status": row.get("status", "ok"), "file": row.get("file", "")})
            counts[row.get("status", "ok")] = counts.get(row.get("status", "ok"), 0) + 1
    return counts


def write_build(out: str, counts: Dict[str, int], started: float, **extra) -> None:
    """build.json. The harness adds the identity (builder, params, digests) when the build succeeds."""
    write_json(os.path.join(out, "build.json"), {
        "status": "finished", "counts": counts, "seconds": round(time.time() - started, 1),
        "python": sys.version.split()[0], "platform": platform.platform(), **extra})


def write_predictions(out: str, rows: Sequence[Dict[str, object]], name: str = "predictions.csv") -> None:
    """rows: dicts with key, split, label and score. predictions_code_zeroed.csv is the code-input check."""
    with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "split", "label", "score"])
        for row in rows:
            score = float(row["score"])
            if math.isnan(score) or math.isinf(score):
                raise ValueError(f"{row['key']}: the score is {score}")
            writer.writerow([row["key"], row["split"], int(row["label"]), f"{score:.6f}"])


def package_versions(names: Iterable[str]) -> Dict[str, Optional[str]]:
    try:
        from importlib import metadata
    except ImportError:                                   # Python 3.7
        return {}
    found: Dict[str, Optional[str]] = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def write_run(out: str, started: float, packages: Iterable[str] = (), **extra) -> None:
    """run.json of a training run. status "finished" tells the harness the run is complete."""
    write_json(os.path.join(out, "run.json"), {
        "status": "finished", "seconds": round(time.time() - started, 1), "python": sys.version.split()[0],
        "platform": platform.platform(), "packages": package_versions(packages), **extra})


def split_rows(rows: List[Dict[str, str]], split: str) -> List[Dict[str, str]]:
    return [row for row in rows if row["split"] == split]
