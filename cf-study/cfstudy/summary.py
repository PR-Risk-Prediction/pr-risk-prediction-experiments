"""First numbers from explanation records: one row per pair.

These are the measures that need no further model calls (methods report, section 7): validity, size,
fidelity, cost, and whether the edits land on code. Minimality, necessity and sufficiency, fix
proximity and stability need more work and come with the study's own scoring scripts.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

from cfstudy.protocol import read_records

COLUMNS = ["pair", "instances", "explained", "errors", "found", "validity", "edits_median",
           "drop_median", "calls_median", "seconds_median", "on_code"]


def record_files(paths: list[Path]) -> list[Path]:
    """explanations.jsonl files: given directly, in a pair folder, or in an experiment folder."""
    files = []
    for path in map(Path, paths):
        if path.is_file():
            files.append(path)
        elif (path / "explanations.jsonl").is_file():
            files.append(path / "explanations.jsonl")
        else:
            files += sorted(path.glob("*/explanations.jsonl"))
    return files


def _median(values):
    return round(statistics.median(values), 4) if values else None


def lands_on_code(record: dict) -> bool:
    """At least one edit maps to lines of code (not only to a file, a commit or a metric)."""
    return any(loc.get("start_line") is not None for loc in record.get("locations") or [])


def summarise(path: Path) -> dict:
    records = read_records(str(path))
    explained = [r for r in records if not r.get("skipped")]
    errors = [r for r in explained if r.get("error")]
    found = [r for r in explained if r.get("found")]
    return {
        "pair": path.parent.name,
        "instances": len(records),
        "explained": len(explained),
        "errors": len(errors),
        "found": len(found),
        "validity": round(len(found) / len(explained), 4) if explained else None,
        "edits_median": _median([len(r.get("edits") or []) for r in found]),
        "drop_median": _median([r["original_score"] - r["final_score"] for r in found
                                if r.get("original_score") is not None and r.get("final_score") is not None]),
        "calls_median": _median([r.get("calls", 0) for r in explained]),
        "seconds_median": _median([r.get("seconds", 0) for r in explained]),
        "on_code": round(sum(map(lands_on_code, found)) / len(found), 4) if found else None,
    }


def table(rows: list[dict]) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for row in rows:
        lines.append("| " + " | ".join("" if row[c] is None else str(row[c]) for c in COLUMNS) + " |")
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
