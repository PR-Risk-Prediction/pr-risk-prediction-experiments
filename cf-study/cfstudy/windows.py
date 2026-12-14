"""The code each flagged PR shows the model, for the line-level fix check (Phase F, step 3).

    python -m cfstudy windows scoring/<name>.toml

A code-reading model embeds only part of each file: pr-hetero-gnn reads a window of 128 CodeBERT tokens of
the cleaned diff. A line outside that window cannot be what the model reacts to, so the scoring needs to
know which lines of each PR's final files the window covers. This asks the model once per flagged PR and
writes one JSON line per PR to the scoring file's windows path:

    {"key": ..., "files": [{"file": 0, "path": ..., "status": ..., "embedded": true, "cut": false,
                            "lines": [12, 13, ...]}]}

lines are the 1-based lines of the final (head) file with at least one token in the window. PRs already
in the file are skipped, so an interrupted run continues.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from cfstudy.protocol import ModelClient, read_records


def window_of(instance: dict) -> list[dict]:
    files = []
    for f in instance.get("files", []):
        lines = sorted({t["head_line"] for t in f.get("tokens", []) if t.get("head_line") is not None})
        files.append({"file": f["file"], "path": f["path"], "old_path": f.get("old_path"),
                      "status": f.get("status"), "embedded": bool(f.get("embedded")), "cut": bool(f.get("cut")),
                      "lines": lines})
    return files


def write_windows(model: dict, keys: list[str], out: Path, view: str = "code", echo=print) -> int:
    """Ask the model served by model (runner.model_spec) for each key's code view. Returns the PRs read."""
    done = {record["key"] for record in read_records(str(out))}
    todo = [key for key in keys if key not in done]
    echo(f"{len(todo)} PRs to read, {len(done)} done already")
    if not todo:
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with ModelClient(model["command"], cwd=model["cwd"], env=model["env"]) as client, \
            open(out, "a", encoding="utf-8", newline="\n") as f:
        for i, key in enumerate(todo, 1):
            f.write(json.dumps({"key": key, "files": window_of(client.instance(key, view))}, sort_keys=True) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                echo(f"  {i} of {len(todo)} read ({time.time() - started:.0f} s)")
    return len(todo)
