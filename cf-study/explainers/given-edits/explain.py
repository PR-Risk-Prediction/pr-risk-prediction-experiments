"""Ask a model for its score of edits that are given, such as the known fix of a bug.

This is not a counterfactual method, it searches nothing. It shows what a model says to edits whose meaning is known,
so that the same question can be put to every model. report.py applies the rule to the records.

params:
    edits           the file with the edits (datasets/apachejit-fixes), relative to cf-study/
    only_flagged    false also asks about instances that the model does not flag

The model's code view must take the edit op rewrite, which replaces a whole file. A record adds versions, one entry
per edit: its kind, number, source and size, the score, and whether the model's own parser reads the edited files.
found and final_score belong to the real fix.
"""
import json
import lzma
from functools import lru_cache
from pathlib import Path

from cfstudy.protocol import run_explainer

STUDY = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=1)
def given_in(path):
    with lzma.open(STUDY / path, "rt", encoding="utf-8") as f:
        return {row["key"]: row for row in map(json.loads, f)}


def patched(text, changes):
    """The text with stretches of its lines replaced: [[from line, to line, [new lines]]], counted from 0."""
    lines = text.split("\n")
    for start, end, now in reversed(changes):
        lines[start:end] = now
    return "\n".join(lines)


def places(files):
    """The lines of the unedited files that an edit replaces, or the line it is put after."""
    return [{"file": path, "start_line": max(start, 1) if end == start else start + 1, "end_line": max(end, 1),
             "side": "after", "node": "line"} for path, changes in sorted(files.items()) for start, end, _ in changes]


def explain_one(model, key, ctx):
    given = given_in(ctx.params["edits"]).get(key)
    if given is None:
        raise ValueError(f"{ctx.params['edits']} has no edits for it")
    shown = {file["path"]: file for file in model.instance(key, ctx.view, detail="full")["files"]}
    for path, text in given["files"].items():
        if path not in shown:
            raise ValueError(f"the model does not read {path}")
        if shown[path].get("after", text) != text:
            raise ValueError(f"the model reads another version of {path}")
    edit_sets = [[{"op": "rewrite", "file": shown[path]["file"], "text": patched(given["files"][path], changes)}
                  for path, changes in sorted(version["files"].items())] for version in given["versions"]]
    reads = model.parses(key, ctx.view, edit_sets) if "parses" in model.capabilities else [None] * len(edit_sets)
    scores = model.predict(key, ctx.view, edit_sets)
    versions = [{**{name: version[name] for name in ("kind", "n", "source", "size")}, "score": score, "reads": read}
                for version, score, read in zip(given["versions"], scores, reads, strict=True)]
    at = next(i for i, version in enumerate(versions) if version["kind"] == "real")
    real = versions[at]
    found = ctx.original_score >= ctx.threshold > real["score"] and real["reads"] is not False
    return {"found": found, "final_score": real["score"],
            "edits": [{"op": "rewrite", "file": edit["file"], "given": "real"} for edit in edit_sets[at]],
            "locations": places(given["versions"][at]["files"]), "fix": given["fix"], "versions": versions}


if __name__ == "__main__":
    run_explainer(explain_one)
