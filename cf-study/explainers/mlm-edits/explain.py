"""MLM token edits (Cito et al. 2022) on a model's code view or text view. See README.md.

Each flagged instance is searched (search.py) with replacements proposed by CodeBERT's masked language
model (mlm.py). A counterfactual is the smallest set of tokens whose replacement brings the score below
the threshold. In the code view it must also leave every edited Java file parsing as well as before, which
the model checks with its optional parses op.
"""

from __future__ import annotations

import time

from search import Params, Position, search

from cfstudy.protocol import run_explainer

_PROPOSER = None


def proposer(params: dict):
    """One masked language model per process, loaded at the first instance."""
    global _PROPOSER
    if _PROPOSER is None:
        from mlm import Proposer
        _PROPOSER = Proposer(device=params.get("mlm_device"))
    return _PROPOSER


def window_of(tokens: list[dict], unit: str) -> list[str]:
    """A window's subwords in order. The view lists every token of it, at positions 1, 2, 3 and on."""
    ordered = sorted(tokens, key=lambda t: t["position"])
    if [t["position"] for t in ordered] != list(range(1, len(ordered) + 1)):
        raise ValueError(f"the view's tokens of {unit} do not cover its window")
    return [t["piece"] for t in ordered]


def positions_of(shown: dict, view: str) -> tuple[list[Position], dict[str, list[str]]]:
    """The editable tokens of an instance, and the windows they sit in."""
    positions: list[Position] = []
    windows: dict[str, list[str]] = {}
    if view == "code":
        # A model that reads more of a file than one window lists its windows, each with a part number.
        for f in shown.get("windows", shown["files"]):
            if "tokens" not in f:
                raise ValueError("the code view lists no tokens. Does this model need the option tokenizer?")
            if not f["tokens"]:
                continue
            unit = f"file {f['file']}" + (f", part {f['part']}" if "part" in f else "")
            windows[unit] = window_of(f["tokens"], unit)
            for t in f["tokens"]:
                if t["editable"]:
                    edit = {"op": "replace", "file": f["file"], "line": t["head_line"], "start": t["start"],
                            "end": t["end"]}
                    positions.append(Position(len(positions), unit, t["position"], t["piece"], t["text"], edit,
                                              f"{f['path']}:{t['head_line']}"))
    elif view == "text":
        if shown["tokens"]:
            windows["text"] = window_of(shown["tokens"], "text")
        for t in shown["tokens"]:
            if t["editable"]:
                edit = {"op": "replace", "field": t["field"], "start": t["start"], "end": t["end"]}
                positions.append(Position(len(positions), "text", t["position"], t["piece"], t["text"], edit,
                                          t["field"]))
    else:
        raise ValueError(f"this method edits the code or text view, not {view!r}")
    return positions, windows


def spread(edits: list[dict]) -> dict:
    """How far apart a code explanation's edits are: files touched and lines spanned within each."""
    lines: dict[int, list[int]] = {}
    for edit in edits:
        if "file" in edit:
            lines.setdefault(edit["file"], []).append(edit["line"])
    return {"files": len(lines), "lines": max((max(v) - min(v) + 1 for v in lines.values()), default=0)}


def public(edits: list[dict]) -> list[dict]:
    return [dict(edit) for edit in edits]


def explain_one(model, key, ctx):
    params = Params.of(ctx.params)
    shown = model.instance(key, ctx.view)
    positions, windows = positions_of(shown, ctx.view)
    record = {"positions": len(positions)}
    if not positions:
        return {"found": False, "edits": [], "final_score": ctx.original_score, **record,
                "note": "nothing editable"}
    mlm = proposer(ctx.params)
    mlm.load_windows(windows)
    checks_parse = ctx.view == "code" and "parses" in (model.capabilities or [])

    def accept(candidate) -> bool:
        return not checks_parse or model.parses(key, ctx.view, [candidate.edits])[0] is not False

    started = time.time()
    result = search(positions, ctx.threshold,
                    propose=lambda sets: mlm.propose(sets, params.k),
                    score=lambda edit_sets: model.predict(key, ctx.view, edit_sets),
                    text_of=mlm.text_of, params=params, accept=accept)
    record.update({"tried_single": result.tried_single, "rounds": result.rounds, "search_scored": result.scored,
                   "rejected_unparsable": result.rejected, "search_seconds": round(time.time() - started, 2),
                   "params": vars(params)})
    if result.best is not None:
        record.update(best_score=result.best.score, best_size=result.best.size, best_edits=public(result.best.edits))
    if result.refused is not None:
        record.update(refused_score=result.refused.score, refused_size=result.refused.size,
                      refused_edits=public(result.refused.edits))
    if not result.flips:
        return {"found": False, "edits": [], "final_score": ctx.original_score, **record}
    chosen = result.flips[0]
    record.update(size=chosen.size, flips_of_size=len(result.flips),
                  alternatives=[{"edits": public(c.edits), "score": c.score} for c in result.flips[1:6]])
    if ctx.view == "code":
        record.update(spread(chosen.edits), parses=model.parses(key, ctx.view, [chosen.edits])[0]
                      if checks_parse else None)
    return {"found": True, "edits": public(chosen.edits), "final_score": chosen.score, **record}


if __name__ == "__main__":
    run_explainer(explain_one)
