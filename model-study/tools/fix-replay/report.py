"""
Whether the model reacts to real fixes: the rule of docs/decisions.md (45 and 51), and what is reported beside it.

Every number is a fall: the score before an edit minus the score after it, so a positive one means "less risky now".
The unit is the PR. An edit's fall is the mean over the models, a fix's is the mean over its edits of one kind, and a
PR's is the mean over its fixes. A comparison uses only the fixes that have both kinds of edit.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import cases as making
import numpy as np

REAL, RANDOM, ORDINARY, UNDO, SAME = "real", "random", "ordinary", "undo", "same"
KINDS = (REAL, RANDOM, ORDINARY, UNDO)
NAMES = {REAL: "Real fixes", RANDOM: "Random edits of the same size",
         ORDINARY: "Ordinary later commits of about that size", UNDO: "The PR's own change taken back there"}
PARTS = ("size", "code", "other", "gnn", "text")
PART_NAMES = {"size": "Numbers that count changed lines, files and statements",
              "code": "Numbers that count what the methods contain (ifs, loops, calls)",
              "other": "Other numbers (flags, tests)", "gnn": "The GNN part, which reads the code's text",
              "text": "The added layer, which reads the code's text of the whole PR"}
ALPHA, A12_MIN = 0.05, 0.56     # the limits of Stage 2's fix replay
RESAMPLES = 10_000
TOP = 8                         # numbers listed by how much they moved the score
REPLAY_FIELDS = ["key", "fix", "kind", "n", "lines_added", "own_lines_removed", "older_lines_removed", "score_before",
                 "score_after", "fall", *(f"fall_{part}" for part in PARTS), "source"]


# --------------------------------------------------------------------------- statistics
def interval(values: Sequence[float], reps: int = RESAMPLES, seed: int = 0) -> Tuple[float, float]:
    """The 95% interval of a mean, over resamples of the PRs."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(values), (reps, len(values)))
    low, high = np.percentile(values[draws].mean(axis=1), (2.5, 97.5))
    return float(low), float(high)


def a12(x: Sequence[float], y: Sequence[float]) -> float:
    """Vargha and Delaney's A12: how often a value of x is above one of y, a tie counting half."""
    x, y = np.asarray(x, dtype=float)[:, None], np.asarray(y, dtype=float)[None, :]
    return float(((x > y) + 0.5 * (x == y)).mean())


def signed_rank(x: Sequence[float], y: Sequence[float]) -> float:
    """The two-sided p-value of the paired Wilcoxon test. 1 when nothing differs."""
    from scipy.stats import wilcoxon
    different = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    return float(wilcoxon(different).pvalue) if np.any(different) else 1.0


# --------------------------------------------------------------------------- reading
class Scores:
    """Every edit's fall for every model, and its means."""

    def __init__(self, path: str):
        with open(path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.seeds = sorted({int(row["seed"]) for row in rows})
        at = {seed: i for i, seed in enumerate(self.seeds)}
        names = ("score", *PARTS)
        values: Dict[tuple, np.ndarray] = {}
        self.thresholds = np.zeros(len(self.seeds))
        for row in rows:
            edit = (row["key"], row["fix"], row["kind"], int(row["n"]))
            values.setdefault(edit, np.full((len(self.seeds), len(names)), np.nan))
            values[edit][at[int(row["seed"])]] = [float(row[name]) for name in names]
            self.thresholds[at[int(row["seed"])]] = float(row["threshold"])
        self.before = {key: value for (key, _, kind, _), value in values.items() if kind == SAME}
        self.after = {edit: value for edit, value in values.items() if edit[2] != SAME}
        if any(np.isnan(value).any() for value in values.values()):
            raise SystemExit("some edits were not scored by every model")
        self.falls = {edit: self.before[edit[0]] - value for edit, value in self.after.items()}     # models x names
        self.columns = {name: i for i, name in enumerate(names)}

    def by_fix(self, kind: str, values: Dict[tuple, np.ndarray]) -> Dict[Tuple[str, str], np.ndarray]:
        """{(PR, fix): the mean over its edits of one kind}."""
        found = defaultdict(list)
        for (key, fix, each, _), value in values.items():
            if each == kind:
                found[(key, fix)].append(value)
        return {fix: np.mean(value, axis=0) for fix, value in found.items()}


def by_pr(values: Dict[Tuple[str, str], np.ndarray], fixes=None) -> Dict[str, np.ndarray]:
    """{PR: the mean over its fixes}, of the given fixes only."""
    found = defaultdict(list)
    for (key, fix), value in values.items():
        if fixes is None or (key, fix) in fixes:
            found[key].append(value)
    return {key: np.mean(value, axis=0) for key, value in sorted(found.items())}


# --------------------------------------------------------------------------- the comparisons
def describe(values: np.ndarray) -> dict:
    low, high = interval(values)
    return {"prs": len(values), "mean": float(values.mean()), "interval": [low, high],
            "median": float(np.median(values)), "prs_falling": float((values > 0).mean())}


def compare(scores: Scores, other: str) -> dict:
    """Real fixes against another kind of edit, on the fixes that have both."""
    real, against = scores.by_fix(REAL, scores.falls), scores.by_fix(other, scores.falls)
    fixes = set(real) & set(against)
    if not fixes:
        return {}
    a = np.array(list(by_pr(real, fixes).values()))[:, :, 0]            # PRs x models, the score's fall
    b = np.array(list(by_pr(against, fixes).values()))[:, :, 0]
    x, y = a.mean(axis=1), b.mean(axis=1)
    low, high = interval(x - y)
    each = (a - b).mean(axis=0)
    return {"prs": len(x), "fixes": len(fixes), "real": float(x.mean()), "other": float(y.mean()),
            "difference": float((x - y).mean()), "interval": [low, high], "p": signed_rank(x, y), "a12": a12(x, y),
            "models_in_favour": int((each > 0).sum()), "models": len(each)}


def falls_more(found: dict) -> bool:
    """Whether real fixes lower the score more than another kind of edit does, by the rule's limits."""
    return bool(found) and found["difference"] > 0 and found["p"] < ALPHA and found["a12"] >= A12_MIN


def cleared(scores: Scores, kind: str) -> dict:
    """Of the PRs a model flags, the share whose flag clears, averaged over the models."""
    shares, flagged = [], []
    for i, limit in enumerate(scores.thresholds):
        after = {edit: np.array([float(value[i, 0] < limit)]) for edit, value in scores.after.items()
                 if scores.before[edit[0]][i, 0] >= limit}
        prs = by_pr(scores.by_fix(kind, after))
        flagged.append(len(prs))
        if prs:
            shares.append(float(np.mean(list(prs.values()))))
    return {"flagged_prs": float(np.mean(flagged)), "cleared": float(np.mean(shares)) if shares else None}


def parts(scores: Scores, kind: str) -> dict:
    """The mean fall of each part of the score before the softmax, and of their sum."""
    prs = np.array(list(by_pr(scores.by_fix(kind, scores.falls)).values())).mean(axis=1)
    found = {}
    for part in PARTS:
        values = prs[:, scores.columns[part]]
        found[part] = {"mean": float(values.mean()), "interval": list(interval(values))}
    total = prs[:, 1:].sum(axis=1)
    found["total"] = {"mean": float(total.mean()), "interval": list(interval(total))}
    return found


def moved(path: str) -> List[dict]:
    """The numbers whose share of the score moves most when a real fix goes in, beside the random edits."""
    with np.load(path) as data:
        values, columns = data["values"].astype(float), [str(name) for name in data["columns"]]
        edits = [tuple(str(name).split("|")) for name in data["cases"]]
    before = {key: value for (key, _, kind, _), value in zip(edits, values) if kind == SAME}
    means = {}
    for kind in (REAL, RANDOM):
        found = defaultdict(list)
        for (key, fix, each, _), value in zip(edits, values):
            if each == kind:
                found[(key, fix)].append(before[key] - value)
        prs = by_pr({fix: np.mean(value, axis=0) for fix, value in found.items()})
        means[kind] = np.mean(list(prs.values()), axis=0)
    order = np.argsort(-np.abs(means[REAL]))[:TOP]
    return [{"number": columns[i], "real": float(means[REAL][i]), "random": float(means[RANDOM][i])} for i in order]


def summarise(folder: str) -> dict:
    """Everything the report says, from the work folder."""
    scores = Scores(os.path.join(folder, "scores.csv"))
    made = json.load(open(os.path.join(folder, "cases", "cases.json"), encoding="utf-8"))
    scored = json.load(open(os.path.join(folder, "scores.json"), encoding="utf-8"))
    kinds = {}
    for kind in KINDS:
        fixes = scores.by_fix(kind, scores.falls)
        if fixes:
            prs = np.array(list(by_pr(fixes).values()))[:, :, 0].mean(axis=1)
            kinds[kind] = {"edits": sum(1 for edit in scores.after if edit[2] == kind), "fixes": len(fixes),
                           **describe(prs), **cleared(scores, kind), "parts": parts(scores, kind)}
    against = {kind: compare(scores, kind) for kind in (RANDOM, ORDINARY, UNDO)}
    falls = kinds[REAL]["interval"][0] > 0
    more = {kind: falls_more(against[kind]) for kind in (RANDOM, ORDINARY)}
    # How far real fixes fall below the nearer of the two kinds of edit: what the weights are chosen by (decision 50).
    advantage = min((against[kind]["difference"] for kind in more if against[kind]), default=None)
    return {"models": len(scores.seeds), "seeds": scores.seeds, "cases": made, "scoring": scored, "kinds": kinds,
            "against": {kind: value for kind, value in against.items() if value},
            "rule": {"alpha": ALPHA, "a12": A12_MIN, "resamples": RESAMPLES, "falls": bool(falls),
                     "falls_more_than_random": more[RANDOM], "falls_more_than_ordinary": more[ORDINARY],
                     "reacts": bool(falls and all(more.values())), "advantage": advantage},
            "moved": moved(os.path.join(folder, "contributions.npz"))}


# --------------------------------------------------------------------------- writing
def number(value: float, digits: int = 4) -> str:
    return f"{value:+.{digits}f}"


def span(pair: Sequence[float], digits: int = 4) -> str:
    return f"{pair[0]:+.{digits}f} to {pair[1]:+.{digits}f}"


def chance(p: float) -> str:
    return "below 0.001" if p < 0.001 else f"{p:.3f}"


def table(head: Sequence[str], rows: Sequence[Sequence[object]]) -> List[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows), ""]


def text(name: str, found: dict) -> str:
    """summary.md."""
    rule, kinds, made, scored = found["rule"], found["kinds"], found["cases"], found["scoring"]
    real = kinds[REAL]
    answer = "The model reacts to real fixes." if rule["reacts"] else "The model does not react to real fixes."

    def more_than(kind: str, words: str) -> List[str]:
        """The rule's row for one kind of edit."""
        item = found["against"].get(kind)
        value = "no fix has one" if item is None else \
            f"{number(item['difference'])} ({span(item['interval'])}), p {chance(item['p'])}, A12 {item['a12']:.2f}"
        return [f"It falls more than for {words}", f"p below {ALPHA}, A12 at least {A12_MIN}", value,
                "yes" if rule[f"falls_more_than_{kind}"] else "no"]
    lines = [f"# Real fixes replayed on {name}", "", "Written by `python -m modelstudy replay`. The rule is in "
             "docs/decisions.md, 45 and 51.", "", f"**{answer}**", "",
             *table(["The rule", "Limit", "Found", "Holds"],
                    [["The score falls when the fix goes in", "95% interval above 0",
                      f"{number(real['mean'])} ({span(real['interval'])})", "yes" if rule["falls"] else "no"],
                     more_than(RANDOM, "a random edit of the same size"),
                     more_than(ORDINARY, "an ordinary later commit of about that size")]),
             f"A fall is the score before the edit minus the score after it, so + means \"less risky now\". The unit "
             f"is the PR, and the score is the mean of {found['models']} models.", "",
             "## Every kind of edit", "",
             *table(["Edit", "PRs", "Fixes", "Mean fall", "95% interval", "PRs whose score falls",
                     "Flags that clear"],
                    [[NAMES[kind], item["prs"], item["fixes"], number(item["mean"]), span(item["interval"]),
                      f"{item['prs_falling']:.0%}", "" if item["cleared"] is None else
                      f"{item['cleared']:.0%} of {item['flagged_prs']:.0f} PRs"] for kind, item in kinds.items()]),
             "## Real fixes against the other edits", "", "On the fixes that have both kinds of edit.", "",
             *table(["Compared with", "PRs", "Real fixes", "The others", "Difference", "95% interval", "p", "A12",
                     "Models that agree"],
                    [[NAMES[kind], item["prs"], number(item["real"]), number(item["other"]),
                      number(item["difference"]), span(item["interval"]), chance(item["p"]), f"{item['a12']:.2f}",
                      f"{item['models_in_favour']} of {item['models']}"] for kind, item in found["against"].items()]),
             "## Which part of the score moves", "",
             "The score before the softmax is a sum, so its fall splits exactly.", "",
             *table(["Part", *(NAMES[kind] for kind in kinds)],
                    [[PART_NAMES[part], *(f"{number(item['parts'][part]['mean'], 3)} "
                                          f"({span(item['parts'][part]['interval'], 3)})" for item in kinds.values())]
                     for part in PARTS if part != "text" or any(item["parts"][part]["mean"] for item in kinds.values())]
                    + [["Sum", *(number(item["parts"]["total"]["mean"], 3) for item in kinds.values())]]),
             f"The {len(found['moved'])} numbers that move the score most when a real fix goes in:", "",
             *table(["Number", "Real fixes", "Random edits"],
                    [[column(item["number"]), number(item["real"], 3), number(item["random"], 3)]
                     for item in found["moved"]]),
             "## What was replayed", "",
             f"{made['fixes']} later fixes change source files of {made['prs_with_a_fix']} of the {made['prs']} buggy "
             f"PRs. {made['status'].get(making.REPLAYED, 0)} could be put on, in {made['replayed_prs']} PRs.", "",
             *table(["Outcome", "Fixes"], [[status, count] for status, count in made["status"].items()]),
             f"Rebuilt without an edit, {scored['prs']} PRs gave back their stored graph. The largest difference was "
             f"{scored['largest_embedding_difference']:.0e} in an embedding and "
             f"{scored['largest_score_difference']:.0e} in a score. {len(scored['prs_left_out'])} PRs did not and are "
             f"left out."]
    if scored["cases_not_rebuilt"]:
        lines += ["", "Edits that could not be rebuilt: "
                  + "; ".join(f"{why} ({count})" for why, count in scored["cases_not_rebuilt"].items()) + "."]
    return "\n".join(lines) + "\n"


def column(name: str) -> str:
    """A number's name for a reader: "the mean of additions over the files"."""
    node_type, feature, pooled = name.split("|")
    where = {"pr": "the PR", "commit": "commits", "file": "files", "method": "methods"}.get(node_type, node_type)
    if not pooled:
        return f"`{feature}` of {where}"
    return f"`{feature}`, {'mean over' if pooled == 'mean' else 'largest among'} the {where}"


def replays(folder: str) -> List[dict]:
    """One row per edit, averaged over the models."""
    scores = Scores(os.path.join(folder, "scores.csv"))
    rows = []
    for _, group in making.read(os.path.join(folder, "cases")):
        for case in group:
            edit = (case["key"], case["fix"], case["kind"], case["n"])
            if edit not in scores.after:
                continue
            fall = scores.falls[edit].mean(axis=0)
            rows.append({**dict(zip(("key", "fix", "kind", "n"), edit)), "lines_added": case["size"][0],
                         "own_lines_removed": case["size"][1], "older_lines_removed": case["size"][2],
                         "score_before": f"{scores.before[edit[0]][:, 0].mean():.6f}",
                         "score_after": f"{scores.after[edit][:, 0].mean():.6f}", "fall": f"{fall[0]:.6f}",
                         **{f"fall_{part}": f"{fall[scores.columns[part]]:.6f}" for part in PARTS},
                         "source": case["source"]})
    return rows


def write(spec: dict, folder: str, out: str) -> dict:
    """summary.json, summary.md, replays.csv and cohort.csv in the results folder."""
    found = summarise(folder)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"experiment": spec["experiment"], "cell": spec["cell"], **found}, f, indent=1)
        f.write("\n")
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(text(f"{spec['cell']} of {spec['experiment']}", found))
    with open(os.path.join(out, "replays.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REPLAY_FIELDS)
        writer.writeheader()
        writer.writerows(replays(folder))
    shutil.copyfile(os.path.join(folder, "cases", "cohort.csv"), os.path.join(out, "cohort.csv"))
    return found

