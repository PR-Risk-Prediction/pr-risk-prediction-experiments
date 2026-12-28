"""Score every run of an experiment the same way, and apply the judging rule (docs/protocol.md).

For each run the decision threshold is chosen on the validation split by the best MCC, as in Stages 1
and 2. Then:

    phase = "selection"   validation numbers only. A candidate is selected when its mean validation ROC-AUC
                          beats every reference by at least rule.min_gain (0.02). Test is not read.
    phase = "test"        the same, plus the test split: every measure, per repository, and paired bootstrap
                          intervals over the test PRs (the same draws for every model and seed)

An experiment with a [split] table holds training PRs only, cut again in time order. Its rule is applied to the held-out
part (the slice's "test"), which chose neither an epoch nor a threshold, and its intervals count the seeds too.

A run folder may hold predictions_code_zeroed.csv: the same model rescored with its code input zeroed. The
score then reports how far the scores moved and how many flags flipped, on the phase's split, because a model
that ignores its code input cannot be explained by code edits (the Stage 3 finding on config E).

Writes runs/<experiment>/scores/summary.json, summary.md and runs.csv. When every run of an experiment of this area
is there, the same files also go to results/<experiment>/, which git keeps, so the scores reach the other machines.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from modelstudy import metrics as M
from modelstudy.config import STUDY, ConfigError, Experiment, Local
from modelstudy.runner import read_csv, runs_dir, write_csv

RESULTS = STUDY / "results"
MEASURES = ("roc_auc", "pr_auc", "mcc", "recall_at_20_effort", "flag_rate", "precision", "recall")


def fmt(value: float, digits: int = 3) -> str:
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def signed(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:+.3f}"


class SplitData:
    """One split of the slice, in a fixed order."""

    def __init__(self, rows: list[dict]):
        self.keys = [r["key"] for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.churn = [float(r["total_churn"]) if r.get("total_churn") not in (None, "") else 0.0 for r in rows]
        self.tiebreak = [(r["repo"], int(r["pr"])) for r in rows]
        self.repos = [r["repo"] for r in rows]

    def subset(self, repo: str) -> list[int]:
        return [i for i, r in enumerate(self.repos) if r == repo]


def load_scores(path: Path, keys: list[str]) -> list[float] | None:
    if not path.is_file():
        return None
    found = {r["key"]: float(r["score"]) for r in read_csv(path)}
    if any(k not in found for k in keys):
        return None
    return [found[k] for k in keys]


def take(values: list, idx: list[int]) -> list:
    return [values[i] for i in idx]


def measures(data: SplitData, scores: list[float], threshold: float, idx: list[int] | None = None) -> dict:
    if idx is None:
        return M.metric_set(data.labels, scores, data.churn, threshold, data.tiebreak)
    return M.metric_set(take(data.labels, idx), take(scores, idx), take(data.churn, idx), threshold,
                        take(data.tiebreak, idx))


def aggregate(per_seed: list[dict]) -> dict:
    return {m: {"mean": M.mean([r[m] for r in per_seed]), "sd": M.sd([r[m] for r in per_seed])}
            for m in per_seed[0] if m != "n"} | {"n": per_seed[0]["n"]}


def code_check(folder: Path, data: SplitData, scores: list[float], threshold: float) -> dict | None:
    zeroed = load_scores(folder / "predictions_code_zeroed.csv", data.keys)
    if zeroed is None:
        return None
    moves = [abs(a - b) for a, b in zip(scores, zeroed, strict=True)]
    flips = sum(1 for a, b in zip(scores, zeroed, strict=True) if (a >= threshold) != (b >= threshold))
    return {"mean_abs_change": M.mean(moves), "max_abs_change": max(moves), "flips": flips, "n": len(scores)}


def judged(summary: dict) -> str:
    """The part of the slice the rule is applied to: validation, or the held-out training PRs of a [split]."""
    return "test" if summary.get("split") else "val"


def change_between(labels: list[int], new: list[list[float]], old: list[list[float]]) -> dict:
    """The change in mean ROC-AUC between two cells, one score list per seed, with a 95% interval that counts both
    kinds of chance: which PRs are scored (DeLong) and the training seeds."""
    aucs = [[M.roc_auc(labels, s) for s in seeds] for seeds in (new, old)]
    noise = M.paired_auc_variance(labels, new, old) + sum(M.sd(a) ** 2 / (len(a) - 1) for a in aucs if len(a) > 1)
    change, reach = M.mean(aucs[0]) - M.mean(aucs[1]), 1.96 * math.sqrt(noise)
    return {"difference": change, "interval": [change - reach, change + reach]}


def publish(experiment: Experiment, root: Path, summary: dict, results: Path = RESULTS) -> Path | None:
    """
    Copy an experiment's scores to results/<experiment>/. A selection-phase experiment also keeps each run's score per
    PR, so a later experiment can import a model instead of training it again. Nothing is copied while a run is missing:
    a part of an experiment must not replace the whole of it.
    """
    if summary["missing_runs"]:
        return None
    out = results / experiment.name
    out.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "summary.md", "runs.csv"):
        shutil.copyfile(root / "scores" / name, out / name)
    if experiment.phase == "selection":
        for cell in (c for c in experiment.cells if not c.is_import):
            for seed in cell.seeds:
                target = out / "predictions" / cell.name / f"seed{seed}.csv"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / cell.name / f"seed{seed}" / "predictions.csv", target)
    return out


def score(experiment: Experiment, local: Local, limit: int | None = None, reps: int | None = None,
          echo=print) -> dict:
    root = runs_dir(experiment, local, limit)
    slice_path = root / "slice.csv"
    if not slice_path.is_file():
        raise ConfigError(f"no slice yet in {root}: run python -m modelstudy train {experiment.path.name} first")
    rows = read_csv(slice_path)
    val = SplitData([r for r in rows if r["split"] == "val"])
    test = SplitData([r for r in rows if r["split"] == "test"])
    held_out = bool(experiment.split)                   # the slice's test part is made of training PRs
    reading_test = experiment.phase == "test" or held_out
    rule = experiment.rule
    metric = rule["metric"]
    reps = reps or int(rule["reps"])

    runs_csv, cells, missing = [], {}, []
    for cell in experiment.cells:
        seeds = {}
        for seed in cell.seeds:
            folder = root / cell.name / f"seed{seed}"
            v = load_scores(folder / "predictions.csv", val.keys)
            t = load_scores(folder / "predictions.csv", test.keys) if reading_test else []
            if v is None or t is None:
                missing.append(f"{cell.name}/seed{seed}")
                continue
            threshold = M.choose_threshold(val.labels, v)
            entry = {"threshold": threshold, "val": measures(val, v, threshold), "val_scores": v}
            check_data, check_scores = (test, t) if reading_test else (val, v)
            entry["code_check"] = code_check(folder, check_data, check_scores, threshold)
            if reading_test:
                entry["test"] = measures(test, t, threshold)
                entry["test_scores"] = t
                entry["test_by_repo"] = {repo: measures(test, t, threshold, test.subset(repo))
                                         for repo in sorted(set(test.repos))}
            seeds[seed] = entry
            for split in ("val", "test") if reading_test else ("val",):
                runs_csv.append({"cell": cell.name, "role": cell.role, "seed": seed,
                                 "split": "held-out" if held_out and split == "test" else split,
                                 "threshold": round(threshold, 6),
                                 **{m: round(entry[split][m], 6) if isinstance(entry[split][m], float) else
                                    entry[split][m] for m in (*MEASURES, "n", "buggy_share")}})
        if seeds:
            cells[cell.name] = {"cell": cell, "seeds": seeds}
    if not cells:
        raise ConfigError(f"no complete runs under {root}")

    summary = {"experiment": experiment.name, "dataset": experiment.dataset.name, "phase": experiment.phase,
               "rule": rule, "slice": json.loads((root / "slice.json").read_text(encoding="utf-8"))
               if (root / "slice.json").is_file() else None, "missing_runs": missing, "cells": {}}
    if held_out:
        summary["split"] = experiment.split
    on = judged(summary)
    for name, c in cells.items():
        seeds = c["seeds"]
        item = {"role": c["cell"].role, "seeds": sorted(seeds), "note": c["cell"].note,
                "thresholds": {s: seeds[s]["threshold"] for s in seeds},
                "val": aggregate([seeds[s]["val"] for s in seeds]),
                "code_check": {s: seeds[s]["code_check"] for s in seeds if seeds[s]["code_check"]}}
        if reading_test:
            item["test"] = aggregate([seeds[s]["test"] for s in seeds])
            item["test_by_repo"] = {repo: aggregate([seeds[s]["test_by_repo"][repo] for s in seeds])
                                    for repo in sorted(set(test.repos))}
        summary["cells"][name] = item

    # ------------------------------------------------------------------ the rule, on validation or the held-out PRs
    references = [n for n, c in cells.items() if c["cell"].role == "reference"]
    candidates = [n for n, c in cells.items() if c["cell"].role == "candidate"]
    decisions = {}
    for name in candidates:
        gains = {ref: summary["cells"][name][on][metric]["mean"] - summary["cells"][ref][on][metric]["mean"]
                 for ref in references}
        passes = bool(references) and all(g >= rule["min_gain"] for g in gains.values())
        decisions[name] = {"gains": gains, "passes": passes}
    passing = [n for n in candidates if decisions[n]["passes"]]
    best = max(passing, key=lambda n: summary["cells"][n][on][metric]["mean"], default=None)
    summary["selection"] = {"metric": metric, "min_gain": rule["min_gain"], "references": references,
                            "decisions": decisions, "selected": best,
                            "missing_references": [c.name for c in experiment.cells
                                                   if c.role == "reference" and c.name not in cells]}

    # ------------------------------------------------------------------ test intervals and expectations
    if held_out:
        scores = {n: [c["seeds"][s]["test_scores"] for s in c["seeds"]] for n, c in cells.items()}
        summary["paired"] = {f"{cand} - {ref}": change_between(test.labels, scores[cand], scores[ref])
                             for cand in candidates for ref in references}
        # One model per cell, the mean of its seeds' scores: what is left of a gap when training is steadier.
        summary["averaged"] = {n: M.roc_auc(test.labels, [M.mean(list(s)) for s in zip(*per_seed, strict=True)])
                               for n, per_seed in scores.items()}
    elif reading_test and metric == "roc_auc":
        draws = M.resample_counts(len(test.keys), reps, int(rule["bootstrap_seed"]))
        aucs = {n: [M.WeightedAuc(test.labels, c["seeds"][s]["test_scores"]) for s in c["seeds"]]
                for n, c in cells.items()}
        summary["intervals"] = {n: M.bootstrap_mean_auc(aucs[n], draws) for n in cells}
        test_auc = {n: summary["cells"][n]["test"]["roc_auc"]["mean"] for n in cells}
        summary["paired"] = {f"{cand} - {ref}": {"difference": test_auc[cand] - test_auc[ref],
                                                 "interval": M.bootstrap_mean_auc(aucs[cand], draws, aucs[ref])}
                             for cand in candidates for ref in references}
        summary["bootstrap"] = {"reps": reps, "seed": int(rule["bootstrap_seed"])}
    if reading_test and experiment.expect:
        tolerance = float(rule.get("tolerance", 0.001))
        summary["expect"] = {}
        for name, expected in experiment.expect.items():
            got = summary["cells"].get(name, {}).get("test", {}).get("roc_auc", {}).get("mean", math.nan)
            summary["expect"][name] = {"expected": expected, "got": got,
                                       "passes": not math.isnan(got) and abs(got - expected) <= tolerance}

    out = root / "scores"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "runs.csv", runs_csv, ["cell", "role", "seed", "split", "threshold", *MEASURES, "n", "buggy_share"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "summary.md").write_text(markdown(experiment, summary), encoding="utf-8")
    echo(markdown(experiment, summary))
    echo(f"written to {out}")
    if limit is None and experiment.path.parent == (STUDY / "experiments").resolve():
        kept = publish(experiment, root, summary)
        echo(f"copied to {kept}, for git" if kept else f"not copied to {RESULTS}: {len(missing)} runs are missing")
    return summary


def cell_value(item: dict, split: str, measure: str, spread: bool = True) -> str:
    value = item[split][measure]
    text = fmt(value["mean"])
    if spread and len(item["seeds"]) > 1:
        text += f" ± {fmt(value['sd'])}"
    return text


def markdown(experiment: Experiment, summary: dict) -> str:
    again, on = summary.get("split"), judged(summary)
    part = "held-out" if again else "validation"
    lines = [f"# {experiment.name}", ""]
    if experiment.description:
        lines += [experiment.description, ""]
    sl = summary.get("slice") or {}
    lines += [f"Dataset {summary['dataset']}, phase {summary['phase']}. Slice: "
              + ", ".join(f"{k} {v}" for k, v in sl.items()) + ".", "",
              "Thresholds are chosen on validation by the best MCC. Values are the mean over seeds, ± the "
              "standard deviation over seeds.", ""]
    if again:
        lines += ["These are the dataset's training PRs only, cut again in time order: the oldest "
                  f"{again['train']:.0%} train, the next {again['val']:.0%} choose the epoch and the threshold, and "
                  "the rest are held out and scored. No validation or test PR of the dataset is read.", ""]
    if summary["missing_runs"]:
        lines += [f"Runs missing or incomplete: {', '.join(summary['missing_runs'])}.", ""]

    sel = summary["selection"]
    lines += ["## The held-out PRs and the rule" if again else "## Validation and the rule", "",
              f"A candidate is selected when its mean {part} {sel['metric']} beats every reference by at "
              f"least {sel['min_gain']}.", ""]
    refs = sel["references"] if sel["decisions"] else []      # gains only matter when there are candidates
    header = (f"| Cell | Role | Seeds | {part.capitalize()} ROC-AUC | {part.capitalize()} PR-AUC |"
              + "".join(f" Gain over {r} |" for r in refs) + " Decision |")
    lines += [header, "|" + "---|" * (5 + len(refs) + 1)]
    for name, item in summary["cells"].items():
        decision = sel["decisions"].get(name)
        gains = "".join(f" {signed(decision['gains'][r])} |" if decision else " |" for r in refs)
        verdict = ("selected" if sel["selected"] == name else "passes" if decision["passes"] else "not selected") \
            if decision else "reference"
        lines.append(f"| {name} | {item['role']} | {len(item['seeds'])} | {cell_value(item, on, 'roc_auc')} | "
                     f"{cell_value(item, on, 'pr_auc')} |{gains} {verdict} |")
    lines += ["", f"Selected: {sel['selected'] or 'none'}."]
    if sel["missing_references"]:
        lines.append(f"References without runs: {', '.join(sel['missing_references'])}. The rule needs them all.")
    lines.append("")

    if again:
        lines += ["### Changes, and what the seeds' average keeps of them", "",
                  "| Comparison | Change in ROC-AUC | 95% interval | Change with the seeds' scores averaged |",
                  "|---|---|---|---|"]
        for label, value in summary["paired"].items():
            (lo, hi), (cand, ref) = value["interval"], label.split(" - ")
            lines.append(f"| {label} | {signed(value['difference'])} | {signed(lo)} to {signed(hi)} | "
                         f"{signed(summary['averaged'][cand] - summary['averaged'][ref])} |")
        lines += ["", "The interval counts which PRs are held out and the training seeds.", ""]

    if summary["phase"] == "test":
        intervals = summary.get("intervals", {})
        lines += ["## Test", "",
                  "| Cell | Seeds | ROC-AUC [95% interval] | PR-AUC | MCC | Recall@20%Effort | Flag rate |",
                  "|---|---|---|---|---|---|---|"]
        for name, item in summary["cells"].items():
            ci = intervals.get(name)
            interval = f" [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else ""
            lines.append(f"| {name} | {len(item['seeds'])} | {cell_value(item, 'test', 'roc_auc')}{interval} | "
                         f"{cell_value(item, 'test', 'pr_auc')} | {cell_value(item, 'test', 'mcc')} | "
                         f"{cell_value(item, 'test', 'recall_at_20_effort')} | "
                         f"{cell_value(item, 'test', 'flag_rate')} |")
        lines.append("")
        repos = sorted({r for item in summary["cells"].values() for r in item.get("test_by_repo", {})})
        if len(repos) > 1:
            lines += ["### Test ROC-AUC by repository", "", "| Cell |" + "".join(f" {r} |" for r in repos),
                      "|---|" + "---|" * len(repos)]
            for name, item in summary["cells"].items():
                by_repo = item["test_by_repo"]
                lines.append(f"| {name} |" + "".join(f" {fmt(by_repo[r]['roc_auc']['mean'])} |" for r in repos))
            lines.append("")
        if summary.get("paired"):
            lines += ["### Paired differences in test ROC-AUC", "", "| Comparison | Difference | 95% interval |",
                      "|---|---|---|"]
            for label, value in summary["paired"].items():
                lo, hi = value["interval"]
                lines.append(f"| {label} | {signed(value['difference'])} | [{signed(lo)}, {signed(hi)}] |")
            lines.append("")
        if summary.get("bootstrap"):
            lines += [f"Intervals: {summary['bootstrap']['reps']} paired bootstrap resamples of the test PRs, "
                      f"seed {summary['bootstrap']['seed']}.", ""]
        if summary.get("expect"):
            lines += ["### Expected test ROC-AUC", "", "| Cell | Expected | Got | Check |", "|---|---|---|---|"]
            for name, value in summary["expect"].items():
                lines.append(f"| {name} | {fmt(value['expected'])} | {fmt(value['got'], 4)} | "
                             f"{'pass' if value['passes'] else 'FAIL'} |")
            lines.append("")

    checks = {n: item["code_check"] for n, item in summary["cells"].items() if item["code_check"]}
    if checks:
        split = "test" if summary["phase"] == "test" else part
        lines += [f"## Code-input check ({split})", "",
                  "The model rescored with its code input zeroed. Few flips mean the model barely reads code.", "",
                  "| Cell | Seed | Mean change | Largest change | Flags flipped |", "|---|---|---|---|---|"]
        for name, per_seed in checks.items():
            for seed, c in per_seed.items():
                lines.append(f"| {name} | {seed} | {fmt(c['mean_abs_change'], 5)} | {fmt(c['max_abs_change'], 5)} | "
                             f"{c['flips']} of {c['n']} |")
        lines.append("")
    return "\n".join(lines) + "\n"
