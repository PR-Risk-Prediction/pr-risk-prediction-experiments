"""Does a model react when a bug is really fixed? The rule, applied to the records of given-edits.

    python report.py <experiment folder or explanations.jsonl files> --out <folder>

A fall is the score before an edit minus the score after it, so a positive one means "less risky now". The unit is the
commit: a random or ordinary edit counts with the mean over the commit's edits of that kind. The model reacts to real
fixes when all three hold, on the commits that it flags:

    1. its score falls when the fix goes in: the 95% interval of the mean fall is above zero
    2. it falls more than for random edits of the same size
    3. it falls more than for ordinary later commits of about that size

2 and 3 each need a paired Wilcoxon p below 0.05 and an A12 of at least 0.56. These are the rule and the limits of the
model study (docs/decisions.md there, 45 and 51), set before any model was asked.

Writes summary.md and summary.json.
"""
import argparse
import json
import math
import random
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from cfstudy.protocol import read_records
from cfstudy.summary import record_files

ALPHA, A12_MIN, RESAMPLES = 0.05, 0.56, 10_000
REAL, RANDOM, ORDINARY, UNDO = "real", "random", "ordinary", "undo"
NAMES = {REAL: "The real fix", RANDOM: "Random edits of the same size",
         ORDINARY: "Ordinary later commits of about that size", UNDO: "The commit's own change undone there"}
# Lines put in minus lines taken out: up to this many, and the group's name.
SIZES = ((-1, "more lines out than in"), (0, "as many in as out"), (5, "1 to 5 more in"), (math.inf, "over 5 more in"))


# --------------------------------------------------------------------------- statistics
def interval(values, reps=RESAMPLES, seed=0):
    """The 95% interval of a mean, over resamples of the commits."""
    rng, n = random.Random(seed), len(values)
    means = sorted(math.fsum(rng.choices(values, k=n)) / n for _ in range(reps))
    return [means[int(0.025 * reps)], means[int(0.975 * reps) - 1]]


def a12(x, y):
    """Vargha and Delaney's A12: how often a value of x is above one of y, a tie counting half."""
    y = sorted(y)
    return sum(bisect_left(y, value) + bisect_right(y, value) for value in x) / (2 * len(x) * len(y))


def signed_rank(differences):
    """The two-sided p-value of the Wilcoxon signed-rank test, by its normal approximation with ties."""
    values = sorted((d for d in differences if d), key=abs)
    n, above, ties, at = len(values), 0.0, 0, 0
    if not n:
        return 1.0
    while at < n:
        end = at
        while end < n and abs(values[end]) == abs(values[at]):
            end += 1
        above += (at + 1 + end) / 2 * sum(v > 0 for v in values[at:end])
        ties += (end - at) ** 3 - (end - at)
        at = end
    spread = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - ties / 48)
    return math.erfc(abs(above - n * (n + 1) / 4) / spread / math.sqrt(2)) if spread else 1.0


# --------------------------------------------------------------------------- the commits
def read(paths):
    """(one dict per commit that the model could be asked about, why others were not)"""
    commits, left_out = [], Counter()
    for path in record_files(paths):
        for record in read_records(str(path)):
            if record.get("error") or record.get("skipped"):
                left_out[record.get("skipped") or "error: " + record["error"]] += 1
                continue
            scores, more = defaultdict(list), defaultdict(list)
            for version in record["versions"]:
                if version["reads"] is not False:
                    scores[version["kind"]].append(version["score"])
                    added, own, older = version["size"]
                    more[version["kind"]].append(added - own - older)
            if REAL not in scores:
                left_out["the model's parser cannot read the fixed file"] += 1
                continue
            before, threshold = record["original_score"], record["threshold"]
            commits.append({"key": record["key"], "project": record["key"].split("@")[0].split("/")[-1],
                            "before": before, "threshold": threshold, "flagged": before >= threshold,
                            "scores": dict(scores), "more": dict(more)})
    return commits, left_out


def falls(commits, kind):
    """{commit: its mean fall over the edits of one kind}"""
    return {c["key"]: c["before"] - fmean(c["scores"][kind]) for c in commits if kind in c["scores"]}


def describe(commits, kind, reps=RESAMPLES):
    found = falls(commits, kind)
    if not found:
        return None
    values = list(found.values())
    cleared = [fmean(s < c["threshold"] for s in c["scores"][kind]) for c in commits
               if c["flagged"] and kind in c["scores"]]
    return {"commits": len(values), "mean": fmean(values), "interval": interval(values, reps), "median": median(values),
            "falling": fmean(v > 0 for v in values), "cleared": fmean(cleared) if cleared else None}


def compare(commits, kind, reps=RESAMPLES):
    """Real fixes against another kind of edit, on the commits that have both."""
    real, other = falls(commits, REAL), falls(commits, kind)
    both = sorted(set(real) & set(other))
    if not both:
        return None
    x, y = [real[k] for k in both], [other[k] for k in both]
    differences = [a - b for a, b in zip(x, y, strict=True)]
    return {"commits": len(both), "real": fmean(x), "other": fmean(y), "difference": fmean(differences),
            "interval": interval(differences, reps), "p": signed_rank(differences), "a12": a12(x, y),
            "real_falls_more": fmean((d > 0) + 0.5 * (d == 0) for d in differences)}


def by_size(commits, kind):
    """{group: (edits, their mean fall)}, by how many more lines an edit puts in than it takes out"""
    groups = {name: [] for _, name in SIZES}
    for c in commits:
        for score, more in zip(c["scores"].get(kind, ()), c["more"].get(kind, ()), strict=True):
            groups[next(name for limit, name in SIZES if more <= limit)].append(c["before"] - score)
    return {name: (len(found), fmean(found) if found else None) for name, found in groups.items()}


def falls_more(found):
    return bool(found) and found["difference"] > 0 and found["p"] < ALPHA and found["a12"] >= A12_MIN


def summarise(commits, left_out):
    flagged = [c for c in commits if c["flagged"]]
    if not flagged:
        raise SystemExit("the model flags none of these commits")
    kinds = {kind: describe(flagged, kind) for kind in NAMES}
    against = {kind: compare(flagged, kind) for kind in (RANDOM, ORDINARY, UNDO)}
    rule = {"falls": kinds[REAL]["interval"][0] > 0, "more_than_random": falls_more(against[RANDOM]),
            "more_than_ordinary": falls_more(against[ORDINARY])}
    projects = {}
    for project in dict.fromkeys(c["project"] for c in commits):
        own = [c for c in flagged if c["project"] == project]
        projects[project] = {"commits": sum(c["project"] == project for c in commits), "flagged": len(own),
                             **({kind: describe(own, kind, 1000) for kind in NAMES} if own else {}),
                             "against": {kind: compare(own, kind, 1000) for kind in (RANDOM, ORDINARY)} if own else {}}
    others = [c for c in commits if not c["flagged"]]
    return {"reacts": all(rule.values()), "rule": rule,
            "limits": {"alpha": ALPHA, "a12": A12_MIN, "resamples": RESAMPLES}, "commits": len(commits),
            "flagged": len(flagged), "left_out": dict(left_out), "kinds": kinds, "against": against,
            "not_flagged": {kind: describe(others, kind, 1000) for kind in NAMES}, "projects": projects,
            "sizes": {kind: by_size(flagged, kind) for kind in NAMES}}


# --------------------------------------------------------------------------- writing
def signed(value, digits=3):
    return f"{value:+.{digits}f}"


def span(pair):
    return f"{signed(pair[0])} to {signed(pair[1])}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows), ""]


def text(name, found):
    kinds, against, rule = found["kinds"], found["against"], found["rule"]

    def more(kind, words, holds):
        item = against[kind]
        return [f"It falls more than for {words}", f"p below {ALPHA}, A12 at least {A12_MIN}",
                "no commit has one" if item is None else
                f"{signed(item['difference'])} ({span(item['interval'])}), p {item['p']:.2g}, A12 {item['a12']:.2f}",
                "yes" if holds else "no"]

    def cell(item, name="mean"):
        return "" if item is None else f"{item[name]:.0%}" if name == "cleared" else signed(item[name])
    answer = "reacts" if found["reacts"] else "does not react"
    return "\n".join([
        f"# Real fixes put into the commits that needed them: {name}", "",
        "Written by `explainers/given-edits/report.py`, which also holds the rule.", "",
        f"**The model {answer} to real fixes.**", "",
        *table(["The rule", "Limit", "Found", "Holds"],
               [["The score falls when the fix goes in", "95% interval above 0",
                 f"{signed(kinds[REAL]['mean'])} ({span(kinds[REAL]['interval'])})", "yes" if rule["falls"] else "no"],
                more(RANDOM, "random edits of the same size", rule["more_than_random"]),
                more(ORDINARY, "ordinary later commits of about that size", rule["more_than_ordinary"])]),
        f"On {found['flagged']:,} flagged commits. A fall is the score before the edit minus the score after it, so + "
        f"means \"less risky now\". The model flags a commit from 0.5 on.", "",
        "## Every kind of edit", "",
        *table(["Edit", "Commits", "Mean fall", "95% interval", "Commits whose score falls", "Flags that go"],
               [[NAMES[kind], f"{item['commits']:,}", signed(item["mean"]), span(item["interval"]),
                 f"{item['falling']:.0%}", f"{item['cleared']:.0%}"] for kind, item in kinds.items() if item]),
        "## By the size of the edit", "",
        "Mean falls by how many more lines an edit puts in than it takes out, and the number of edits.", "",
        *table(["Edit", *(name for _, name in SIZES)],
               [[NAMES[kind], *(f"{signed(mean)} ({n:,})" if n else "" for n, mean in groups.values())]
                for kind, groups in found["sizes"].items()]),
        "## Every project", "",
        *table(["Project", "Flagged commits", "Real fix", "Random edits", "Ordinary commits", "Change undone",
                "Flags that go with the real fix", "with random edits", "with ordinary commits"],
               [[project, item["flagged"], *(cell(item.get(kind)) for kind in NAMES),
                 *(cell(item.get(kind), "cleared") for kind in (REAL, RANDOM, ORDINARY))]
                for project, item in found["projects"].items()]),
        f"The columns from the real fix to the change undone are mean falls. {found['commits'] - found['flagged']:,} "
        f"commits are not flagged and do not count here. Their mean fall with the real fix is "
        f"{cell(found['not_flagged'][REAL]) or 'unknown'}.",
        *(["", "Not asked about: " + "; ".join(f"{why} ({n:,})" for why, n in found["left_out"].items()) + "."]
          if found["left_out"] else []), ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="the model", help="the model's name, for the title")
    args = parser.parse_args(argv)
    found = summarise(*read(args.records))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8", newline="\n")
    (args.out / "summary.md").write_text(text(args.name, found), encoding="utf-8", newline="\n")
    print(text(args.name, found))


if __name__ == "__main__":
    main()
