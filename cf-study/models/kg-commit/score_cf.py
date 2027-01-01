"""Score the runs on KG-Commit: how often a flag goes, what the changes touch, whether they point at the real fix, and
which inputs a flag comes from.

    python -m cfstudy exec models/kg-commit -- python score_cf.py links         asks the adapter about the changed links
    python -m cfstudy exec models/kg-commit -- python score_cf.py tokens        the same for the token edits
    python -m cfstudy exec models/kg-commit -- python score_cf.py tables        counts both, from files only
    python -m cfstudy exec models/kg-commit -- python score_cf.py attribution   LIME and KernelSHAP, from files only

links reads the records of experiments/kg-commit-ofs-obs.toml and writes one line per removed flag to
runs/scores/kg-commit-cf/links.jsonl: what kind of link each change touches, the lines behind the links that a change of
code can make, the lines of code the commit added and the lines its real fix changes (datasets/apachejit-fixes). tokens
reads experiments/kg-commit-mlm.toml and writes tokens.jsonl beside it. tables writes results/cf/summary.json and
summary.md.

attribution reads the records of experiments/kg-commit-attribution.toml and writes results/attribution/summary.json and
summary.md.
"""
import argparse
import json
import lzma
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))

from cfstudy.protocol import read_records  # noqa: E402

RECORDS = STUDY / "runs" / "experiments"
WORK = STUDY / "runs" / "scores" / "kg-commit-cf"
# What a changed link stands for, and whether a change of code can make it.
TOUCHED = {"kind dropped": ("A kind of code change, taken away", True),
           "kind added": ("A kind of code change, added", True),
           "code word": ("A word that only the code says", True),
           "message word": ("A word of the commit message", False),
           "file": ("A file", False), "author": ("The author", False)}
# At most this many changes count as small enough to read, the limit of Cito et al. (ICSE SEIP 2022)
SMALL = 5
# The inputs that LIME and KernelSHAP weigh, and the kind each counts as. The words of the links come from the code and
# from the message. They count as code, because 82% of them stand in the code only (220 commits drawn at random).
INPUTS = {"commit,makes,change": ("Kinds of code change, such as an added if", "Code"),
          "commit.code_text": ("Words of the changed code, as text", "Code"),
          "commit,mentions,word": ("Words, as links to earlier commits", "Code"),
          "commit.history": ("Past bugs and changes of the files", "Files and their history"),
          "commit,touches,file": ("Files, as links to earlier commits", "Files and their history"),
          "commit,made_by,author": ("Author", "Author"), "commit.message": ("Commit message", "Commit message"),
          "commit.time": ("Hour and weekday", "Time")}


def records(folder):
    """{run: its records by key}"""
    return {path.parent.name: {r["key"]: r for r in read_records(str(path))}
            for path in sorted(Path(folder).glob("*/explanations.jsonl"))}


# --------------------------------------------------------------------------- links: needs the model
def fix_lines(data):
    """{key: {path: the lines of the commit's final file that the real fix changes, or the line it writes after}}"""
    found = {}
    for path in sorted((data / "edits").glob("*.jsonl.xz")):
        with lzma.open(path, "rt", encoding="utf-8") as f:
            for row in map(json.loads, f):
                real = next(v for v in row["versions"] if v["kind"] == "real")
                found[row["key"]] = {p: sorted({line for start, end, _ in changes for line in
                                                (range(start + 1, end + 1) if end > start else (max(start, 1),))})
                                     for p, changes in real["files"].items()}
    return found


def touched(edit, words, code_words):
    """Which of TOUCHED an edit is. words: the names behind the links to words, in order."""
    relation = edit["relation"][1]
    if relation == "makes":
        return "kind added" if edit["op"] == "add_edge" else "kind dropped"
    if relation == "mentions":
        return "code word" if words[int(edit["index"])] in code_words else "message word"
    return {"touches": "file", "made_by": "author"}[relation]


def name_of(edit, nodes):
    """The kind of change or the word behind a changed link."""
    return str(edit["endpoints"][1]) if edit["op"] == "add_edge" else nodes[edit["relation"][2]][int(edit["index"])]


def is_code(text):
    """Not an empty line, a lone bracket or a comment."""
    text = text.strip()
    return any(c.isalnum() for c in text) and not text.startswith(("//", "/*", "*"))


def code_lines(diff, context=False):
    """The lines of code that a diff adds, by their number in the new file. With context, also the lines around them."""
    from api import diff_lines
    kinds = ("added", "context") if context else ("added",)
    return [number for kind, number, text in diff_lines(diff, lambda kind, new, old, text: (kind, new, text))
            if kind in kinds and is_code(text)]


def row_of(run, key, kinds, names, places, added, fix):
    """One removed flag: the links it changes, and the lines behind those that a change of code can make."""
    lines = defaultdict(set)
    for place in places:
        if place["start_line"] is not None and place["side"] == "after":
            lines[place["file"]] |= set(range(place["start_line"], place["end_line"] + 1))
    return {"run": run, "key": key, "touched": Counter(kinds), "names": names, "added": added, "fix": fix,
            "lines": {path: sorted(found) for path, found in lines.items()}}


def ask(args):
    import api
    runs, fixes = records(args.records / "kg-commit-ofs-obs"), fix_lines(args.fixes)
    adapter = api.load(args.work, None, {"edit": "all"})
    removed = sorted((key, run) for run, found in runs.items() for key, r in found.items() if r.get("found"))
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "links.part", "w", encoding="utf-8", newline="\n") as out:
        now = None
        for n, (key, run) in enumerate(removed):                            # by project, as the adapter likes it
            edits = runs[run][key]["edits"]
            if key != now:
                adapter.edit = "code"
                code_words = set(adapter.instance(key, "graph", detail="full")["node_ids"]["word"])
                adapter.edit = "all"
                nodes = adapter.instance(key, "graph", detail="full")["node_ids"]
                files = adapter.instance(key, "code")["files"]
                now, added = key, {f["path"]: code_lines(f["diff"]) for f in files}
            kinds = [touched(e, nodes["word"], code_words) for e in edits]
            names = [[kind, name_of(e, nodes)] for e, kind in zip(edits, kinds, strict=True) if TOUCHED[kind][1]]
            places = adapter.locate(key, "graph", [e for e, k in zip(edits, kinds, strict=True) if TOUCHED[k][1]])
            out.write(json.dumps(row_of(run, key, kinds, names, places, added, fixes[key])) + "\n")
            if (n + 1) % 250 == 0:
                print(f"{n + 1} of {len(removed)}", flush=True)
    (args.out / "links.part").replace(args.out / "links.jsonl")
    adapter.close()
    print(f"{len(removed)} removed flags, {len({k for k, _ in removed})} commits")


# --------------------------------------------------------------------------- tokens: needs the model
def smallest_flips(record):
    """{"paper": ..., "parses": ...}, each (size, score, edits). The paper's method takes any edit that removes the
    flag. Ours refuses those whose code does not parse, and keeps the smallest of them beside its own."""
    ours = (record["size"], record["final_score"], record["edits"]) if record.get("found") else None
    broken = ((record["refused_size"], record["refused_score"], record["refused_edits"])
              if record.get("refused_edits") else None)
    flips = {"parses": ours, "paper": min(filter(None, (ours, broken)), key=lambda flip: flip[:2], default=None)}
    return {kind: flip for kind, flip in flips.items() if flip}


def ask_tokens(args):
    import api
    from content import numbered
    found = {key: r for run in records(args.records / "kg-commit-mlm").values() for key, r in run.items()}
    fixes, adapter = fix_lines(args.fixes), api.load(args.work, None, {"edit": "all"})
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "tokens.part", "w", encoding="utf-8", newline="\n") as out:
        for key, record in sorted(found.items()):
            flips = smallest_flips(record)
            files = adapter.instance(key, "code")["files"] if flips else ()
            for kind, (size, score, edits) in flips.items():
                lines = defaultdict(set)
                for edit in edits:
                    lines[files[edit["file"]]["path"]].add(edit["line"])
                written = {(f["path"], n) for f in files for side, n, _ in numbered(f["diff"]) if side == "after"}
                out.write(json.dumps({"kind": kind, "key": key, "size": size, "drop": record["original_score"] - score,
                                      "edits": edits, "lines": {path: sorted(n) for path, n in lines.items()},
                                      "its own line": bool(written & pairs(lines)),
                                      "lines to choose from": {f["path"]: code_lines(f["diff"], True) for f in files},
                                      "fix": fixes[key]}) + "\n")
    (args.out / "tokens.part").replace(args.out / "tokens.jsonl")
    adapter.close()
    print(f"{len(found)} commits")


# --------------------------------------------------------------------------- tables: from files
def wilson(k, n, z=1.959964):
    p, d = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(p + z * z / (2 * n) - half) / d, (p + z * z / (2 * n) + half) / d]


def pairs(files):
    return {(path, line) for path, lines in files.items() for line in lines}


def by_chance(added, fixed, drawn):
    """How likely this many lines, drawn from the added ones, would include one of the fixed ones."""
    return 1 - math.comb(added - fixed, drawn) / math.comb(added, drawn)


def real_fix(flips, pool="added", draws=2000):
    """Do the changed lines include one that the real fix changes, more often than random lines would?

    Both come from the same pool of lines of code. For a link these are the lines that the commit added: the model
    compares a file with its last labelled version, so a link can also stand for lines that another commit wrote. The
    token edits may change every line of the diff, also the unchanged ones around a change.
    """
    rows = defaultdict(list)
    for row in flips:
        added = pairs(row[pool])
        pointed, fixed = added & pairs(row["lines"]), added & pairs(row["fix"])
        if pointed:
            rows[row["key"]].append({
                "file": bool({path for path, _ in pointed} & set(row["fix"])), "line": bool(pointed & fixed),
                "chance": by_chance(len(added), len(fixed), len(pointed)), "lines": len(pointed), "added": len(added),
                "of the lines": len(pointed & fixed) / len(pointed), "of the added": len(fixed) / len(added)})
    flat = [r for found in rows.values() for r in found]
    if not flat:
        return {"point at a line": 0}
    # The runs of one commit are alike, so the range comes from drawing commits, not removed flags
    gains = [(sum(r["line"] - r["chance"] for r in found), len(found)) for _, found in sorted(rows.items())]
    rng, drawn = random.Random(0), []
    for _ in range(draws):
        some = rng.choices(gains, k=len(gains))
        drawn.append(sum(g for g, _ in some) / sum(n for _, n in some))
    drawn.sort()
    return {"point at a line": len(flat), "in a file of the fix": sum(r["file"] for r in flat),
            "on a line of the fix": sum(r["line"] for r in flat),
            "by chance": statistics.fmean(r["chance"] for r in flat),
            "better than chance": [sum(g for g, _ in gains) / len(flat), drawn[int(0.025 * draws)],
                                   drawn[int(0.975 * draws) - 1]],
            "lines pointed at": statistics.median(r["lines"] for r in flat),
            "lines added": statistics.median(r["added"] for r in flat),
            "share of the added lines": statistics.median(r["lines"] / r["added"] for r in flat),
            "lines of the fix, of those pointed at": statistics.fmean(r["of the lines"] for r in flat),
            "lines of the fix, of all added": statistics.fmean(r["of the added"] for r in flat)}


def run_table(found):
    """One run: its flagged commits, the removed flags and the costs."""
    flagged = [r for r in found.values() if not r.get("skipped")]
    if any(r.get("error") for r in flagged):
        raise SystemExit("some records are errors. Look at them first")
    gone = [r for r in flagged if r.get("found")]
    return {"commits": len(flagged), "removed": len(gone), "interval": wilson(len(gone), len(flagged)),
            "edits": statistics.median(len(r["edits"]) for r in gone),
            "score drop": statistics.median(r["original_score"] - r["final_score"] for r in gone),
            "seconds": statistics.median(r["seconds"] for r in flagged),
            "scored": statistics.median(r["scored"] for r in flagged)}


def project_of(key):
    return key.split("/")[-1].split("@")[0]


def tables(runs, links):
    flagged = {key for found in runs.values() for key, r in found.items() if not r.get("skipped")}
    gone = {run: {key for key, r in found.items() if r.get("found")} for run, found in runs.items()}
    times = Counter(key for keys in gone.values() for key in keys)
    original = {key: r["original_score"] for found in runs.values() for key, r in found.items() if key in flagged}
    projects, gone_there = Counter(map(project_of, flagged)), Counter()
    for key, n in times.items():
        gone_there[project_of(key)] += n
    result = {"runs": {run: run_table(found) for run, found in runs.items()},
              "commits": len(flagged), "in at least one run": len(times),
              "in every run": sum(n == len(runs) for n in times.values()),
              "projects": {p: {"flagged": n, "removed per run": gone_there[p] / len(runs)}
                           for p, n in projects.most_common()}}

    # What the changes touch, over all runs
    total, with_it = Counter(), Counter()
    for row in links:
        total.update(row["touched"])
        with_it.update(set(row["touched"]))
    only_code = [row for row in links if all(TOUCHED[k][1] for k in row["touched"])]
    result["touched"] = {"removed flags": len(links), "only code": len(only_code),
                         **{k: {"flags": with_it[k], "links": total[k]} for k in TOUCHED}}

    result["real fix"] = real_fix(links)

    # Which flags go, and whether the runs agree on the links
    scores = {name: [original[k] for k in flagged if (k in times) == there] for name, there in
              (("removed in some run", True), ("never removed", False))}
    edits = {run: {key: {json.dumps(e, sort_keys=True) for e in found[key]["edits"]} for key in gone[run]}
             for run, found in runs.items()}
    shared = [len(edits[a][key] & edits[b][key]) / len(edits[a][key] | edits[b][key])
              for a, b in combinations(sorted(runs), 2) for key in gone[a] & gone[b]]
    after = [found[key]["final_score"] for run, found in runs.items() for key in gone[run]]
    result["agreement"] = {"median original score": {k: statistics.median(v) for k, v in scores.items() if v},
                           "median score after": statistics.median(after),
                           "links shared by two runs": statistics.fmean(shared) if shared else None}
    return result


def token_table(found, rows):
    """The token edits, as in the paper (any edit that removes the flag) and only if the code still parses."""
    if any(r.get("error") for r in found.values()):
        raise SystemExit("some records are errors. Look at them first")
    tried = Counter(map(project_of, found))
    result = {"commits": len(found), "seconds": statistics.median(r["seconds"] for r in found.values()),
              "scored": statistics.median(r["scored"] for r in found.values()),
              "projects": {p: {"tried": n} for p, n in tried.most_common()}}
    for kind in ("paper", "parses"):
        mine = [row for row in rows if row["kind"] == kind]
        gone = Counter(project_of(row["key"]) for row in mine)
        for p in tried:
            result["projects"][p][kind] = gone[p]
        result[kind] = {"removed": len(mine), "interval": wilson(len(mine), len(found)),
                        "change a line of the commit": sum(row["its own line"] for row in mine),
                        "real fix": real_fix(mine, "lines to choose from")}
        if mine:
            result[kind] |= {"edits": statistics.median(row["size"] for row in mine),
                             "score drop": statistics.median(row["drop"] for row in mine)}
    return result


def useful(links, tokens, tried):
    """Of 100 flagged commits, how many still have an explanation after each check that a developer would make. The
    random lines are as many as the explanation has, from the same commits. tried: the flagged commits of each method,
    over all its runs."""
    code_only = [row for row in links if all(TOUCHED[k][1] for k in row["touched"])]
    small = [row for row in code_only if sum(row["touched"].values()) <= SMALL]
    parsing = [row for row in tokens if row["kind"] == "parses"]
    small_tokens = [row for row in parsing if row["size"] <= SMALL]
    steps = {"OFS and OBS": ([links, code_only, None, small], real_fix(small), tried["links"]),
             "token edits": ([[r for r in tokens if r["kind"] == "paper"]] * 2 + [parsing, small_tokens],
                             real_fix(small_tokens, "lines to choose from"), tried["tokens"])}
    found = {}
    for method, (kept, fix, n) in steps.items():
        left = [None if rows is None else 100 * len(rows) / n for rows in kept]
        found[method] = dict(zip(("the flag goes", "only the code changes", "the code still parses",
                                  f"at most {SMALL} changes"), left, strict=True))
        found[method]["on a line of the real fix"] = 100 * fix.get("on a line of the fix", 0) / n
        found[method]["as many random lines"] = 100 * fix.get("by chance", 0) * fix["point at a line"] / n
    return found


def useful_markdown(t):
    methods = list(t)
    lines = ["# Of 100 flagged commits, how many get an explanation that a developer could use?", "",
             "Each line keeps only what passed the lines above. The last one is a comparison.", "",
             "| Check | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for check in t[methods[0]]:
        cells = ["cannot be checked" if t[m][check] is None else f"{t[m][check]:.1f}" for m in methods]
        lines.append(f"| {check} | " + " | ".join(cells) + " |")
    return "\n".join([*lines, ""])


def percent(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else ""


def markdown(t):
    runs = list(t["runs"].values())
    mean = statistics.fmean(r["removed"] for r in runs)
    lines = ["# OFS and OBS on KG-Commit", "",
             f"{t['commits']:,} flagged commits with a known fix, {len(runs)} runs that differ in the seed only.", "",
             "| Run | Flags removed | Share | 95% range | Links changed (median) | Seconds | Graphs scored |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {name} | {r['removed']} | {percent(r['removed'], r['commits'])} | {100 * r['interval'][0]:.1f} to "
              f"{100 * r['interval'][1]:.1f}% | {r['edits']:g} | {r['seconds']:.1f} | {r['scored']:g} |"
              for name, r in t["runs"].items()]
    lines += [f"| {name} | {n:g} | {percent(n, t['commits'])} | | | | |" for name, n in
              (("mean", mean), *((k, t[k]) for k in ("in at least one run", "in every run")))]
    lines += ["", "| Project | Flagged | Removed per run | Share |", "|---|---|---|---|"]
    lines += [f"| {p} | {r['flagged']} | {r['removed per run']:.1f} | {percent(r['removed per run'], r['flagged'])} |"
              for p, r in t["projects"].items()]
    flags = t["touched"]["removed flags"]
    lines += ["", f"What the changes touch, in the {flags:,} removed flags of all runs:", "",
              "| Link | Can a code edit do it? | Removed flags that change it | Share | Links |",
              "|---|---|---|---|---|"]
    lines += [f"| {name} | {'yes' if code else 'no'} | {t['touched'][k]['flags']:,} | "
              f"{percent(t['touched'][k]['flags'], flags)} | {t['touched'][k]['links']:,} |"
              for k, (name, code) in TOUCHED.items()]
    lines += [f"| Only links that a code edit can change | yes | {t['touched']['only code']:,} | "
              f"{percent(t['touched']['only code'], flags)} | |"]
    f = t["real fix"]
    n = f["point at a line"]
    if n:
        gain, low, high = (100 * x for x in f["better than chance"])
        lines += ["", f"In {n:,} of them a changed link stands for lines of code that the commit added, and for half "
                  f"of these that is at least {100 * f['share of the added lines']:.0f}% of the code it added. "
                  f"{percent(f['in a file of the fix'], n)} point at a file that the real fix changes and "
                  f"{percent(f['on a line of the fix'], n)} at a line that it changes. As many lines of code, drawn at "
                  f"random from those it added, would do so in {100 * f['by chance']:.1f}%. The difference is "
                  f"{gain:+.1f} points (95% range {low:+.1f} to {high:+.1f}, from drawing commits). Of the lines "
                  f"pointed at, {100 * f['lines of the fix, of those pointed at']:.1f}% are lines of the fix; of all "
                  f"the code it added, {100 * f['lines of the fix, of all added']:.1f}%."]
    a = t["agreement"]
    before = ", ".join(f"{100 * v:.0f}% for flags {k}" for k, v in a["median original score"].items())
    lines += ["", f"Median score before: {before}. After a removal: {100 * a['median score after']:.1f}%. Two runs "
              f"that remove the same flag share "
              f"{100 * (a['links shared by two runs'] or 0):.0f}% of their changed links.", ""]
    return "\n".join(lines)


def token_markdown(t):
    lines = ["# Token edits on KG-Commit", "",
             f"{t['commits']} of these commits, drawn at random, up to 50 per project.", "",
             "| | As in the paper | Only if the code still parses |", "|---|---|---|"]
    kinds = [t["paper"], t["parses"]]
    fixes = [k["real fix"] for k in kinds]
    cells = {"Flags removed": [f"{k['removed']} ({percent(k['removed'], t['commits'])}, 95% range "
                               f"{100 * k['interval'][0]:.1f} to {100 * k['interval'][1]:.1f}%)" for k in kinds],
             "Tokens changed (median)": [f"{k.get('edits', 0):g}" for k in kinds],
             "Score drop (median)": [f"{k.get('score drop', 0):.3f}" for k in kinds],
             "In a file that the real fix changes": [percent(f.get("in a file of the fix", 0), f["point at a line"])
                                                     for f in fixes],
             "On a line that the real fix changes": [percent(f.get("on a line of the fix", 0), f["point at a line"])
                                                     for f in fixes],
             "As many random lines of code from the diff": [f"{100 * f.get('by chance', 0):.1f}%" for f in fixes],
             "Change a line that the commit wrote": [percent(k["change a line of the commit"], k["removed"])
                                                     for k in kinds]}
    lines += [f"| {name} | {a} | {b} |" for name, (a, b) in cells.items()]
    lines += ["", "| Project | Tried | As in the paper | Code still parses |", "|---|---|---|---|"]
    lines += [f"| {p} | {r['tried']} | {r['paper']} | {r['parses']} |" for p, r in t["projects"].items()]
    lines += ["", f"Median per commit: {t['seconds']:.0f} seconds and {t['scored']:,.0f} scored edits.", ""]
    return "\n".join(lines)


def count(args):
    runs = records(args.records / "kg-commit-ofs-obs")
    links = [json.loads(line) for line in (args.out / "links.jsonl").read_text(encoding="utf-8").splitlines()]
    removed = sum(bool(r.get("found")) for found in runs.values() for r in found.values())
    if removed != len(links):
        raise SystemExit(f"the records have {removed} removed flags and links.jsonl {len(links)}. Run links again")
    found = tables(runs, links)
    text = markdown(found)
    if (args.out / "tokens.jsonl").exists():
        tokens = {key: r for run in records(args.records / "kg-commit-mlm").values() for key, r in run.items()}
        rows = [json.loads(line) for line in (args.out / "tokens.jsonl").read_text(encoding="utf-8").splitlines()]
        found["token edits"] = token_table(tokens, rows)
        found["of 100 flagged commits"] = useful(links, rows, {"links": found["commits"] * len(runs),
                                                               "tokens": len(tokens)})
        text += "\n" + token_markdown(found["token edits"]) + "\n" + useful_markdown(found["of 100 flagged commits"])
    write(args.results, found, text)


# --------------------------------------------------------------------------- attribution: from files
def weigh(found):
    """One method: each input's share of what raises the score (the mean over commits, as in cfstudy/score.py), and how
    often it is the input that raises the score most."""
    flagged = {key: r for key, r in found.items() if not r.get("skipped")}
    if any(r.get("error") for r in flagged.values()):
        raise SystemExit("some records are errors. Look at them first")
    shares, top = {name: [] for name in INPUTS}, {}
    for key, r in flagged.items():
        raising = {name: value for name, value in r["attributions"].items() if value > 0}
        top[key] = max(raising, key=raising.get, default=None)
        for name in INPUTS:
            shares[name].append(raising.get(name, 0) / sum(raising.values()) if raising else 0.0)
    often = Counter(top.values())
    kinds = defaultdict(lambda: {"share": 0.0, "top": 0.0})
    inputs = {name: {"share": statistics.fmean(shares[name]), "top": often[name] / len(flagged)} for name in INPUTS}
    for name, numbers in inputs.items():
        for what, value in numbers.items():
            kinds[INPUTS[name][1]][what] += value
    fits = [r["fit_score"] for r in flagged.values() if "fit_score" in r]
    return {"commits": len(flagged), "inputs": inputs, "kinds": dict(kinds),
            "score without any input": statistics.median(r["base_value"] for r in flagged.values()),
            "score": statistics.median(r["full_value"] for r in flagged.values()),
            "fit of LIME": statistics.median(fits) if fits else None}, top


def weights_markdown(t):
    names = list(t["methods"])
    one = t["methods"][names[0]]
    lines = ["# LIME and KernelSHAP on KG-Commit", "",
             f"{one['commits']:,} flagged commits. A share is the part of everything that raises the score, as the "
             "mean over the commits. Top: how often this input raises the score most.", ""]
    for what, rows in (("Input", {INPUTS[k][0]: k for k in INPUTS}), ("Kind", {k: k for k in one["kinds"]})):
        part = "inputs" if what == "Input" else "kinds"
        lines += [f"| {what} | " + " | ".join(f"{n}: share | {n}: top" for n in names) + " |", "|---" * 5 + "|"]
        for shown, k in rows.items():
            cells = [f"{100 * t['methods'][n][part][k][column]:.1f}%" for n in names for column in ("share", "top")]
            lines.append(f"| {shown} | " + " | ".join(cells) + " |")
        lines.append("")
    before, hidden = (100 * one[k] for k in ("score", "score without any input"))
    lines += [f"Median score: {before:.0f}%, and {hidden:.0f}% with every input hidden. The two methods name the same "
              f"top input in {100 * t['same top input']:.0f}% of the commits. KernelSHAP is exact here, because it "
              "scored all combinations of the eight inputs. LIME's straight line fits with a median R2 of "
              f"{t['methods']['LIME']['fit of LIME']:.2f}.", ""]
    return "\n".join(lines)


def attribution(args):
    runs = records(args.records / "kg-commit-attribution")
    found = {shown: weigh(runs[name]) for name, shown in (("lime", "LIME"), ("kernel-shap", "KernelSHAP"))}
    tops = [top for _, top in found.values()]
    t = {"methods": {shown: numbers for shown, (numbers, _) in found.items()},
         "same top input": statistics.fmean(tops[0][key] == tops[1][key] for key in tops[0])}
    write(args.results, t, weights_markdown(t))


def write(folder, numbers, text):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(numbers, indent=1) + "\n", encoding="utf-8", newline="\n")
    (folder / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = {"links": (ask, "cf"), "tokens": (ask_tokens, "cf"), "tables": (count, "cf"),
             "attribution": (attribution, "attribution")}
    parser.add_argument("step", choices=steps)
    parser.add_argument("--records", type=Path, default=RECORDS, help="the folder that holds the experiments' records")
    parser.add_argument("--work", type=Path, help="links, tokens: the work folder of train.py with its scored projects")
    parser.add_argument("--fixes", type=Path, default=STUDY / "data" / "apachejit-fixes")
    parser.add_argument("--out", type=Path, default=WORK)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    step, folder = steps[args.step]
    if args.step in ("links", "tokens") and not args.work:
        parser.error(f"{args.step} needs --work")
    args.results = args.results or HERE / "results" / folder
    step(args)
