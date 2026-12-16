"""Phase F: every method's explanations scored the same way (methods report, sections 7 and 8).

    python -m cfstudy windows scoring/<name>.toml    once: the code each flagged PR shows the model
    python -m cfstudy score scoring/<name>.toml      every table, from files only

A scoring file names the methods' record folders, the dataset whose labels tell true defects from false
alarms, the answer key (what later bug fixes changed in each PR, from Stage 2's S10) and a category for
every input and relation an explanation can change. score writes, by default to runs/scores/<name>/:

    per_pr/<method>.csv   one row per flagged PR, every method in the same columns
    per_pr.csv            one row per flagged PR, one column per method
    summary.csv           validity, size, score drop and cost (Phase F step 1)
    by_label.csv          validity and size for true defects and false alarms (step 5)
    actionability.csv     which kinds of input the explanations change (step 4)
    inputs.csv            the same per input and relation, with each attribution method's share of it
    fix_proximity.csv     whether they point at the files and lines a later fix changed (step 3)
    windows.csv           how much of the fixed code the model reads at all (step 3)
    paired.csv            each two methods on the same PRs, with bootstrap intervals (step 5)
    categories.csv        the category of every input and relation
    examples.md           a few PRs as every method explains them

Minimality, necessity and sufficiency for every method, and stability need the model again (step 2).
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

from cfstudy.config import STUDY, ConfigError, Local, expand_paths, get_component, read_toml
from cfstudy.protocol import read_records

CATEGORIES = {
    "code": "Code itself",
    "change": "Change size and shape",
    "author": "Author",
    "text": "PR text",
    "process": "Other process",
    "structure": "Links",
}
# The non-code inputs the supervisors ask about: who wrote the PR, how it is described, how it was put together.
PROCESS = ("author", "text", "process")
AUTHOR_LINK = "author,created,pr"
GRAPH_OPS = ("drop_edge", "add_edge")
LABELS = {1: "true defects", 0: "false alarms"}
BOOTSTRAP = 2000
LINK_WORDS = {
    "author,created,pr": "author-PR link",
    "author,authored,commit": "author-commit link",
    "commit,belongs_to,pr": "commit-PR link",
    "file,modified_by,commit": "file-commit link",
    "file,relates_to,file": "file-file link",
    "pr,similar_to,pr": "similar-PR link",
}


# --------------------------------------------------------------------------- the scoring file
@dataclass
class Method:
    name: str
    records: Path
    unit: str = ""              # what a size counts; sizes are compared only between methods with the same unit
    note: str = ""

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")


@dataclass
class Spec:
    name: str
    path: Path
    dataset: str
    exclude: set[str]
    methods: list[Method]
    categories: dict[str, str]
    answer_key: dict[str, Path]
    windows: Path | None
    model: dict
    study: Path = STUDY
    edit_inputs: dict = field(default_factory=dict)     # a raw edit (code-token) and the one input it reaches
    descriptions: dict = field(default_factory=dict)    # each input in plain words, for the per-input table


def load_spec(path: Path, local: Local | None = None, study: Path | None = None) -> Spec:
    """A scoring file. Paths are relative to cf-study/, or use a {name} from local.toml [paths]."""
    study = study or STUDY
    data = read_toml(path)

    def where(value: str) -> Path:
        return (study / expand_paths(value, local)).resolve()

    problems = []
    methods = []
    for table in data.get("methods", []):
        found = where(table["records"])
        records = found if found.is_file() else found / "explanations.jsonl"
        if not records.is_file():
            problems.append(f"{table['name']}: no records at {records}")
        methods.append(Method(table["name"], records, table.get("unit", ""), table.get("note", "")))
    if not methods:
        problems.append("no [[methods]]")
    if len({m.name for m in methods}) != len(methods) or len({m.slug for m in methods}) != len(methods):
        problems.append("two methods have the same name")
    categories = dict(data.get("categories", {}))
    unknown = sorted({c for c in categories.values() if c not in CATEGORIES})
    if unknown:
        problems.append(f"categories must be one of {list(CATEGORIES)}, not {unknown}")
    if "dataset" not in data:
        problems.append("no dataset")
    edit_inputs = dict(data.get("edit_inputs", {}))
    strays = sorted(v for v in edit_inputs.values() if v not in categories)
    if strays:
        problems.append(f"edit_inputs names inputs that have no category: {strays}")
    if problems:
        raise ConfigError(f"{path.name}: " + "; ".join(problems))
    model = dict(data.get("model", {}))
    if model.get("run"):
        model["run"] = where(model["run"])
    return Spec(name=data.get("name", path.stem), path=path, dataset=data["dataset"],
                exclude=set(data.get("exclude", [])), methods=methods, categories=categories,
                answer_key={k: where(v) for k, v in data.get("answer_key", {}).items()},
                windows=where(data["windows"]) if data.get("windows") else None, model=model, study=study,
                edit_inputs=edit_inputs, descriptions=dict(data.get("describe", {})))


# --------------------------------------------------------------------------- inputs
def load_instances(dataset: str, study: Path | None = None) -> dict[str, dict]:
    """The dataset's instances by key: pr number, label and split."""
    study = study or STUDY
    component = get_component(dataset, "dataset", study)
    path = (study / component.section["instances"]).resolve()
    if not path.is_file():
        raise ConfigError(f"{path} does not exist. Prepare {component.ref} first.")
    return {row["key"]: row for row in read_records(str(path))}


def read_table(path: Path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


@dataclass
class AnswerKey:
    """What later bug fixes changed in each PR, by PR number."""

    lines: dict[str, set[tuple[str, int]]]      # (path, 1-based line of the PR's final file)
    files: dict[str, set[str]]                  # the PR's files a fix changed
    change: dict[str, set[str]]                 # every file of the PR's real change


def load_answer_key(paths: dict[str, Path]) -> AnswerKey:
    lines: dict[str, set] = defaultdict(set)
    files: dict[str, set] = defaultdict(set)
    change: dict[str, set] = defaultdict(set)
    if "lines" in paths:
        for row in read_table(paths["lines"]):
            lines[row["pr_number"]].add((row["path"], int(row["line"])))
    if "links" in paths:
        for row in read_table(paths["links"]):
            if row["status"] == "mapped":        # the fixed file is in the PR's real change
                files[row["pr_number"]].add(row["path"])
    if "change" in paths:
        for row in read_table(paths["change"]):
            change[row["pr_number"]].add(row["path"])
    return AnswerKey(dict(lines), dict(files), dict(change))


def load_windows(path: Path | None) -> dict[str, list[dict]]:
    """cfstudy windows output: per PR, each file's path and the final-file lines inside the model's window."""
    if not path or not path.is_file():
        return {}
    return {record["key"]: record["files"] for record in read_records(str(path))}


# --------------------------------------------------------------------------- one row per method and PR
@dataclass
class Row:
    """One flagged PR as one method explains it."""

    method: str
    key: str
    pr: str
    label: int | None
    original: float
    threshold: float
    status: str                 # flipped, no flip, error, or attribution
    view: str = ""
    final: float | None = None
    edits: list = field(default_factory=list)
    players: list = field(default_factory=list)        # one input or relation name per edit
    files: set = field(default_factory=set)            # files the explanation points at
    lines: set = field(default_factory=set)            # (path, line) of code it edits
    attempt: list = field(default_factory=list)        # the best edits of a code search that found no flip
    attempt_lines: set = field(default_factory=set)
    attempt_score: float | None = None
    seconds: float | None = None
    evaluations: int | None = None
    error: str = ""
    attributions: dict = field(default_factory=dict)

    @property
    def flipped(self) -> bool:
        return self.status == "flipped"

    @property
    def size(self) -> int | None:
        return len(self.edits) if self.flipped else None

    def count(self, *ops: str) -> int | None:
        return sum(1 for edit in self.edits if edit.get("op") in ops) if self.flipped else None

    @property
    def drop(self) -> float | None:
        return self.original - self.final if self.flipped and self.final is not None else None


def player_of(edit: dict, view: str) -> str:
    """The input or relation an edit changes, named as the attribution methods name their players."""
    op = edit.get("op")
    if op in GRAPH_OPS:
        return ",".join(edit["relation"])
    if op == "mask_feature":
        return f"{edit['node_type']}.{edit['unit']}"
    if op == "replace":
        return f"{view}-token"
    return f"?{op}"


def located(locations) -> tuple[set, set]:
    """Files, and (path, line) pairs, from the harness's locations of an explanation's edits."""
    files, lines = set(), set()
    for loc in locations or []:
        if loc.get("file"):
            files.add(loc["file"])
            if loc.get("start_line") is not None:
                end = loc.get("end_line") or loc["start_line"]
                lines.update((loc["file"], n) for n in range(loc["start_line"], end + 1))
    return files, lines


def make_row(method: str, record: dict, instance: dict) -> Row:
    label = instance.get("label")
    row = Row(method=method, key=record["key"], pr=str(instance.get("pr", "")),
              label=int(label) if label not in (None, "") else None,
              original=float(record["original_score"]), threshold=float(record["threshold"]), status="no flip",
              view=record.get("view", ""), seconds=record.get("seconds"),
              evaluations=record.get("forward_passes") or record.get("scored"))
    if record.get("error"):
        row.status, row.error = "error", record["error"]
    elif "attributions" in record:
        row.status, row.attributions = "attribution", dict(record["attributions"])
    elif record.get("found"):
        row.status, row.final = "flipped", record.get("final_score")
        row.edits = list(record.get("edits") or [])
        row.players = [player_of(edit, row.view) for edit in row.edits]
        row.files, row.lines = located(record.get("locations"))
    else:
        row.final = record.get("final_score")
        if row.view == "code" and record.get("best_edits"):
            row.attempt, row.attempt_score = list(record["best_edits"]), record.get("best_score")
    return row


def load_rows(spec: Spec, instances: dict[str, dict]) -> dict[str, dict[str, Row]]:
    """Each method's flagged PRs (score at or above the threshold), streamed: attribution records are large."""
    rows = {}
    for method in spec.methods:
        by_key = {}
        with open(method.records, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                key = record.get("key")
                if key in spec.exclude or record.get("original_score") is None:
                    continue
                if float(record["original_score"]) < float(record["threshold"]):
                    continue
                by_key[key] = make_row(method.name, record, instances.get(key, {}))
        rows[method.name] = by_key
    return rows


def attach_attempts(rows: dict[str, dict[str, Row]], windows: dict[str, list[dict]]) -> None:
    """The (path, line) of a code search's best edits, which name files by their place in the PR."""
    for by_key in rows.values():
        for row in by_key.values():
            if row.attempt and row.key in windows:
                paths = {f["file"]: f["path"] for f in windows[row.key]}
                row.attempt_lines = {(paths[e["file"]], e["line"]) for e in row.attempt
                                     if e.get("line") is not None and e.get("file") in paths}


def check_categories(rows: dict[str, dict[str, Row]], categories: dict[str, str]) -> None:
    used = set()
    for by_key in rows.values():
        for row in by_key.values():
            used.update(row.players)
            used.update(row.attributions)
    missing = sorted(p for p in used if p not in categories)
    if missing:
        raise ConfigError(f"no category for {missing}. Add them under [categories] in the scoring file.")


def is_attribution(by_key: dict[str, Row]) -> bool:
    return any(row.status == "attribution" for row in by_key.values())


# --------------------------------------------------------------------------- small statistics
def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def quartiles(values) -> tuple[float, float] | None:
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    if len(values) == 1:
        return values[0], values[0]
    q = statistics.quantiles(values, n=4, method="inclusive")
    return q[0], q[2]


def share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    """The Wilson 95% interval of a proportion k / n."""
    if n == 0:
        return None
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap(statistic, n: int, reps: int = BOOTSTRAP, seed: int = 0) -> tuple[float, float] | None:
    """Percentile 95% interval of statistic(indices) over resamples of n items, the same for every run."""
    if n == 0:
        return None
    rng = random.Random(seed)
    values = sorted(statistic([rng.randrange(n) for _ in range(n)]) for _ in range(reps))
    return values[int(0.025 * reps)], values[int(0.975 * reps) - 1]


def interval(bounds, digits: int = 3) -> str:
    return "" if bounds is None else f"{bounds[0]:.{digits}f} to {bounds[1]:.{digits}f}"


def rounded(value, digits: int = 4):
    if value is None:
        return ""
    if isinstance(value, float):
        return round(value, digits)
    return value


def blank_if_zero(value):
    return "" if value in (None, 0) else value


# --------------------------------------------------------------------------- categories
def categories_of(row: Row, categories: dict[str, str]) -> set[str]:
    return {categories[p] for p in row.players}


def positive_shares(row: Row, categories: dict[str, str]) -> dict[str, float]:
    """Each category's share of the attribution that pushes the PR's score up."""
    positive = {p: v for p, v in row.attributions.items() if v > 0}
    total = sum(positive.values())
    shares = dict.fromkeys(CATEGORIES, 0.0)
    for player, value in positive.items():
        shares[categories[player]] += value / total if total else 0.0
    return shares


def top_input(row: Row) -> tuple[str, float] | None:
    positive = [(v, p) for p, v in row.attributions.items() if v > 0]
    if not positive:
        return None
    value, player = max(positive)
    return player, value


# --------------------------------------------------------------------------- tables
def summary_table(spec: Spec, rows, keys: list[str]) -> list[dict]:
    table = []
    for method in spec.methods:
        prs = [rows[method.name][k] for k in keys]
        attribution = is_attribution(rows[method.name])
        flips = [r for r in prs if r.flipped]
        entry = {"method": method.name, "explains by": "attribution" if attribution else "counterfactual",
                 "flagged PRs": len(prs), "errors": sum(r.status == "error" for r in prs)}
        if attribution:
            entry.update(dict.fromkeys(("flips", "validity", "validity 95% CI", "size unit", "size median",
                                        "size IQR", "edges median", "inputs median", "subwords median",
                                        "score drop median", "points at a file", "edits code lines"), ""))
        else:
            iqr = quartiles([r.size for r in flips])
            entry.update({
                "flips": len(flips),
                "validity": rounded(share(len(flips), len(prs)), 3),
                "validity 95% CI": interval(wilson(len(flips), len(prs))),
                "size unit": method.unit,
                "size median": rounded(median([r.size for r in flips]), 1),
                "size IQR": "" if iqr is None else f"{iqr[0]:g} to {iqr[1]:g}",
                "edges median": blank_if_zero(median([r.count(*GRAPH_OPS) for r in flips])),
                "inputs median": blank_if_zero(median([r.count("mask_feature") for r in flips])),
                "subwords median": blank_if_zero(median([r.count("replace") for r in flips])),
                "score drop median": rounded(median([r.drop for r in flips])),
                "points at a file": rounded(share(sum(bool(r.files) for r in flips), len(flips)), 3),
                "edits code lines": rounded(share(sum(bool(r.lines) for r in flips), len(flips)), 3),
            })
        entry.update({"seconds per PR median": rounded(median([r.seconds for r in prs]), 2),
                      "model evaluations per PR median": rounded(median([r.evaluations for r in prs]), 1),
                      "note": method.note})
        table.append(entry)
    return table


def by_label_table(spec: Spec, rows, keys: list[str]) -> list[dict]:
    table = []
    for method in spec.methods:
        if is_attribution(rows[method.name]):
            continue
        for label, name in LABELS.items():
            prs = [rows[method.name][k] for k in keys if rows[method.name][k].label == label]
            flips = [r for r in prs if r.flipped]
            table.append({"method": method.name, "PRs": name, "flagged PRs": len(prs), "flips": len(flips),
                          "validity": rounded(share(len(flips), len(prs)), 3),
                          "validity 95% CI": interval(wilson(len(flips), len(prs))),
                          "size median": rounded(median([r.size for r in flips]), 1),
                          "score drop median": rounded(median([r.drop for r in flips]))})
    return table


def actionability_table(spec: Spec, rows, keys: list[str]) -> list[dict]:
    """Counterfactuals: the share of flips that change each kind of input. Attributions: the share of
    the attribution that pushes the score up, and the kind of the input that pushes it most."""
    names = list(CATEGORIES.values())
    table = []
    for method in spec.methods:
        groups = [("all", keys)] + [(name, [k for k in keys if rows[method.name][k].label == label])
                                    for label, name in LABELS.items()]
        for group, group_keys in groups:
            prs = [rows[method.name][k] for k in group_keys]
            if is_attribution(rows[method.name]):
                shares = [positive_shares(r, spec.categories) for r in prs if r.status == "attribution"]
                tops = Counter(spec.categories[t[0]] for t in map(top_input, prs) if t)
                for measure, values in (
                    ("mean share of the positive attribution",
                     {c: mean([s[c] for s in shares]) for c in CATEGORIES}),
                    ("share of PRs whose top input is of this kind",
                     {c: share(tops[c], sum(tops.values())) for c in CATEGORIES}),
                ):
                    entry = {"method": method.name, "PRs": group, "measure": measure, "explanations": len(shares)}
                    entry.update({names[i]: rounded(values[c], 3) for i, c in enumerate(CATEGORIES)})
                    entry.update({"any process input": rounded(sum(values[c] or 0 for c in PROCESS), 3),
                                  "no code": "", "code only": "", "removes the author-PR link": ""})
                    table.append(entry)
                continue
            flips = [r for r in prs if r.flipped]
            kinds = [categories_of(r, spec.categories) for r in flips]
            n = len(flips)
            entry = {"method": method.name, "PRs": group, "measure": "share of flips that change it",
                     "explanations": n}
            entry.update({names[i]: rounded(share(sum(c in k for k in kinds), n), 3)
                          for i, c in enumerate(CATEGORIES)})
            entry.update({
                "any process input": rounded(share(sum(bool(k & set(PROCESS)) for k in kinds), n), 3),
                "no code": rounded(share(sum("code" not in k for k in kinds), n), 3),
                "code only": rounded(share(sum(k == {"code"} for k in kinds), n), 3),
                "removes the author-PR link": rounded(share(sum(AUTHOR_LINK in r.players for r in flips), n), 3),
            })
            table.append(entry)
    return table


def inputs_table(spec: Spec, rows, keys: list[str]) -> list[dict]:
    """Per input and relation: the share of each counterfactual method's flips that change it, and each
    attribution method's mean share of the positive attribution and share of PRs where it is the top input.
    A raw edit counts under the input it reaches (spec.edit_inputs): MLM's text edits under the PR text."""
    reaches = spec.edit_inputs
    inputs = [p for p in spec.categories if p not in reaches]
    columns = []
    for method in spec.methods:
        prs = [rows[method.name][k] for k in keys]
        if is_attribution(rows[method.name]):
            explained = [r for r in prs if r.status == "attribution"]
            shares = []
            for r in explained:
                positive = {p: v for p, v in r.attributions.items() if v > 0}
                total = sum(positive.values())
                shares.append({p: v / total for p, v in positive.items()} if total else {})
            tops = Counter(t[0] for t in map(top_input, explained) if t)
            columns.append((f"{method.name}: share of the attribution",
                            {p: mean([s.get(p, 0.0) for s in shares]) for p in inputs}))
            columns.append((f"{method.name}: PRs where it is the top input",
                            {p: share(tops[p], len(explained)) for p in inputs}))
        else:
            flips = [r for r in prs if r.flipped]
            changed = [{reaches.get(p, p) for p in r.players} for r in flips]
            columns.append((f"{method.name}: flips that change it ({len(flips)} flips)",
                            {p: share(sum(p in c for c in changed), len(flips)) for p in inputs}))
    order = {c: i for i, c in enumerate(CATEGORIES)}

    def rank(p):
        values = [v[p] for _, v in columns if v[p] is not None]
        return (order[spec.categories[p]], -max(values, default=0), p)

    table = []
    for p in sorted(inputs, key=rank):
        entry = {"input": p, "what it is": spec.descriptions.get(p, ""),
                 "kind of input": CATEGORIES[spec.categories[p]]}
        entry.update({name: rounded(values[p], 3) for name, values in columns})
        table.append(entry)
    return table


def window_lines(files: list[dict]) -> set[tuple[str, int]]:
    return {(f["path"], n) for f in files for n in f.get("lines", [])}


def fix_proximity_table(spec: Spec, rows, keys: list[str], key: AnswerKey, windows) -> list[dict]:
    """On flagged true defects that have an answer: do the explanations point at what the fix changed?"""
    table = []
    for method in spec.methods:
        if is_attribution(rows[method.name]):
            continue
        prs = [rows[method.name][k] for k in keys if rows[method.name][k].label == 1]
        prs = [r for r in prs if key.files.get(r.pr) or key.lines.get(r.pr)]
        flips = [r for r in prs if r.flipped]
        pointing = [r for r in flips if r.files and key.files.get(r.pr)]
        hits = [r for r in pointing if r.files & key.files[r.pr]]
        coding = [r for r in flips if r.lines and key.lines.get(r.pr)]
        line_hits = [r for r in coding if r.lines & key.lines[r.pr]]
        table.append({
            "method": method.name, "explanations": "flips",
            "true defects with an answer": len(prs), "flips on them": len(flips),
            "point at a file": len(pointing),
            "hit a fixed file": len(hits),
            "file hit rate": rounded(share(len(hits), len(pointing)), 3),
            "file precision": rounded(mean([len(r.files & key.files[r.pr]) / len(r.files) for r in pointing]), 3),
            "file recall": rounded(mean([len(r.files & key.files[r.pr]) / len(key.files[r.pr])
                                         for r in pointing]), 3),
            "file precision by chance": rounded(mean([
                len(key.files[r.pr] & key.change[r.pr]) / len(key.change[r.pr])
                for r in pointing if key.change.get(r.pr)]), 3),
            "edit code lines": len(coding), "hit a fixed line": len(line_hits),
            "line precision": rounded(mean([len(r.lines & key.lines[r.pr]) / len(r.lines) for r in coding]), 3),
            "line precision by chance": "",
        })
        attempts = [r for r in prs if r.attempt_lines and key.lines.get(r.pr) and r.key in windows]
        if attempts:
            attempt_hits = [r for r in attempts if r.attempt_lines & key.lines[r.pr]]
            chance = []
            for r in attempts:
                seen = window_lines(windows[r.key])
                if seen:
                    chance.append(len(seen & key.lines[r.pr]) / len(seen))
            table.append({
                "method": method.name, "explanations": "best attempt, no flip",
                "true defects with an answer": len(prs), "flips on them": len(attempts),
                "point at a file": "", "hit a fixed file": "", "file hit rate": "", "file precision": "",
                "file recall": "", "file precision by chance": "",
                "edit code lines": len(attempts), "hit a fixed line": len(attempt_hits),
                "line precision": rounded(mean([len(r.attempt_lines & key.lines[r.pr]) / len(r.attempt_lines)
                                                for r in attempts]), 3),
                "line precision by chance": rounded(mean(chance), 3),
            })
    return table


def windows_table(rows, keys: list[str], key: AnswerKey, windows) -> list[dict]:
    """How many of the lines a later fix changed fall inside the window of code the model reads."""
    some = next(iter(rows.values()))
    prs = [some[k] for k in keys if some[k].label == 1 and key.lines.get(some[k].pr)]
    read = [r for r in prs if r.key in windows]
    fixed = embedded = inside = with_inside = 0
    per_pr, cut, files = [], 0, 0
    for r in read:
        lines = key.lines[r.pr]
        shown = windows[r.key]
        paths = {f["path"] for f in shown if f.get("embedded")}
        seen = window_lines(shown) & lines
        fixed += len(lines)
        embedded += sum(1 for path, _ in lines if path in paths)
        inside += len(seen)
        with_inside += bool(seen)
        per_pr.append(len(seen) / len(lines))
        files += sum(1 for f in shown if f.get("embedded"))
        cut += sum(1 for f in shown if f.get("embedded") and f.get("cut"))
    return [{
        "PRs": "flagged true defects with fixed lines", "PRs counted": len(read),
        "PRs without a window": len(prs) - len(read), "fixed lines": fixed,
        "in files the model embeds": embedded, "inside the 128-token window": inside,
        "share inside": rounded(share(inside, fixed), 3),
        "PRs with a fixed line inside": with_inside,
        "median share inside, per PR": rounded(median(per_pr), 3),
        "embedded files cut at 128 tokens": rounded(share(cut, files), 3),
        "files the model embeds": files, "files cut at 128 tokens": cut,
    }]


def paired_table(spec: Spec, rows, keys: list[str]) -> list[dict]:
    """Each two counterfactual methods on the same PRs. Sizes only between methods with the same unit."""
    methods = [m for m in spec.methods if not is_attribution(rows[m.name])]
    table = []
    for a, b in combinations(methods, 2):
        fa = [rows[a.name][k].flipped for k in keys]
        fb = [rows[b.name][k].flipped for k in keys]
        n = len(keys)
        both = [k for k, x, y in zip(keys, fa, fb, strict=True) if x and y]

        def validity_gap(idx, fa=fa, fb=fb):
            return (sum(fa[i] for i in idx) - sum(fb[i] for i in idx)) / len(idx)

        entry = {"method A": a.name, "method B": b.name, "PRs": n, "both flip": len(both),
                 "only A": sum(x and not y for x, y in zip(fa, fb, strict=True)),
                 "only B": sum(y and not x for x, y in zip(fa, fb, strict=True)),
                 "neither": sum(not x and not y for x, y in zip(fa, fb, strict=True)),
                 "validity A minus B": rounded(share(sum(fa) - sum(fb), n), 3),
                 "95% CI": interval(bootstrap(validity_gap, n))}
        if a.unit and a.unit == b.unit and both:
            gaps = [rows[a.name][k].size - rows[b.name][k].size for k in both]
            entry.update({"size compared on": len(both),
                          "median size A": rounded(median([rows[a.name][k].size for k in both]), 1),
                          "median size B": rounded(median([rows[b.name][k].size for k in both]), 1),
                          "median of A minus B": rounded(median(gaps), 1),
                          "size 95% CI": interval(bootstrap(lambda idx, g=gaps: median([g[i] for i in idx]),
                                                            len(gaps)), 1),
                          "A smaller": sum(g < 0 for g in gaps), "same size": sum(g == 0 for g in gaps),
                          "A larger": sum(g > 0 for g in gaps)})
        else:
            entry.update({"size compared on": "different units" if both else "no PR both flip",
                          "median size A": "", "median size B": "", "median of A minus B": "", "size 95% CI": "",
                          "A smaller": "", "same size": "", "A larger": ""})
        table.append(entry)
    return table


# --------------------------------------------------------------------------- explanations in words
def describe(row: Row) -> str:
    if row.status == "error":
        return f"error: {row.error[:100]}"
    if row.status == "attribution":
        top = sorted(((v, p) for p, v in row.attributions.items() if v > 0), reverse=True)[:3]
        return "top inputs: " + ", ".join(f"{p} {v:+.4f}" for v, p in top)
    if not row.flipped:
        return "no flip" + (f" (best score {row.attempt_score:.4f})" if row.attempt_score is not None else "")
    parts = []
    links = Counter((e.get("op"), p) for e, p in zip(row.edits, row.players, strict=True) if e.get("op") in GRAPH_OPS)
    for (op, player), n in links.most_common():
        words = LINK_WORDS.get(player, player)
        parts.append(f"{'add' if op == 'add_edge' else 'remove'} {n} {words}{'s' if n > 1 else ''}")
    masked = [p for e, p in zip(row.edits, row.players, strict=True) if e.get("op") == "mask_feature"]
    if masked:
        parts.append("hide " + ", ".join(masked))
    replaced = [e for e in row.edits if e.get("op") == "replace"]
    if replaced:
        shown = ", ".join(f"'{e.get('old', '')}' to '{e.get('text', '')}'" for e in replaced[:6])
        more = f" and {len(replaced) - 6} more" if len(replaced) > 6 else ""
        parts.append(f"replace {shown}{more}")
    return "; ".join(parts) + f" (score {row.original:.4f} to {row.final:.4f})"


def pick_examples(spec: Spec, rows, keys: list[str], key: AnswerKey, how_many: int = 3) -> list[str]:
    """The PRs most methods flip, true defects with an answer first, plus one for any method not yet shown."""
    methods = [m.name for m in spec.methods if not is_attribution(rows[m.name])]
    if not methods:
        return []

    def rank(k):
        some = rows[methods[0]][k]
        answered = some.label == 1 and bool(key.files.get(some.pr))
        return (-sum(rows[m][k].flipped for m in methods), not answered, -some.original, k)

    ranked = sorted(keys, key=rank)
    chosen = ranked[:how_many]
    for m in methods:
        if not any(rows[m][k].flipped for k in chosen):
            extra = next((k for k in ranked if rows[m][k].flipped), None)
            if extra:
                chosen.append(extra)
    return chosen


def examples_table(spec: Spec, rows, chosen: list[str], key: AnswerKey) -> list[dict]:
    table = []
    for k in chosen:
        some = rows[spec.methods[0].name][k]
        fixed = sorted(key.files.get(some.pr, set()))
        for method in spec.methods:
            table.append({"PR": some.pr, "label": LABELS.get(some.label, "")[:-1], "score": rounded(some.original),
                          "files a fix changed": "; ".join(fixed), "method": method.name,
                          "explanation": describe(rows[method.name][k])})
    return table


def examples_markdown(table: list[dict]) -> str:
    lines = ["# Worked examples", ""]
    current = None
    for entry in table:
        if entry["PR"] != current:
            current = entry["PR"]
            fixed = entry["files a fix changed"] or "none known"
            lines += ["", f"## PR {current}: {entry['label']}, score {entry['score']}", "",
                      f"Files a later fix changed: {fixed}", "", "| Method | Explanation |", "|---|---|"]
        lines.append(f"| {entry['method']} | {entry['explanation'].replace('|', '/')} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- per PR
def per_pr_rows(spec: Spec, rows, method: Method, keys: list[str], key: AnswerKey) -> list[dict]:
    table = []
    for k in keys:
        r = rows[method.name][k]
        kinds = categories_of(r, spec.categories)
        fixed, fixed_lines = key.files.get(r.pr, set()), key.lines.get(r.pr, set())
        top = top_input(r)
        entry = {"key": k, "pr": r.pr, "label": "" if r.label is None else r.label,
                 "original score": rounded(r.original), "threshold": rounded(r.threshold), "status": r.status,
                 "final score": rounded(r.final), "score drop": rounded(r.drop), "size": rounded(r.size),
                 "edges": rounded(r.count(*GRAPH_OPS)), "inputs": rounded(r.count("mask_feature")),
                 "subwords": rounded(r.count("replace")), "categories": "; ".join(sorted(kinds)),
                 "code only": int(kinds == {"code"}) if r.flipped else "",
                 "any process input": int(bool(kinds & set(PROCESS))) if r.flipped else "",
                 "removes the author-PR link": int(AUTHOR_LINK in r.players) if r.flipped else "",
                 "files pointed at": "; ".join(sorted(r.files)), "fixed files hit": len(r.files & fixed),
                 "files a fix changed": len(fixed), "PR files": len(key.change.get(r.pr, set())),
                 "code lines edited": len(r.lines or r.attempt_lines),
                 "fixed lines hit": len((r.lines or r.attempt_lines) & fixed_lines),
                 "lines a fix changed": len(fixed_lines),
                 "top input": "" if top is None else top[0]}
        shares = positive_shares(r, spec.categories) if r.status == "attribution" else {}
        entry.update({f"attribution share: {CATEGORIES[c]}": rounded(shares.get(c), 3) for c in CATEGORIES})
        entry.update({"seconds": rounded(r.seconds, 2), "model evaluations": rounded(r.evaluations),
                      "explanation": describe(r), "error": r.error})
        table.append(entry)
    return table


def wide_table(spec: Spec, rows, keys: list[str], key: AnswerKey) -> list[dict]:
    """One row per flagged PR: each counterfactual's size (or no or error), each attribution's top input."""
    table = []
    for k in keys:
        some = rows[spec.methods[0].name][k]
        entry = {"PR": some.pr, "label": LABELS.get(some.label, "")[:-1], "score": rounded(some.original),
                 "files a fix changed": len(key.files.get(some.pr, set()))}
        for method in spec.methods:
            r = rows[method.name][k]
            if r.status == "attribution":
                top = top_input(r)
                entry[method.name] = "" if top is None else top[0]
            else:
                entry[method.name] = r.size if r.flipped else ("error" if r.status == "error" else "no")
        table.append(entry)
    return table


# --------------------------------------------------------------------------- the command
def write_csv(path: Path, table: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if not table:
            return
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def flagged_keys(spec: Spec) -> list[str]:
    """The PRs every method saw as flagged, without the excluded ones."""
    rows = load_rows(spec, {})
    return sorted(set.intersection(*(set(by_key) for by_key in rows.values())))


def run(spec: Spec, out: Path, echo=print) -> dict[str, list[dict]]:
    instances = load_instances(spec.dataset, spec.study)
    rows = load_rows(spec, instances)
    check_categories(rows, spec.categories)
    sets = {name: set(by_key) for name, by_key in rows.items()}
    keys = sorted(set.intersection(*sets.values()))
    for name, found in sets.items():
        if len(found) != len(keys):
            echo(f"{name}: {len(found) - len(keys)} flagged PRs that another method lacks are left out")
    if not keys:
        raise ConfigError("no flagged PR is in every method's records")
    key = load_answer_key(spec.answer_key)
    windows = load_windows(spec.windows)
    attach_attempts(rows, windows)
    chosen = pick_examples(spec, rows, keys, key)
    tables = {
        "summary": summary_table(spec, rows, keys),
        "by_label": by_label_table(spec, rows, keys),
        "actionability": actionability_table(spec, rows, keys),
        "inputs": inputs_table(spec, rows, keys),
        "fix_proximity": fix_proximity_table(spec, rows, keys, key, windows) if spec.answer_key else [],
        "windows": windows_table(rows, keys, key, windows) if windows and key.lines else [],
        "paired": paired_table(spec, rows, keys),
        "categories": [{"input or relation": p, "category": c, "category name": CATEGORIES[c]}
                       for p, c in spec.categories.items()],
        "per_pr": wide_table(spec, rows, keys, key),
        "examples": examples_table(spec, rows, chosen, key),
    }
    for name, table in tables.items():
        if table:
            write_csv(out / f"{name}.csv", table)
    for method in spec.methods:
        write_csv(out / "per_pr" / f"{method.slug}.csv", per_pr_rows(spec, rows, method, keys, key))
    (out / "examples.md").write_text(examples_markdown(tables["examples"]), encoding="utf-8")
    echo(f"{len(keys)} flagged PRs, {len(spec.methods)} methods, tables in {out}")
    return tables
