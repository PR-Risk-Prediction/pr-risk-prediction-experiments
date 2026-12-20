"""Write the feature inventory workbook: every stored feature and every input of the seniors' model, measured on the
training split, beside a suggestion, with a column for the team's decision.

    ../PR_Risk_Main/.venv/Scripts/python.exe model-study/features/inventory.py          (from the repository root)

It runs in PR_Risk_Main's environment (numpy, scipy, scikit-learn, openpyxl, pymongo) and reads:

    Features_apache_kafka       the 134 stored fields (every field but _id), from MongoDB (MONGO_URI, --db)
    the prism-kafka export      the split and labels (index.csv), and the column tags (mskit.columns)
    a stage1-table build        the seniors' 41 inputs, flattened as Stage 1's S2 did
    suggestions.toml            a suggestion and its reason for every field, input and candidate

Statistics use the training split only (3,079 PRs), so nothing here has looked at validation or test PRs.
The workbook goes to model-study/data/features/, which git ignores. Its look follows the team's journal sheet:
plain titles, gridlines, bordered tables with a tinted header row, and pills.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import tomllib
from datetime import datetime
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Border, PatternFill
from openpyxl.utils import get_column_letter
from pymongo import MongoClient
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path[:0] = [str(STUDY / "kit"), str(STUDY / "workbooks")]
from mskit import columns as tags  # noqa: E402
from style import HIGHLIGHT, MUTED, Sheet, font, solid, solid_data_bars  # noqa: E402

# ----------------------------------------------------------------------------------------------- the seniors' model
# The PR node's 13 stored columns (graph_building/node_encoders_with_embedding.py PRNodeEncoder.ML_FEATURES).
PR_INPUTS = ["total_churn", "num_commits", "test_inclusion", "test_churn", "test_files_count", "test_to_src_ratio",
             "src_churn", "src_files_count", "title_word_count", "description_word_count", "readability_cli",
             "technical_keyword_count", "bug_fix"]
# Stored author fields the author node copies (graph_building/author_extractor.py), by the input's name.
AUTHOR_FIELDS = {"prior_prs": "author_prior_prs_in_project", "prior_buggy_prs": "author_prior_buggy_prs",
                 "prior_clean_prs": "author_prior_non_buggy_prs", "prior_bug_rate": "author_prior_bug_rate",
                 "prior_avg_pr_size": "author_prior_avg_pr_size", "is_core_contributor": "author_is_core_contributor",
                 "is_first_pr": "author_is_first_pr"}
INPUT_NAMES = {
    "pr": PR_INPUTS,
    "author": ["prior_prs", "prior_buggy_prs", "prior_clean_prs", "prior_bug_rate", "prior_avg_pr_size",
               "is_core_contributor", "is_first_pr", "commit_count_in_pr"],
    "commit": ["additions", "deletions", "total", "position_ratio", "hours_since_open", "files", "files_added",
               "files_deleted", "files_modified", "files_renamed"],
    "file": ["additions", "deletions", "is_test", "is_config", "is_source", "is_added", "is_modified", "is_deleted",
             "is_renamed", "extension"],
}
HOW = {
    "pr": "Copied from the stored field of the same name (ML_Features).",
    "author": "Copied from the stored field {field} at the PR.",
    "author:commit_count_in_pr": "Counted from the PR's commits: how many this author made.",
    "commit:additions": "log(1 + lines the commit adds) / 10.",
    "commit:deletions": "log(1 + lines the commit deletes) / 10.",
    "commit:total": "log(1 + lines the commit changes) / 10.",
    "commit:position_ratio": "The commit's position in the PR divided by the number of commits.",
    "commit:hours_since_open": ("Days from the PR's opening to the commit, divided by 30 and capped at 1 "
                                "(the name says hours)."),
    "commit:files": "log(1 + files the commit changes) / 10.",
    "commit:files_added": "log(1 + files the commit adds) / 10.",
    "commit:files_deleted": "log(1 + files the commit removes) / 10.",
    "commit:files_modified": "log(1 + files the commit edits) / 10.",
    "commit:files_renamed": "log(1 + files the commit renames) / 10.",
    "file:additions": "log(1 + lines added to the file) / 10.",
    "file:deletions": "log(1 + lines deleted from the file) / 10.",
    "file:is_test": "1 for a test file, from its path.",
    "file:is_config": "1 for a configuration file, from its extension.",
    "file:is_source": "1 for a source file, from its extension.",
    "file:is_added": "1 for a new file.",
    "file:is_modified": "1 for an edited file.",
    "file:is_deleted": "1 for a removed file.",
    "file:is_renamed": "1 for a renamed file.",
    "file:extension": "The extension's position in a fixed list, divided by the list's length.",
}
FLAT = {"pr": "pr_{}", "author": "author_{}", "commit": "commit_sum_{}", "file": "file_sum_{}"}
FLAT_SPECIAL = {"commit:position_ratio": "commit_position_ratio", "commit:hours_since_open": "commit_hours_since_open",
                "file:extension": "file_extension"}
GROUP_NAMES = {"size": "Size of the change", "tests": "Tests", "file_type": "File types", "change_meta": "Diff text",
               "text": "How the PR is written", "intent": "Intent", "timing": "Timing", "author": "The author",
               "linked_issue": "Linked JIRA issue", "outcome": "Outcome (after merge)", "other": "Other",
               "none": "Not a feature"}
GROUP_ORDER = list(GROUP_NAMES)
STAGE1_GROUPS = {"author_history": "author history", "assembly_timing": "assembly and timing", "text": "PR text",
                 "intent": "intent", "tests": "tests", "size": "size", "change_shape": "change shape",
                 "file_type": "file type"}
PROCESS = {"author_history", "assembly_timing", "text", "intent"}
SUGGEST_PILL = {"Keep": "green", "Maybe": "amber", "Drop": "red", "Not a feature": "gray"}
KNOWN_PILL = {"review": "green", "review (to confirm)": "amber", "merge": "red", "later": "red", "-": "gray"}


# ----------------------------------------------------------------------------------------------- measuring
def stored_type(values):
    present = [v for v in values if v not in (None, "")]
    if not present:
        return "empty"
    if all(isinstance(v, bool) for v in present):
        return "true/false"
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
        return "number"
    if all(isinstance(v, str) and re.match(r"\d{4}-\d\d-\d\dT", v) for v in present):
        return "date"
    return "text"


def single_auc(labels, values):
    """ROC-AUC of one column alone, on the rows that have a value; (strength, direction) or (None, None)."""
    pairs = [(y, 1.0 if v is True else 0.0 if v is False else float(v)) for y, v in zip(labels, values, strict=True)
             if isinstance(v, (int, float, bool)) and not (isinstance(v, float) and math.isnan(v))]
    if len(pairs) < 50 or len({p[1] for p in pairs}) < 2 or len({p[0] for p in pairs}) < 2:
        return None, None
    y, x = zip(*pairs, strict=True)
    a = roc_auc_score(y, x)
    return max(a, 1 - a), ("higher is riskier" if a >= 0.5 else "lower is riskier")


def churn_rho(churn, values):
    pairs = [(c, 1.0 if v is True else 0.0 if v is False else float(v)) for c, v in zip(churn, values, strict=True)
             if isinstance(v, (int, float, bool))]
    if len(pairs) < 50 or len({p[1] for p in pairs}) < 2:
        return None
    c, x = zip(*pairs, strict=True)
    return float(spearmanr(c, x).correlation)


def senior_use(name):
    if name in PR_INPUTS:
        return f"PR node, column {PR_INPUTS.index(name) + 1} of 13"
    for input_name, field in AUTHOR_FIELDS.items():
        if field == name:
            return f"author node ({input_name})"
    if name in ("pr_title", "pr_description"):
        return "PR node's text embedding"
    return ""


def known_when(name, value):
    if name not in suggestions_fields or suggestions_fields[name]["suggest"] == "Not a feature":
        return "-"
    info = tags.describe(name, value)
    return "review (to confirm)" if info["known_at"] == "review" and info["uncertain"] else info["known_at"]


def group_key(name):
    if suggestions_fields[name]["suggest"] == "Not a feature":
        return "none"
    return tags.group_of(name)


def decision_column(sheet, col, first, last):
    """The blank "Your decision" column: a dropdown, coloured like the suggestions once filled."""
    for r in range(first, last + 1):
        sheet.put(r, col, None, center=True).fill = solid("FFFFFF")
    sheet.live_pills(col, first, last, {k: v for k, v in SUGGEST_PILL.items() if k != "Not a feature"})


def holds_all_41(folder: Path) -> bool:
    """A finished stage1-table build with the seniors' inputs as they are, not one changed by a feature spec."""
    record = folder / "build.json"
    info = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    columns = info.get("columns") or {}
    return info.get("status") == "finished" and len(columns) == 41 and "added" not in columns.values()


# ----------------------------------------------------------------------------------------------- main
suggestions_fields: dict = {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", default=str(STUDY / "data" / "prism-kafka" / "export"))
    parser.add_argument("--stage1-table", default=None, help="a stage1-table build (default: the newest finished)")
    parser.add_argument("--db", default="prism_kafka_test")
    parser.add_argument("--collection", default="Features_apache_kafka")
    parser.add_argument("--out", default=str(STUDY / "data" / "features" / "Feature_Inventory_Kafka.xlsx"))
    args = parser.parse_args()

    with open(HERE / "suggestions.toml", "rb") as f:
        sug = tomllib.load(f)
    suggestions_fields.update(sug["fields"])

    export = Path(args.export)
    index = list(csv.DictReader(open(export / "index.csv", encoding="utf-8")))
    train = {int(r["pr"]): int(r["label"]) for r in index if r["split"] == "train"}
    docs = {d["pr_number"]: d for d in MongoClient(os.environ.get("MONGO_URI", "mongodb://localhost:27017/"))
            [args.db][args.collection].find({"pr_number": {"$in": list(train)}})}
    fields = sorted({k for d in docs.values() for k in d} - {"_id"})
    missing = sorted(set(fields) - set(suggestions_fields))
    extra = sorted(set(suggestions_fields) - set(fields))
    if missing or extra:
        sys.exit(f"suggestions.toml and {args.collection} disagree. Missing: {missing}. Not stored: {extra}.")
    prs = [n for n in sorted(train) if n in docs]
    labels = [train[n] for n in prs]
    churn = [float(docs[n].get("total_churn") or 0) for n in prs]

    rows = []
    for name in fields:
        values = [docs[n].get(name) for n in prs]
        present = [v for v in values if v not in (None, "")]
        feature = suggestions_fields[name]["suggest"] != "Not a feature"
        auc, direction = single_auc(labels, values) if feature else (None, None)
        rows.append({
            "name": name, "group": group_key(name), "type": stored_type(values),
            "known": known_when(name, present[0] if present else None), "seniors": senior_use(name),
            "missing": 1 - len(present) / len(values), "distinct": len({json.dumps(v, default=str) for v in present}),
            "auc": auc, "direction": direction, "rho": churn_rho(churn, values) if feature else None,
            **suggestions_fields[name]})
    rows.sort(key=lambda r: (GROUP_ORDER.index(r["group"]), r["name"]))

    # the seniors' 41, from a stage1-table build
    build = Path(args.stage1_table) if args.stage1_table else max(
        (p for p in (STUDY / "data" / "prism-kafka" / "reps").glob("stage1-table-*") if holds_all_41(p)),
        key=lambda p: p.stat().st_mtime)
    groups41 = json.loads((build / "build.json").read_text())["columns"]
    table = {r["key"]: r for r in csv.DictReader(open(build / "table.csv", encoding="utf-8"))}
    keys = [f"apache/kafka#{n}" for n in prs if f"apache/kafka#{n}" in table]
    labels41 = [train[int(k.split("#")[1])] for k in keys]
    inputs = []
    for node, names in INPUT_NAMES.items():
        for name in names:
            ref = f"{node}:{name}"
            column = FLAT_SPECIAL.get(ref, FLAT[node].format(name))
            if column not in groups41:
                column = f"{node}_{name}"
            auc, direction = single_auc(labels41, [float(table[k][column]) for k in keys])
            how = HOW.get(ref) or HOW[node].format(field=AUTHOR_FIELDS.get(name, name))
            inputs.append({"node": node, "name": name, "how": how, "stage1": STAGE1_GROUPS[groups41[column]],
                           "process": "process" if groups41[column] in PROCESS else "the change",
                           "auc": auc, "direction": direction, **sug["inputs"][ref]})

    write(Path(args.out), rows, inputs, sug["candidates"], len(prs), build.name)
    print(f"{len(rows)} fields, {len(inputs)} inputs and {len(sug['candidates'])} candidates written to {args.out}")
    return 0


def write(path, rows, inputs, candidates, n_train, build_name):
    wb = Workbook()
    wb.remove(wb.active)
    path.parent.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- Read me
    s = Sheet(wb, "Read me", "green", (2, 26, 92))
    s.title("Feature inventory: Kafka", f"Made on {datetime.now():%d %B %Y} by model-study/features/inventory.py. "
            "Fill in the \"Your decision\" columns; the Summary tab counts them.")
    lines = [
        ("What this is", "Every field stored for each Kafka PR (the 134 fields of Features_apache_kafka), every input "
         "of the seniors' model (41 numbers on 4 node types), and features we could add. Each has a suggestion and "
         "its reason, and a blank column for your decision."),
        ("Where the numbers come from", f"The training split of Stages 1 and 2 ({n_train:,} Kafka PRs) only, so "
         "nothing here has looked at validation or test PRs."),
        ("ROC-AUC alone", "How well the feature alone ranks buggy PRs above clean ones. 0.5 means no signal; the "
         "bar fills from 0.5 to 0.75. The direction says whether higher or lower values are riskier. A feature can be "
         "useful together with others even when it is weak alone."),
        ("Spearman with churn", "Rank correlation with total churn. Near 1 means the feature mostly repeats the size "
         "of the change."),
        ("Known when", "review: known while the PR is open. merge: known only once it is merged or closed. later: "
         "measured when the corpus was collected, or built from labels found after the PR. Only review features "
         "belong in a model meant to run at review. \"to confirm\" marks a judgement call."),
        ("Seniors' inputs", f"The 41 numbers come from the graph builder, flattened as Stage 1's S2 did "
         f"(build {build_name}): commit and file inputs are summed over the PR (commit timing averaged, the file "
         "extension taken as the most common), so their AUC is for that total."),
        ("Suggestions", "Keep: about the change itself. Maybe: about the author, the timing or how the PR is written; "
         "the supervisors asked whether the model should judge the change or the author, and Stages 1 and 2 found "
         "these inputs add no prediction. Drop: a leak, an identity, constant, or a repeat of a kept feature. Not a "
         "feature: an identifier, a label, a date or text that reaches the model through embeddings."),
        ("Checked for this sheet", "author_account_age_days is the PR's date minus the account's creation on every "
         "PR, so it is known at review. linked_issue_age_days is always years more than the issue's age at the PR, "
         "so it was measured later. The stored author bug counts use labels found after the PR (Stage 1, S0)."),
        ("What happens next", "Your decisions become a feature spec (model-study/features/specs/). Every model "
         "study run takes the spec as a setting, so the code-representation runs can be redone with your features."),
    ]
    for i, (head, text) in enumerate(lines, 4):
        s.put(i, 2, head, bold=True, wrap=True)
        s.put(i, 3, text, wrap=True)
        s.ws.row_dimensions[i].height = 15 * max(1, math.ceil(len(text) / 95))
    s.ws.cell(row=4 + len(lines) + 1, column=2, value="Pills").font = font(s.accent, 11, bold=True)
    for j, (word, kind) in enumerate(list(SUGGEST_PILL.items()), 0):
        s.pill(4 + len(lines) + 2 + j, 2, word, kind)
    s.ws.cell(row=4 + len(lines) + 2, column=3, value="Yellow rows on the field list: the seniors' model uses that "
              "field.").font = font(MUTED, 9, italic=True)

    # ---------------------------------------------------------------- All 134
    s = Sheet(wb, "All 134 fields", "blue", (37, 20, 12, 16, 25, 10, 10, 10, 15, 12, 13, 60, 12))
    s.title("All 134 stored fields", "Grouped by what they describe. Statistics from the training split only.")
    head = ["Field", "Group", "Stored as", "Known when", "Seniors use it", "Missing", "Distinct values",
            "ROC-AUC alone", "Direction", "Spearman with churn", "Suggestion", "Reason", "Your decision"]
    s.header(4, head, filtered=True)
    for i, r in enumerate(rows, 5):
        s.put(i, 1, r["name"], bold=bool(r["seniors"]))
        s.put(i, 2, GROUP_NAMES[r["group"]], wrap=True)
        s.put(i, 3, r["type"], center=True)
        s.pill(i, 4, r["known"], KNOWN_PILL[r["known"]])
        s.put(i, 5, r["seniors"] or None, wrap=True)
        s.put(i, 6, r["missing"], "0%", center=True)
        s.put(i, 7, r["distinct"], "#,##0", center=True)
        s.put(i, 8, r["auc"], "0.000", center=True)
        s.put(i, 9, r["direction"], wrap=True)
        s.put(i, 10, r["rho"], "+0.00;-0.00;0.00", center=True)
        s.pill(i, 11, r["suggest"], SUGGEST_PILL[r["suggest"]])
        s.put(i, 12, r["reason"], wrap=True)
        if r["seniors"]:
            for col in (1, 2, 3, 5, 6, 7, 9, 10, 12):
                s.ws.cell(row=i, column=col).fill = solid(HIGHLIGHT)
    last = 4 + len(rows)
    decision_column(s, 13, 5, last)
    s.auc_bars(8, 5, last)
    s.ws.freeze_panes = "B5"
    s.ws.auto_filter.ref = f"A4:{get_column_letter(len(head))}{last}"

    # ---------------------------------------------------------------- the seniors' 41
    s = Sheet(wb, "Seniors' 41 inputs", "purple", (9, 26, 46, 18, 13, 10, 15, 13, 56, 12))
    s.title("The 41 inputs of the seniors' model", "The numbers on the PR, author, commit and file nodes, in the order "
            "the graph stores them. AUC on the training split, for the flattened table of Stage 1's S2.")
    head = ["Node", "Input", "How it is computed", "Stage 1 group", "Process or change", "ROC-AUC alone", "Direction",
            "Suggestion", "Reason", "Your decision"]
    s.header(4, head)
    for i, r in enumerate(inputs, 5):
        s.put(i, 1, r["node"], center=True)
        s.put(i, 2, r["name"], bold=True)
        s.put(i, 3, r["how"], wrap=True)
        s.put(i, 4, r["stage1"], wrap=True)
        s.pill(i, 5, r["process"], "purple" if r["process"] == "process" else "blue")
        s.put(i, 6, r["auc"], "0.000", center=True)
        s.put(i, 7, r["direction"], wrap=True)
        s.pill(i, 8, r["suggest"], SUGGEST_PILL[r["suggest"]])
        s.put(i, 9, r["reason"], wrap=True)
    last = 4 + len(inputs)
    decision_column(s, 10, 5, last)
    s.auc_bars(6, 5, last)
    s.ws.freeze_panes = "C5"

    # ---------------------------------------------------------------- candidates
    s = Sheet(wb, "Candidates to add", "teal", (24, 9, 58, 11, 10, 13, 52, 12))
    s.title("Features we could add", "Computable from data we already have, but not stored. Small effort: from the "
            "export. Medium: needs the git history before each PR.")
    head = ["Candidate", "Node", "How it would be computed", "Known when", "Effort", "Suggestion", "Reason",
            "Your decision"]
    s.header(4, head)
    for i, c in enumerate(candidates, 5):
        s.put(i, 1, c["name"], bold=True)
        s.put(i, 2, c["node"], center=True)
        s.put(i, 3, c["how"], wrap=True)
        s.pill(i, 4, c["known_at"], KNOWN_PILL.get(c["known_at"], "gray"))
        s.pill(i, 5, c["effort"], "green" if c["effort"] == "small" else "amber")
        s.pill(i, 6, c["suggest"], SUGGEST_PILL[c["suggest"]])
        s.put(i, 7, c["reason"], wrap=True)
    decision_column(s, 8, 5, 4 + len(candidates))

    # ---------------------------------------------------------------- summary
    s = Sheet(wb, "Summary", "green", (28, 10, 10, 10, 14, 4, 14, 14, 14))
    s.title("Summary", "The suggestions by group, and your decisions as you fill them in (these update by themselves).")
    s.header(4, ["Group", "Keep", "Maybe", "Drop", "Not a feature", None, "Your Keep", "Your Maybe", "Your Drop"])
    s.ws.cell(row=4, column=6).fill = PatternFill(fill_type=None)
    s.ws.cell(row=4, column=6).border = Border()
    used = [g for g in GROUP_ORDER if any(r["group"] == g for r in rows)]
    fr = "'All 134 fields'"
    for i, g in enumerate(used, 5):
        s.put(i, 1, GROUP_NAMES[g], bold=True)
        for j, word in enumerate(["Keep", "Maybe", "Drop", "Not a feature"], 2):
            s.put(i, j, f'=COUNTIFS({fr}!$B:$B,$A{i},{fr}!$K:$K,"{word}")', center=True)
        for j, word in enumerate(["Keep", "Maybe", "Drop"], 7):
            s.put(i, j, f'=COUNTIFS({fr}!$B:$B,$A{i},{fr}!$M:$M,"{word}")', center=True)
    total = 5 + len(used)
    s.put(total, 1, "All fields", bold=True)
    for j in (2, 3, 4, 5, 7, 8, 9):
        col = get_column_letter(j)
        s.put(total, j, f"=SUM({col}5:{col}{total - 1})", bold=True, center=True)
    for j in range(1, 10):
        if j != 6:
            s.ws.cell(row=total, column=j).fill = solid(HIGHLIGHT)
    row = total + 2
    s.section(row, "The seniors' 41 inputs")
    s.header(row + 1, ["Node", "Keep", "Maybe", "Drop", None, None, "Your Keep", "Your Maybe", "Your Drop"])
    for j in (5, 6):
        s.ws.cell(row=row + 1, column=j).fill = PatternFill(fill_type=None)
        s.ws.cell(row=row + 1, column=j).border = Border()
    ir = "'Seniors'' 41 inputs'"
    for i, node in enumerate(INPUT_NAMES, row + 2):
        s.put(i, 1, node, bold=True)
        for j, word in enumerate(["Keep", "Maybe", "Drop"], 2):
            s.put(i, j, f'=COUNTIFS({ir}!$A:$A,$A{i},{ir}!$H:$H,"{word}")', center=True)
        for j, word in enumerate(["Keep", "Maybe", "Drop"], 7):
            s.put(i, j, f'=COUNTIFS({ir}!$A:$A,$A{i},{ir}!$J:$J,"{word}")', center=True)
    wb.move_sheet("Summary", offset=-3)
    wb.active = 0
    wb.save(path)
    solid_data_bars(path)


if __name__ == "__main__":
    sys.exit(main())
