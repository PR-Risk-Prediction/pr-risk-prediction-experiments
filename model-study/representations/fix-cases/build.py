"""The edited files of every buggy training PR: with a later bug fix put in, and with other edits of about its size.

It is the first stage of the fix replay (tools/fix-replay/cases.py, which describes the kinds of edit), run on every
buggy training PR of the export at once. A model that learns from fixes (models/hetero-gnn-compared) takes some of
them, and the replay of an experiment that cuts the training PRs again takes others.

    cases.jsonl.xz   the edited files
    cohort.csv       every later fix to a source file of these PRs, with why it was left out
    fixes.csv        for each fix that could be put on: when it was made (UTC), and every PR that it repaired
    ordinary.csv     for each ordinary commit that was put on: when it was made (UTC)

A fix's PRs include validation and test PRs, by number only: a fix that also repaired one of those must not be trained
on. The dates are there because a run may only learn from commits made before its first scored PR opened. No model,
score or graph is read.

It needs git, the repository's clone and the corpus export, so it is built where the clone is. The build folder has the
same name on every machine, so it can be copied to another one. MS_WORKERS sets the number of processes (default 4).
"""

import csv
import gzip
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

from mskit.outputs import write_build, write_index
from mskit.spec import load

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "fix-replay")
FIX_FIELDS = ["fix", "made", "prs"]
ORDINARY_FIELDS = ["commit", "made"]


def made(clone, shas):
    """{commit: when it was committed, in UTC, written as the export writes a PR's created_at}."""
    done = subprocess.run(["git", "-C", clone, "log", "--no-walk=unsorted", "--stdin", "--format=%H %ct"],
                          input="\n".join(shas).encode(), capture_output=True)
    if done.returncode:
        raise SystemExit(f"git log failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    rows = (line.split() for line in done.stdout.decode().splitlines())
    return {sha: datetime.fromtimestamp(int(seconds), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for sha, seconds in rows}


def repaired(table, repo):
    """{fix: the keys of the PRs whose lines it changed}, from the table of damaged lines."""
    found = defaultdict(set)
    with gzip.open(table, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            found[row["bug_fixing_commit"]].add(f"{repo}#{int(row['pr_number'])}")
    return found


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    started = time.time()
    spec = load()
    clones = spec.get("clones") or {}
    if len(clones) != 1:
        raise SystemExit(f"the table of later fixes covers one repository, and this dataset has {sorted(clones)}")
    (repo, clone), = clones.items()
    sys.path.insert(0, os.path.abspath(TOOL))
    import cases
    rows = spec.key_rows()
    prs = [row["key"] for row in rows if row["split"] == "train" and int(row["label"]) == 1 and row["repo"] == repo]
    info = cases.make({"prs": prs, "export": spec["export"], "clone": clone, "fixes": spec["fixes"],
                       "pr_risk_main": os.environ["PRRISK_MAIN"]}, spec.out, int(os.environ.get("MS_WORKERS", 4)))
    with open(os.path.join(spec.out, "cohort.csv"), newline="", encoding="utf-8") as f:
        cohort = list(csv.DictReader(f))
    used = sorted({row["fix"] for row in cohort if row["status"] == cases.REPLAYED})
    ordinary = sorted({commit for _, group in cases.read(spec.out) for case in group if case["kind"] == "ordinary"
                       for commit in case["source"].split()})
    dates, prs_of = made(clone, used + ordinary), repaired(spec["fixes"], repo)
    write_csv(os.path.join(spec.out, "fixes.csv"), FIX_FIELDS,
              ({"fix": fix, "made": dates[fix], "prs": " ".join(sorted(prs_of[fix]))} for fix in used))
    write_csv(os.path.join(spec.out, "ordinary.csv"), ORDINARY_FIELDS,
              ({"commit": commit, "made": dates[commit]} for commit in ordinary))
    have = {row["key"] for row in cohort if row["status"] == cases.REPLAYED}
    seen = {row["key"] for row in cohort}
    counts = write_index(spec.out, [
        {"key": key, "status": "ok" if key in have else "no later fix can be put on" if key in seen else
         "no later fix to a source file"} for key in prs])
    # Under one name: the summary has a "status" of its own, and the harness reads the record's.
    write_build(spec.out, counts, started, summary=info, different_fixes=len(used),
                different_ordinary_commits=len(ordinary))


if __name__ == "__main__":
    main()
