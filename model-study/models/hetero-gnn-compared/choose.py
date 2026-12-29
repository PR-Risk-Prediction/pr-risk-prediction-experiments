"""Which later fixes a run may learn from (docs/decisions.md, 49).

A fix is used when

    the PR it is put onto is in the run's training part,
    every PR it repaired is in the training part too, so the fix replay never meets a fix the training has seen,
    it was made before the first scored PR opened: a model in use knows only the fixes made so far.

Each one gives a comparison: the PR as it was, the PR with the fix, and the same files with other edits of about its
size. An ordinary commit has to be made in time as well. Otherwise the training could see a commit that the fix replay
later puts onto a scored PR. Of the others only those that take out some of the PR's own lines are used, if there are
any, because a fix always does.

When the scored PRs are not the validation PRs, the validation PRs give comparisons as well, under the same rules. They
are never trained on. The trainer measures them after each epoch, which shows whether something is being learnt.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

FIELDS = ["comparison", "kind", "file", "split"]
BEFORE, REAL, ORDINARY = "before", "real", "ordinary"
OUTSIDE = "also repaired a PR outside the training part"
LATE = "made after the first scored PR opened"
NOT_BUILT = "its graph could not be built"


def choose(versions: Sequence[dict], fixes: Sequence[dict], rows: Sequence[dict],
           scored: str) -> Tuple[List[dict], dict]:
    """The rows of the trainer's comparison file, and a record of what was used and what was left out.

    versions and fixes are versions.csv and fixes.csv of a fix-pairs build, rows the experiment's slice, and scored
    the split its models are compared on.
    """
    split = {row["key"]: row["split"] for row in rows}
    first = min(row["created_at"] for row in rows if row["split"] == scored)
    train = {key for key, part in split.items() if part == "train"}
    allowed = {"train": train}
    if scored != "val":
        allowed["val"] = train | {key for key, part in split.items() if part == "val"}
    fix_of = {row["fix"]: row for row in fixes}
    before: Dict[str, str] = {}
    edits: Dict[Tuple[str, str], Dict[str, List[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in versions:
        if row["kind"] == BEFORE:
            before[row["key"]] = row["file"]
        else:
            edits[(row["key"], row["fix"])][row["kind"]].append(row)

    chosen, record = [], {"first_scored_pr_opened": first}
    for part in allowed:
        record[part] = {"fixes": 0, "used": 0, "prs": set(), "prs_with_an_ordinary_commit": set(),
                        "ordinary_commits_made_too_late": 0, "left_out": {}}
    for (key, fix), kinds in sorted(edits.items()):
        part = split.get(key)
        if part not in allowed:
            continue
        mine = record[part]
        mine["fixes"] += 1
        reason = None
        if len(kinds.get(REAL, ())) != 1:
            reason = NOT_BUILT
        elif not set(fix_of[fix]["prs"].split()) <= allowed[part]:
            reason = OUTSIDE
        elif fix_of[fix]["made"] >= first:
            reason = LATE
        if reason:
            mine["left_out"][reason] = mine["left_out"].get(reason, 0) + 1
            continue
        mine["used"] += 1
        mine["prs"].add(key)
        ordinary = kinds.pop(ORDINARY, [])
        in_time = [row for row in ordinary if row["made"] < first]
        mine["ordinary_commits_made_too_late"] += len(ordinary) - len(in_time)
        if in_time:
            mine["prs_with_an_ordinary_commit"].add(key)
            kinds[ORDINARY] = [row for row in in_time if int(row["own_removed"])] or in_time
        name = f"{key} {fix[:12]}"
        chosen.append({"comparison": name, "kind": BEFORE, "file": before[key], "split": part})
        for kind, each in sorted(kinds.items()):
            chosen += [{"comparison": name, "kind": "fix" if kind == REAL else kind, "file": row["file"],
                        "split": part} for row in each]
    for part in allowed:
        record[part] = {name: len(value) if isinstance(value, set) else value for name, value in record[part].items()}
    return chosen, record
