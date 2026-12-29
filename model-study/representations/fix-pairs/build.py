"""The graphs of buggy training PRs before and after a later bug fix, and after other edits of about the same size.

    params:
      source   the method graphs the model trains on, as "@<representation>"
      cases    the edited files, as "@<representation>" (representations/fix-cases)

Every edited PR is built again from its files, as the fix replay does it (tools/fix-replay/rebuild.py and scoring.py):
the numbers of the PR, its commits, files and methods, and the CodeBERT embeddings of the changed diffs. A PR whose
rebuild without an edit is not its stored graph is left out, with the reason in index.csv.

    versions.csv    one row per graph: key, fix, kind, n, the lines added, the PR's own and older lines taken out, when
                    an ordinary commit was made (the latest one, if its files come from several), and the file. The
                    kind is before (the PR as it was), real, random or ordinary
    fixes.csv       when each fix was made and which PRs it repaired, from fix-cases
    graphs/         the graphs, as PR_Risk_Main writes them

No comparison is chosen here: models/hetero-gnn-compared takes those its training part allows. It needs a GPU.
MS_WORKERS sets the number of processes that rebuild graphs (default 4, each about 0.6 GB).
"""

import csv
import os
import pickle
import shutil
import sys
import time

from mskit.embed import CodeBert
from mskit.graphs import source_graphs
from mskit.outputs import write_build, write_index
from mskit.spec import load

TOOL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "fix-replay")
FIELDS = ["key", "fix", "kind", "n", "added", "own_removed", "older_removed", "made", "file"]
SAME, BEFORE = "same", "before"
KINDS = (SAME, "real", "random", "ordinary")    # the PR's own change taken back is no edit to learn from
PRS_PER_BATCH = 20                              # PRs embedded together


def file_name(key, item):
    """Where a graph goes, from the build folder: one folder per PR."""
    repo, _, pr = key.partition("#")
    name = BEFORE if item["kind"] == SAME else f"{item['fix'][:12]}_{item['kind']}{item['n']}"
    return f"graphs/{repo.replace('/', '_')}/PR_{pr}/{name}.pkl"


def main():
    started = time.time()
    spec = load()
    if not spec.param("source") or not spec.param("cases"):
        raise SystemExit('params.source and params.cases must be set: source = "@methods", cases = "@fix-cases"')
    sys.path.insert(0, os.path.abspath(TOOL))
    import cases

    import scoring
    files, _ = source_graphs(spec.param("source"))
    with open(os.path.join(spec.param("cases"), "ordinary.csv"), newline="", encoding="utf-8") as f:
        dates = {row["commit"]: row["made"] for row in csv.DictReader(f)}
    groups, sizes, made_at, status = {}, {}, {}, {}
    for key, group in cases.read(spec.param("cases")):
        if key not in files:
            status[key] = "no graph in the source"
            continue
        groups[key] = [case for case in group if case["kind"] in KINDS]
        sizes.update({(key, case["fix"], case["kind"], case["n"]): case["size"] for case in groups[key]})
        made_at.update({(key, case["fix"], case["kind"], case["n"]): max(dates[c] for c in case["source"].split())
                        for case in groups[key] if case["kind"] == "ordinary"})
    print(f"{len(groups)} PRs with {sum(map(len, groups.values()))} graphs to build", flush=True)

    bert = CodeBert()
    rows, not_built, worst, pending = [], {}, 0.0, []

    def flush():
        nonlocal worst
        good = [item for made in pending for item in made if not item["problem"]]
        scoring.embed(good, bert)
        for made in pending:
            key = made[0]["key"]
            same = next(item for item in made if item["kind"] == SAME)
            problem = same["problem"]
            if not problem:
                difference = scoring.embedding_difference(same, files[key])
                if difference > scoring.EMBEDDING_TOLERANCE:
                    problem = f"embeddings differ by {difference:.4f}"
                else:
                    worst = max(worst, difference)
            status[key] = problem or "ok"
            if problem:
                continue
            for item in made:
                if item["problem"]:
                    not_built[f"{item['kind']}: {item['problem']}"] = \
                        not_built.get(f"{item['kind']}: {item['problem']}", 0) + 1
                    continue
                name = file_name(key, item)
                path = os.path.join(spec.out, name)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    pickle.dump(item["graph"], f, protocol=pickle.HIGHEST_PROTOCOL)
                this = (key, item["fix"], item["kind"], item["n"])
                size = sizes[this]
                rows.append({"key": key, "fix": item["fix"], "kind": BEFORE if item["kind"] == SAME else item["kind"],
                             "n": item["n"], "added": size[0], "own_removed": size[1], "older_removed": size[2],
                             "made": made_at.get(this, ""), "file": name})
        pending.clear()

    workers = int(os.environ.get("MS_WORKERS", 4))
    for made in scoring.rebuilt_prs(spec["export"], os.environ["PRRISK_MAIN"], groups, files, workers):
        pending.append(made)
        if len(pending) >= PRS_PER_BATCH:
            flush()
    if pending:
        flush()

    with open(os.path.join(spec.out, "versions.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(os.path.join(spec.param("cases"), "fixes.csv"), os.path.join(spec.out, "fixes.csv"))
    kinds = {kind: sum(1 for row in rows if row["kind"] == kind) for kind in (BEFORE, *KINDS[1:])}
    counts = write_index(spec.out, [{"key": key, "status": why} for key, why in sorted(status.items())])
    write_build(spec.out, counts, started, versions=kinds, not_built=not_built,
                largest_embedding_difference=worst, device=str(bert.device))
    print(f"{counts}, {kinds}, largest embedding difference {worst:.1e}", flush=True)


if __name__ == "__main__":
    main()
