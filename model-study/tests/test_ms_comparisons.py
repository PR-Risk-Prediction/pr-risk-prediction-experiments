"""Learning from real fixes: which fixes a run may use (models/hetero-gnn-compared), the two builders that make their
graphs, and the harness's side of it. PR_Risk_Main's trainer and its parser are stand-ins."""

import csv
import gzip
import importlib.util
import json
import lzma
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from modelstudy import runner
from modelstudy.config import KIT, STUDY, ConfigError, Local, get_component, load_experiment
from ms_helpers import make_export

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def module(path: str):
    """A component's script as a module, under a name of its own."""
    path = STUDY / path
    spec = importlib.util.spec_from_file_location("ms_" + "_".join(path.with_suffix("").parts[-2:]).replace("-", "_"),
                                                  path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


choose = module("models/hetero-gnn-compared/choose.py")


# --------------------------------------------------------------------------- which fixes a run may use
def key(pr: int) -> str:
    return f"apache/kafka#{pr}"


def slice_rows():
    """PRs 1 to 4 train, 5 and 6 validate, 7 is scored and opened on 1 June."""
    parts = {1: "train", 2: "train", 3: "train", 4: "train", 5: "val", 6: "val", 7: "test"}
    return [{"key": key(pr), "split": part, "label": "1", "created_at": f"2020-0{min(pr, 6)}-01T00:00:00Z"}
            for pr, part in parts.items()]


def versions(*pairs, ordinary=()):
    """versions.csv: each (PR, fix) with the fix and two random edits, then ordinary commits as (PR, fix, own lines
    removed) or (PR, fix, own lines removed, when it was made)."""
    rows = [{"key": key(pr), "fix": "", "kind": "before", "n": 0, "own_removed": 0, "made": "",
             "file": f"PR_{pr}/before.pkl"} for pr in sorted({pr for pr, _ in pairs})]
    for pr, fix in pairs:
        rows += [{"key": key(pr), "fix": fix, "kind": kind, "n": n, "own_removed": 1, "made": "",
                  "file": f"PR_{pr}/{fix}_{kind}{n}.pkl"} for kind, n in (("real", 0), ("random", 0), ("random", 1))]
    rows += [{"key": key(pr), "fix": fix, "kind": "ordinary", "n": n, "own_removed": own,
              "made": when[0] if when else "2020-02-01T00:00:00Z", "file": f"PR_{pr}/{fix}_ordinary{n}.pkl"}
             for n, (pr, fix, own, *when) in enumerate(ordinary)]
    return rows


def fix(name, *prs, made="2020-02-01T00:00:00Z"):
    return {"fix": name, "made": made, "prs": " ".join(key(pr) for pr in prs)}


def test_a_fix_counts_only_if_its_prs_all_train_and_it_was_made_in_time():
    pairs = [(1, "good"), (2, "shared"), (3, "late"), (4, "wide")]
    fixes = [fix("good", 1), fix("shared", 2, 3), fix("late", 3, made="2020-06-01T00:00:00Z"), fix("wide", 4, 7)]
    rows, record = choose.choose(versions(*pairs), fixes, slice_rows(), "test")
    assert {row["comparison"] for row in rows} == {f"{key(1)} good", f"{key(2)} shared"}
    assert {row["split"] for row in rows} == {"train"}
    assert record["train"] == {"fixes": 4, "used": 2, "prs": 2, "prs_with_an_ordinary_commit": 0,
                               "ordinary_commits_made_too_late": 0, "left_out": {choose.LATE: 1, choose.OUTSIDE: 1}}
    assert record["first_scored_pr_opened"] == "2020-06-01T00:00:00Z"
    mine = [(row["kind"], row["file"]) for row in rows if row["comparison"] == f"{key(1)} good"]
    assert mine == [("before", "PR_1/before.pkl"), ("random", "PR_1/good_random0.pkl"),
                    ("random", "PR_1/good_random1.pkl"), ("fix", "PR_1/good_real0.pkl")]


def test_a_scored_pr_is_never_used_and_validation_prs_are_only_measured():
    pairs = [(1, "a"), (5, "b"), (6, "c"), (7, "d")]
    fixes = [fix("a", 1), fix("b", 1, 5), fix("c", 6, 7), fix("d", 7)]
    rows, record = choose.choose(versions(*pairs), fixes, slice_rows(), "test")
    assert {(row["comparison"], row["split"]) for row in rows} == {(f"{key(1)} a", "train"), (f"{key(5)} b", "val")}
    assert record["val"]["left_out"] == {choose.OUTSIDE: 1} and record["val"]["fixes"] == 2


def test_when_the_validation_prs_are_scored_they_give_no_comparison():
    rows, record = choose.choose(versions((1, "a"), (5, "b")), [fix("a", 1), fix("b", 5)], slice_rows(), "val")
    assert {row["split"] for row in rows} == {"train"} and "val" not in record
    assert record["first_scored_pr_opened"] == "2020-05-01T00:00:00Z"


def test_ordinary_commits_that_take_out_own_lines_go_first():
    both = [(1, "a", 0), (1, "a", 2), (2, "b", 0)]
    rows, record = choose.choose(versions((1, "a"), (2, "b"), ordinary=both), [fix("a", 1), fix("b", 2)],
                                 slice_rows(), "test")
    taken = [row["file"] for row in rows if row["kind"] == "ordinary"]
    assert taken == ["PR_1/a_ordinary1.pkl", "PR_2/b_ordinary2.pkl"]
    assert record["train"]["prs_with_an_ordinary_commit"] == 2


def test_an_ordinary_commit_has_to_be_made_before_the_first_scored_pr_opened():
    """A later one could also be put onto a scored PR by the replay. The fix itself stays, with its other edits."""
    late = "2020-06-01T00:00:00Z"               # when PR 7 opened
    commits = [(1, "a", 0), (1, "a", 2, late), (2, "b", 1, late)]
    rows, record = choose.choose(versions((1, "a"), (2, "b"), ordinary=commits), [fix("a", 1), fix("b", 2)],
                                 slice_rows(), "test")
    assert [row["file"] for row in rows if row["kind"] == "ordinary"] == ["PR_1/a_ordinary0.pkl"]
    assert record["train"]["ordinary_commits_made_too_late"] == 2
    assert record["train"]["prs_with_an_ordinary_commit"] == 1 and record["train"]["used"] == 2
    assert {row["kind"] for row in rows if row["comparison"] == f"{key(2)} b"} == {"before", "fix", "random"}


def test_a_fix_whose_graph_could_not_be_built_is_left_out():
    made = [row for row in versions((1, "a"), (2, "b")) if (row["fix"], row["kind"]) != ("a", "real")]
    rows, record = choose.choose(made, [fix("a", 1), fix("b", 2)], slice_rows(), "test")
    assert {row["comparison"] for row in rows} == {f"{key(2)} b"}
    assert record["train"]["left_out"] == {choose.NOT_BUILT: 1}


# --------------------------------------------------------------------------- the model's script
TRAINER = '''
import argparse, csv, json, os
p = argparse.ArgumentParser()
for name in ("graph_dir", "pr_split_dir", "checkpoint_dir", "comparisons", "comparison_weight", "readout"):
    p.add_argument("--" + name)
args, _ = p.parse_known_args()
rows = []
for split in ("val", "test"):
    with open(os.path.join(args.pr_split_dir, "apache_kafka", split + ".csv"), newline="") as f:
        rows += [{"split": split, "pr_number": r["pr_number"], "label": r["label"], "prob_buggy": 0.5}
                 for r in csv.DictReader(f)]
with open(os.path.join(args.checkpoint_dir, "predictions.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, ["split", "pr_number", "label", "prob_buggy"]); w.writeheader(); w.writerows(rows)
listed = list(csv.DictReader(open(args.comparisons, newline="")))
json.dump({"best_epoch": 3, "comparisons": {"weight": float(args.comparison_weight), "listed": len(listed)}},
          open(os.path.join(args.checkpoint_dir, "run.json"), "w"))
'''


def test_the_model_trains_hetero_gnn_with_the_chosen_comparisons(tmp_path):
    training = tmp_path / "main" / "HeterogeneousGraphBuilding" / "graph_training"
    training.mkdir(parents=True)
    (training / "train_gnn.py").write_text(TRAINER, encoding="utf-8")
    (training / "comparisons.py").write_text("", encoding="utf-8")
    pairs, graphs, out = tmp_path / "pairs", tmp_path / "graphs", tmp_path / "run" / "seed42"
    for folder in (pairs, graphs, out):
        folder.mkdir(parents=True)
    (graphs / "build.json").write_text(json.dumps({"graphs": str(graphs)}), encoding="utf-8")

    def table(path, rows):
        runner.write_csv(path, rows, list(rows[0]))
    table(pairs / "versions.csv", versions((1, "a"), (5, "b")))
    table(pairs / "fixes.csv", [fix("a", 1), fix("b", 5)])
    table(tmp_path / "slice.csv", [{**row, "repo": "apache/kafka", "pr": row["key"].split("#")[1]}
                                   for row in slice_rows()])
    spec = {"kind": "train", "phase": "selection", "scored": "test", "seed": 42, "slice": str(tmp_path / "slice.csv"),
            "params": {"comparison_weight": 0.3, "readout": "per_type", "code_check": False}, "out": str(out),
            "inputs": [{"name": "methods", "builder": "pr-extras", "dir": str(graphs)},
                       {"name": "fix-pairs", "builder": "fix-pairs", "dir": str(pairs)}]}
    (out / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    folder = STUDY / "models" / "hetero-gnn-compared"
    done = subprocess.run([sys.executable, "train.py", "--spec", str(out / "spec.json")], cwd=folder,
                          env={**os.environ, "PRRISK_MAIN": str(tmp_path / "main"),
                               "PYTHONPATH": os.pathsep.join([str(folder), str(KIT)])}, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "finished" and run["best_epoch"] == 3
    assert run["comparisons"] == {"weight": 0.3, "listed": 8} and run["fixes"]["train"]["used"] == 1
    listed = runner.read_csv(out / "comparisons.csv")
    assert Path(listed[0]["file"]) == pairs / "PR_1" / "before.pkl" and set(listed[0]) == set(choose.FIELDS)
    assert runner.check_predictions(out / "predictions.csv", runner.read_csv(tmp_path / "slice.csv")) == []
    # the wrapped trainer gets the graphs alone
    assert [i["name"] for i in json.loads((out / "gnn-spec.json").read_text(encoding="utf-8"))["inputs"]] == ["methods"]


# --------------------------------------------------------------------------- fix-cases
def git(folder, *args, when="2020-01-01T10:00:00+02:00"):
    env = {**os.environ, "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(folder), *args],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@needs_git
def test_a_fixs_date_is_utc_like_a_prs(tmp_path):
    build = module("representations/fix-cases/build.py")
    git(tmp_path, "init", "-q")
    shas = []
    for when in ("2020-01-01T10:00:00+02:00", "2019-12-31T23:30:00-05:00"):
        git(tmp_path, "commit", "-q", "--allow-empty", "-m", "x", when=when)
        shas.append(git(tmp_path, "rev-parse", "HEAD"))
    assert build.made(str(tmp_path), shas) == {shas[0]: "2020-01-01T08:00:00Z", shas[1]: "2020-01-01T04:30:00Z"}


def test_a_fix_names_every_pr_it_repaired(tmp_path):
    build = module("representations/fix-cases/build.py")
    with gzip.open(tmp_path / "lines.csv.gz", "wt", encoding="utf-8", newline="") as f:
        f.write("pr_number,path,origin_path,bug_fixing_commit\n7,A.java,A.java,f1\n9,B.txt,B.txt,f1\n7,A.java,A.java,f2\n")
    assert build.repaired(str(tmp_path / "lines.csv.gz"), "apache/kafka") == {"f1": {key(7), key(9)}, "f2": {key(7)}}


@needs_git
def test_the_harness_accepts_the_record_of_a_build_with_fixes(tmp_path, monkeypatch):
    """The whole script with a stand-in for cases.make: its summary must not replace the record's own status."""
    build = module("representations/fix-cases/build.py")
    monkeypatch.syspath_prepend(str(STUDY / "tools" / "fix-replay"))
    import cases
    clone, out, table = tmp_path / "clone", tmp_path / "fix-cases-1", tmp_path / "lines.csv.gz"
    clone.mkdir()
    out.mkdir()
    git(clone, "init", "-q")
    git(clone, "commit", "-q", "--allow-empty", "-m", "a fix")
    sha = git(clone, "rev-parse", "HEAD")
    git(clone, "commit", "-q", "--allow-empty", "-m", "an ordinary commit", when="2020-03-01T10:00:00+02:00")
    commit = git(clone, "rev-parse", "HEAD")
    table.write_bytes(gzip.compress(f"pr_number,path,origin_path,bug_fixing_commit\n1,A.java,A.java,{sha}\n".encode()))
    asked = {}

    def make(spec, folder, workers):
        asked.update(spec)
        runner.write_csv(Path(folder) / "cohort.csv", [{"key": key(1), "fix": sha, "status": cases.REPLAYED},
                                                       {"key": key(2), "fix": sha, "status": "conflict"}],
                         cases.COHORT_FIELDS)
        with lzma.open(Path(folder) / "cases.jsonl.xz", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps({"key": key(1), "fix": sha, "kind": kind, "n": 0, "source": source}) + "\n"
                         for kind, source in (("real", ""), ("ordinary", f"{commit} {sha}")))
        return {"prs": 3, "status": {cases.REPLAYED: 1, "conflict": 1}, "seconds": 0.1}

    monkeypatch.setattr(cases, "make", make)
    rows = [{"key": key(pr), "repo": "apache/kafka", "pr": pr, "split": split, "label": label}
            for pr, split, label in ((1, "train", 1), (2, "train", 1), (3, "train", 1), (4, "train", 0), (5, "val", 1))]
    runner.write_csv(tmp_path / "index.csv", rows, list(rows[0]))
    (out / "spec.json").write_text(json.dumps({
        "kind": "build", "params": {}, "export": str(tmp_path), "keys": str(tmp_path / "index.csv"),
        "clones": {"apache/kafka": str(clone)}, "fixes": str(table), "out": str(out)}), encoding="utf-8")
    monkeypatch.setenv("PRRISK_MAIN", str(tmp_path / "main"))
    monkeypatch.setattr(sys, "argv", ["build.py", "--spec", str(out / "spec.json")])
    build.main()
    record = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert record["status"] == "finished" and record["summary"]["status"] == {cases.REPLAYED: 1, "conflict": 1}
    (out / "build.json").write_text(json.dumps({**record, "identity": {}}), encoding="utf-8")     # the harness adds it
    assert runner.is_built(out) and asked["prs"] == [key(1), key(2), key(3)]
    assert runner.coverage(out) == {key(1): "ok", key(2): "no later fix can be put on",
                                    key(3): "no later fix to a source file"}
    assert runner.read_csv(out / "fixes.csv") == [{"fix": sha, "made": "2020-01-01T08:00:00Z", "prs": key(1)}]
    assert {row["commit"]: row["made"] for row in runner.read_csv(out / "ordinary.csv")} == {
        sha: "2020-01-01T08:00:00Z", commit: "2020-03-01T08:00:00Z"}


def test_the_replay_takes_the_cases_of_its_prs_out_of_a_build(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(STUDY / "tools" / "fix-replay"))
    import cases
    built, out = tmp_path / "fix-cases-1", tmp_path / "work"
    built.mkdir()
    made = [{"key": key(pr), "fix": fix, "kind": kind, "n": 0, "size": [1, 1, 0], "files": []}
            for pr in (1, 2, 3) for fix, kind in (("f", "real"), ("f", "random"), ("", "same"))]
    with lzma.open(built / "cases.jsonl.xz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(case) + "\n" for case in made)
    with open(built / "cohort.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cases.COHORT_FIELDS, restval="")
        writer.writeheader()
        writer.writerows([{"key": key(1), "fix": "f", "status": cases.REPLAYED},
                          {"key": key(3), "fix": "f", "status": cases.REPLAYED},
                          {"key": key(3), "fix": "g", "status": "conflict"}])
    (built / "cases.json").write_text('{"git": "git version 2"}', encoding="utf-8")
    info = cases.take(str(built), [key(3), key(4)], str(out))
    assert dict(cases.read(str(out))) == {key(3): [case for case in made if case["key"] == key(3)]}
    assert info == {"prs": 2, "prs_with_a_fix": 1, "fixes": 2, "status": {cases.REPLAYED: 1, "conflict": 1},
                    "replayed_prs": 1, "cases": {"real": 1, "random": 1, "same": 1}, "git": "git version 2",
                    "taken_from": "fix-cases-1"}


def test_every_graph_has_a_file_of_its_own():
    pytest.importorskip("numpy")
    build = module("representations/fix-pairs/build.py")
    items = [{"kind": "same", "fix": "", "n": 0}, {"kind": "real", "fix": "a" * 40, "n": 0},
             {"kind": "random", "fix": "a" * 40, "n": 0}, {"kind": "random", "fix": "a" * 40, "n": 1}]
    names = [build.file_name(key(5), item) for item in items]
    assert names == ["graphs/apache_kafka/PR_5/before.pkl", "graphs/apache_kafka/PR_5/aaaaaaaaaaaa_real0.pkl",
                     "graphs/apache_kafka/PR_5/aaaaaaaaaaaa_random0.pkl",
                     "graphs/apache_kafka/PR_5/aaaaaaaaaaaa_random1.pkl"]


# --------------------------------------------------------------------------- the harness
LEARNING = """
description = "a test"
dataset = "prism-kafka"
phase = "selection"
seeds = [42]

[split]
train = 0.4
val = 0.2
test = 0.2

[[representations]]
name = "graphs"
builder = "table"
params = { features = "size" }

[[representations]]
name = "fix-cases"
builder = "fix-cases"

[[cells]]
name = "m4"
model = "_template"
inputs = ["graphs"]
role = "reference"
params = { column = "total_churn" }
"""


@pytest.fixture
def learning(tmp_path):
    make_export(tmp_path / "data")
    table = tmp_path / "main" / "study" / "data" / "kafka_damaged_lines.csv.gz"
    table.parent.mkdir(parents=True)
    table.write_bytes(gzip.compress(b"pr_number,path,origin_path,bug_fixing_commit\n"))
    local = Local({"model-study": {"data": str(tmp_path / "data"), "runs": str(tmp_path / "runs"), "components": {
        "representations/fix-cases": {"python": sys.executable}}}, "paths": {"pr_risk_main": str(tmp_path / "main")}},
        root=tmp_path, source=None)
    path = tmp_path / "learning.toml"
    path.write_text(LEARNING, encoding="utf-8")
    return tmp_path, local, load_experiment(path, local=local)


def test_a_builder_that_reads_the_clone_gets_it_with_the_table_of_fixes(learning):
    tmp, local, experiment = learning
    assert experiment.problems() == []
    builder = get_component("fix-cases", "representation")
    folder = runner.build_dir(experiment, "fix-cases", local)
    with pytest.raises(ConfigError, match=r"there is none at .*kafka_repo.*copy the folder fix-cases-"):
        runner.build(experiment, local, only=["fix-cases"], echo=lambda *_: None)
    assert not folder.exists()
    (tmp / "main" / "repos" / "kafka_repo").mkdir(parents=True)
    given = runner.clones_for(builder, "fix-cases", folder, experiment, local)
    assert Path(given["clones"]["apache/kafka"]) == tmp / "main" / "repos" / "kafka_repo"
    assert Path(given["fixes"]) == tmp / "main" / "study" / "data" / "kafka_damaged_lines.csv.gz"
    assert runner.clones_for(get_component("table", "representation"), "graphs", folder, experiment, local) == {}


def test_the_table_of_fixes_and_the_replays_code_are_part_of_the_builds_name(learning, monkeypatch):
    tmp, local, experiment = learning
    before = {name: runner.build_dir(experiment, name, local) for name in experiment.representations}
    table = tmp / "main" / "study" / "data" / "kafka_damaged_lines.csv.gz"
    table.write_bytes(gzip.compress(b"another table"))
    after = {name: runner.build_dir(experiment, name, local) for name in experiment.representations}
    assert after["fix-cases"] != before["fix-cases"] and after["graphs"] == before["graphs"]
    builder = experiment.representations["fix-cases"].builder
    assert set(builder.uses) == {"tools/fix-replay/cases.py", "tools/fix-replay/edits.py"}
    assert runner.digest_code(get_component("table", "representation")) == \
        runner.digest_dir(STUDY / "representations" / "table")           # nothing used: older builds keep their names
    windows, linux = tmp / "w.py", tmp / "l.py"
    windows.write_bytes(b"a = 1\r\nb = 2\r\n")
    linux.write_bytes(b"a = 1\nb = 2\n")
    digests = []
    for path in (windows, linux):
        monkeypatch.setattr(type(builder), "uses", property(lambda self, path=path: {"tools/x.py": path}))
        digests.append(runner.digest_code(builder))
    assert digests[0] == digests[1] != runner.digest_dir(builder.dir)
    table.unlink()
    with pytest.raises(ConfigError, match="the table of later fixes .* does not exist"):
        runner.build_dir(experiment, "fix-cases", local)


def test_a_split_with_a_test_share_leaves_the_newest_prs_out(learning):
    tmp, local, experiment = learning
    rows = runner.split_again(runner.read_csv(tmp / "data" / "prism-kafka" / "export" / "index.csv"), experiment.split)
    assert [sum(r["split"] == s for r in rows) for s in ("train", "val", "test")] == [14, 8, 7] and len(rows) == 29
    everything = runner.split_again(runner.read_csv(tmp / "data" / "prism-kafka" / "export" / "index.csv"),
                                    {"train": 0.4, "val": 0.2})
    assert rows[:22] == everything[:22] and len(everything) == 36
    assert runner.scored_split(experiment) == "test"
    experiment.split = {**experiment.split, "test": 0.5}
    assert any("[split] needs train and val" in p for p in experiment.problems())


def test_components_name_real_files_under_uses(tmp_path):
    folder = tmp_path / "models" / "m"
    folder.mkdir(parents=True)
    (folder / "train.py").write_text("", encoding="utf-8")
    (folder / "component.toml").write_text(
        '[model]\ntrain = ["python", "train.py"]\nuses = ["models/m/train.py", "x.py"]\n', encoding="utf-8")
    assert get_component(str(folder)).problems() == ["[model] uses x.py, which does not exist"]
