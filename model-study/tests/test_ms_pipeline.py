"""The harness end to end on a tiny export, with standard-library components only: build, slice, train,
import, score, and the caching rules."""

import csv
import json

import pytest

from modelstudy import metrics as M
from modelstudy import runner, score
from modelstudy.config import ConfigError, load_experiment
from ms_helpers import local_for, make_export, write_experiment


@pytest.fixture()
def setup(tmp_path):
    make_export(tmp_path / "data")
    return tmp_path, local_for(tmp_path)


def quiet(*_):
    pass


def test_build_train_and_score(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp), local=local)
    assert experiment.problems() == []
    folders = runner.build(experiment, local, echo=quiet)
    assert all(runner.is_built(f) for f in folders.values())
    failed = runner.train(experiment, local, echo=quiet)
    assert failed == []
    root = runner.runs_dir(experiment, local)
    rows = runner.read_csv(root / "slice.csv")
    assert len(rows) == 59                                  # one PR has an unresolved change
    assert "apache/kafka#1005" not in {r["key"] for r in rows}

    summary = score.score(experiment, local, reps=50, echo=quiet)
    test = [r for r in rows if r["split"] == "test"]
    want = M.roc_auc([int(r["label"]) for r in test], [float(r["total_churn"]) for r in test])
    assert summary["cells"]["by-size"]["test"]["roc_auc"]["mean"] == pytest.approx(want)
    decision = summary["selection"]["decisions"]["smallest-first"]
    assert decision["passes"] is False and summary["selection"]["selected"] is None
    assert decision["gains"]["by-size"] < 0
    assert (root / "scores" / "summary.md").is_file()
    assert "smallest-first - by-size" in summary["paired"]


def test_selection_phase_never_reads_test(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp, phase="selection"), local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    summary = score.score(experiment, local, echo=quiet)
    assert "test" not in summary["cells"]["by-size"]
    assert "intervals" not in summary
    text = (runner.runs_dir(experiment, local) / "scores" / "summary.md").read_text(encoding="utf-8")
    assert "## Test" not in text


def test_builds_and_runs_are_reused_and_stale_runs_refused(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp), local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    said = []
    runner.build(experiment, local, echo=said.append)
    assert all("built already" in line for line in said)
    said.clear()
    assert runner.train(experiment, local, echo=said.append) == []
    assert any("done already" in line for line in said)

    changed = load_experiment(write_experiment(tmp, sign=1), local=local)    # the candidate's params changed
    failed = runner.train(changed, local, echo=quiet)
    assert failed == ["smallest-first/seed42"]
    assert runner.train(changed, local, force=True, echo=quiet) == []


def test_a_new_param_makes_a_new_build_folder(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp), local=local)
    rep = experiment.representations["size"]
    before = runner.build_dir(rep, local, experiment.dataset)
    rep.params = {"features": "review"}
    assert runner.build_dir(rep, local, experiment.dataset) != before


def test_review_set_leaves_out_merge_time_and_later_columns(setup):
    tmp, local = setup
    path = tmp / "review.toml"
    text = write_experiment(tmp).read_text(encoding="utf-8")
    path.write_text(text.replace('features = "size"', 'features = "review"'), encoding="utf-8")
    experiment = load_experiment(path, local=local)
    folder = runner.build(experiment, local, only=["size"], echo=quiet)["size"]
    header = next(csv.reader(open(folder / "table.csv", encoding="utf-8")))
    assert "pr_merged_at" not in header and "author_followers" not in header
    assert {"total_churn", "stored_files", "num_commits", "bug_fix"} <= set(header)


def test_imports_convert_pr_risk_main_predictions(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp), local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    rows = runner.read_csv(runner.runs_dir(experiment, local) / "slice.csv")
    source = tmp / "elsewhere"
    source.mkdir()
    with open(source / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "pr_number", "label", "prob_buggy"])
        for r in rows:
            if r["split"] != "train":
                writer.writerow([r["split"], r["pr"], r["label"], "0.5"])
    (source / "run.json").write_text(json.dumps({"git_sha": "abc", "seed": 42}), encoding="utf-8")
    out = runner.import_run(experiment, experiment.cell("by-size"), 42, source, rows, local)
    converted = runner.read_csv(out / "predictions.csv")
    assert converted[0]["key"].startswith("apache/kafka#")
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["source_run"]["git_sha"] == "abc"

    rows.append({"key": "apache/kafka#99999", "split": "test", "label": "1"})
    with pytest.raises(ConfigError, match="has no score"):
        runner.import_run(experiment, experiment.cell("by-size"), 42, source, rows, local)


def test_expected_values_are_checked(setup):
    tmp, local = setup
    path = write_experiment(tmp)
    path.write_text(path.read_text(encoding="utf-8") + '\n[expect]\n"by-size" = 0.1\n', encoding="utf-8")
    experiment = load_experiment(path, local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    summary = score.score(experiment, local, reps=20, echo=quiet)
    assert summary["expect"]["by-size"]["passes"] is False
