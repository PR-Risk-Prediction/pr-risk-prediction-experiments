"""The experiment tracker: the plan is sound, and statuses and results come from the harness, never from the plan."""

import os
import shutil
import time
from pathlib import Path

import pytest

import tracker
from modelstudy import runner, score
from modelstudy.config import Local, load_experiment
from ms_helpers import local_for, make_export, write_experiment


def quiet(*_):
    pass


def plan_for(**model):
    """A one-model plan on the toy experiment."""
    return {"steps": [], "models": [{"id": "X1", "name": "x", "group": "g", "experiment": "exp", "cell": "by-size",
                                     "role": "Reference", "status": "Planned", "note": "", "beats": [], **model}]}


@pytest.fixture()
def setup(tmp_path):
    make_export(tmp_path / "data")
    local = local_for(tmp_path)
    return tmp_path, local, load_experiment(write_experiment(tmp_path, phase="selection"), local=local)


def follow(tmp, local, **model):
    return tracker.collect(plan_for(**model), local, experiments=tmp, results=tmp / "results")["models"][0]


def test_the_plan_is_sound():
    plan = tracker.read_plan()
    machine = Local({"paths": {"pr_risk_main": "PR_Risk_Main"}}, root=Path("/machine"))
    assert tracker.plan_problems(plan, local=machine) == []
    by_id = {m["id"]: m for m in plan["models"]}
    assert by_id["F1"]["group"] == "1. File window" and by_id["F1"]["layers"] == 2       # from its group
    assert by_id["R1"]["seeds"] == "42"                                                  # its own value wins


def test_mistakes_in_the_plan_are_named(setup):
    tmp, local, _ = setup
    plan = plan_for(status="Almost", beats=["R9"], cell="no-such-cell", colour="red")
    found = " ".join(tracker.plan_problems(plan, tmp, local))
    for text in ("unknown status 'Almost'", "compared with R9", "no cell called no-such-cell", "['colour']"):
        assert text in found


def test_status_follows_the_builds_and_runs(setup):
    tmp, local, experiment = setup
    assert follow(tmp, local, status="Waiting")["status"] == "Waiting"         # nothing has started: the plan's word
    runner.build(experiment, local, echo=quiet)
    assert follow(tmp, local)["status"] == "Ready to run"
    assert follow(tmp, local, status="Waiting")["status"] == "Waiting"         # a person's hold stays until it runs
    out = runner.runs_dir(experiment, local) / "by-size" / "seed42"
    out.mkdir(parents=True)
    log = out / "train.log"
    log.write_text("epoch 1", encoding="utf-8")
    assert follow(tmp, local)["status"] == "Running"
    old = time.time() - 2 * tracker.ACTIVE
    os.utime(log, (old, old))
    stopped = follow(tmp, local, note="A note.")
    assert stopped["status"] == "Failed" and stopped["note"].startswith("A note. See train.log")
    assert "results" not in stopped


def test_results_come_from_the_scorer_and_only_for_finished_models(setup):
    tmp, local, experiment = setup
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    model = follow(tmp, local)
    assert model["status"] == "Done"
    want = score.score(experiment, local, echo=quiet)["cells"]["by-size"]["val"]["roc_auc"]["mean"]
    assert model["results"]["val"] == pytest.approx(want) and model["results"]["seeds"] == 1
    assert "test" not in model["results"]                                      # a selection phase reads no test
    assert follow(tmp, local, cell=None)["status"] == "Done"                   # the whole experiment

    write_experiment(tmp, phase="selection", sign=1)                           # the candidate's settings change
    changed = follow(tmp, local, cell="smallest-first")
    assert changed["status"] == "Ready to run" and "changed after it ran" in changed["note"]
    assert "results" not in changed


def test_the_tracker_never_scores_a_test_phase(setup):
    tmp, local, experiment = setup
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    final = load_experiment(write_experiment(tmp, phase="test"), local=local)
    assert tracker.summary_of(final, local) is None
    assert not (runner.runs_dir(final, local) / "scores").exists()
    score.score(final, local, reps=20, echo=quiet)                             # the person's decision
    model = follow(tmp, local)
    assert 0 <= model["results"]["low"] <= model["results"]["test"] <= model["results"]["high"] <= 1


def test_scores_kept_in_git_stand_in_for_runs_made_elsewhere(setup):
    tmp, local, experiment = setup
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    root, summary = runner.runs_dir(experiment, local), score.score(experiment, local, echo=quiet)
    assert not (tmp / "results").exists()                                      # only this area's experiments are kept
    assert score.publish(experiment, root, {**summary, "missing_runs": ["by-size/seed43"]}, tmp / "results") is None
    kept = score.publish(experiment, root, summary, tmp / "results")
    assert (kept / "predictions" / "by-size" / "seed42.csv").is_file()
    here = follow(tmp, local)
    shutil.rmtree(root)                                                        # a machine that never ran it
    there = follow(tmp, local)
    assert there["status"] == "Done" and there["results"]["val"] == pytest.approx(here["results"]["val"])


def test_runs_copied_from_another_machine_count(setup):
    tmp, local, experiment = setup
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    for folder in set(runner.build_folders(experiment, local).values()):
        (folder / "build.json").unlink()                                       # the builds stayed there
    assert follow(tmp, local)["status"] == "Done"
