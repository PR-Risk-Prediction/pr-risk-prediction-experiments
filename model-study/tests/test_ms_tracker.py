"""The experiment tracker: the plan is sound, and statuses and results come from the harness, never from the plan."""

import copy
import json
import math
import os
import shutil
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tracker
from modelstudy import runner, score
from modelstudy.config import Local, load_experiment, load_feature_spec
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


def test_mistakes_in_the_draft_are_named():
    plan = copy.deepcopy(tracker.read_plan())
    machine = Local({"paths": {"pr_risk_main": "PR_Risk_Main"}}, root=Path("/machine"))
    draft = plan["draft"]
    draft["keeps"][0]["left_out"].pop()
    draft["rules"][1]["cell"], draft["rules"][2]["spec"] = "no-such-cell", "draft-1"
    draft["rules"][3]["status"], draft["models"][0]["id"] = "Almost", "R9"
    next(m for m in draft["models"] if m["id"] == "M4")["with_41"]["cell"] = "methods-per_type-3"      # the draft's own
    found = " ".join(tracker.plan_problems(plan, local=machine))
    for text in ("Pull request: keeps 5 and leaves out 6 of 13", "no cell called no-such-cell",
                 "wording-back reads another feature list", "unknown status 'Almost'", "R9 is not a model of the plan",
                 "M4 with the 41 inputs: methods-per_type-3 reads another feature list"):
        assert text in found


def test_each_run_of_the_rules_puts_back_what_the_tab_says_was_left_out():
    draft = tracker.read_plan()["draft"]
    kept = load_feature_spec(draft["spec"])["keep"]
    for rule in ("Drop the wording", "Drop the author and the timing", "Drop the repeats"):
        spec = load_feature_spec(next(r["spec"] for r in draft["rules"] if r["rule"] == rule))["keep"]
        reasons = {"Drop the wording": {"Wording"}, "Drop the author and the timing": {"Author and timing"},
                   "Drop the repeats": {"Repeats", "Never vary"}}[rule]
        for item in draft["keeps"][:-1]:                                       # the line nodes keep everything
            left = {n for reason, names in item["left_out"] if reason in reasons for n in names}
            now = spec[item["type"]]
            back = left if now == "all" else set(now) - set(kept[item["type"]])
            assert back == left, (rule, item["node"])
    counts = [tracker.numbers_of(row["spec"], draft["keeps"]) for row in draft["rules"]]
    assert counts == [39, 0, 44, 47, 63, 80]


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


def draft_plan():
    """The toy experiment's two models, seen as the models of the plan and as the rows of the draft's tab."""
    def model(name, cell, beats):
        return {**plan_for(id=name, cell=cell, beats=beats)["models"][0]}

    def row(cell, **more):
        return {"experiment": "exp", "cell": cell, "spec": "draft-1", "status": "Planned", "note": "", **more}

    return {"steps": [], "models": [model("X1", "by-size", []), model("X2", "smallest-first", ["X1"])],
            "draft": {**{k: "" for k in ("title", "note", "beside", "rules_note", "simple_note")},
                      "models_notes": [""], "spec": "draft-1", "simple_models": "none.json", "keeps": [],
                      "rules": [row("by-size", rule="The draft", run=""),
                                row("smallest-first", rule="Drop", run="", fails="it gains", limit=0.02),
                                {"rule": "Whole", "run": "", "model": "X2", "spec": "draft-1", "limit": -0.02,
                                 "status": "Planned", "note": ""}],
                      "models": [row("smallest-first", id="X1"), row("smallest-first", id="X2")]}}


def test_the_draft_rows_carry_their_change_and_its_interval(setup):
    tmp, local, experiment = setup
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    for cell, turn in (("by-size", 1), ("smallest-first", 2)):                 # the toy models are perfect: blur them
        path = runner.runs_dir(experiment, local) / cell / "seed42" / "predictions.csv"
        rows = runner.read_csv(path)
        for i, r in enumerate(rows):
            r["score"] = 0.5 + 0.4 * math.sin(turn * i) + 0.2 * int(r["label"])
        runner.write_csv(path, rows, list(rows[0]))
    summary = score.score(experiment, local, echo=quiet)
    follow_all = {"experiments": tmp, "results": tmp / "results"}
    before = tracker.collect(draft_plan(), local, **follow_all)["draft"]
    assert before["rules"][1]["interval"] is None                              # git keeps no predictions yet
    score.publish(experiment, runner.runs_dir(experiment, local), summary, tmp / "results")

    draft = tracker.collect(draft_plan(), local, **follow_all)["draft"]
    first, second, whole = draft["rules"]
    assert whole["status"] == "Done" and whole["results"] == second["results"]                 # taken from X2
    change = second["results"]["val"] - first["results"]["val"]
    low, high = (float(x) for x in second["interval"].split(" to "))
    assert low < change < high and low + high == pytest.approx(2 * change, abs=0.0011)
    assert draft["models"][1]["interval"] == "+0.000 to +0.000"                 # X2 against itself

    plan = draft_plan()                                                        # a GNN: only against its own trainer
    for model in plan["models"]:
        model["layers"] = 3
    plan["draft"]["models"][0]["with_41"] = {"rule": "X1 with the 41 inputs", "experiment": "exp", "cell": "by-size",
                                             "spec": "seniors-41", "status": "Waiting", "note": ""}
    first_gnn, second_gnn = tracker.collect(plan, local, **follow_all)["draft"]["models"]
    assert first_gnn["with_41"]["status"] == "Done"
    assert first_gnn["interval"] == second["interval"]                          # the same two runs as the rule above
    assert second_gnn["interval"] is None                                       # no 41-input run in its trainer


def test_a_call_repeated_on_the_training_prs_shows_the_held_out_numbers(tmp_path):
    def cell(held_out):
        return {"seeds": [42, 43], "code_check": {}, "val": {"roc_auc": {"mean": 0.9, "sd": 0.0}},
                "test": {"roc_auc": {"mean": held_out, "sd": 0.02}}}

    summary = {"phase": "selection", "split": {"train": 0.55, "val": 0.15},     # as the scorer writes it
               "cells": {"draft": cell(0.70), "back": cell(0.74)}, "averaged": {"draft": 0.72, "back": 0.73},
               "paired": {"back - draft": {"difference": 0.04, "interval": [0.01, 0.07]}}}
    draft, back = tracker.results_of(summary, "draft"), tracker.results_of(summary, "back")
    assert draft["val"] == 0.70 and "against" not in draft
    assert back["val"] == 0.74 and back["against"]["draft"]["interval"] == [0.01, 0.07]

    plan = draft_plan()
    plan["draft"]["tests"] = [
        {"name": "again", "question": "", "title": "Again", "notes": ["a", "b", "c"], "rows": [
            {"rule": "The draft", "run": "", "cell": "draft", "spec": "draft-1", "status": "Done", "results": draft},
            {"rule": "Drop", "run": "", "cell": "back", "spec": "draft-1", "status": "Done", "results": back,
             "fails": "it gains", "limit": 0.02}]},
        {"name": "bar", "question": "", "title": "Bar", "base": "the simple model", "notes": ["a"], "rows": [
            {"rule": "Simple", "run": "", "cell": "lr", "spec": "draft-1", "numbers": 18, "status": "Done",
             "results": draft},
            {"rule": "Before", "run": "", "cell": "back", "spec": "draft-1", "status": "Done", "results": back},
            {"rule": "After", "run": "", "cell": "back", "spec": "draft-1", "status": "Done", "results": back,
             "passes": "it is above", "limit": 0}]}]
    tracker.compare_draft(plan, tmp_path)
    again, bar = (test["rows"] for test in plan["draft"]["tests"])
    assert again[1]["interval"] == "+0.010 to +0.070" and bar[1]["interval"] is None     # no pair with this first row
    page, (_, rules, (first, second), models) = Page(), tracker.draft_places(plan["draft"])
    tracker.write_draft(page, plan, {}, "Results", {"X1": 5, "X2": 6}, "G")
    assert rules + 3 + 5 == first                                               # two notes, a gap, a title, a header
    assert first + 2 + 6 == second and second + 3 + 4 == models                 # three notes and one, and the same
    assert page.cells[first, 7] == 0.70 and page.cells[first + 1, 8].endswith(f'G{first + 1}-$G${first},"")')
    assert page.cells[first + 1, 10] == f'=IF(ISNUMBER(H{first + 1}),IF(H{first + 1}>=0.02,"Fails","Holds"),"")'
    assert page.cells[first + 1, 12] == pytest.approx(0.01)
    assert page.cells[models, 1] == "X1"
    # a bar to pass: the runs beside it show their change too, and only a candidate gets a verdict
    assert page.cells[second, 4] == 18 and page.cells[second, 8] is None
    assert page.cells[second + 1, 8].endswith(f'-$G${second},"")') and page.cells[second + 1, 10] is None
    after = second + 2
    assert page.cells[after, 10] == (f'=IF(ISNUMBER(H{after}),IF(H{after}>0,"Passes",'
                                     f'IF(H{after}>=-0.01,"Close","Does not pass")),"")')
    assert "Change from the simple model" in tracker.test_header(plan["draft"]["tests"][1])


class Page:
    """Stands in for style.Sheet, which needs openpyxl: it remembers what is written where."""

    def __init__(self):
        self.cells, self.ws = {}, MagicMock()

    def put(self, row, col, value, *_, **__):
        self.cells[row, col] = value

    def __getattr__(self, name):
        return lambda *_, **__: None


def test_the_draft_tab_points_at_the_right_cells():
    plan = draft_plan()
    page, (_, rules, _, models) = Page(), tracker.draft_places(plan["draft"])
    tracker.write_draft(page, plan, {}, "Results", {"X1": 5, "X2": 6}, "G")
    assert page.cells[rules, 8] is None                                        # the draft is not compared with itself
    assert page.cells[rules + 1, 8].endswith(f'G{rules + 1}-$G${rules},"")')
    gains, loses = page.cells[rules + 1, 10], page.cells[rules + 2, 10]
    assert ">=0.02," in gains and "<0.03," in gains and ">0.01," in gains
    assert ">-0.02," in loses and "<-0.01," in loses and ">-0.03," in loses
    assert page.cells[models, 7].startswith("=IF(ISNUMBER(Results!$G$5)")
    assert page.cells[models, 10] == (f'=IF(AND(ISNUMBER(G{models}),ISNUMBER(I{models})),I{models}-G{models},"")')
    assert page.cells[models, 12] is None                                      # X1 has nothing to beat
    best = page.cells[models + 1, 12]                                          # X1 with the old inputs, and here
    assert f"COUNT(Results!$G$5,$I${models})=2" in best and f"MAX(Results!$G$5,$I${models})" in best

    for model in plan["models"]:                                               # GNNs: the change needs the new trainer
        model["layers"] = 3
    plan["draft"]["models"][0]["with_41"] = {"results": {"val": 0.7}}
    tracker.write_draft(page, plan, {}, "Results", {"X1": 5, "X2": 6}, "G")
    assert page.cells[models, 8] == 0.7 and page.cells[models + 1, 10] is None
    assert page.cells[models, 10] == (f'=IF(AND(ISNUMBER(H{models}),ISNUMBER(I{models})),I{models}-H{models},"")')
    assert f"COUNT(Results!$G$5,$H${models},$I${models})=3" in page.cells[models + 1, 12]


def replay_summary(reacts: bool) -> dict:
    kind = {"prs": 3, "edits": 4, "mean": -0.012, "interval": [-0.02, -0.004], "prs_falling": 0.25, "cleared": 0.0}
    against = {"difference": 0.002, "interval": [-0.001, 0.005], "p": 0.0004, "a12": 0.54}
    return {"cases": {"fixes": 9, "prs": 8, "prs_with_a_fix": 5, "status": {"replayed": 4}, "replayed_prs": 3},
            "kinds": {"real": kind, "random": kind}, "against": {"random": against}, "rule": {"reacts": reacts}}


def test_the_replay_tab_shows_what_the_tool_wrote(setup):
    tmp, local, _ = setup
    folder = tmp / "results" / "fix-replay" / "exp.cell"
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps(replay_summary(reacts=False)), encoding="utf-8")
    replay = {**copy.deepcopy(tracker.read_plan()["replay"]),
              "sets": [{"run": "not-there", "name": "n"}, {"run": "exp.cell", "name": "n"}]}
    tracker.collect({**plan_for(), "replay": replay}, local, experiments=tmp, results=tmp / "results")

    page = Page()
    page.pill = lambda row, col, value, kind: page.put(row, col, (value, kind))
    tracker.write_replay(page, replay)
    assert page.cells[8, 1] == "Real fixes" and page.cells[8, 5] == -0.012         # the set without results is skipped
    assert page.cells[8, 6] == "-0.0200 to -0.0040" and page.cells[8, 9] is None   # not compared with itself
    assert page.cells[9, 9] == 0.002 and page.cells[9, 11] == "below 0.001"
    assert page.cells[10, 2] == ("No", "red")                                      # kinds the replay lacks take no row


def test_a_replay_without_results_is_named():
    plan = {**plan_for(), "replay": {"sets": [{"run": "no-such.replay", "name": "n"}]}}
    assert "no-such.replay has no summary.json" in " ".join(tracker.plan_problems(plan))
