"""The experiment tracker: the plan is sound, and statuses and results come from the harness, never from the plan."""

import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tracker
from modelstudy import runner, score
from modelstudy.config import STUDY, Local, load_experiment, load_feature_spec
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


def test_the_trial_table_says_what_each_way_of_learning_fails_on(setup):
    tmp, local, _ = setup
    results = tmp / "results"

    def write(run, summary):
        (results / run).mkdir(parents=True)
        (results / run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")

    def scored(mean):
        return {"seeds": [42, 43], "test": {"roc_auc": {"mean": mean, "sd": 0.01}}, "code_check": {}}

    def replayed(**parts):
        found = replay_summary(reacts=not parts)
        found["against"]["ordinary"] = found["against"]["random"]
        found["rule"].update({"falls": True, "falls_more_than_random": True, "falls_more_than_ordinary": True, **parts})
        return found

    write("exp", {"phase": "selection", "split": {"train": 0.5}, "rule": {"min_gain": -0.02}, "paired": {},
                  "cells": {"labels": scored(0.73), "good": scored(0.72), "bad": scored(0.7)}})
    write("fix-replay/exp.labels", replayed(falls=False))
    write("fix-replay/exp.good", replayed())
    write("fix-replay/exp.bad", replayed(falls_more_than_ordinary=False))
    trial = {"experiment": "exp", "title": "t", "note": "n", "question": "q",
             "rows": [["labels", "The labels alone"], ["good", "Good"], ["bad", "Bad"], ["unscored", "Not there"]]}
    replay = {**copy.deepcopy(tracker.read_plan()["replay"]), "sets": [], "trial": trial}
    tracker.collect({**plan_for(), "replay": replay}, local, experiments=tmp, results=results)

    page = Page()
    page.pill = lambda row, col, value, kind: page.put(row, col, (value, kind))
    tracker.write_replay(page, replay)
    first = 8
    assert page.cells[first, 2] == "A real fix does not clearly lower the score."
    assert page.cells[first, 3] == 0.73 and page.cells[first, 4] is None           # not compared with itself
    assert page.cells[first + 1, 2] == "Nothing" and page.cells[first + 1, 4] == pytest.approx(-0.01)
    assert page.cells[first + 2, 2] == ("It loses more than 0.02 ROC-AUC. "
                                        "It does not fall clearly more than for ordinary commits.")
    assert page.cells[first + 3, 2] == ("Yes", "green")                            # one without results has no row
    trial["rows"].pop(1)
    tracker.write_replay(page, replay)
    assert page.cells[first + 2, 2] == ("No", "red")


def test_the_code_graph_replays_say_what_each_model_fails_on():
    def replayed(prs, **rule):
        side = {"prs": prs - 1, "difference": 0.02, "interval": [0.01, 0.03], "p": 0.0004, "a12": 0.6}
        return {"kinds": {"real": {"prs": prs, "mean": 0.01, "interval": [-0.01, 0.03]}},
                "against": {"random": side, "ordinary": {**side, "a12": 0.5}},
                "rule": {"falls": True, "falls_more_than_random": True, "falls_more_than_ordinary": True, **rule}}
    graphs = {"title": "t", "note": "n", "question": "q",
              "rows": [["a", "First"], ["b", "Second"], ["c", "Not there"]],
              "replays": {"a": replayed(9, falls=False, falls_more_than_random=False), "b": replayed(5), "c": None}}
    page = Page()
    page.pill = lambda row, col, value, kind: page.put(row, col, (value, kind))
    end = tracker.write_graphs(page, 1, graphs)
    row = [page.cells.get((4, col)) for col in range(1, 13)]
    assert row[:5] == ["First", "A real fix does not clearly lower the score. "
                       "It does not fall clearly more than for random edits.", 9, 8, 0.01]
    assert row[6:9] == [0.02, "below 0.001", 0.02] and row[11] == 0.5          # against random, then ordinary
    assert page.cells[5, 2] == "Nothing" and page.cells[6, 2] == ("Yes", "green") and end == 8
    graphs["rows"].pop(1)
    tracker.write_graphs(page, 1, graphs)
    assert page.cells[5, 2] == ("No", "red")


def test_mistakes_in_the_table_of_inputs_are_named():
    plan = copy.deepcopy(tracker.read_plan())
    inputs, keeps = plan["inputs"], plan["draft"]["keeps"]
    assert tracker.input_problems(inputs, keeps) == []
    by_type = {node["type"]: node for node in inputs["nodes"]}
    by_type["pr"]["rows"].pop()
    by_type["stmt"]["rows"].pop()
    by_type["file"]["rows"][1]["reach"] = "Perhaps"
    inputs["left_out"].pop("Repeats")
    inputs["moves"] = "graph-inputs/not-there.json"
    found = " ".join(tracker.input_problems(inputs, keeps))
    for text in ("Pull request: its rows are not the inputs", "Line: its rows are not the inputs",
                 "unknown label 'Perhaps'", "not the draft's", "not-there.json is missing"):
        assert text in found


def test_the_line_rows_are_the_columns_of_a_line_node():
    sys.path.insert(0, str(STUDY / "representations" / "code-lines"))
    from lines import COLUMNS
    rows = next(node for node in tracker.read_plan()["inputs"]["nodes"] if node["type"] == "stmt")["rows"]
    assert {n for row in rows for n in row["inputs"]} == {*COLUMNS, "text"}


def test_the_inputs_tab_counts_the_labels_and_shows_the_measured_shares():
    plan = tracker.read_plan()
    inputs = plan["inputs"]
    names = [f"{node['type']}:{n}" for node in inputs["nodes"] if node["type"] != "stmt"
             for row in node["rows"] for n in row["inputs"]]
    inputs["measured_on"] = {"fixes": 4, "prs": 3, "moved": {**dict.fromkeys(names, 1), "commit:files_added": 0}}
    page = Page()
    page.pill = lambda row, col, value, kind: page.put(row, col, value)
    page.remark = lambda row, col, text: page.put(row, col, text)
    tracker.write_inputs(page, inputs, plan["draft"]["keeps"])
    assert [page.cells[row, 4] for row in range(6, 10)] == [0, 25, 13, 1]      # direct, indirect, whole files, no
    assert page.cells[10, 2].startswith("M4 reads 39 numbers") and "The other 14 " in page.cells[10, 2]
    table = {(page.cells.get((row, 1)), page.cells[row, 2]): page.cells.get((row, 8)) for row, col in page.cells
             if col == 2}
    assert table["Pull request", "total_churn"] == 0.25
    assert table["Commit", "files_added, files_deleted, files_modified, files_renamed"] == "0% to 25%"
    assert table["Line", "changed"] == "Not measured"
    left = {page.cells[row, 2]: page.cells.get((row, 4)) for row, col in page.cells if col == 2}
    assert sum(left[reason] for reason in inputs["left_out"]) == 41            # with the 39 kept: all 80 numbers


def test_what_is_left_out_is_listed_node_by_node_with_its_own_reason():
    plan = copy.deepcopy(tracker.read_plan())
    inputs, keeps = plan["inputs"], plan["draft"]["keeps"]
    inputs["gains"] = {"wording-back": 0.003, "author-timing-back": 0.006, "repeats-back": 0.004}
    inputs["why_out"] = {"pr:test_churn": {"step": 3, "why": "it repeats pr:total_churn (0.81)"},
                         "method:nloc_before": {"step": 3, "why": "it repeats method:token_count_before (0.99), which "
                                                "is dropped too. The closest one left is method:n_unchanged (0.59)"},
                         "method:subtree_size": {"step": 3, "why": "the others together predict it (variance ...)"}}
    page = Page()
    page.pill = lambda row, col, value, kind: page.put(row, col, value)
    page.remark = lambda row, col, text: page.put(row, col, text)
    end = tracker.write_left(page, 1, inputs, keeps)
    rows = {(page.cells[r, 1], page.cells[r, 2]): r for r, c in page.cells if c == 2 and r > 5}
    assert len(rows) == 44 and end == max(rows.values()) + 1                  # 41 numbers, two texts and a whole node
    assert sum(node == "Author" for node, _ in rows) == 9 and ("Author", "the whole node") in rows
    assert "Author 8 of 8" in page.cells[2, 1] and "Line 0 of 21" in page.cells[2, 1]
    why = {name: page.cells[r, 7] for name, r in rows.items()}
    assert why["Pull request", "test_churn"] == "It repeats total_churn (0.81)."
    assert why["Method", "nloc_before"] == ("It repeats token_count_before (0.99), which is out too. The closest one "
                                            "left is n_unchanged (0.59).")
    assert why["Method", "subtree_size"] == "The other numbers together already predict it."
    later = {"step": 1, "why": "it uses bugs found after the PR was opened"}
    assert tracker.why_out(later).endswith("after the pull request was opened, so nobody knows it at review.")
    assert tracker.why_out({"step": 2, "why": "it describes the author"}).endswith("Editing the code cannot change it.")
    assert page.cells[rows["Author", "prior_prs"], 8] == 0.006
    assert page.cells[rows["File", "extension"], 8] == "Not tried"

    next(n for n in inputs["left"]["nodes"] if n["type"] == "file")["rows"].pop()
    assert "File: the rows of what is left out are not the draft's" in " ".join(tracker.input_problems(inputs, keeps))


def test_the_code_graph_tables_take_their_numbers_from_the_build():
    inputs = tracker.read_plan()["inputs"]
    inputs["measured_on"] = {"fixes": 2, "prs": 1, "moved": {}, "lines": {"fixes": 4, "prs": 3, "moved": {
        "stmt:kind_if": 1, "link:stmt cdg stmt": 3}}, "code_lines": {
        "prs": 4000, "java_files": 9000, "hops": 2, "changed_lines": 100, "changed_lines_with_node": 60, "lines": 80,
        "changed_lines_without_node": {"comment": 30, "blank": 10}, "edges": {"cdg": 5, "ddg": 7, "cfg": 11}}}
    page = Page()
    page.pill = lambda row, col, value, kind: page.put(row, col, value)
    end = tracker.write_code_graphs(page, 1, inputs)
    table = {page.cells[row, 2]: row for row, col in page.cells if col == 2}
    numbers = {name: [page.cells[table[name], col] for col in (4, 5, 6)] for name in table}
    assert numbers["Methods only (M1 to M4)"] == [39, 2, None] and numbers["PDG (G1, G2)"] == [60, 3, 12]
    assert numbers["DFG (G3, G4)"][2] == 7 and numbers["CFG (G5, G6)"][2] == 11
    assert numbers["Changed lines"] == [60, 0.75, "Kept"] and numbers["Background lines"] == [20, 0.25, "Kept"]
    assert numbers["Lines without a statement"] == [40, 0.4, "Left out"]
    assert "9,000 files" in page.cells[table["What Joern reads"], 3] and end == max(row for row, _ in page.cells) + 1
    assert tracker.share_moved("stmt", ["kind_if"], inputs["measured_on"]) == 0.25
    assert tracker.share_moved("link", ["stmt cdg stmt"], inputs["measured_on"]) == 0.75


def test_a_replay_without_results_is_named():
    plan = {**plan_for(), "replay": {"sets": [{"run": "no-such.replay", "name": "n"}],
                                     "graphs": {"rows": [["no-graph.replay", "G"]]},
                                     "trial": {"experiment": "no-exp", "rows": [["cell", "Name"]]}}}
    found = " ".join(tracker.plan_problems(plan))
    assert "results/fix-replay/no-graph.replay has no summary.json" in found
    assert "no-such.replay has no summary.json" in found and "results/no-exp has no summary.json" in found
    assert "results/fix-replay/no-exp.cell has no summary.json" in found
