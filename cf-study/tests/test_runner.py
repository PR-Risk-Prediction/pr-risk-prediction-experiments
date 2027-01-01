import json

import pytest

from cfstudy.config import STUDY, ConfigError, load_experiment
from cfstudy.protocol import read_records
from cfstudy.runner import run_experiment, select_keys
from cfstudy.summary import record_files, summarise

SMOKE = STUDY / "experiments" / "smoke.toml"


def smoke(toy_run):
    experiment = load_experiment(SMOKE)
    for pair in experiment.pairs:
        pair.run = toy_run
    return experiment


def test_both_couplings_explain_every_test_instance_alike(toy_run, current_local, tmp_path):
    experiment = smoke(toy_run)
    assert run_experiment(experiment, current_local, runs_root=tmp_path, echo=lambda *_: None) == 0
    by_pair = {}
    for pair in experiment.pairs:
        out = tmp_path / "smoke" / pair.name
        records = read_records(str(out / "explanations.jsonl"))
        assert sorted(r["key"] for r in records) == select_keys(experiment)
        assert json.loads((out / "run.json").read_text())["status"] == "finished"
        by_pair[pair.name] = {r["key"]: (r.get("edits"), r["found"]) for r in records}
    first, second = by_pair.values()
    assert first == second
    flagged = [r for r in read_records(str(tmp_path / "smoke" / "toy-greedy" / "explanations.jsonl"))
               if not r.get("skipped")]
    assert flagged and all(r["found"] and r["final_score"] < r["threshold"] <= r["original_score"] for r in flagged)
    assert all(r["calls"] >= 1 and r["scored"] >= r["calls"] for r in flagged)
    row = summarise(record_files([tmp_path / "smoke"])[0])
    assert row["validity"] == 1.0 and row["on_code"] == 0.0     # a metric model cannot land on code


def test_a_finished_pair_is_skipped_and_force_runs_it_again(toy_run, current_local, tmp_path):
    experiment = smoke(toy_run)
    run_experiment(experiment, current_local, runs_root=tmp_path, echo=lambda *_: None)
    said = []
    run_experiment(experiment, current_local, runs_root=tmp_path, echo=said.append)
    assert sum("explained already, skipped" in line for line in said) == 2
    said.clear()
    run_experiment(experiment, current_local, only=["toy-greedy"], force=True, runs_root=tmp_path, echo=said.append)
    assert any("toy-greedy: finished" in line for line in said)


def test_a_dry_run_writes_nothing(toy_run, current_local, tmp_path):
    said = []
    run_experiment(smoke(toy_run), current_local, dry_run=True, runs_root=tmp_path, echo=said.append)
    assert any("explainer:" in line for line in said) and not any(tmp_path.iterdir())


def test_keys_follow_the_selection(toy_run):
    experiment = smoke(toy_run)
    assert len(select_keys(experiment)) == 8
    experiment.split, experiment.limit = None, 5
    assert select_keys(experiment) == ["t01", "t02", "t03", "t04", "t05"]
    experiment.keys = ["t30", "t02"]
    assert select_keys(experiment) == ["t02", "t30"]
    experiment.keys = ["nope"]
    with pytest.raises(ConfigError, match="keys not in"):
        select_keys(experiment)
    experiment.keys, experiment.limit, experiment.where = None, None, {"label": 1}
    flagged = select_keys(experiment)
    experiment.where = {"label": 0}
    assert flagged and not set(flagged) & set(select_keys(experiment))
    experiment.where = {"label": "no such label"}
    with pytest.raises(ConfigError, match="no instance"):
        select_keys(experiment)


def test_a_pair_can_take_a_part_of_the_selection(toy_run):
    experiment = smoke(toy_run)
    experiment.split, experiment.limit = None, 10
    [pair, other] = experiment.pairs
    pair.where = {"label": 1}
    flagged = select_keys(experiment, pair)
    assert flagged and set(flagged) < set(select_keys(experiment)) == set(select_keys(experiment, other))
    pair.where = {"label": "no such label"}
    with pytest.raises(ConfigError, match="no selected instance"):
        select_keys(experiment, pair)


def test_a_mismatched_view_stops_the_run(toy_run, current_local, tmp_path):
    experiment = smoke(toy_run)
    experiment.pairs[0].model.data["model"]["views"] = ["graph"]
    with pytest.raises(ConfigError, match="does not offer"):
        run_experiment(experiment, current_local, runs_root=tmp_path, echo=lambda *_: None)
