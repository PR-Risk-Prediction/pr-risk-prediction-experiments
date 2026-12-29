"""python -m modelstudy replay: the spec it writes for tools/fix-replay. No numpy needed, so CI runs these."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from modelstudy import runner
from modelstudy.config import ConfigError, Local, get_component, load_experiment
from ms_helpers import make_export

REPLAY_EXPERIMENT = """
description = "the replay's test"
dataset = "prism-kafka"
phase = "selection"
seeds = [42, 43]
{split}

[[representations]]
name = "graphs"
builder = "prgraph"
params = {{ graphs = "{graphs}" }}

[[cells]]
name = "m4"
model = "hetero-gnn"
inputs = ["graphs"]
role = "candidate"
"""
CUT_AGAIN = "[split]\ntrain = 0.55\nval = 0.15\n"


@pytest.fixture
def study(tmp_path):
    """An experiment with committed predictions, as a machine that did not train it sees it."""
    make_export(tmp_path / "data")
    (tmp_path / "graphs").mkdir()
    table = tmp_path / "main" / "study" / "data" / "kafka_damaged_lines.csv.gz"
    table.parent.mkdir(parents=True)
    table.write_bytes(b"")
    local = Local({"model-study": {"data": str(tmp_path / "data"), "runs": str(tmp_path / "runs")},
                   "paths": {"pr_risk_main": str(tmp_path / "main")}}, root=tmp_path, source=None)

    def load(split=""):
        path = tmp_path / "toy.toml"
        path.write_text(REPLAY_EXPERIMENT.format(split=split, graphs=(tmp_path / "graphs").as_posix()),
                        encoding="utf-8")
        scores = tmp_path / "results" / "toy" / "predictions" / "m4" / "seed42.csv"
        scores.parent.mkdir(parents=True, exist_ok=True)
        scores.write_text("key,split,label,score\napache/kafka#1,val,1,0.6\napache/kafka#2,val,0,0.6\n"
                          "apache/kafka#3,val,1,0.2\napache/kafka#4,test,1,0.9\napache/kafka#5,test,0,0.9\n",
                          encoding="utf-8")
        return load_experiment(path, local=local)

    return tmp_path, local, load


def test_the_replay_is_a_tool_component():
    tool = get_component(runner.REPLAY, "tool")
    assert tool.kind == "tool" and tool.problems() == [] and tool.command() == ["python", "replay.py"]


def test_the_spec_takes_the_buggy_validation_prs_and_never_the_datasets_test_prs(study):
    tmp, local, load = study
    experiment = load()
    spec = runner.replay_spec(experiment, experiment.cell("m4"), local, workers=2, results=tmp / "results")
    assert spec["prs"] == ["apache/kafka#1", "apache/kafka#3"] and spec["split"] == "val"
    assert [run["seed"] for run in spec["runs"]] == [42, 43]
    assert Path(spec["runs"][1]["folder"]) == tmp / "runs" / "toy" / "m4" / "seed43"
    assert Path(spec["folder"]) == tmp / "runs" / "replays" / "toy.m4"
    assert Path(spec["results"]) == tmp / "results" / "fix-replay" / "toy.m4"
    assert Path(spec["clone"]) == tmp / "main" / "repos" / "kafka_repo"
    assert Path(spec["fixes"]).name == "kafka_damaged_lines.csv.gz" and Path(spec["graphs"]).name.startswith("prgraph-")
    json.dumps(spec)                                          # the tool reads it as JSON


def test_held_out_training_prs_are_replayed_when_the_experiment_cuts_them_again(study):
    tmp, local, load = study
    experiment = load(CUT_AGAIN)
    spec = runner.replay_spec(experiment, experiment.cell("m4"), local, workers=2, results=tmp / "results")
    assert spec["prs"] == ["apache/kafka#4"] and spec["split"] == "test"


def test_ready_made_cases_are_used_for_training_prs_only(study):
    tmp, local, load = study
    built = '[[representations]]\nname = "fix-cases"\nbuilder = "fix-cases"\n'
    for split, wanted in ((CUT_AGAIN + built, True), (built, False)):
        experiment = load(split)
        folder = runner.build_dir(experiment, "fix-cases", local)
        spec = runner.replay_spec(experiment, experiment.cell("m4"), local, workers=2, results=tmp / "results")
        assert spec["made"] is None                          # not built yet: the replay makes its own
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "build.json").write_text('{"status": "finished", "identity": {}}', encoding="utf-8")
        (folder / "index.csv").write_text("key,status,file\n", encoding="utf-8")
        spec = runner.replay_spec(experiment, experiment.cell("m4"), local, workers=2, results=tmp / "results")
        assert spec["made"] == (str(folder) if wanted else None)
        (folder / "build.json").unlink()


def test_a_trial_keeps_its_results_away_from_the_studys(study):
    tmp, local, load = study
    experiment = load()
    spec = runner.replay_spec(experiment, experiment.cell("m4"), local, workers=2, limit=1, results=tmp / "results")
    assert spec["prs"] == ["apache/kafka#1"]
    assert Path(spec["results"]) == tmp / "runs" / "replays" / "toy.m4-limit1" / "results"


def test_a_cell_that_was_never_scored_is_refused(study):
    tmp, local, load = study
    experiment = load()
    with pytest.raises(ConfigError, match="score the experiment first"):
        runner.replay_spec(experiment, experiment.cell("m4"), local, workers=2, results=tmp / "elsewhere")


def test_a_code_graph_names_the_java_that_joern_needs():
    def rep(builder, *sources, **env):
        return SimpleNamespace(builder=SimpleNamespace(name=builder, env=env),
                               params={f"source{i}": f"@{name}" for i, name in enumerate(sources)})
    experiment = SimpleNamespace(representations={
        "methods": rep("method-diff"), "lines": rep("code-lines", "methods", java="21"),
        "graphs-pdg": rep("code-graph", "methods", "lines"), "pdg": rep("pr-extras", "graphs-pdg")})
    here = Local({"java": {"21": "/jdk-21"}}, root=Path("/machine"))
    code, method = (SimpleNamespace(name=name, inputs=[name]) for name in ("pdg", "methods"))
    assert Path(runner.joerns_java(experiment, code, here)).name == "jdk-21"
    assert runner.joerns_java(experiment, method, Local({}, root=Path("/machine"))) is None
    with pytest.raises(ConfigError, match="runs on Java 21"):
        runner.joerns_java(experiment, code, Local({}, root=Path("/machine")))
