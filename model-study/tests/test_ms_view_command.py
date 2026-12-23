"""python -m modelstudy view: the spec it writes for tools/graph-viewer. No numpy needed, so CI runs these."""

import json
from pathlib import Path

import pytest

from modelstudy import runner
from modelstudy.config import ConfigError, get_component, load_experiment
from ms_helpers import local_for, make_export

VIEW_EXPERIMENT = """
description = "the viewer's test"
dataset = "prism-kafka"

[[representations]]
name = "g128"
builder = "prgraph"
params = {{ graphs = "{e}" }}

[[representations]]
name = "g512"
builder = "file-diff"
params = {{ source = "@g128", max_length = 512 }}

[[representations]]
name = "methods"
builder = "method-diff"
params = {{ source = "@g512", methods = "{s9}", max_length = 512 }}
"""


def test_the_viewer_is_a_tool_component():
    tool = get_component(runner.VIEWER, "tool")
    assert tool.kind == "tool" and tool.problems() == []
    assert tool.command() == ["python", "view.py"]


def test_a_pr_is_named_by_its_number_in_a_one_repository_dataset():
    dataset = get_component("prism-kafka", "dataset")
    assert runner.pr_key(dataset, "10000") == "apache/kafka#10000"
    assert runner.pr_key(dataset, "apache/kafka#7") == "apache/kafka#7"
    with pytest.raises(ConfigError):
        runner.pr_key(dataset, "ten")


def test_the_spec_follows_the_build_order_and_finds_graphs_read_from_elsewhere(tmp_path):
    make_export(tmp_path / "data")
    local = local_for(tmp_path)
    e, s9 = tmp_path / "kafka_E", tmp_path / "kafka_S9"
    e.mkdir()
    (e / "build_config.json").write_text("{}", encoding="utf-8")
    s9.mkdir()
    (s9 / "PR_1000.pkl").write_bytes(b"")
    path = tmp_path / "view.toml"
    path.write_text(VIEW_EXPERIMENT.format(e=e.as_posix(), s9=s9.as_posix()), encoding="utf-8")
    experiment = load_experiment(path, local=local)
    spec = runner.view_spec(experiment, local, ["apache/kafka#1000", "apache/kafka#1001"], tmp_path / "out")
    versions = spec["versions"]
    assert [v["name"] for v in versions] == ["g128", "g512", "methods"]
    assert [v["sources"] for v in versions] == [[], ["g128"], ["g512"]]
    assert Path(versions[0]["inputs"]["graphs"]) == e and Path(versions[2]["inputs"]["methods"]) == s9
    assert "max_length" not in versions[2]["inputs"] and not any(v["built"] for v in versions)
    assert spec["export"] == str(tmp_path / "data" / "prism-kafka" / "export")
    assert [Path(p["out"]).name for p in spec["prs"]] == ["PR_1000.html", "PR_1001.html"]
    json.dumps(spec)                                          # the viewer reads it as JSON
