"""Settings: the committed components and experiments are valid, and mistakes are reported, not run."""

from pathlib import Path

import pytest

from modelstudy import envs
from modelstudy.config import (
    STUDY,
    ConfigError,
    Local,
    dataset_sources,
    fill,
    find_components,
    get_component,
    load_experiment,
)
from ms_helpers import local_for


def test_every_committed_component_is_valid():
    components = find_components()
    assert {c.kind for c in components} == {"dataset", "representation", "model", "tool"}
    for component in components:
        assert component.problems() == [], component.ref


@pytest.mark.parametrize("path", sorted((STUDY / "experiments").glob("*.toml")), ids=lambda p: p.name)
def test_every_committed_experiment_is_valid(path):
    local = Local({"paths": {"pr_risk_main": "PR_Risk_Main"}}, root=Path("/machine"))
    experiment = load_experiment(path, local=local)
    assert experiment.problems() == []
    assert any(c.role == "reference" for c in experiment.cells)


def test_placeholders_come_from_local_paths():
    local = Local({"paths": {"pr_risk_main": "../PR_Risk_Main"}}, root=Path("/repo"))
    assert fill("{pr_risk_main}/study", local).replace("\\", "/").endswith("PR_Risk_Main/study")
    with pytest.raises(ConfigError, match="not under \\[paths\\]"):
        fill("{nowhere}/x", local)


def test_dataset_patterns_and_machine_overrides(tmp_path):
    dataset = get_component("prrisk", "dataset")
    local = Local({"paths": {"pr_risk_main": str(tmp_path / "main")},
                   "model-study": {"datasets": {"prrisk": {"clones": {"kafka": str(tmp_path / "kafka_repo")}}}}},
                  root=tmp_path)
    sources = {s.repo: s for s in dataset_sources(dataset, local)}
    assert sources["apache/camel"].db == "prrisk_camel"
    assert sources["apache/camel"].splits == tmp_path / "main" / "study" / "splits_prrisk" / "apache_camel"
    assert sources["apache/camel"].clone == tmp_path / "main" / "repos" / "camel"
    assert sources["apache/kafka"].clone == tmp_path / "kafka_repo"


def test_an_experiment_without_references_is_refused(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text('dataset = "prism-kafka"\n[[representations]]\nname = "size"\nbuilder = "table"\n'
                    '[[cells]]\nname = "x"\nmodel = "logreg"\ninputs = ["size", "nothing"]\n', encoding="utf-8")
    problems = load_experiment(path, local=local_for(tmp_path)).problems()
    assert any("no cell has role" in p for p in problems)
    assert any("'nothing' is not one of" in p for p in problems)


def test_unknown_keys_are_refused(tmp_path):
    path = tmp_path / "typo.toml"
    path.write_text('dataset = "prism-kafka"\nseed = [42]\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown keys"):
        load_experiment(path)


def test_external_components_name_their_interpreter_in_the_area_table(tmp_path):
    model = get_component("models/logreg")
    with pytest.raises(ConfigError, match=r'\[model-study.components."models/logreg"\]'):
        envs.launch(model, Local({}, root=tmp_path))


def test_a_process_gets_the_kit_and_no_foreign_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere")
    launch = envs.launch(get_component("models/_template"), Local({}, root=tmp_path))
    assert launch.env["PYTHONPATH"].split(";" if envs.WINDOWS else ":")[0].endswith("kit")
    assert "VIRTUAL_ENV" not in envs.child_env(launch.env)
    assert envs.prefix_of(get_component("models/logreg"), Local({}, root=tmp_path)).name == "ms-model-logreg"


def test_local_paths_keep_symlinks(tmp_path):
    """A Linux venv's python links to the system interpreter. Following the link loses the venv."""
    import os
    real = tmp_path / "system_python"
    real.write_text("")
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    link = venv_bin / "python"
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError):
        pytest.skip("this machine cannot make symlinks")
    local = Local({}, root=tmp_path / "repo")
    assert local.resolve("../venv/bin/python") == link
