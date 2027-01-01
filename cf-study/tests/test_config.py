from pathlib import Path

import pytest

from cfstudy.config import (
    REPO,
    STUDY,
    Component,
    ConfigError,
    Local,
    expand_paths,
    find_components,
    get_component,
    load_experiment,
    load_local,
    read_toml,
)


def test_placeholders_come_from_local_paths():
    local = Local({"paths": {"pr_risk_main": "../PR_Risk_Main"}})
    expected = f"{(REPO / '../PR_Risk_Main').resolve()}/study/outputs"
    assert expand_paths("{pr_risk_main}/study/outputs", local) == expected
    assert expand_paths("runs/models/x", None) == "runs/models/x"
    with pytest.raises(ConfigError, match="not under \\[paths\\]"):
        expand_paths("{nowhere}/run", local)


def test_every_component_and_experiment_in_the_repository_is_valid():
    components = find_components()
    assert {c.ref for c in components} >= {"models/_template", "explainers/_template", "datasets/_toy"}
    assert {c.ref: c.problems() for c in components if c.problems()} == {}
    # A committed experiment names a run outside the repository through a local.toml placeholder, and the example
    # file documents every one of them.
    local = Local(read_toml(REPO / "local.example.toml"))
    for path in (STUDY / "experiments").glob("*.toml"):
        assert load_experiment(path, local=local).problems() == [], path.name


def test_components_are_found_by_reference_name_or_kind():
    assert get_component("models/_template").kind == "model"
    assert get_component("_template", "explainer").kind == "explainer"
    assert get_component("_toy").ref == "datasets/_toy"
    with pytest.raises(ConfigError, match="ambiguous"):
        get_component("_template")
    with pytest.raises(ConfigError, match="no model called"):
        get_component("nothing", "model")


def make(kind, data, tmp_path) -> Component:
    folder = tmp_path / {"model": "models", "explainer": "explainers", "dataset": "datasets"}[kind] / "x"
    folder.mkdir(parents=True, exist_ok=True)
    return Component(kind, "x", folder, data)


def test_problems_name_what_to_fix(tmp_path):
    assert "the [model] table is missing" in make("model", {}, tmp_path).problems()
    model = make("model", {"env": {"manager": "pip"}, "model": {"api": "api.py", "views": []}}, tmp_path)
    text = " ".join(model.problems())
    assert "manager must be one of" in text and "api file api.py does not exist" in text
    assert "views must be a non-empty list" in text
    explainer = make("explainer", {"explainer": {"entry": "python x.py", "coupling": "socket"}}, tmp_path)
    text = " ".join(explainer.problems())
    assert "entry must be a command as a list" in text and "view must name" in text and "coupling" in text
    assert "unknown tables" in " ".join(make("dataset", {"datset": {}}, tmp_path).problems())


def test_a_pair_needs_a_view_the_model_offers(tmp_path):
    experiment = load_experiment(STUDY / "experiments" / "smoke.toml")
    pair = experiment.pairs[0]
    pair.explainer.data["explainer"]["view"] = "graph"
    assert "does not offer" in " ".join(pair.problems())


def test_local_settings_resolve_paths_from_the_repository_root(tmp_path):
    local = Local({"paths": {"pr_risk_main": "../PR_Risk_Main"}, "python": {"3.8": "py38/python.exe"},
                   "java": {"11": "/opt/jdk-11"}, "components": {"models/x": {"manager": "venv"}}})
    assert local.path("pr_risk_main") == (REPO / "../PR_Risk_Main").resolve()
    assert local.python("3.8") == str((REPO / "py38/python.exe").resolve())
    assert local.java_home("11") == str(Path("/opt/jdk-11").resolve())
    assert local.component("models/x") == {"manager": "venv"} and local.component("models/y") == {}
    assert local.envs_root == REPO / ".envs"
    assert load_local(tmp_path / "missing.toml").data == {}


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
