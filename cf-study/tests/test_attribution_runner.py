"""Exercise the real PyPI packages over a separate black-box process when their venvs exist."""

import json
from pathlib import Path

import pytest

from cfstudy.config import Local, get_component, load_experiment
from cfstudy.envs import env_python, prefix_of
from cfstudy.protocol import read_records
from cfstudy.runner import run_experiment
from fixtures.attribution_model import EMPTY, MAIN, MIRROR


@pytest.mark.parametrize("method", ["kernel-shap", "lime"])
def test_factual_pair(tmp_path, method):
    local = Local()
    prefix = prefix_of(get_component(method, "explainer"), local)
    if not env_python("venv", prefix).exists():
        pytest.skip(f"run python -m cfstudy env create explainers/{method} first")

    dataset = tmp_path / "datasets" / "mock"
    dataset.mkdir(parents=True)
    instances = dataset / "instances.jsonl"
    instances.write_text("".join(json.dumps({"key": k, "split": "test"}) + "\n" for k in ("high", "low")))
    (dataset / "component.toml").write_text(f'[dataset]\ninstances = "{instances.as_posix()}"\n')
    model = tmp_path / "models" / "additive"
    model.mkdir(parents=True)
    api = Path(__file__).parent / "fixtures" / "attribution_model.py"
    (model / "component.toml").write_text(f'[model]\napi = "{api.as_posix()}"\nviews = ["graph"]\n')
    config = tmp_path / "mock.toml"
    config.write_text(f'dataset = "{dataset.as_posix()}"\n[[pairs]]\nname = "pair"\nmodel = "{model.as_posix()}"\n'
                      f'explainer = "{method}"\nparams = {{only_flagged = false, seed = 7}}\n')
    experiment = load_experiment(config)
    assert run_experiment(experiment, local, runs_root=tmp_path) == 0
    path = tmp_path / "mock" / "pair" / "explanations.jsonl"
    high, low = read_records(path)
    assert high["original_score"] >= high["threshold"] > low["original_score"]
    for record in (high, low):
        assert "error" not in record and "skipped" not in record, record.get("error")
        assert record["seed"] == 7 and record["calls"] > 1
        assert not record["found"] and record["edits"] == []
        assert record["final_score"] == record["full_value"] == record["original_score"]
        assert record["base_value"] == pytest.approx(0.2 if record["key"] == "high" else 0.12)
        values = record["attributions"]
        assert values.keys() == record["players"].keys()
        assert values[",".join(EMPTY)] == values["missing.history"] == 0
        tol = 1e-6 if method == "kernel-shap" else 0.005
        assert values["person.history"] == pytest.approx(0.30, abs=tol)
        assert values["item.embedding"] == pytest.approx(-0.10, abs=tol)
        assert values[",".join(MAIN)] == pytest.approx(0.05, abs=tol)
        assert values[",".join(MIRROR)] == pytest.approx(0, abs=tol)
        for i in range(9):
            assert values[f"item.x{i}"] == pytest.approx(0.01, abs=tol)
        if method == "kernel-shap":
            assert record["samples"] == 2 * len(record["active_players"]) + 2048
            assert abs(record["additivity_error"]) <= 1e-6
            assert sum(values.values()) == pytest.approx(record["full_value"] - record["base_value"], abs=1e-6)
        else:
            assert record["samples"] == len(record["sample_masks"]) == 2000
            assert record["sample_masks"][0] == "1" * len(record["active_players"])
            assert record["kernel_width"] == 0.25 and record["fit_score"] > 0.99

    # The same seed gives the same neighbourhood after a restart with only the last key pending.
    path.write_text(json.dumps(high) + "\n", encoding="utf-8")
    assert run_experiment(experiment, local, runs_root=tmp_path) == 0
    kept, repeated = read_records(path)
    assert kept == high
    assert repeated["attributions"] == pytest.approx(low["attributions"])
    if method == "lime":
        assert repeated["sample_masks"] == low["sample_masks"]
