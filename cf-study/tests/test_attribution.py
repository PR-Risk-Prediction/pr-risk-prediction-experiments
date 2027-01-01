"""The attribution glue and report run without SHAP, LIME, NumPy or PyTorch."""

import csv
import json
from types import SimpleNamespace

import pytest

from cfstudy.config import STUDY, Local, load_experiment
from explainers._attribution import explain
from explainers._attribution.aggregate import summarize, write_report
from explainers._attribution.players import coalition_edits, players_for, score_rows
from fixtures.attribution_model import EMPTY, MAIN, MIRROR, Oracle


@pytest.fixture
def players():
    model = Oracle()
    return players_for(model.info(), model.instance("high", "graph", "full"))


def test_player_schema_and_logical_edits(players):
    index = {p.name: p for p in players}
    assert list(index) == sorted(index)
    assert len(index) == 15
    assert index["person.history"].edits == [
        {"op": "mask_feature", "node_type": "person", "node": i, "unit": "history"} for i in range(2)
    ]
    embedding = index["item.embedding"]
    assert embedding.group == "embeddings" and embedding.kind == "code"
    assert len(embedding.edits) == 3
    assert index[",".join(MAIN)].edits == [
        {"op": "drop_edge", "relation": MAIN, "index": i} for i in (0, 1)
    ]
    assert index[",".join(MIRROR)].edits == [
        {"op": "drop_edge", "relation": MIRROR, "index": i} for i in (0, 2)
    ]
    assert index[",".join(EMPTY)].edits == index["missing.history"].edits == []
    assert coalition_edits(players, [1] * len(players)) == []
    assert coalition_edits(players, [0] * len(players)) == [e for p in players for e in p.edits]
    assert coalition_edits(players, [p != embedding for p in players]) == embedding.edits


def test_missing_stores_keep_the_schema(players):
    model = Oracle()
    graph = model.instance("low", "graph", "full")
    graph["nodes"].pop("missing")
    graph["edge_lists"].pop(",".join(EMPTY))
    assert players_for(model.info(), graph) == players
    graph["edges"] = {",".join(EMPTY): 2}
    with pytest.raises(ValueError, match="incomplete"):
        players_for(model.info(), graph)
    with pytest.raises(ValueError, match="drop_edge"):
        players_for(dict(model.info(), view_ops={"graph": ["mask_feature"]}), graph)
    with pytest.raises(ValueError, match="feature_units"):
        players_for(model.info(), {})


def test_scoring_preserves_order_and_bounds_batches(players):
    class Spy(Oracle):
        def predict(self, key, view, edit_sets):
            sizes.append(len(edit_sets))
            return super().predict(key, view, edit_sets)

    sizes = []
    rows = [[1] * len(players), [0] * len(players), [p.name != "person.history" for p in players]]
    assert score_rows(Spy(), "high", "graph", players, rows, 2) == pytest.approx([0.54, 0.20, 0.24])
    assert sizes == [2, 1]
    with pytest.raises(ValueError, match="binary"):
        coalition_edits(players, [0.5] * len(players))
    with pytest.raises(ValueError):
        coalition_edits(players, [1])
    with pytest.raises(ValueError, match="batch_size"):
        score_rows(Spy(), "high", "graph", players, rows, 0)


def test_a_repeated_coalition_is_scored_once(players):
    class Spy(Oracle):
        def predict(self, key, view, edit_sets):
            sizes.append(len(edit_sets))
            return super().predict(key, view, edit_sets)

    sizes = []
    whole, empty = [1] * len(players), [0] * len(players)
    scores = score_rows(Spy(), "high", "graph", players, [whole, empty, whole, empty, whole], 64)
    assert scores == pytest.approx([0.54, 0.20, 0.54, 0.20, 0.54]) and sizes == [2]


@pytest.mark.parametrize("method", ["kernel-shap", "lime"])
def test_no_editable_players_need_no_fit(method):
    class Empty(Oracle):
        def instance(self, key, view, detail):
            graph = super().instance(key, view, detail)
            graph.update(nodes={}, edge_lists={})
            return graph

        def predict(self, key, view, edit_sets):
            pytest.fail("the harness already supplied the only possible score")

    ctx = SimpleNamespace(view="graph", info=Empty().info(), params={}, original_score=0.35)
    result = explain.explain_one(Empty(), "low", ctx, method=method)
    assert result["full_value"] == result["base_value"] == 0.35
    assert result["samples"] == 0 and result["active_players"] == []
    assert set(result["attributions"].values()) == {0.0}


def test_bad_additivity_is_reported_without_rescaling(monkeypatch):
    def inconsistent(predict, size, params, seed):
        return [0.0] * size, {"base_value": 0.2}

    monkeypatch.setattr(explain, "kernel_shap", inconsistent)
    ctx = SimpleNamespace(view="graph", info=Oracle().info(), params={}, original_score=0.54)
    with pytest.raises(ValueError, match="SHAP additivity failed"):
        explain.explain_one(Oracle(), "high", ctx, method="kernel-shap")


def record(key, score, a, b, c):
    return {
        "key": key, "model": "mock", "explainer": "lime", "original_score": score, "threshold": 0.6,
        "players": {"a": {"kind": "code", "group": "text"}, "b": {"kind": "process", "group": "text"},
                    "c": {"kind": "process", "group": "other"}},
        "attributions": {"a": a, "b": b, "c": c},
    }


def test_ranking_and_denominators():
    one = record("first", 0.6, -0.4, 0.3, 0.0)
    two = record("second", 0.59, 0.4, 0.1, -0.2)
    rows, excluded = summarize([one, two, {"key": "bad", "error": "failed"}, {"key": "skip", "skipped": "x"}], "p")
    assert excluded == {"errors": 1, "skipped": 1}
    assert len(rows) == 9
    a, b, c = rows[:3]
    assert a["player"] == "a" and a["mean_abs"] == 0.4 and a["mean_signed"] == 0
    assert b["rank"] == b["group_rank"] == 2 and b["kind_rank"] == 1
    assert c["kind_rank"] == 2 and c["group_rank"] == 1
    assert c["mean_signed"] == -0.1 and c["n"] == 2
    assert rows[3]["stratum"] == "flagged" and rows[3]["mean_signed"] == -0.4
    assert rows[6]["stratum"] == "unflagged" and rows[6]["n"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        summarize([one, one], "p")
    del two["attributions"]["c"]
    with pytest.raises(ValueError, match="inconsistent"):
        summarize([one, two], "p")


def test_report_keeps_pairs_separate(tmp_path):
    for method in ("kernel-shap", "lime"):
        pair = tmp_path / method
        pair.mkdir()
        entry = dict(record("same", 0.7, 0.2, -0.2, 0.0), explainer=method)
        (pair / "explanations.jsonl").write_text(json.dumps(entry) + "\n")
    write_report(tmp_path, tmp_path)
    with (tmp_path / "attributions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12 and rows[0]["player"] == "a"
    assert {r["explainer"] for r in rows} == {"kernel-shap", "lime"}
    assert {r["stratum"] for r in rows} == {"overall", "flagged"}
    report = (tmp_path / "attributions.md").read_text()
    assert "## kernel-shap" in report and "## lime" in report and "| flagged |" in report


@pytest.mark.parametrize(("suffix", "limit"), [("-smoke", 30), ("", None)])
def test_experiment_scope(suffix, limit):
    local = Local({"paths": {"pr_risk_main": "../PR_Risk_Main"}})
    experiment = load_experiment(STUDY / "experiments" / f"attribution-kafka{suffix}.toml", local=local)
    assert experiment.limit == limit and experiment.split == "test"
    assert {p.explainer.name for p in experiment.pairs} == {"kernel-shap", "lime"}
    assert all(p.coupling == "protocol" and p.params["only_flagged"] is False for p in experiment.pairs)
