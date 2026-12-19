"""Tests for CFExplainer (domain logic, prefix extraction, experiment configs, and optional torch run)."""

import importlib.util
import sys
import types

import pytest

from cfstudy.config import STUDY, Local, load_experiment

DOMAIN_PATH = STUDY / "explainers" / "cfexplainer" / "cfexplainer_domain.py"
_spec = importlib.util.spec_from_file_location("cfexplainer_domain", DOMAIN_PATH)
cfe = importlib.util.module_from_spec(_spec)
sys.modules["cfexplainer_domain"] = cfe
_spec.loader.exec_module(cfe)

RELATIONS = [
    {"relation": ["commit", "belongs_to", "pr"], "directed": False, "reverse": ["pr", "rev_belongs_to", "commit"]},
    {"relation": ["author", "created", "pr"], "directed": False, "reverse": ["pr", "rev_created", "author"]},
    {"relation": ["file", "relates_to", "file"], "directed": False, "storage": "mirrored"},
]
LISTS = {
    "commit,belongs_to,pr": [[0, 0], [1, 0]],
    "pr,rev_belongs_to,commit": [[0, 1], [0, 0]],
    "author,created,pr": [[0, 0]],
    "pr,rev_created,author": [[0, 0]],
    "file,relates_to,file": [[0, 1], [2, 2], [1, 0]],
}


def test_logical_edges_pair_each_relationship_with_its_other_direction():
    edges = cfe.logical_edges(cfe.families_of(RELATIONS), LISTS)
    assert [(e.relation[1], e.index, e.entries) for e in edges] == [
        ("belongs_to", 0, [(("commit", "belongs_to", "pr"), 0), (("pr", "rev_belongs_to", "commit"), 1)]),
        ("belongs_to", 1, [(("commit", "belongs_to", "pr"), 1), (("pr", "rev_belongs_to", "commit"), 0)]),
        ("created", 0, [(("author", "created", "pr"), 0), (("pr", "rev_created", "author"), 0)]),
        ("relates_to", 0, [(("file", "relates_to", "file"), 0), (("file", "relates_to", "file"), 2)]),
        ("relates_to", 1, [(("file", "relates_to", "file"), 1)]),
    ]
    entries = [entry for edge in edges for entry in edge.entries]
    assert len(entries) == len(set(entries)) == sum(len(pairs) for pairs in LISTS.values())
    assert edges[0].drop() == {"op": "drop_edge", "relation": ["commit", "belongs_to", "pr"], "index": 0}


def test_invalid_relations_and_stores_are_refused():
    broken = dict(LISTS, **{"pr,rev_belongs_to,commit": [[0, 1]]})
    with pytest.raises(ValueError, match="must mirror it exactly"):
        cfe.logical_edges(cfe.families_of(RELATIONS), broken)
    lonely = dict(LISTS, **{"file,relates_to,file": [[0, 1]]})
    with pytest.raises(ValueError, match="has no 1->0"):
        cfe.logical_edges(cfe.families_of(RELATIONS), lonely)
    with pytest.raises(ValueError, match="cannot be mirrored"):
        cfe.families_of([{"relation": ["file", "modified_by", "commit"], "storage": "mirrored"}])
    with pytest.raises(ValueError, match="declare its editable relations"):
        cfe.families_of(None)


def test_settings_defaults_and_validation():
    assert cfe.settings({}) == {"alpha": 0.5, "lr": 0.05, "epochs": 800, "max_edits": 8, "seed": 0}
    assert cfe.settings({"alpha": 0.7, "max_edits": 5, "only_flagged": True})["alpha"] == 0.7
    for bad in (
        {"lam": 1.0},
        {"alpha": -0.1},
        {"alpha": 1.2},
        {"lr": 0},
        {"epochs": 0},
        {"epochs": 1.5},
        {"max_edits": 0},
        {"alpha": True},
    ):
        with pytest.raises(ValueError):
            cfe.settings(bad)


def test_seeds_repeat_for_a_key_and_differ_across_keys():
    assert cfe.instance_seed(0, "apache/kafka#1") == cfe.instance_seed(0, "apache/kafka#1")
    assert cfe.instance_seed(0, "apache/kafka#1") != cfe.instance_seed(0, "apache/kafka#2")
    assert cfe.instance_seed(1, "apache/kafka#1") != cfe.instance_seed(0, "apache/kafka#1")


def test_rank_edges_and_select_smallest_flipping_prefix():
    edges = cfe.logical_edges(cfe.families_of(RELATIONS), LISTS)
    # Lowest mask weights should come first (drop first).
    weights = [0.85, 0.05, 0.92, 0.12, 0.70]
    ranked = cfe.rank_edges(edges, weights, max_edits=3)
    assert [edge.relation[1] for edge, _ in ranked] == ["belongs_to", "relates_to", "relates_to"]
    assert [round(w, 2) for _, w in ranked] == [0.05, 0.12, 0.70]

    # Prefix k=1 stays above threshold 0.5; k=2 flips below 0.5; k=3 also flips -> picks k=2.
    found, chosen, final_score = cfe.select_prefix(ranked, [0.62, 0.41, 0.25], threshold=0.5, flagged=True)
    assert found is True
    assert len(chosen) == 2
    assert final_score == 0.41

    # No prefix flips -> found is False, edits empty, final_score is the last prefix score.
    found2, chosen2, final_score2 = cfe.select_prefix(ranked, [0.70, 0.60, 0.55], threshold=0.5, flagged=True)
    assert found2 is False
    assert chosen2 == []
    assert final_score2 == 0.55


def test_experiment_files_validate_in_process():
    for filename in ("cfexplainer-kafka-smoke.toml", "cfexplainer-kafka-dev.toml"):
        experiment = load_experiment(
            STUDY / "experiments" / filename,
            local=Local({"paths": {"pr_risk_main": "PRM"}}),
        )
        assert experiment.problems() == []
        (pair,) = experiment.pairs
        assert pair.coupling == "in-process"
        assert pair.explainer.section["view"] == "graph"
        assert pair.params["alpha"] == 0.5
        assert pair.params["max_edits"] == 8


def test_optimisation_and_explain_instance_with_mock_soft_forward():
    torch = pytest.importorskip("torch")
    explainer_dir = str(STUDY / "explainers" / "cfexplainer")
    if explainer_dir not in sys.path:
        sys.path.insert(0, explainer_dir)
    mod_path = STUDY / "explainers" / "cfexplainer" / "cfexplainer.py"
    spec = importlib.util.spec_from_file_location("cfexplainer", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Tiny synthetic graph: edge 0 (belongs_to, 0) carries all the risk; edge 1 (belongs_to, 1) is harmless.
    rel_fwd = ("commit", "belongs_to", "pr")
    rel_rev = ("pr", "rev_belongs_to", "commit")

    class FakeStore:
        def __init__(self, pairs):
            self.edge_index = torch.tensor(pairs, dtype=torch.long).t()

    class FakeData:
        def __init__(self):
            self._stores = {rel_fwd: FakeStore([[0, 0], [1, 0]]), rel_rev: FakeStore([[0, 0], [0, 1]])}
            self.edge_types = list(self._stores.keys())

        def __getitem__(self, key):
            return self._stores[key]

    class FakeHandler:
        def __init__(self):
            self._data = FakeData()

        def graph_data(self, key):
            return self._data

        def soft_forward(self, data, edge_weights=None):
            w = edge_weights[rel_fwd]
            # Risk is driven strongly by edge 0 (weight 3.0) and barely by edge 1 (weight 0.1).
            logit = -1.2 + 3.0 * w[0] + 0.1 * w[1]
            return torch.sigmoid(logit).unsqueeze(0)

    class FakeModel:
        def __init__(self):
            self.handler = FakeHandler()

        def predict(self, key, view, edit_sets):
            scores = []
            for edits in edit_sets:
                dropped = {e["index"] for e in edits}
                w0 = 0.0 if 0 in dropped else 1.0
                w1 = 0.0 if 1 in dropped else 1.0
                scores.append(float(torch.sigmoid(torch.tensor(-1.2 + 3.0 * w0 + 0.1 * w1))))
            return scores

    ctx = types.SimpleNamespace(
        view="graph",
        threshold=0.5,
        original_score=float(torch.sigmoid(torch.tensor(1.9))),
        info={"relations": [RELATIONS[0]]},
        params={"alpha": 0.7, "lr": 0.1, "epochs": 80, "max_edits": 2, "seed": 0},
    )
    record = mod.explain_instance(FakeModel(), "apache/kafka#99", ctx)
    assert record["found"] is True
    assert record["edits"] == [{"op": "drop_edge", "relation": ["commit", "belongs_to", "pr"], "index": 0}]
    assert record["size"] == 1
    assert record["final_score"] < 0.5
