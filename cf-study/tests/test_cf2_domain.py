"""CF2's parts that need no PyTorch. explainers/cf2/check.py covers the optimisation in the model's environment."""

import importlib.util
import sys

import pytest

from cfstudy.config import STUDY, Local, load_experiment

PATH = STUDY / "explainers" / "cf2" / "cf2_domain.py"
_spec = importlib.util.spec_from_file_location("cf2_domain", PATH)
cf2 = importlib.util.module_from_spec(_spec)
sys.modules["cf2_domain"] = cf2       # dataclasses look their module up
_spec.loader.exec_module(cf2)

# The adapter's declaration for our PR model (models/pr-hetero-gnn/api.py, GRAPH_FAMILIES).
RELATIONS = [
    {"relation": ["commit", "belongs_to", "pr"], "directed": False, "reverse": ["pr", "rev_belongs_to", "commit"]},
    {"relation": ["author", "created", "pr"], "directed": False, "reverse": ["pr", "rev_created", "author"]},
    {"relation": ["file", "relates_to", "file"], "directed": False, "storage": "mirrored"},
]
LISTS = {
    "commit,belongs_to,pr": [[0, 0], [1, 0]],
    "pr,rev_belongs_to,commit": [[0, 1], [0, 0]],          # the reverse store, in its own order
    "author,created,pr": [[0, 0]],
    "pr,rev_created,author": [[0, 0]],
    "file,relates_to,file": [[0, 1], [2, 2], [1, 0]],      # a pair and a loop
}


def test_logical_edges_pair_each_relationship_with_its_other_direction():
    edges = cf2.logical_edges(cf2.families_of(RELATIONS), LISTS)
    assert [(e.relation[1], e.index, e.entries) for e in edges] == [
        ("belongs_to", 0, [(("commit", "belongs_to", "pr"), 0), (("pr", "rev_belongs_to", "commit"), 1)]),
        ("belongs_to", 1, [(("commit", "belongs_to", "pr"), 1), (("pr", "rev_belongs_to", "commit"), 0)]),
        ("created", 0, [(("author", "created", "pr"), 0), (("pr", "rev_created", "author"), 0)]),
        ("relates_to", 0, [(("file", "relates_to", "file"), 0), (("file", "relates_to", "file"), 2)]),
        ("relates_to", 1, [(("file", "relates_to", "file"), 1)]),
    ]
    # Every stored direction belongs to exactly one logical edge.
    entries = [entry for edge in edges for entry in edge.entries]
    assert len(entries) == len(set(entries)) == sum(len(pairs) for pairs in LISTS.values())
    assert edges[0].drop() == {"op": "drop_edge", "relation": ["commit", "belongs_to", "pr"], "index": 0}


def test_a_store_that_does_not_mirror_its_relation_is_refused():
    broken = dict(LISTS, **{"pr,rev_belongs_to,commit": [[0, 1]]})
    with pytest.raises(ValueError, match="must mirror it exactly"):
        cf2.logical_edges(cf2.families_of(RELATIONS), broken)
    lonely = dict(LISTS, **{"file,relates_to,file": [[0, 1]]})
    with pytest.raises(ValueError, match="has no 1->0"):
        cf2.logical_edges(cf2.families_of(RELATIONS), lonely)
    with pytest.raises(ValueError, match="cannot be mirrored"):
        cf2.families_of([{"relation": ["file", "modified_by", "commit"], "storage": "mirrored"}])
    with pytest.raises(ValueError, match="declare its editable relations"):
        cf2.families_of(None)


def test_a_graph_without_a_declared_store_has_no_edges_of_it():
    edges = cf2.logical_edges(cf2.families_of(RELATIONS), {"author,created,pr": [[0, 0]],
                                                          "pr,rev_created,author": [[0, 0]]})
    assert [e.relation for e in edges] == [("author", "created", "pr")]


def test_settings_default_to_the_codes_and_refuse_unknown_or_bad_values():
    assert cf2.settings({}) == {"lam": 1000.0, "alp": 0.6, "gam": 0.5, "lr": 0.05, "epochs": 500,
                                "mask_thresh": 0.5, "seed": 0}
    assert cf2.settings({"lam": 20, "seed": 3, "only_flagged": True})["lam"] == 20.0
    for bad in ({"lambda": 5}, {"lam": 0}, {"alp": 1.5}, {"mask_thresh": 1}, {"epochs": 2.5}, {"lam": True}):
        with pytest.raises(ValueError):
            cf2.settings(bad)


def test_seeds_repeat_for_a_key_and_differ_between_keys():
    assert cf2.instance_seed(0, "apache/kafka#1") == cf2.instance_seed(0, "apache/kafka#1")
    assert cf2.instance_seed(0, "apache/kafka#1") != cf2.instance_seed(0, "apache/kafka#2")
    assert cf2.instance_seed(1, "apache/kafka#1") != cf2.instance_seed(0, "apache/kafka#1")


def test_pn_ps_and_fns_follow_the_paper():
    records = [{"found": True, "ps": True}, {"found": True, "ps": False}, {"found": False, "ps": True},
               {"found": False, "ps": False}, {"found": False, "skipped": "not flagged"},
               {"found": False, "error": "x"}]
    assert cf2.measures(records) == {"explained": 4, "pn": 0.5, "ps": 0.5, "fns": 0.5}
    assert cf2.fns(0.0, 0.0) is None and cf2.measures([])["pn"] is None


def test_the_smoke_experiment_runs_both_versions_in_process():
    experiment = load_experiment(STUDY / "experiments" / "cf2-kafka-smoke.toml",
                                 local=Local({"paths": {"pr_risk_main": "PRM"}}))
    assert experiment.problems() == []
    faithful, features = experiment.pairs
    for pair in (faithful, features):
        assert pair.coupling == "in-process" and pair.explainer.section["view"] == "graph"
        assert pair.params == {"lam": 1000, "seed": 0}
    # The version comes from the component's entry, never from a parameter.
    assert faithful.explainer.section["entry"] == ["python", "explain.py"]
    assert features.explainer.section["entry"] == ["python", "../cf2/explain.py", "--features"]
    assert (features.explainer.dir / features.explainer.section["entry"][1]).resolve() == \
        (faithful.explainer.dir / "explain.py").resolve()
