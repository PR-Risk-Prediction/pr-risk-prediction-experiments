"""Independent graph-oracle, pseudocode and wire-format tests for Algorithms 1 and 2."""

import importlib
import json
from itertools import combinations
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from cfstudy.config import Local, get_component, load_experiment
from cfstudy.protocol import read_records
from cfstudy.runner import run_experiment
from cfstudy.summary import summarise
from fixtures.ofs_obs_model import BASE, RELATION, GraphOracle


@pytest.fixture
def method(monkeypatch):
    monkeypatch.syspath_prepend(str(get_component("ofs-obs", "explainer").dir))
    return importlib.import_module("explain")


@pytest.fixture
def search(method):
    return importlib.import_module("search")


def context(**params):
    return SimpleNamespace(view="graph", info=GraphOracle().info(), original_score=0.7, threshold=0.7, params=params)


class Draws:
    """Supply exact coin values and uniform-draw indices, checking the pool sizes."""

    def __init__(self, coins, draws):
        self.coins, self.draws = iter(coins), iter(draws)

    def random(self):
        return next(self.coins)

    def randrange(self, size):
        expected_size, index = next(self.draws)
        assert expected_size == size and 0 <= index < size
        return index

    def sample(self, population, k):
        return population[:k]


@pytest.mark.parametrize("original_label", [0, 1])
def test_ofs_coin_per_edit_and_query_only_after_k_changes(search, original_label):
    original = frozenset({(0, 1), (1, 2)})
    calls = []

    def classify(edges):
        calls.append(edges)
        return original_label if len(calls) == 1 else 1 - original_label

    # Addition pool starts with four elements, deletion pool with two.
    rng = Draws([0.499, 0.5, 0.1, 0.8], [(4, 2), (2, 1), (3, 0), (1, 0)])
    phase = search.ofs(4, original, original_label, classify, rng=rng, k=2, eta=2)
    assert calls == [frozenset({(0, 1), (1, 3)}), frozenset({(1, 3), (0, 2)})]
    assert phase.graph == calls[-1] and phase.queries == 2
    assert [search.edit_distance(original, edges) for edges in calls] == [2, 4]


@pytest.mark.parametrize("add", [True, False])
def test_each_pair_in_the_coin_selected_pool_can_be_drawn(search, add):
    original = frozenset({(0, 1)})  # five possible additions versus one removal
    universe = set(combinations(range(4), 2))
    expected = universe - original if add else original
    changed = []
    for i in range(len(expected)):
        rng = Draws([0.25 if add else 0.75], [(len(expected), i)])
        phase = search.ofs(4, original, 1, lambda edges: 0, k=1, eta=1, rng=rng)
        changed.extend(phase.graph ^ original)
    assert set(changed) == expected and len(changed) == len(expected)


@pytest.mark.parametrize(("original", "coins", "draws", "pool"), [
    (frozenset(), [0.5], [], "deletion"),
    (frozenset(combinations(range(3), 2)), [0.1], [], "addition"),
    (frozenset({(0, 1)}), [0.8, 0.9], [(1, 0)], "deletion"),
])
def test_empty_draw_stops_without_switching_or_scoring_partial_groups(search, original, coins, draws, pool):
    phase = search.ofs(3, original, 1, lambda g: pytest.fail("partial group scored"), k=2, rng=Draws(coins, draws))
    assert phase.graph is None and phase.queries == 0
    assert phase.stop_reason == "pool_empty" and phase.empty_pool == pool


def test_empty_draw_after_a_scored_group_counts_only_completed_queries(search):
    calls = []
    # Remove the only edge and add one. The second group adds one, then draws a deletion.
    rng = Draws([0.8, 0.1, 0.1, 0.8], [(1, 0), (5, 0), (4, 0)])
    phase = search.ofs(4, frozenset({(0, 1)}), 1, lambda g: calls.append(g) or 1, rng=rng, k=2, eta=2)
    assert calls == [frozenset({(0, 2)})]
    assert phase.queries == 1 and phase.graph is None
    assert phase.stop_reason == "pool_empty" and phase.empty_pool == "deletion"


def test_no_flip_after_eta_complete_groups(search):
    calls = []
    rng = Draws([0.1, 0.8], [(5, 0), (5, 0)])
    phase = search.ofs(5, BASE, 1, lambda g: calls.append(g) or 1, rng=rng, k=1, eta=2)
    assert phase.graph is None and phase.queries == len(calls) == 2 and phase.stop_reason == "budget"


def test_obs_refreshes_difference_pool_and_retries_failed_groups(search):
    # Letters denote four toggles, including additions and removals relative to the original.
    toggles = dict(zip("abcd", [(0, i) for i in range(1, 5)], strict=True))
    original = frozenset({toggles["a"], toggles["b"]})
    first = original ^ frozenset(toggles.values())
    calls = []

    def classify(edges):
        state = "".join(c for c, edge in toggles.items() if edge in edges ^ original)
        calls.append(state)
        return int(state not in {"abcd", "acd"})

    phase = search.obs(original, first, 1, classify, rng=Draws([], []), k=2)
    # Fail ab, then a alone. Accept undoing b. Reset the pool (a eligible again) and grow k.
    assert calls == ["cd", "bcd", "acd", "d", "cd", "ad", "ac"]
    assert phase.graph == first ^ {toggles["b"]}
    assert phase.queries == 7 and phase.stop_reason == "empty_pool"


def test_obs_queries_the_original_at_distance_one_using_clamped_k(search):
    calls = []
    first = BASE ^ {(0, 2)}
    phase = search.obs(BASE, first, 0, lambda g: calls.append(g) or 0, rng=Random(1), k=5)
    assert calls == [BASE] and phase.graph == first and phase.stop_reason == "empty_pool"


def test_obs_budget_retains_last_accepted_graph(search):
    calls = []
    first = frozenset(combinations(range(3), 2))
    phase = search.obs(frozenset(), first, 0, lambda g: calls.append(g) or int(bool(g)),
                       rng=Draws([], []), k=1, eta=2)
    assert calls == [frozenset({(0, 2), (1, 2)}), frozenset()]
    assert phase.queries == 2 and phase.graph == calls[0] and phase.stop_reason == "budget"


@pytest.mark.parametrize("params", [{"k": 0}, {"eta": False}, {"eta": 0}, {"k": 1.2}])
def test_parameters_are_positive_integers(search, params):
    with pytest.raises(ValueError, match="positive integer"):
        search.ofs(5, BASE, 1, lambda g: 1, rng=Random(0), **params)
    with pytest.raises(ValueError, match="positive integer"):
        search.obs(BASE, BASE ^ {(0, 2)}, 1, lambda g: 0, rng=Random(0), **params)


def test_all_simple_graphs_round_trip_through_protocol_and_preserve_distance(method):
    model = GraphOracle()
    graph = method.GraphView.from_instance(model.instance("mixed", "graph", "full"))
    pairs = list(combinations(range(5), 2))
    for mask in range(1 << len(pairs)):
        candidate = frozenset(edge for i, edge in enumerate(pairs) if mask & (1 << i))
        logical = frozenset((tuple(RELATION), u, v) for u, v in candidate)
        edits = graph.edits(logical)
        assert model.decode(edits) == candidate
        # Independent dense-adjacency definition from notebook cell 9.
        differing_entries = sum(((min(i, j), max(i, j)) in BASE) != ((min(i, j), max(i, j)) in candidate)
                                for i in range(5) for j in range(5))
        assert method.edit_distance(graph.original, logical) == len(edits) == differing_entries // 2


@pytest.mark.parametrize("case", ["typed", "two_stores", "loop", "parallel", "bad_count", "endpoint"])
def test_reject_incompatible_instance(method, case):
    graph = {"nodes": {"v": 3}, "edges": {"v,r,v": 2}, "edge_lists": {"v,r,v": [[1, 0], [1, 2]]}}
    if case == "typed":
        graph["nodes"]["author"] = 0
    elif case == "two_stores":
        graph["edges"]["v,s,v"] = 0
        graph["edge_lists"]["v,s,v"] = []
    elif case == "bad_count":
        graph["edges"]["v,r,v"] = 3
    else:
        graph["edge_lists"]["v,r,v"][1] = {"loop": [0, 0], "parallel": [1, 0], "endpoint": [False, 0]}[case]
    with pytest.raises(ValueError):
        method.GraphView.from_instance(graph)


@pytest.mark.parametrize("missing", ["graph_domain", "add_edge", "drop_edge"])
def test_reject_unqualified_adapter_before_query(method, missing):
    ctx = context()
    if missing == "graph_domain":
        del ctx.info[missing]
    else:
        ctx.info["edit_ops"].remove(missing)
    with pytest.raises(ValueError, match="incompatible adapter"):
        method.explain_one(object(), "mixed", ctx)


@pytest.mark.parametrize("params", [{"scope": "all"}, {"mode": "ofs"}, {"max_candidates": 200}, {"max_edits": 1}])
def test_old_parameters_are_rejected(method, params):
    with pytest.raises(ValueError, match="unsupported"):
        method.explain_one(GraphOracle(), "mixed", context(**params))


@pytest.mark.parametrize("response", [[], [0, 1], ["0.6"], [True], [float("nan")], [float("inf")]])
def test_invalid_prediction(method, monkeypatch, response):
    model = GraphOracle()
    monkeypatch.setattr(model, "predict", lambda *args: response)
    with pytest.raises(ValueError, match="probability|finite"):
        method.explain_one(model, "mixed", context(k=1, seed=42))


def test_wrapper_returns_verified_score_after_successful_then_rejected_restorations(method, monkeypatch):
    model = GraphOracle()
    calls = []

    def predict(key, view, edit_sets):
        edits, = edit_sets
        calls.append(edits)
        distance = len(model.decode(edits) ^ BASE)
        return [{0: 0.7, 1: 0.6, 3: 0.2}[distance]]

    monkeypatch.setattr(model, "predict", predict)
    result = method.explain_one(model, "mixed", context(k=3, eta=3, seed=4))
    assert [len(edits) for edits in calls] == [3, 0, 1, 0]
    assert result["found"] and result["edits"] == calls[2] and result["final_score"] == 0.6
    assert result["forward_distance"] == 3 and result["distance"] == 1
    assert result["backward_scored"] == 3 and result["stop_reason"] == "backward_empty_pool"


def test_full_published_defaults(search):
    original = frozenset(list(combinations(range(202), 2))[::2])  # both pools exceed 5 * 2000
    # No-flip classifier with the paper's default forward budget. Check distances without copying a trajectory.
    distances = []

    def classify(edges):
        distances.append(search.edit_distance(original, edges))
        return 1

    phase = search.ofs(202, original, 1, classify, rng=Random(42))
    assert phase.graph is None and phase.queries == 2000
    assert distances == list(range(5, 10001, 5))


def test_runner_simple_graph_protocol(tmp_path):
    model = tmp_path / "models" / "graph-oracle"
    dataset = tmp_path / "datasets" / "mock"
    model.mkdir(parents=True)
    dataset.mkdir(parents=True)
    api = Path(__file__).parent / "fixtures" / "ofs_obs_model.py"
    (model / "component.toml").write_text(f'[model]\napi = "{api.as_posix()}"\nviews = ["graph"]\n')
    instances = dataset / "instances.jsonl"
    instances.write_text("".join(json.dumps({"key": k, "split": "test"}) + "\n" for k in GraphOracle().keys()))
    (dataset / "component.toml").write_text(f'[dataset]\ninstances = "{instances.as_posix()}"\n')
    config = tmp_path / "smoke.toml"
    config.write_text(f'dataset = "{dataset.as_posix()}"\n[[pairs]]\nname = "mock"\nmodel = "{model.as_posix()}"\n'
                      'explainer = "ofs-obs"\nparams = {seed=0, k=2, eta=1}\n')
    experiment = load_experiment(config)
    assert run_experiment(experiment, Local(), runs_root=tmp_path) == 0
    output = tmp_path / "smoke" / "mock" / "explanations.jsonl"
    flip, failed, clean = read_records(output)
    assert flip["found"] and flip["forward_distance"] == flip["distance"] == 2
    assert {edit["op"] for edit in flip["edits"]} == {"add_edge", "drop_edge"}
    assert flip["calls"] == flip["scored"] == 2 and flip["forward_scored"] == flip["backward_scored"] == 1
    assert GraphOracle().predict("mixed", "graph", [flip["edits"]]) == [flip["final_score"]] == [0.6]
    assert failed["stop_reason"] == "forward_budget" and failed["backward_scored"] == 0 and failed["edits"] == []
    assert failed["empty_pool"] is None
    assert clean["skipped"] == "not flagged" and clean["scored"] == 0
    assert summarise(output)["validity"] == 0.5

    # With the Kafka smoke settings the second group runs out of deletions before reaching k.
    experiment.keys = ["stays"]
    pair = experiment.pairs[0]
    pair.name = "empty-pool"
    pair.params = {"seed": 0, "k": 5, "eta": 2000}
    assert run_experiment(experiment, Local(), runs_root=tmp_path) == 0
    output = tmp_path / "smoke" / pair.name / "explanations.jsonl"
    record, = read_records(output)
    assert record["stop_reason"] == "forward_pool_empty" and record["empty_pool"] == "deletion"
    assert record["calls"] == record["scored"] == record["forward_scored"] == 1
    assert record["backward_scored"] == 0 and record["forward_distance"] is None
    assert not record["found"] and record["edits"] == [] and record["final_score"] == record["original_score"]
    row = summarise(output)
    assert row["explained"] == 1 and row["errors"] == 0 and row["validity"] == 0
