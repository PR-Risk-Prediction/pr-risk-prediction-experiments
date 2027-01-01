"""The same OFS/OBS entry point and protocol applied to different adapter domains."""

import importlib
import json
from pathlib import Path
from random import Random
from types import SimpleNamespace

import pytest

from cfstudy.config import Local, get_component, load_experiment
from cfstudy.protocol import read_records
from cfstudy.runner import run_experiment
from fixtures.ofs_obs_domains import (
    ARC,
    AVOIDS,
    INVERSE,
    NEIGHBOR,
    VISITS,
    DirectedOracle,
    PairedOracle,
    TypedOracle,
)


@pytest.fixture
def method(monkeypatch):
    monkeypatch.syspath_prepend(str(get_component("ofs-obs", "explainer").dir))
    return importlib.import_module("explain")


def read_view(method, model):
    return method.GraphView.from_instance(model.instance("mixed", "graph", "full"), "typed_relations", model.relations)


def external(model, edge):
    rel, i, j = edge
    u, v = model.ids[rel[0]][i], model.ids[rel[2]][j]
    if rel == NEIGHBOR:
        u, v = sorted((u, v))
    return rel, u, v


@pytest.mark.parametrize("adapter", [DirectedOracle, TypedOracle, PairedOracle])
def test_every_representable_graph_round_trips_and_costs_one_per_difference(method, adapter):
    model = adapter()
    graph = read_view(method, model)
    coordinates = list(graph.universe)
    assert len(coordinates) == len(graph.universe) == len(set(coordinates))
    assert {external(model, e) for e in coordinates} == model.eligible
    assert {external(model, e) for e in graph.original} == model.original
    # Exercises opposite directions, empty declared stores, and different relations on the same endpoints.
    for mask in range(1 << len(coordinates)):
        candidate = frozenset(e for i, e in enumerate(coordinates) if mask & (1 << i))
        expected = {external(model, e) for e in candidate}
        edits = graph.edits(candidate)
        assert model.decode(edits) == expected
        assert len(model.original ^ expected) == method.edit_distance(graph.original, candidate) == len(edits)


@pytest.mark.parametrize("add", [True, False])
def test_typed_pool_is_uniform_over_logical_edges(method, add):
    graph = read_view(method, PairedOracle())
    expected = set(graph.universe) - graph.original if add else graph.original

    class IndexedDraw(Random):
        def random(self):
            return 0.49 if add else 0.5

        def randrange(self, size):
            assert size == len(expected)
            return self.index

    rng = IndexedDraw()
    outcomes = []
    for rng.index in range(len(expected)):
        result = method.forward_search(graph.universe, graph.original, 1, lambda g: 0, rng=rng, k=1, eta=1)
        outcomes.extend(result.graph ^ graph.original)
    assert set(outcomes) == expected and len(outcomes) == len(expected)


def test_seeded_trajectory_is_independent_of_reverse_storage_and_schema_order(method):
    def trajectory(model):
        model.relations.reverse()
        graph = read_view(method, model)
        calls = []

        def classify(candidate):
            calls.append(graph.edits(candidate))
            return int(model.predict("mixed", "graph", [calls[-1]])[0] >= 0.7)

        rng = Random(0)
        first = method.forward_search(graph.universe, graph.original, 1, classify, rng=rng, k=2, eta=2)
        last = method.obs(graph.original, first.graph, 1, classify, rng=rng, k=2, eta=2)
        return calls, graph.edits(last.graph)

    plain = TypedOracle()
    paired = PairedOracle()
    paired.relations.reverse()
    assert trajectory(plain) == trajectory(paired) == trajectory(PairedOracle())


@pytest.mark.parametrize("directed", [True, False])
def test_explicit_self_loops_and_overlapping_type_local_ids(method, directed):
    model = DirectedOracle()
    model.ids["station"] = ["x", 99]
    model.rows[ARC] = [["x", "x"]]
    model.relations[0].update(self_loops=True, directed=directed)
    graph = read_view(method, model)
    assert len(graph.universe) == (4 if directed else 3)
    assert (ARC, 0, 0) in graph.original and (ARC, 1, 1) in set(graph.universe)

    model = TypedOracle()
    model.ids["place"] = [100, 20]
    model.rows[VISITS] = [[100, 100]]
    graph = read_view(method, model)
    assert (VISITS, 0, 0) in graph.original  # different typed vertices
    assert len(graph.universe) == 9


def test_cross_type_undirected_and_separately_toggleable_opposite_stores(method):
    model = TypedOracle()
    model.relations[0]["directed"] = False
    model.relations.append({"relation": list(INVERSE), "directed": True})
    model.rows[INVERSE] = [["north", 20]]
    graph = read_view(method, model)
    assert len(graph.universe) == 13 and len(graph.original) == 4
    assert (VISITS, 1, 0) in graph.original and (INVERSE, 0, 1) in graph.original


@pytest.mark.parametrize(("problem", "message"), [
    ("reverse", "paired reverse"), ("mirror", "mirrored"), ("reused_store", "duplicate store"),
    ("parallel", "parallel"), ("undeclared", "undeclared"), ("unknown_id", "unknown endpoint"),
    ("ids", "node identities"), ("counts", "edge count"), ("loop", "self-loop"), ("single", "duplicate logical"),
    ("flag", "boolean"), ("constraint", "unsupported relation"), ("inverse_types", "swapped endpoint"),
])
def test_inconsistent_metadata_fails_explicitly(method, problem, message):
    model = PairedOracle()
    if problem == "reverse":
        model.rows[INVERSE].pop()
    elif problem == "mirror":
        model.rows[NEIGHBOR].pop()
    elif problem == "reused_store":
        model.relations.append({"relation": list(INVERSE), "directed": True})
    elif problem == "parallel":
        model.rows[VISITS].append(model.rows[VISITS][0])
    elif problem == "undeclared":
        model.rows["place", "surprise", "place"] = []
    elif problem == "unknown_id":
        model.rows[VISITS][0][0] = "absent"
    elif problem == "ids":
        model.ids["object"] = [20, 20]
    elif problem == "loop":
        model.rows[NEIGHBOR].append([100, 100])
    elif problem == "single":
        model.relations[-1]["storage"] = "single"
    elif problem == "flag":
        model.relations[1]["directed"] = "yes"
    elif problem == "constraint":
        model.relations[0]["max_degree"] = 1
    elif problem == "inverse_types":
        model.relations[0]["reverse"] = list(NEIGHBOR)
    graph = model.instance("mixed", "graph", "full")
    if problem == "counts":
        graph["edges"][",".join(NEIGHBOR)] += 1
    with pytest.raises(ValueError, match=message):
        method.GraphView.from_instance(graph, "typed_relations", model.relations)


def test_empty_relation_and_empty_pool_semantics(method):
    model = TypedOracle()
    model.rows = {AVOIDS: []}
    graph = read_view(method, model)
    assert not graph.original and len(graph.universe) == 9
    phase = method.forward_search(graph.universe, graph.original, 1, lambda _: pytest.fail(), rng=Random(0), k=1)
    assert phase.graph is None and phase.queries == 0
    assert phase.stop_reason == "pool_empty" and phase.empty_pool == "deletion"


def test_backward_refinement_retains_a_valid_mixed_cf_on_a_paired_domain(method):
    model = PairedOracle()
    ctx = SimpleNamespace(info=model.info(), view="graph", original_score=0.7, threshold=0.7,
                          params={"seed": 0, "k": 4, "eta": 25})
    result = method.explain_one(model, "mixed", ctx)
    assert result["forward_distance"] == 4 and result["distance"] == 2
    assert result["stop_reason"] == "backward_empty_pool" and result["found"]
    assert model.predict("mixed", "graph", [result["edits"]]) == [result["final_score"]] == [0.4]
    assert result == method.explain_one(PairedOracle(), "mixed", ctx)


def test_multimodel_runner(tmp_path):
    # The runner selects test models only. All pairs invoke the same registered component and parameters.
    fixture = Path(__file__).parent / "fixtures"
    dataset = tmp_path / "datasets" / "mock"
    dataset.mkdir(parents=True)
    instances = dataset / "instances.jsonl"
    instances.write_text(json.dumps({"key": "mixed", "split": "test"}) + "\n")
    (dataset / "component.toml").write_text(f'[dataset]\ninstances = "{instances.as_posix()}"\n')
    config = tmp_path / "domains.toml"
    parts = [f'dataset = "{dataset.as_posix()}"\n']
    kinds = ["undirected", "directed", "typed", "paired", "unsupported"]
    for kind in kinds:
        folder = tmp_path / "models" / kind
        folder.mkdir(parents=True)
        api = fixture / ("ofs_obs_model.py" if kind == "undirected" else "ofs_obs_domains.py")
        (folder / "component.toml").write_text(f'[model]\napi = "{api.as_posix()}"\nviews = ["graph"]\n')
        parts.append(f'[[pairs]]\nname = "{kind}"\nmodel = "{folder.as_posix()}"\nexplainer = "ofs-obs"\n'
                     f'options = {{kind = "{kind}"}}\nparams = {{k = 2, eta = 1, seed = 0}}\n')
    config.write_text("\n".join(parts))
    assert run_experiment(load_experiment(config), Local(), runs_root=tmp_path) == 0
    for kind in kinds:
        record, = read_records(tmp_path / "domains" / kind / "explanations.jsonl")
        if kind == "unsupported":
            assert not record["found"] and "require add_edge and drop_edge" in record["error"]
            assert record["scored"] == 0
            continue
        assert record["found"] and record["final_score"] < record["threshold"] <= record["original_score"]
        assert record["eligible_edges"] == {"undirected": 10, "directed": 6, "typed": 9, "paired": 9}[kind]
        assert record["forward_distance"] == record["distance"] == 2
        assert record["forward_scored"] == record["backward_scored"] == 1
        assert record["calls"] == record["scored"] == 2
        assert {e["op"] for e in record["edits"]} == {"add_edge", "drop_edge"}


def universes(domain):
    """Graph domains of every shape, with more than one relation in some."""
    def family(src, name, dst, directed, loops=False):
        return domain.Family((src, name, dst), directed, loops, "single")
    shapes = [[family("a", "r", "a", False)], [family("a", "r", "a", False, True)], [family("a", "r", "a", True)],
              [family("a", "r", "a", True, True)], [family("a", "r", "b", True)]]
    shapes.append([shapes[2][0], family("a", "s", "a", False), family("b", "t", "a", False),
                   family("b", "u", "b", True)])
    for a, b in [(0, 0), (1, 0), (1, 2), (2, 3), (5, 4), (7, 1)]:
        for families in shapes:
            yield domain.CandidateUniverse({"a": range(a), "b": range(b)}, tuple(families))


def test_the_universe_knows_the_place_of_every_edge(method):
    domain = importlib.import_module("domain")
    for universe in universes(domain):
        written_out = list(universe)
        assert len(universe) == len(written_out)
        assert [universe[i] for i in range(len(universe))] == written_out
        assert [universe.place(e) for e in written_out] == list(range(len(universe)))
        for outside in (-1, len(universe)):
            with pytest.raises(IndexError):
                universe[outside]


def test_sampling_without_the_list_draws_what_the_list_draws(method):
    domain, search = importlib.import_module("domain"), importlib.import_module("search")
    for seed, universe in enumerate(universes(domain)):
        written_out = list(universe)
        original = frozenset(Random(seed).sample(written_out, len(written_out) // 3))
        lazy, listed = domain.Additions(universe, original), search.Listed(e for e in written_out if e not in original)
        a, b = Random(seed), Random(seed)
        while listed:
            assert lazy.take(a) == listed.take(b) and len(lazy) == len(listed)
        assert not lazy

        def classify(graph, original=original):
            return int(len(graph ^ original) < 6)

        runs = [search.forward_search(edges, original, 1, classify, rng=Random(seed), k=2, eta=9)
                for edges in (universe, written_out)]
        assert runs[0] == runs[1]


def test_a_graph_with_millions_of_possible_edges_needs_no_list_of_them(method):
    domain, search = importlib.import_module("domain"), importlib.import_module("search")
    universe = domain.CandidateUniverse({"n": range(20_000)}, (domain.Family(("n", "r", "n"), False, False, "single"),))
    original = frozenset((("n", "r", "n"), i, i + 1) for i in range(19_999))
    assert len(universe) == 199_990_000
    phase = search.forward_search(universe, original, 1, lambda g: int(len(g ^ original) < 50), rng=Random(1))
    assert phase.stop_reason == "flip" and all(u < v for _, u, v in phase.graph)
