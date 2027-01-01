"""
The MLM method's search and its plumbing (explainers/mlm-edits), with stand-ins for the masked language
model and the model to explain, so no PyTorch is needed.
"""

import importlib.util
import itertools
import sys

import pytest

from cfstudy.config import STUDY

METHOD = STUDY / "explainers" / "mlm-edits"
PLAIN = ("search", "mlm", "explain")


def load_method():
    """
    The method's modules. explain.py imports its siblings by their plain names, so those names point at
    them while they load, and afterwards back at whatever they held: other methods' tests import their own
    search and explain modules by the same names.
    """
    saved_modules = {name: sys.modules.get(name) for name in PLAIN}
    saved_path = list(sys.path)
    sys.path.insert(0, str(METHOD))
    loaded = {}
    try:
        for name in PLAIN:
            spec = importlib.util.spec_from_file_location(name, METHOD / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
    finally:
        sys.path[:] = saved_path
        for name, module in saved_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return loaded["search"], loaded["mlm"], loaded["explain"]


search, mlm, explain = load_method()


def positions(n=6):
    return [search.Position(i, "u", i + 1, f"Ġt{i}", f"t{i}", {"op": "replace", "file": 0, "line": i + 1,
                                                               "start": 0, "end": 2}, f"F:{i + 1}")
            for i in range(n)]


def propose(sets, options=("X1", "X2")):
    """Every combination of the options, one per position, best first."""
    return [list(itertools.product(options, repeat=len(chosen))) for chosen in sets]


def scorer(drops, base=0.8):
    """Score after an edit set: base minus the drop of each (line, text) it holds."""
    def score(edit_sets):
        return [base - sum(drops.get((e["line"], e["text"]), 0.0) for e in edits) for edits in edit_sets]
    return score


def text_of(position, piece):
    return piece


def test_a_single_token_that_flips_is_found_in_the_first_round():
    result = search.search(positions(), 0.5, propose, scorer({(3, "X1"): 0.5}), text_of, search.Params(k=2))
    assert [(c.size, c.edits[0]["line"], c.edits[0]["text"]) for c in result.flips] == [(1, 3, "X1")]
    assert result.rounds == 1 and result.flips[0].score == pytest.approx(0.3)
    assert result.flips[0].edits[0]["old"] == "t2" and result.flips[0].edits[0]["new_piece"] == "X1"


def test_a_pair_is_found_by_growing_the_best_single():
    drops = {(2, "X1"): 0.2, (4, "X1"): 0.15}
    result = search.search(positions(), 0.5, propose, scorer(drops), text_of, search.Params(k=4, shortlist=3))
    assert result.rounds == 2
    [best] = result.flips[:1]
    assert best.size == 2 and sorted(e["line"] for e in best.edits) == [2, 4]
    assert best.score == pytest.approx(0.45)


def test_the_budget_ends_a_search_and_the_first_round_samples():
    params = search.Params(k=2, budget=10, first_round_share=0.6, batch=4, seed=1)
    result = search.search(positions(40), 0.1, propose, scorer({}), text_of, params)
    assert not result.flips and result.scored <= 10
    assert 0 < result.tried_single < 40 and result.best is not None


def test_a_flip_the_model_cannot_parse_is_refused():
    result = search.search(positions(), 0.5, propose, scorer({(3, "X1"): 0.5, (3, "X2"): 0.5}), text_of,
                           search.Params(k=2), accept=lambda c: c.edits[0]["text"] == "X2")
    assert [c.edits[0]["text"] for c in result.flips] == ["X2"] and result.rejected == 1


def test_a_set_whose_flip_is_refused_is_kept_but_not_grown():
    asked = []

    def score(edit_sets):
        asked.extend(sorted(e["line"] for e in edits) for edits in edit_sets)
        return scorer({(3, "X1"): 0.5, (2, "X1"): 0.2, (4, "X1"): 0.15})(edit_sets)

    result = search.search(positions(), 0.5, propose, score, text_of, search.Params(k=4, shortlist=3),
                           accept=lambda c: all(e["line"] != 3 for e in c.edits))
    assert [sorted(e["line"] for e in c.edits) for c in result.flips] == [[2, 4]]
    assert result.rejected == 1 and [e["line"] for e in result.refused.edits] == [3]
    assert not any(3 in lines and len(lines) > 1 for lines in asked)


def test_params_read_the_experiment_file_and_ignore_the_rest():
    params = search.Params.of({"k": "5", "first_round_share": "0.5", "only_flagged": False, "seed": 7})
    assert (params.k, params.first_round_share, params.seed, params.max_size) == (5, 0.5, 7, 5)


def test_joint_replacements_are_the_most_likely_combinations():
    per_position = {0: [(-0.1, "a"), (-2.0, "b")], 1: [(-0.2, "c"), (-0.3, "d")]}
    assert mlm.joint(per_position, 2, 3) == [("a", "c"), ("a", "d"), ("b", "c")]
    assert mlm.joint({0: []}, 1, 3) == []                      # a position with no usable proposal


def test_code_and_text_views_give_positions_and_windows():
    code = {"files": [{"file": 0, "path": "A.java", "tokens": [
        {"position": 1, "piece": "int", "text": "int", "editable": True, "head_line": 3, "start": 0, "end": 3},
        {"position": 2, "piece": "Ġa", "text": "a", "editable": True, "head_line": 3, "start": 4, "end": 5},
        {"position": 3, "piece": "Ċ", "text": "\n", "editable": False, "head_line": 3, "start": 5, "end": 6}]},
        {"file": 1, "path": "B.java", "tokens": []}]}
    found, windows = explain.positions_of(code, "code")
    assert windows == {"file 0": ["int", "Ġa", "Ċ"]}
    assert [(p.index, p.edit["line"], p.edit["start"], p.label) for p in found] == [(1, 3, 0, "A.java:3"),
                                                                                    (2, 3, 4, "A.java:3")]
    # A model that reads more than one window of a file lists the parts, each with positions of its own.
    parts = [{"file": 0, "part": n, "path": "A.java", "tokens": code["files"][0]["tokens"]} for n in (0, 1)]
    found, windows = explain.positions_of({"files": [{"file": 0}], "windows": parts}, "code")
    assert list(windows) == ["file 0, part 0", "file 0, part 1"] and len(found) == 4
    with pytest.raises(ValueError, match="tokenizer"):
        explain.positions_of({"files": [{"file": 0}]}, "code")
    text = {"tokens": [{"position": 1, "piece": "fix", "text": "fix", "editable": True, "field": "title",
                        "start": 0, "end": 3}]}
    found, windows = explain.positions_of(text, "text")
    assert windows == {"text": ["fix"]} and found[0].edit == {"op": "replace", "field": "title", "start": 0, "end": 3}
    with pytest.raises(ValueError, match="cover its window"):
        explain.window_of([{"position": 2, "piece": "x"}], "u")
