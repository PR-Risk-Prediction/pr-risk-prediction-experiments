"""The feature selection (features/selection.py): what each step drops, on small made-up nodes. The numbers it gives on
Kafka are in docs/decisions.md; running it needs PR_Risk_Main's graphs."""

import pickle
import sys

import pytest

from modelstudy.config import STUDY

np = pytest.importorskip("numpy")
sys.path.insert(0, str(STUDY / "features"))
import selection as sel  # noqa: E402

GROUPS = {"pr:total_churn": "size", "pr:src_churn": "size", "pr:test_inclusion": "tests", "pr:bug_fix": "intent",
          "author:prior_prs": "author_history", "author:prior_bug_rate": "author_history",
          "file:additions": "size", "file:extension": "file_type"}


def columns(n=400):
    """Two inputs that repeat each other, and one of its own."""
    rng = np.random.default_rng(3)
    size, other = rng.normal(size=n), rng.normal(size=n)
    return np.column_stack([size, size + 0.1 * rng.normal(size=n), other])


def nodes(n=400):
    rng = np.random.default_rng(4)
    pr = np.column_stack([columns(n), rng.integers(0, 2, n)])
    return {"pr": (["pr:total_churn", "pr:src_churn", "pr:test_inclusion", "pr:bug_fix"], pr),
            "author": (["author:prior_prs", "author:prior_bug_rate"], rng.normal(size=(n, 2))),
            "file": (["file:additions", "file:extension"], rng.normal(size=(2 * n, 2)))}


def test_ranks_share_ties_and_correlation_ignores_the_scale():
    assert sel.ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]
    x = np.arange(1.0, 30.0)
    assert sel.spearman(np.column_stack([x, -np.exp(x / 5)]))[0, 1] == pytest.approx(1.0)


def test_of_two_inputs_that_repeat_each_other_one_stays():
    left, dropped = sel.autospearman(columns(), ["a", "b", "c"])
    assert "c" in left and len(left) == 2 and len(dropped) == 1
    (gone, why), = dropped.items()
    assert why.startswith(f"it repeats {'a' if gone == 'b' else 'b'} (0.9")
    for wanted in ("a", "b"):
        assert sel.autospearman(columns(), ["a", "b", "c"], prefer=[wanted])[0] == [wanted, "c"]


def test_a_constant_input_and_one_the_others_predict_together_go():
    rng = np.random.default_rng(5)
    parts = rng.normal(size=(500, 4))
    same = np.full(500, np.log1p(1.0))                                 # its standard deviation is 1e-16, not 0
    values = np.column_stack([parts, parts.sum(axis=1), same])         # each part correlates 0.5 with the sum
    left, dropped = sel.autospearman(values, ["a", "b", "c", "d", "sum", "same"])
    assert dropped["same"] == "it has the same value on every node"
    assert len(left) == 4 and sum("the others together predict it" in why for why in dropped.values()) == 1


def test_a_dropped_input_says_so_when_nothing_left_stands_in_for_it():
    # a repeats b, b repeats c and c repeats d, but a and c do not repeat each other. b goes first, then c.
    rng = np.random.default_rng(1)
    names, rho = ["a", "b", "c", "d"], np.eye(4)
    for i, j, r in ((0, 1, 0.80), (1, 2, 0.85), (0, 2, 0.60), (2, 3, 0.75), (1, 3, 0.65), (0, 3, 0.30)):
        rho[i, j] = rho[j, i] = r
    values = rng.normal(size=(4000, 4)) @ np.linalg.cholesky(rho).T
    left, dropped = sel.autospearman(values, names)
    assert left == ["a", "d"] and "b" in dropped and "c" in dropped
    assert "which is dropped too" not in dropped["c"] and dropped["c"].startswith("it repeats d")


def test_each_step_drops_its_own_kind_and_the_team_can_overrule_step_two():
    result = sel.select(GROUPS, nodes())
    steps = {name: step for name, (step, _) in result.items()}
    assert steps["author:prior_bug_rate"] == steps["file:extension"] == 1
    assert steps["pr:bug_fix"] == steps["author:prior_prs"] == 2
    assert sorted(steps[n] for n in ("pr:total_churn", "pr:src_churn")) == [0, 3]
    assert steps["pr:test_inclusion"] == steps["file:additions"] == 0

    chosen = sel.select(GROUPS, nodes(), keep=["author:prior_prs"], drop=["pr:test_inclusion"], prefer=["pr:src_churn"])
    assert chosen["author:prior_prs"][0] == 0 and chosen["pr:test_inclusion"] == (2, "the team's decision")
    assert chosen["pr:src_churn"][0] == 0 and chosen["pr:total_churn"][0] == 3


def test_step_one_cannot_be_overruled_and_a_misspelt_input_is_named():
    with pytest.raises(SystemExit, match="step 1 is a rule"):
        sel.select(GROUPS, nodes(), keep=["author:prior_bug_rate"])
    with pytest.raises(SystemExit, match="not among the inputs: pr:churn"):
        sel.select(GROUPS, nodes(), drop=["pr:churn"])


def test_one_part_comes_back_at_a_time_and_an_invalid_input_never_does():
    result = sel.select(GROUPS, nodes(), prefer=["pr:total_churn"])
    draft = {n for n, (step, _) in result.items() if step == 0}
    back = {part: set(names) - draft for part, names in sel.with_one_part_back(GROUPS, result).items()}
    assert back == {"wording": {"pr:bug_fix"}, "author and timing": {"author:prior_prs"},
                    "repeats": {"pr:src_churn"}, "all three": {"pr:bug_fix", "author:prior_prs", "pr:src_churn"}}


def test_each_block_is_scored_by_a_model_of_the_older_rows():
    blocks = sel.later_blocks(3076)
    assert [len(later) for _, later in blocks] == [512] * 5 and len(blocks[0][0]) == 516    # as TimeSeriesSplit(5)
    for older, later in sel.later_blocks(3076, start=0.4):
        assert older[0] == 0 and older[-1] + 1 == later[0] and len(older) >= 0.4 * 3076
    assert blocks[-1][1][-1] == 3075


def test_method_numbers_are_read_as_the_trainer_scales_them(tmp_path):
    names = ["nloc_after", "rel_churn", "is_test"]
    for pr, values in ((7, [[9.0, 0.5, 1.0], [0.0, 2.0, 0.0]]), (8, np.zeros((0, 3)))):
        with open(tmp_path / f"PR_{pr}.pkl", "wb") as f:
            pickle.dump({"method": {"x": np.array(values, dtype=np.float32)}}, f)
    log = lambda x: np.sign(x) * np.log1p(np.abs(x))                     # noqa: E731
    values, counts = sel.read_methods(tmp_path, [{"pr": 7}, {"pr": 8}], names, log)
    assert counts == [2, 0]
    assert values == pytest.approx(np.array([[np.log(10), 0.5, np.log(2)], [0, 2.0, 0]]))


def test_the_script_says_when_the_draft_and_the_spec_part_ways(tmp_path):
    spec = tmp_path / "draft.toml"
    spec.write_text('[keep]\npr = ["total_churn", "bug_fix"]\nauthor = []\nfile = ["additions"]\nmethod = ["n_if"]\n')
    assert sel.spec_difference(spec, ["pr:total_churn", "pr:test_inclusion", "file:additions"]) == \
        (["pr:bug_fix"], ["pr:test_inclusion"])                          # methods were not asked about


def test_a_firm_call_holds_in_every_resample():
    made = nodes()
    sizes = {"pr": [1] * 400, "author": [1] * 400, "file": [2] * 400}
    share = sel.steadiness(GROUPS, made, sizes, {"prefer": ["pr:total_churn"]}, draws=5)
    assert share["pr:total_churn"] == 1 and share["pr:src_churn"] == 0 and share["pr:bug_fix"] == 0


def test_the_auc_of_the_cost_matches_the_study_s_own():
    from modelstudy.metrics import roc_auc
    rng = np.random.default_rng(6)
    labels, scores = rng.integers(0, 2, 60), rng.integers(0, 9, 60) / 9
    assert sel.auc(labels, scores) == pytest.approx(roc_auc(labels.tolist(), scores.tolist()))
