"""The standard-library measures against values PR_Risk_Main's originals (numpy, sklearn) computed on the
same predictions (tests/fixtures/expected_metrics.json). The threshold must be the very one the original
chooses: it decides every test measure that follows."""

import csv
import json
import math
from pathlib import Path

import pytest

from modelstudy import metrics as M

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED = json.loads((FIXTURES / "expected_metrics.json").read_text(encoding="utf-8"))


def load(name):
    rows = list(csv.DictReader(open(FIXTURES / f"predictions_{name}.csv", encoding="utf-8")))
    return ([int(r["label"]) for r in rows], [float(r["prob"]) for r in rows], [float(r["churn"]) for r in rows],
            [int(r["pr"]) for r in rows])


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_measures_match_the_originals(name):
    labels, probs, churn, prs = load(name)
    want = EXPECTED[name]
    assert len({M.np_round(p, 4) for p in probs}) == want["unique_rounded"]
    threshold = M.choose_threshold(labels, probs)
    assert threshold == want["threshold"]
    assert M.roc_auc(labels, probs) == pytest.approx(want["roc_auc"], abs=1e-12)
    assert M.average_precision(labels, probs) == pytest.approx(want["pr_auc"], abs=1e-12)
    assert M.mcc(labels, [int(p >= threshold) for p in probs]) == pytest.approx(want["mcc"], abs=1e-12)
    assert M.recall_at_effort(labels, probs, churn, prs) == want["recall_at_20_effort"]
    for q, value in want["quantiles"].items():
        assert M.np_quantile(probs, float(q)) == value


def test_the_fixtures_cover_both_threshold_paths():
    counts = {name: EXPECTED[name]["unique_rounded"] for name in EXPECTED}
    assert any(c > 200 for c in counts.values()) and any(c <= 200 for c in counts.values())


def test_one_class_gives_nan_not_an_error():
    assert math.isnan(M.roc_auc([1, 1, 1], [0.1, 0.2, 0.3]))
    assert math.isnan(M.average_precision([0, 0], [0.1, 0.2]))
    assert M.mcc([1, 0, 1], [1, 1, 1]) == 0.0


def test_weighted_auc_with_every_item_once_is_the_plain_auc():
    labels, probs, _, _ = load("ties")
    assert M.WeightedAuc(labels, probs)([1] * len(labels)) == pytest.approx(M.roc_auc(labels, probs), abs=1e-12)


def test_weighted_auc_counts_repeats():
    labels, scores = [0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8]
    counts = [2, 1, 0, 3]
    expanded_labels = [0, 0, 1, 1, 1, 1]
    expanded_scores = [0.1, 0.1, 0.4, 0.8, 0.8, 0.8]
    assert M.WeightedAuc(labels, scores)(counts) == pytest.approx(M.roc_auc(expanded_labels, expanded_scores))


def test_bootstrap_is_paired_and_repeatable():
    labels, probs, _, _ = load("many")
    draws = M.resample_counts(len(labels), 50, seed=0)
    assert draws == M.resample_counts(len(labels), 50, seed=0)
    assert all(sum(c) == len(labels) for c in draws)
    same = [M.WeightedAuc(labels, probs)]
    assert M.bootstrap_mean_auc(same, draws, same) == (0.0, 0.0)
    lo, hi = M.bootstrap_mean_auc(same, draws)
    assert lo <= M.roc_auc(labels, probs) <= hi


def test_the_variance_of_a_difference_matches_the_bootstrap():
    labels, probs, churn, _ = load("many")
    other = [p + 0.15 * math.sin(i) for i, p in enumerate(probs)]                  # the same model, blurred
    shares = M.auc_shares(labels, probs)
    for wanted in (0, 1):
        assert M.mean([s for s, y in zip(shares, labels, strict=True) if y == wanted]) == pytest.approx(
            M.roc_auc(labels, probs))
    error = math.sqrt(M.paired_auc_variance(labels, [probs], [other]))
    low, high = M.bootstrap_mean_auc([M.WeightedAuc(labels, probs)], M.resample_counts(len(labels), 600),
                                     [M.WeightedAuc(labels, other)])
    assert high - low == pytest.approx(2 * 1.96 * error, rel=0.15)
    assert M.paired_auc_variance(labels, [probs, other], [probs, other]) == 0      # a model against itself
    assert math.isnan(M.paired_auc_variance([1, 0, 0], [[0.3, 0.2, 0.1]], [[0.1, 0.2, 0.3]]))      # one buggy PR


def test_spread_is_the_population_sd():
    assert M.sd([1.0, 3.0]) == 1.0
    assert M.mean([1.0, float("nan"), 3.0]) == 2.0
