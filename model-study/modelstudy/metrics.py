"""Prediction measures with the standard library only, so the scoring runs in the tooling environment and in CI.

Each function is a port of what PR_Risk_Main scored Stages 1 and 2 with:

    roc_auc, average_precision   sklearn roc_auc_score and average_precision_score
    mcc                          sklearn matthews_corrcoef
    choose_threshold             graph_training/run_files.py: the validation threshold with the best MCC
    recall_at_effort             study/common.py: buggy PRs found within 20% of the changed lines
    metric_set                   study/common.py, same keys

choose_threshold must pick the very threshold the original picks, because the test measures depend on
it. Its candidates are numpy's np.round(p, 4) and np.quantile(p, np.linspace(0, 1, 201)), so both are
reproduced operation by operation (numpy's "linear" method: (n - 1) * q, then its two-sided lerp). The
tests hold values computed with the originals.

The bootstrap draws with Python's random module, so its intervals differ a little from Stage 1's numpy
draws. Point estimates are the same.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence

NAN = float("nan")
EFFORT = 0.20


# --------------------------------------------------------------------------- ranking measures
def roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve, ties counted as half (Mann-Whitney). NaN when only one class is present."""
    pos = sum(1 for y in labels if y)
    neg = len(labels) - pos
    if not pos or not neg:
        return NAN
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    u, neg_below, i = 0.0, 0, 0
    while i < len(order):
        j = i
        group_pos = group_neg = 0
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            if labels[order[j]]:
                group_pos += 1
            else:
                group_neg += 1
            j += 1
        u += group_pos * (neg_below + 0.5 * group_neg)
        neg_below += group_neg
        i = j
    return u / (pos * neg)


def average_precision(labels: Sequence[int], scores: Sequence[float]) -> float:
    """sklearn's average precision: the sum over score thresholds of the recall gained times the precision."""
    total_pos = sum(1 for y in labels if y)
    if not total_pos or total_pos == len(labels):
        return NAN
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ap, tp, fp, previous_recall, i = 0.0, 0, 0, 0.0, 0
    while i < len(order):
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            if labels[order[j]]:
                tp += 1
            else:
                fp += 1
            j += 1
        recall = tp / total_pos
        ap += (recall - previous_recall) * (tp / (tp + fp))
        previous_recall = recall
        i = j
    return ap


def mcc(labels: Sequence[int], predicted: Sequence[int]) -> float:
    """sklearn's Matthews correlation from the confusion matrix. 0 when a row or column is empty."""
    tp = sum(1 for y, p in zip(labels, predicted, strict=True) if y and p)
    tn = sum(1 for y, p in zip(labels, predicted, strict=True) if not y and not p)
    fp = sum(1 for y, p in zip(labels, predicted, strict=True) if not y and p)
    fn = sum(1 for y, p in zip(labels, predicted, strict=True) if y and not p)
    n = tp + tn + fp + fn
    true_sums, pred_sums = (tn + fp, fn + tp), (tn + fn, fp + tp)
    cov_ytyp = (tp + tn) * n - (true_sums[0] * pred_sums[0] + true_sums[1] * pred_sums[1])
    cov_ypyp = n * n - (pred_sums[0] ** 2 + pred_sums[1] ** 2)
    cov_ytyt = n * n - (true_sums[0] ** 2 + true_sums[1] ** 2)
    product = cov_ypyp * cov_ytyt
    return 0.0 if product == 0 else cov_ytyp / math.sqrt(product)


# --------------------------------------------------------------------------- numpy-exact helpers
def np_round(x: float, decimals: int) -> float:
    """np.round on a float: multiply, round half to even, divide."""
    scale = 10.0 ** decimals
    return round(x * scale) / scale


def np_quantile(values: Sequence[float], q: float) -> float:
    """np.quantile(values, q) with numpy's default linear method, operation by operation."""
    a = sorted(values)
    n = len(a)
    if n == 0:
        return NAN
    v = (n - 1) * q
    if v >= n - 1:
        return a[-1]
    if v < 0:
        return a[0]
    lo = math.floor(v)
    t = v - lo
    x, y = a[lo], a[lo + 1]
    d = y - x
    return y - d * (1 - t) if t >= 0.5 else x + d * t


def np_linspace(start: float, stop: float, num: int) -> list[float]:
    """np.linspace(start, stop, num) with the endpoint, as numpy computes it."""
    if num == 1:
        return [start]
    step = (stop - start) / (num - 1)
    values = [i * step + start for i in range(num)]
    values[-1] = stop
    return values


def choose_threshold(labels: Sequence[int], probs: Sequence[float]) -> float:
    """The decision threshold with the best MCC on these (validation) predictions, as Stages 1 and 2 chose it."""
    candidates = sorted({np_round(p, 4) for p in probs})
    if len(candidates) > 200:
        candidates = [np_quantile(probs, q) for q in np_linspace(0.0, 1.0, 201)]
    best_t, best = 0.5, -2.0
    for t in candidates:
        value = mcc(labels, [1 if p >= t else 0 for p in probs])
        if value > best:
            best_t, best = float(t), value
    return best_t


# --------------------------------------------------------------------------- effort and the measure set
def recall_at_effort(labels: Sequence[int], probs: Sequence[float], churn: Sequence[float],
                     tiebreak: Sequence | None = None, effort: float = EFFORT) -> float:
    """Share of buggy PRs found after reviewing `effort` of all changed lines, PRs taken in order of score per
    changed line (Kamei et al. 2013). Ties go to the smaller tiebreak (the PR number, or (repo, PR))."""
    churn = [max(float(c), 1.0) for c in churn]
    density = [p / c for p, c in zip(probs, churn, strict=True)]
    tiebreak = list(tiebreak) if tiebreak is not None else list(range(len(probs)))
    order = sorted(range(len(probs)), key=lambda i: (-density[i], tiebreak[i]))
    budget = effort * sum(churn)
    spent, found = 0.0, 0
    for i in order:
        spent += churn[i]
        if spent > budget:
            break
        found += 1 if labels[i] else 0
    total = sum(1 for y in labels if y)
    return found / total if total else NAN


def metric_set(labels: Sequence[int], probs: Sequence[float], churn: Sequence[float], threshold: float,
               tiebreak: Sequence | None = None) -> dict[str, float]:
    """The measures of one run on one split, under a threshold chosen elsewhere (study/common.py metric_set)."""
    predicted = [1 if p >= threshold else 0 for p in probs]
    n = len(labels)
    positives = sum(1 for y in labels if y)
    flagged = sum(predicted)
    tp = sum(1 for y, p in zip(labels, predicted, strict=True) if y and p)
    return {
        "roc_auc": roc_auc(labels, probs),
        "pr_auc": average_precision(labels, probs),
        "mcc": mcc(labels, predicted) if n else NAN,
        "recall_at_20_effort": recall_at_effort(labels, probs, churn, tiebreak),
        "flag_rate": flagged / n if n else NAN,
        "precision": tp / flagged if flagged else NAN,
        "recall": tp / positives if positives else NAN,
        "n": n,
        "buggy_share": positives / n if n else NAN,
    }


# --------------------------------------------------------------------------- summaries and the bootstrap
def mean(values: Sequence[float]) -> float:
    kept = [v for v in values if not math.isnan(v)]
    return sum(kept) / len(kept) if kept else NAN


def sd(values: Sequence[float]) -> float:
    """Population standard deviation (np.nanstd), as Stage 1 reported the spread over seeds."""
    kept = [v for v in values if not math.isnan(v)]
    if not kept:
        return NAN
    m = sum(kept) / len(kept)
    return math.sqrt(sum((v - m) ** 2 for v in kept) / len(kept))


def percentile_interval(values: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    kept = [v for v in values if not math.isnan(v)]
    if not kept:
        return NAN, NAN
    tail = (1 - level) / 2
    return np_quantile(kept, tail), np_quantile(kept, 1 - tail)


def resample_counts(n: int, reps: int, seed: int = 0) -> list[list[int]]:
    """How many times each of n items is drawn, in each of `reps` resamples with replacement. The same draws
    serve every model and seed, so differences between them are paired."""
    rng = random.Random(seed)
    draws = []
    for _ in range(reps):
        counts = [0] * n
        for i in rng.choices(range(n), k=n):
            counts[i] += 1
        draws.append(counts)
    return draws


class WeightedAuc:
    """ROC-AUC of one score vector under many resamples. The order is sorted once, and each resample is a
    vector of draw counts, so one resample costs one pass instead of a sort."""

    def __init__(self, labels: Sequence[int], scores: Sequence[float]):
        order = sorted(range(len(scores)), key=lambda i: scores[i])
        self.groups: list[tuple[list[int], list[int]]] = []     # (positive items, negative items) per tie group
        i = 0
        while i < len(order):
            j = i
            pos, neg = [], []
            while j < len(order) and scores[order[j]] == scores[order[i]]:
                (pos if labels[order[j]] else neg).append(order[j])
                j += 1
            self.groups.append((pos, neg))
            i = j

    def __call__(self, counts: Sequence[int]) -> float:
        u, neg_below, total_pos, total_neg = 0.0, 0, 0, 0
        for pos, neg in self.groups:
            group_pos = sum(counts[i] for i in pos)
            group_neg = sum(counts[i] for i in neg)
            u += group_pos * (neg_below + 0.5 * group_neg)
            neg_below += group_neg
            total_pos += group_pos
            total_neg += group_neg
        return u / (total_pos * total_neg) if total_pos and total_neg else NAN


def bootstrap_mean_auc(per_seed: Sequence[WeightedAuc], draws: Sequence[Sequence[int]],
                       reference: Sequence[WeightedAuc] | None = None) -> tuple[float, float]:
    """Interval of the seed-averaged AUC, or of its difference from a reference's, over the same draws."""
    values = []
    for counts in draws:
        value = mean([auc(counts) for auc in per_seed])
        if reference is not None:
            value -= mean([auc(counts) for auc in reference])
        values.append(value)
    return percentile_interval(values)


def auc_shares(labels: Sequence[int], scores: Sequence[float]) -> list[float]:
    """For each item, the share of the other class it is ranked on the right side of, ties as half. The mean over either
    class is the ROC-AUC."""
    pos = sorted(s for y, s in zip(labels, scores, strict=True) if y)
    neg = sorted(s for y, s in zip(labels, scores, strict=True) if not y)

    def below(ranked: list[float], value: float) -> float:
        return (bisect_left(ranked, value) + bisect_right(ranked, value)) / 2 / len(ranked)

    return [below(neg, s) if y else 1 - below(pos, s) for y, s in zip(labels, scores, strict=True)]


def paired_auc_variance(labels: Sequence[int], a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """
    How much the choice of items moves the difference between two models' seed-averaged ROC-AUCs, as a variance (DeLong,
    DeLong and Clarke-Pearson 1988). `a` and `b` hold one score list per seed. On this study's models its square root
    equals the bootstrap's standard error to 0.0001, and it needs no draws.
    """
    def averaged(per_seed: Sequence[Sequence[float]]) -> list[float]:
        return [sum(shares) / len(shares) for shares in zip(*(auc_shares(labels, s) for s in per_seed), strict=True)]

    gaps = [x - y for x, y in zip(averaged(a), averaged(b), strict=True)]
    total = 0.0
    for wanted in (True, False):
        group = [g for g, y in zip(gaps, labels, strict=True) if bool(y) == wanted]
        if len(group) < 2:
            return NAN
        middle = sum(group) / len(group)
        total += sum((g - middle) ** 2 for g in group) / (len(group) - 1) / len(group)
    return total


Statistic = Callable[[Sequence[int]], float]
