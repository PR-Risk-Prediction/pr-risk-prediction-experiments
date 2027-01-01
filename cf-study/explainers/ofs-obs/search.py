"""Abrate & Bonchi, Algorithms 1 and 2, over a supplied universe of logical edges."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import combinations
from random import Random
from typing import Generic, TypeVar

from domain import Additions, CandidateUniverse

E = TypeVar("E", bound=tuple)
Edges = frozenset[E]
Classifier = Callable[[Edges[E]], int]


@dataclass(frozen=True)
class Phase(Generic[E]):
    graph: Edges[E] | None
    queries: int
    stop_reason: str
    empty_pool: str | None = None


def edit_distance(left: Edges[E], right: Edges[E]) -> int:
    return len(left ^ right)


def _validate_parameters(k, eta, original_label):
    for name, value in (("k", k), ("eta", eta)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if original_label not in (0, 1):
        raise ValueError("original label must be binary")


def _flips(classify, graph, original_label):
    label = classify(graph)
    if label not in (0, 1):
        raise ValueError("classifier must return a binary label")
    return label != original_label


class Listed(list):
    """Sampling without replacement from a list: the drawn element makes way for the last one."""

    def take(self, rng):
        index = rng.randrange(len(self))
        element = self[index]
        self[index] = self[-1]
        self.pop()
        return element


def ofs(order: int, original: Edges[tuple[int, int]], original_label: int, classify: Classifier[tuple[int, int]], *,
        rng: Random, k: int = 5, eta: int = 2000) -> Phase[tuple[int, int]]:
    """Reference-domain entry point. Vertices are numbered 0..order-1, and edges have u < v."""
    if type(order) is not int or order < 0:
        raise ValueError("order must be a nonnegative integer")
    for edge in original:
        u, v = edge
        if type(u) is not int or type(v) is not int or not 0 <= u < v < order:
            raise ValueError(f"invalid simple undirected edge {edge!r}")
    return forward_search(combinations(range(order), 2), original, original_label, classify, rng=rng, k=k, eta=eta)


def forward_search(universe: Iterable[E], original: Edges[E], original_label: int, classify: Classifier[E], *,
                   rng: Random, k: int = 5, eta: int = 2000) -> Phase[E]:
    """Algorithm 1. The universe enumerates each eligible logical edge exactly once and contains the original."""
    _validate_parameters(k, eta, original_label)
    if isinstance(universe, CandidateUniverse):
        unused_additions = Additions(universe, original)
    else:
        unused_additions = Listed(edge for edge in universe if edge not in original)
    unused_deletions = Listed(sorted(original))
    current = set(original)
    for iteration in range(1, eta + 1):
        for _ in range(k):
            add = rng.random() < 0.5
            pool = unused_additions if add else unused_deletions
            if not pool:
                # The current group is incomplete, so only earlier groups reached the classifier.
                return Phase(None, iteration - 1, "pool_empty", empty_pool="addition" if add else "deletion")
            edge = pool.take(rng)
            if add:
                current.add(edge)
            else:
                current.remove(edge)
        trial = frozenset(current)
        if _flips(classify, trial, original_label):
            return Phase(trial, iteration, "flip")
    return Phase(None, eta, "budget")


def obs(original: Edges[E], first_cf: Edges[E], original_label: int, classify: Classifier[E], *,
        rng: Random, k: int = 5, eta: int = 2000) -> Phase[E]:
    """Algorithm 2. first_cf must be a verified opposite-class graph on the same vertices."""
    _validate_parameters(k, eta, original_label)
    current = first_cf
    pool = original ^ current
    if not pool:
        raise ValueError("OBS requires an opposite-class starting graph")
    queries = 0
    while queries < eta and pool:
        k = min(k, len(pool))
        undo = rng.sample(sorted(pool), k)
        trial = current.symmetric_difference(undo)
        queries += 1
        if _flips(classify, trial, original_label):
            current = trial
            pool = original ^ current
            k += 1
        elif k > 1:
            k -= 1
        else:
            pool = pool.difference(undo)
    return Phase(current, queries, "empty_pool" if not pool else "budget")
