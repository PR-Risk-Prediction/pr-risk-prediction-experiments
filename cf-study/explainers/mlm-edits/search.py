"""
The search of Cito et al. (2022), "Counterfactual Explanations for Models of Code", Algorithms 1 and 2,
adapted to a model that reads long windows of tokens and returns a probability.

Algorithm 2 (FindCounterfactual) masks a set of tokens, lets a masked language model propose joint
replacements for them, and keeps the replacements that flip the prediction.

Algorithm 1 (GenerateCounterfactualExplanations) looks for explanations of increasing size. The first
round tries every editable token on its own. Each later round grows the most promising set found so far,
the one whose best replacement lowered the score most (Choose), by one more token. The search ends at
the first round that flips, and keeps every flip of that round, since smaller explanations are better. A set
that flips is never grown, also when its flips are refused because the edited code does not parse.

Adapted here, because a PR window holds up to thousands of editable tokens where Cito et al.'s snippets
held tens:
- a budget of edit sets scored per instance. The first round takes single tokens in a random order
  (params["seed"]) until its share of the budget is spent, so a large PR is sampled, not cut at its start.
- a later round grows the chosen set only with the shortlist: the tokens whose replacement moved the
  score most on their own.
- a flip is a score below the decision threshold, as the model returns probabilities.

No PyTorch here. The masked language model and the model to explain are passed in, so the search runs
with stand-ins in the tests.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields


@dataclass(frozen=True)
class Position:
    """One editable token."""

    id: int                 # its index in the instance's list of positions
    unit: str               # the window it belongs to: a file of the code view, or the PR text
    index: int              # its place in that window's input to the encoder
    piece: str              # its subword
    old: str                # the characters it covers
    edit: dict              # the edit that replaces it, everything but "text"
    label: str              # where it is, for the records


@dataclass
class Params:
    k: int = 10                     # joint replacements proposed for each set of tokens
    max_size: int = 5               # the most tokens an explanation may change
    budget: int = 3000              # edit sets scored per instance
    first_round_share: float = 0.6  # of the budget, for single tokens
    shortlist: int = 25             # tokens a later round grows the chosen set with
    batch: int = 256                # edit sets per predict request
    seed: int = 42

    @classmethod
    def of(cls, params: dict) -> Params:
        known = {f.name: f.type for f in fields(cls)}
        values = {}
        for name, value in (params or {}).items():
            if name in known:
                values[name] = float(value) if name == "first_round_share" else int(value)
        return cls(**values)


@dataclass
class Candidate:
    """A set of tokens with one joint replacement, and its score."""

    positions: tuple[Position, ...]
    pieces: tuple[str, ...]
    edits: list[dict]
    score: float

    @property
    def size(self) -> int:
        return len(self.positions)


@dataclass
class Result:
    flips: list[Candidate] = field(default_factory=list)     # the smallest size that flipped, best first
    best: Candidate | None = None                             # the lowest score seen, flipped or not
    rounds: int = 0
    positions: int = 0                                        # editable tokens
    tried_single: int = 0                                     # of them, tried alone in the first round
    scored: int = 0                                           # edit sets scored
    rejected: int = 0                                         # flips refused by accept (they do not parse)
    refused: Candidate | None = None                          # the smallest of them, and of those the lowest score


Propose = Callable[[Sequence[tuple[Position, ...]]], list[list[tuple[str, ...]]]]
Score = Callable[[list[list[dict]]], list[float]]
TextOf = Callable[[Position, str], str]
Accept = Callable[[Candidate], bool]


def search(positions: Sequence[Position], threshold: float, propose: Propose, score: Score, text_of: TextOf,
           params: Params, accept: Accept | None = None) -> Result:
    """Cito et al.'s Algorithm 1 over the given positions, with the budget and shortlist above."""
    result = Result(positions=len(positions))
    if not positions:
        return result
    explored: dict[frozenset, tuple[float, tuple[Position, ...]]] = {}
    expanded: set[frozenset] = set()            # grown already, or flipping already

    def edits_of(chosen: tuple[Position, ...], pieces: tuple[str, ...]) -> list[dict]:
        return [{**p.edit, "text": text_of(p, piece), "old": p.old, "new_piece": piece}
                for p, piece in zip(chosen, pieces, strict=True)]

    def find(sets: list[tuple[Position, ...]]) -> list[Candidate]:
        """Algorithm 2 for each set, within the budget. Returns the flips, and records each set's best score."""
        proposals = propose(sets)
        jobs = [(chosen, pieces) for chosen, options in zip(sets, proposals, strict=True) for pieces in options]
        jobs = jobs[: max(0, params.budget - result.scored)]
        scores: list[float] = []
        for start in range(0, len(jobs), params.batch):
            batch = jobs[start: start + params.batch]
            scores += score([edits_of(chosen, pieces) for chosen, pieces in batch])
        result.scored += len(jobs)
        flips = []
        for (chosen, pieces), value in zip(jobs, scores, strict=True):
            key = frozenset(p.id for p in chosen)
            if key not in explored or value < explored[key][0]:
                explored[key] = (value, chosen)
            found = Candidate(chosen, pieces, edits_of(chosen, pieces), value)
            if result.best is None or value < result.best.score:
                result.best = found
            if value < threshold:
                expanded.add(key)
                if accept is None or accept(found):
                    flips.append(found)
                else:
                    result.rejected += 1
                    if result.refused is None or (found.size, value) < (result.refused.size, result.refused.score):
                        result.refused = found
        return sorted(flips, key=lambda c: c.score)

    # Round 1: every editable token alone, in a random order, until the round's share of the budget is spent.
    order = list(positions)
    random.Random(params.seed).shuffle(order)
    share = int(params.budget * params.first_round_share)
    result.rounds = 1
    chunk = max(1, params.batch // max(1, params.k))
    for start in range(0, len(order), chunk):
        if result.scored >= share:
            break
        singles = [(p,) for p in order[start: start + chunk]]
        result.tried_single += len(singles)
        flips = find(singles)
        if flips:
            result.flips = flips
            return result

    # The shortlist: the tokens whose best replacement lowered the score most on their own, without flipping it.
    alone = sorted((value, chosen[0].id, chosen[0]) for key, (value, chosen) in explored.items()
                   if len(key) == 1 and key not in expanded)
    shortlist = [p for _, _, p in alone[: params.shortlist]]

    # Later rounds: Choose the most promising set not grown yet, and grow it by one shortlisted token.
    while result.scored < params.budget:
        growable = [(key, chosen, value) for key, (value, chosen) in explored.items()
                    if key not in expanded and len(key) < params.max_size]
        if not growable:
            break
        key, chosen, _ = min(growable, key=lambda item: (item[2], len(item[0]), sorted(item[0])))
        expanded.add(key)
        sets = [chosen + (p,) for p in shortlist
                if p.id not in key and frozenset(key | {p.id}) not in explored]
        if not sets:
            continue
        result.rounds += 1
        flips = find(sets)
        if flips:
            result.flips = flips
            return result
    return result
