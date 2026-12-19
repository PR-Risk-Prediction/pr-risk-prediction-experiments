"""The parts of CFExplainer that need no PyTorch: edges, settings, ranking and prefix selection.

CFExplainer (Chu et al., ISSTA 2024) learns one continuous mask weight per edge in (0, 1) and drops
the lowest-weight edges to flip the model's prediction. On a typed PR graph, each logical edge comes
from the adapter's declared editable relations in info()["relations"] (docs/contract.md), with both
directions of a relationship sharing one mask weight.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field

Relation = tuple[str, str, str]

# Paper defaults (Chu et al., ISSTA 2024, Sec. 4.3.2): Adam lr=0.05, 800 epochs, K_M=8, alpha in [0.1, 0.9].
DEFAULTS = {"alpha": 0.5, "lr": 0.05, "epochs": 800, "max_edits": 8, "seed": 0}
HARNESS_PARAMS = ("only_flagged", "threshold")


def relation(value) -> Relation:
    """A relation given as [src, rel, dst] or 'src,rel,dst'."""
    parts = value.split(",") if isinstance(value, str) else list(value)
    if len(parts) != 3 or not all(isinstance(p, str) and p for p in parts):
        raise ValueError(f"a relation is [source type, relation, target type], not {value!r}")
    return tuple(parts)


@dataclass(frozen=True)
class Family:
    """One declared relationship type: its main store and where its other direction is kept."""

    relation: Relation
    reverse: Relation | None = None
    mirrored: bool = False

    @classmethod
    def parse(cls, spec: dict) -> Family:
        if not isinstance(spec, dict) or "relation" not in spec:
            raise ValueError(f"a relation declaration needs a relation, not {spec!r}")
        main = relation(spec["relation"])
        mirrored = spec.get("storage") == "mirrored"
        reverse = relation(spec["reverse"]) if spec.get("reverse") else None
        if mirrored and main[0] != main[2]:
            raise ValueError(f"{list(main)} joins two node types, so it cannot be mirrored in one store")
        if reverse and (reverse == main or reverse[0] != main[2] or reverse[2] != main[0]):
            raise ValueError(f"the reverse of {list(main)} must be another store with the ends swapped")
        return cls(main, reverse, mirrored)


@dataclass
class LogicalEdge:
    """A relationship CFExplainer masks as one: its place in the main store and its stored directions."""

    family: int
    relation: Relation
    index: int
    ends: tuple[int, int]
    entries: list[tuple[Relation, int]] = field(default_factory=list)

    def drop(self) -> dict:
        """The graph-view edit that removes this relationship (the adapter removes the reverse edge too)."""
        return {"op": "drop_edge", "relation": list(self.relation), "index": self.index}


def families_of(relations) -> list[Family]:
    if not isinstance(relations, list) or not relations:
        raise ValueError("CFExplainer needs the model to declare its editable relations in info()['relations']")
    return [Family.parse(spec) for spec in relations]


def logical_edges(families: list[Family], edge_lists: dict) -> list[LogicalEdge]:
    """Every logical edge of a graph, with the store positions of each of its directions."""
    lists = {relation(k): [tuple(int(v) for v in pair) for pair in pairs] for k, pairs in edge_lists.items()}
    edges: list[LogicalEdge] = []
    for number, family in enumerate(families):
        main = lists.get(family.relation)
        if main is None:
            continue
        if family.reverse is not None:
            back = lists.get(family.reverse, [])
            where = _positions(back, family.reverse)
            if len(back) != len(main):
                raise ValueError(
                    f"{list(family.reverse)} has {len(back)} edges and {list(family.relation)} "
                    f"{len(main)}: the reverse store must mirror it exactly"
                )
            for i, (s, d) in enumerate(main):
                if (d, s) not in where:
                    raise ValueError(
                        f"{list(family.relation)} edge {s}->{d} has no reverse in {list(family.reverse)}"
                    )
                edges.append(
                    LogicalEdge(
                        number,
                        family.relation,
                        i,
                        (s, d),
                        [(family.relation, i), (family.reverse, where[(d, s)])],
                    )
                )
        elif family.mirrored:
            where = _positions(main, family.relation)
            done = set()
            for i, (s, d) in enumerate(main):
                if i in done:
                    continue
                if s == d:
                    entries = [(family.relation, i)]
                elif (d, s) in where:
                    entries = [(family.relation, i), (family.relation, where[(d, s)])]
                else:
                    raise ValueError(f"{list(family.relation)} is mirrored but {s}->{d} has no {d}->{s}")
                done.update(p for _, p in entries)
                edges.append(LogicalEdge(number, family.relation, i, (s, d), entries))
        else:
            edges += [
                LogicalEdge(number, family.relation, i, (s, d), [(family.relation, i)])
                for i, (s, d) in enumerate(main)
            ]
    return edges


def _positions(pairs, store) -> dict:
    where = {}
    for i, pair in enumerate(pairs):
        if pair in where:
            raise ValueError(f"{list(store)} holds {pair[0]}->{pair[1]} twice")
        where[pair] = i
    return where


def settings(params: dict) -> dict:
    """Validate and merge experiment params on top of paper defaults. Unknown params fail."""
    unknown = set(params) - set(DEFAULTS) - set(HARNESS_PARAMS)
    if unknown:
        raise ValueError(f"unsupported CFExplainer parameters {sorted(unknown)}. It takes {sorted(DEFAULTS)}")
    chosen = {**DEFAULTS, **{k: params[k] for k in DEFAULTS if k in params}}
    for name in ("alpha", "lr"):
        if (
            isinstance(chosen[name], bool)
            or not isinstance(chosen[name], (int, float))
            or not math.isfinite(chosen[name])
        ):
            raise ValueError(f"{name} must be a finite number")
        chosen[name] = float(chosen[name])
    for name in ("epochs", "max_edits", "seed"):
        if isinstance(chosen[name], bool) or not isinstance(chosen[name], int):
            raise ValueError(f"{name} must be an integer")
    if not 0.0 <= chosen["alpha"] <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if chosen["lr"] <= 0.0 or chosen["epochs"] < 1 or chosen["max_edits"] < 1:
        raise ValueError("lr, epochs and max_edits must be positive")
    return chosen


def instance_seed(seed: int, key: str) -> int:
    """Deterministic per-PR seed so a resumed run repeats the exact same mask initialisation."""
    return (int(seed) * 1_000_003 + zlib.crc32(key.encode("utf-8"))) % (2**31)


def rank_edges(
    edges: list[LogicalEdge], edge_values: list[float], max_edits: int
) -> list[tuple[LogicalEdge, float]]:
    """Return up to max_edits edges sorted from lowest mask weight (drop first) to highest."""
    if len(edges) != len(edge_values):
        raise ValueError(f"got {len(edges)} edges and {len(edge_values)} mask values")
    ranked = sorted(zip(edges, edge_values, strict=True), key=lambda item: item[1])
    return ranked[:max_edits]


def select_prefix(
    ranked: list[tuple[LogicalEdge, float]],
    scores: list[float],
    threshold: float,
    flagged: bool = True,
) -> tuple[bool, list[tuple[LogicalEdge, float]], float | None]:
    """Pick the smallest prefix k = 1..len(ranked) whose score flips across threshold."""
    if len(ranked) != len(scores):
        raise ValueError(f"got {len(ranked)} ranked edges and {len(scores)} prefix scores")
    if not ranked:
        return False, [], None
    flipped = (lambda s: s < threshold) if flagged else (lambda s: s >= threshold)
    for k, score in enumerate(scores, 1):
        if flipped(score):
            return True, ranked[:k], float(score)
    return False, [], float(scores[-1])
