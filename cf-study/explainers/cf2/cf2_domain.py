"""The parts of CF2 that need no PyTorch: the edges it masks, its settings, its edits and its measures.

CF2 learns one mask value per edge of the graph. On a typed graph an edge is a logical relationship that the
adapter declares in info()["relations"] (docs/contract.md): one store holds it, and its other direction is
either a reverse store or the same store again (mirrored). Both directions get the same mask value, as the
authors' code makes its dense mask symmetric, so each logical edge here holds the positions of its
directions in their stores.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field

Relation = tuple[str, str, str]

# The code's settings for whole-graph explanation (utils/argument.py, arg_parse_exp_graph_mutag_0).
DEFAULTS = {"lam": 1000.0, "alp": 0.6, "gam": 0.5, "lr": 0.05, "epochs": 500, "mask_thresh": 0.5, "seed": 0}
HARNESS_PARAMS = ("only_flagged", "threshold")


def relation(value) -> Relation:
    """A relation given as [src, rel, dst] or "src,rel,dst"."""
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
    """A relationship CF2 masks as one: its place in the main store and the positions of its directions."""
    family: int
    relation: Relation
    index: int
    ends: tuple[int, int]
    entries: list[tuple[Relation, int]] = field(default_factory=list)

    def drop(self) -> dict:
        """The graph-view edit that removes the relationship (the adapter removes the other direction)."""
        return {"op": "drop_edge", "relation": list(self.relation), "index": self.index}


def families_of(relations) -> list[Family]:
    if not isinstance(relations, list) or not relations:
        raise ValueError("CF2 needs the model to declare its editable relations in info()['relations']")
    return [Family.parse(spec) for spec in relations]


def logical_edges(families: list[Family], edge_lists: dict) -> list[LogicalEdge]:
    """
    Every logical edge of a graph, with the store positions of each of its directions.

    edge_lists maps a store ("src,rel,dst" or a relation tuple) to its [source, target] pairs in store
    order. Each position of a declared store belongs to exactly one logical edge, or this raises, so that
    a mask never weighs one direction of a relationship without the other.
    """
    lists = {relation(k): [tuple(int(v) for v in pair) for pair in pairs] for k, pairs in edge_lists.items()}
    edges: list[LogicalEdge] = []
    for number, family in enumerate(families):
        main = lists.get(family.relation)
        if main is None:
            continue                                 # this graph has no such store
        if family.reverse is not None:
            back = lists.get(family.reverse, [])
            where = _positions(back, family.reverse)
            if len(back) != len(main):
                raise ValueError(f"{list(family.reverse)} has {len(back)} edges and {list(family.relation)} "
                                 f"{len(main)}: the reverse store must mirror it exactly")
            for i, (s, d) in enumerate(main):
                if (d, s) not in where:
                    raise ValueError(f"{list(family.relation)} edge {s}->{d} has no reverse in {list(family.reverse)}")
                edges.append(LogicalEdge(number, family.relation, i, (s, d),
                                         [(family.relation, i), (family.reverse, where[(d, s)])]))
        elif family.mirrored:
            where = _positions(main, family.relation)
            done = set()
            for i, (s, d) in enumerate(main):
                if i in done:
                    continue
                if s == d:                           # a loop is its own other direction
                    entries = [(family.relation, i)]
                elif (d, s) in where:
                    entries = [(family.relation, i), (family.relation, where[(d, s)])]
                else:
                    raise ValueError(f"{list(family.relation)} is mirrored but {s}->{d} has no {d}->{s}")
                done.update(p for _, p in entries)
                edges.append(LogicalEdge(number, family.relation, i, (s, d), entries))
        else:
            edges += [LogicalEdge(number, family.relation, i, (s, d), [(family.relation, i)])
                      for i, (s, d) in enumerate(main)]
    return edges


def _positions(pairs, store) -> dict:
    where = {}
    for i, pair in enumerate(pairs):
        if pair in where:
            raise ValueError(f"{list(store)} holds {pair[0]}->{pair[1]} twice")
        where[pair] = i
    return where


def settings(params: dict) -> dict:
    """The run's settings: the code's defaults, with the experiment's params on top. Unknown params fail."""
    unknown = set(params) - set(DEFAULTS) - set(HARNESS_PARAMS)
    if unknown:
        raise ValueError(f"unsupported CF2 parameters {sorted(unknown)}. It takes {sorted(DEFAULTS)}")
    chosen = {**DEFAULTS, **{k: params[k] for k in DEFAULTS if k in params}}
    for name in ("lam", "alp", "gam", "lr", "mask_thresh"):
        if isinstance(chosen[name], bool) or not isinstance(chosen[name], (int, float)) \
                or not math.isfinite(chosen[name]):
            raise ValueError(f"{name} must be a number")
        chosen[name] = float(chosen[name])
    for name in ("epochs", "seed"):
        if isinstance(chosen[name], bool) or not isinstance(chosen[name], int):
            raise ValueError(f"{name} must be an integer")
    if chosen["lam"] <= 0 or chosen["lr"] <= 0 or chosen["gam"] < 0 or chosen["epochs"] < 1:
        raise ValueError("lam, lr and epochs must be positive and gam not negative")
    if not 0 <= chosen["alp"] <= 1 or not 0 < chosen["mask_thresh"] < 1:
        raise ValueError("alp must be in [0, 1] and mask_thresh in (0, 1)")
    return chosen


def instance_seed(seed: int, key: str) -> int:
    """The seed of one PR's masks: the run's seed and the PR's key, so a resumed run repeats its masks."""
    return (int(seed) * 1_000_003 + zlib.crc32(key.encode("utf-8"))) % (2 ** 31)


def fns(pn: float, ps: float) -> float | None:
    """The paper's FNS, the harmonic mean of PN and PS (None when both are 0)."""
    return 2 * pn * ps / (pn + ps) if pn + ps > 0 else None


def measures(records: list[dict]) -> dict:
    """PN, PS and FNS over the explained records (skipped and failed ones left out), as in the paper."""
    done = [r for r in records if "ps" in r and not r.get("error")]
    if not done:
        return {"explained": 0, "pn": None, "ps": None, "fns": None}
    pn = sum(bool(r.get("found")) for r in done) / len(done)
    ps = sum(bool(r.get("ps")) for r in done) / len(done)
    return {"explained": len(done), "pn": round(pn, 4), "ps": round(ps, 4),
            "fns": None if fns(pn, ps) is None else round(fns(pn, ps), 4)}
