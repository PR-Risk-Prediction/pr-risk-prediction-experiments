"""Adapter-declared coordinates for independently toggleable logical edges."""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement, product
from math import isqrt

Relation = tuple[str, str, str]
LogicalEdge = tuple[Relation, int, int]


def relation(value) -> Relation:
    if (not isinstance(value, list) or len(value) != 3
            or not all(isinstance(s, str) and s and "," not in s for s in value)):
        raise ValueError(f"expected a relation [source type, name, target type], got {value!r}")
    return tuple(value)


@dataclass(frozen=True)
class Family:
    relation: Relation
    directed: bool
    self_loops: bool
    storage: str
    reverse: Relation | None = None

    @property
    def unordered(self):
        return not self.directed and self.relation[0] == self.relation[2]

    def coordinate(self, u, v) -> LogicalEdge:
        if self.unordered and v < u:
            u, v = v, u
        return self.relation, u, v

    @classmethod
    def parse(cls, spec):
        if not isinstance(spec, dict) or spec.keys() - {"relation", "directed", "self_loops", "storage", "reverse"}:
            raise ValueError(f"unsupported relation declaration {spec!r}")
        rel = relation(spec.get("relation"))
        directed, loops = spec.get("directed"), spec.get("self_loops", False)
        if type(directed) is not bool or type(loops) is not bool:
            raise ValueError(f"expected boolean directed and self_loops for {rel}")
        if loops and rel[0] != rel[2]:
            raise ValueError(f"self_loops requires the same endpoint type for {rel}")
        storage = spec.get("storage", "single")
        if storage not in ("single", "mirrored") or (storage == "mirrored" and (directed or rel[0] != rel[2])):
            raise ValueError(f"invalid storage for {rel}: {storage!r}")
        inverse = relation(spec["reverse"]) if "reverse" in spec else None
        if inverse and (inverse == rel or inverse[0] != rel[2] or inverse[2] != rel[0]):
            raise ValueError(f"reverse must be a distinct store with swapped endpoint types for {rel}")
        return cls(rel, directed, loops, storage, inverse)


def identities(graph):
    counts = graph.get("nodes")
    if not isinstance(counts, dict) or not all(isinstance(t, str) and t and "," not in t and type(n) is int and n >= 0
                                               for t, n in counts.items()):
        raise ValueError("nodes must map node types to nonnegative counts")
    if "node_ids" not in graph:
        return {t: range(n) for t, n in counts.items()}
    ids = graph["node_ids"]
    if not isinstance(ids, dict) or ids.keys() != counts.keys():
        raise ValueError("node_ids must list the identities for every node type")
    for t, values in ids.items():
        if (not isinstance(values, list) or len(values) != counts[t] or any(type(v) not in (str, int) for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"invalid or duplicate node identities for {t}")
    return {t: tuple(values) for t, values in ids.items()}


@dataclass
class CandidateUniverse:
    node_ids: dict
    families: tuple[Family, ...]

    @classmethod
    def from_instance(cls, graph, domain, specs):
        ids = identities(graph)
        if domain == "simple_undirected":
            stores = graph["edge_lists"]
            if specs is not None or len(ids) != 1 or len(stores) != 1:
                raise ValueError("simple_undirected requires one node type and one unqualified relation")
            rel = relation(next(iter(stores)).split(","))
            families = [Family(rel, directed=False, self_loops=False, storage="either")]
        elif domain == "typed_relations" and isinstance(specs, list):
            families = [Family.parse(spec) for spec in specs]
        else:
            raise ValueError("incompatible adapter: typed_relations requires a relations list, "
                             "or declare simple_undirected")

        declared = set()
        for family in families:
            for store in (family.relation, family.reverse):
                if store is None:
                    continue
                if store in declared or store[0] not in ids or store[2] not in ids:
                    raise ValueError(f"duplicate store or unknown endpoint type in declaration for {store}")
                declared.add(store)
        unknown = graph["edge_lists"].keys() - {",".join(s) for s in declared}
        if unknown:
            raise ValueError(f"undeclared edge stores in instance: {sorted(unknown)}")
        return cls(ids, tuple(sorted(families, key=lambda f: f.relation)))

    def __iter__(self):
        for family in self.families:
            src, _, dst = family.relation
            sources = range(len(self.node_ids[src]))
            if family.unordered:
                pairs = combinations_with_replacement(sources, 2) if family.self_loops else combinations(sources, 2)
            else:
                pairs = product(sources, range(len(self.node_ids[dst])))
            for u, v in pairs:
                if src != dst or u != v or family.self_loops:
                    yield family.relation, u, v

    def _size(self, family):
        src, _, dst = family.relation
        n = len(self.node_ids[src])
        if src != dst:
            return n * len(self.node_ids[dst])
        off_diagonal = n * (n - 1)
        return (off_diagonal // 2 if family.unordered else off_diagonal) + (n if family.self_loops else 0)

    def __len__(self):
        return sum(self._size(family) for family in self.families)

    def place(self, edge: LogicalEdge) -> int:
        """Where __iter__ yields this edge, without going through the others."""
        before = 0
        for family in self.families:
            if family.relation == edge[0]:
                break
            before += self._size(family)
        (src, _, dst), u, v = edge
        n, loops = len(self.node_ids[src]), family.self_loops
        if src != dst:
            return before + u * len(self.node_ids[dst]) + v
        if family.unordered:                        # the rows of a triangle get one shorter each time
            return before + u * n - u * (u - 1) // 2 + v - u if loops else before + u * n - u * (u + 1) // 2 + v - u - 1
        return before + (u * n + v if loops else u * (n - 1) + v - (v > u))

    def __getitem__(self, place: int) -> LogicalEdge:
        """The edge that __iter__ yields at this place."""
        if not 0 <= place < len(self):
            raise IndexError(place)
        for family in self.families:
            if place < self._size(family):
                break
            place -= self._size(family)
        src, _, dst = family.relation
        n, loops = len(self.node_ids[src]), family.self_loops
        if src != dst:
            return family.relation, *divmod(place, len(self.node_ids[dst]))
        if family.unordered:
            # Counted from the end, row r (from 0) of the triangle ends after (r + 1)(r + 2) / 2 places.
            left = self._size(family) - 1 - place
            r = (isqrt(8 * left + 1) - 1) // 2
            u = (n if loops else n - 1) - 1 - r
            return family.relation, u, n - 1 - (left - r * (r + 1) // 2)
        u, v = divmod(place, n if loops else n - 1)
        return family.relation, u, v if loops else v + (v >= u)


class Additions:
    """The edges of a universe that the original graph does not have, in order, without writing them out. A graph of
    6,000 nodes has 18 million. take() is the sampling without replacement of Algorithm 1, and draws exactly what it
    would draw from the written out list."""

    def __init__(self, universe: CandidateUniverse, original):
        self.universe = universe
        self.skipped = [place - i for i, place in enumerate(sorted(map(universe.place, original)))]
        self.size = len(universe) - len(self.skipped)
        self.moved = {}                             # what the list would hold at a place after earlier draws

    def __len__(self):
        return self.size

    def take(self, rng):
        index, last = rng.randrange(self.size), self.size - 1
        place = self.moved.get(index, index)
        self.moved[index] = self.moved.pop(last, last)
        self.size = last
        return self.universe[place + bisect_right(self.skipped, place)]
