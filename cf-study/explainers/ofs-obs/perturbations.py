"""Decode full protocol graph instances and encode edits relative to the original stores."""

from dataclasses import dataclass, field

from domain import CandidateUniverse, LogicalEdge


def _rows(lists, store, positions, self_loops):
    """Map ordered endpoint positions to their original physical row indices."""
    indices = {}
    for i, pair in enumerate(lists.get(",".join(store), [])):
        if not isinstance(pair, list) or len(pair) != 2 or any(type(v) not in (int, str) for v in pair):
            raise ValueError(f"invalid endpoints in {store} row {i}")
        try:
            u, v = positions[store[0]][pair[0]], positions[store[2]][pair[1]]
        except KeyError as exc:
            raise ValueError(f"unknown endpoint {exc} in {store} row {i}") from exc
        if not self_loops and store[0] == store[2] and u == v:
            raise ValueError(f"unsupported self-loop in {store} row {i}")
        if (u, v) in indices:
            raise ValueError(f"parallel edges in {store} at row {i}")
        indices[u, v] = i
    return indices


@dataclass
class GraphView:
    universe: CandidateUniverse
    original: frozenset[LogicalEdge]
    indices: dict[LogicalEdge, int]
    written: dict[LogicalEdge, dict] = field(default_factory=dict)      # the edit of each link that was tried so far

    @classmethod
    def from_instance(cls, graph, domain="simple_undirected", specs=None):
        if not isinstance(graph, dict):
            raise ValueError("expected a full graph instance")
        counts, lists = graph.get("edges"), graph.get("edge_lists")
        if not isinstance(counts, dict) or not isinstance(lists, dict) or counts.keys() != lists.keys():
            raise ValueError("edges and edge_lists must describe the same physical stores")
        for key, rows in lists.items():
            if (not isinstance(key, str) or not isinstance(rows, list)
                    or type(counts[key]) is not int or counts[key] != len(rows)):
                raise ValueError(f"invalid edge store or edge count for {key!r}")

        universe = CandidateUniverse.from_instance(graph, domain, specs)
        positions = {t: {node: i for i, node in enumerate(ids)} for t, ids in universe.node_ids.items()}
        indices = {}
        for family in universe.families:
            rows = _rows(lists, family.relation, positions, family.self_loops)
            if family.reverse:
                inverse = _rows(lists, family.reverse, positions, family.self_loops)
                if {(v, u) for u, v in inverse} != rows.keys():
                    raise ValueError(f"inconsistent paired reverse store for {family.relation}")
            for (u, v), index in rows.items():
                edge = family.coordinate(u, v)
                if family.storage == "mirrored" and (v, u) not in rows:
                    raise ValueError(f"missing mirrored row for {edge}")
                if family.storage == "single" and edge in indices:
                    raise ValueError(f"duplicate logical edge in single-row storage for {edge}")
                indices.setdefault(edge, index)
        return cls(universe, frozenset(indices), indices)

    def edits(self, candidate: frozenset[LogicalEdge]):
        return [self._edit(edge) for part in (self.original - candidate, candidate - self.original)
                for edge in sorted(part)]

    def _edit(self, edge: LogicalEdge):
        """Written once per link. A step of the search changes a few links more than the last one, out of thousands."""
        if edge not in self.written:
            (rel, u, v), ids = edge, self.universe.node_ids
            self.written[edge] = (
                {"op": "drop_edge", "relation": list(rel), "index": self.indices[edge]} if edge in self.original else
                {"op": "add_edge", "relation": list(rel), "endpoints": [ids[rel[0]][u], ids[rel[2]][v]]})
        return self.written[edge]
