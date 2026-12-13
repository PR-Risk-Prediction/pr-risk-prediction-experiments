"""Protocol-only test adapter for all 2^10 simple graphs on five fixed vertices."""

RELATION = ["vertex", "connected", "vertex"]
ROWS = [[1, 0], [0, 1], [2, 1], [1, 2], [2, 3], [3, 2], [4, 3], [3, 4], [0, 4], [4, 0]]
BASE = frozenset((min(u, v), max(u, v)) for u, v in ROWS)


class GraphOracle:
    def info(self):
        return {"name": "simple-graph-oracle", "views": ["graph"], "threshold": 0.7,
                "graph_domain": "simple_undirected", "edit_ops": ["drop_edge", "add_edge"]}

    def keys(self):
        return ["mixed", "stays", "clean"]

    def instance(self, key, view, detail):
        assert view == "graph" and detail == "full"
        store = ",".join(RELATION)
        return {"nodes": {"vertex": 5}, "edges": {store: len(ROWS)}, "edge_lists": {store: ROWS}}

    def decode(self, edits):
        edges = set(BASE)
        for edit in edits:
            assert edit["relation"] == RELATION
            if edit["op"] == "drop_edge":
                u, v = ROWS[edit["index"]]
                edges.remove((min(u, v), max(u, v)))
            else:
                assert edit["op"] == "add_edge"
                u, v = edit["endpoints"]
                assert 0 <= u < v < 5 and (u, v) not in edges
                edges.add((u, v))
        return edges

    def predict(self, key, view, edit_sets):
        assert view == "graph"
        scores = []
        for edits in edit_sets:
            candidate = self.decode(edits)
            mixed = bool(candidate - BASE and BASE - candidate)
            scores.append(0.6 if key == "clean" or (key == "mixed" and mixed) else 0.7)
        return scores


def load(run, instances, options):
    return GraphOracle()
