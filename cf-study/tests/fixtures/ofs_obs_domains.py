"""Independent black-box reference adapters. All node IDs and edge keys here are wire values."""

from itertools import permutations, product

ARC = ("station", "routes", "station")
VISITS = ("object", "visits", "place")
AVOIDS = ("object", "avoids", "place")
NEIGHBOR = ("object", "neighbor", "object")
INVERSE = ("place", "receives", "object")


class DomainOracle:
    def info(self):
        return {"name": type(self).__name__, "views": ["graph"], "threshold": 0.7,
                "graph_domain": "typed_relations", "edit_ops": ["drop_edge", "add_edge"], "relations": self.relations}

    def keys(self):
        return ["mixed"]

    def instance(self, key, view, detail):
        assert key == "mixed" and view == "graph" and detail == "full"
        return {"nodes": {t: len(ids) for t, ids in self.ids.items()}, "node_ids": self.ids,
                "edges": {",".join(r): len(rows) for r, rows in self.rows.items()},
                "edge_lists": {",".join(r): rows for r, rows in self.rows.items()}}

    def decode(self, edits):
        current = self.original.copy()
        for edit in edits:
            rel = tuple(edit["relation"])
            if edit["op"] == "drop_edge":
                u, v = self.rows[rel][edit["index"]]
            else:
                assert edit["op"] == "add_edge"
                u, v = edit["endpoints"]
            if rel == NEIGHBOR:
                u, v = sorted((u, v))
            edge = (rel, u, v)
            assert edge in self.eligible
            if edit["op"] == "drop_edge":
                current.remove(edge)
            else:
                assert edge not in current
                current.add(edge)
        return current

    def predict(self, key, view, edit_sets):
        assert key == "mixed" and view == "graph"
        scores = []
        for edits in edit_sets:
            cf = self.decode(edits)
            scores.append(0.4 if cf - self.original and self.original - cf else 0.7)
        return scores


class DirectedOracle(DomainOracle):
    def __init__(self):
        ids = [9, 15, 3]
        self.ids = {"station": ids}
        self.rows = {ARC: [[9, 15], [15, 9]]}
        self.relations = [{"relation": list(ARC), "directed": True}]
        self.eligible = {(ARC, u, v) for u, v in permutations(ids, 2)}
        self.original = {(ARC, 9, 15), (ARC, 15, 9)}


class TypedOracle(DomainOracle):
    def __init__(self):
        self.ids = {"object": [100, 20], "place": ["north", "south"]}
        self.rows = {VISITS: [[20, "north"], [100, "south"]], NEIGHBOR: [[100, 20], [20, 100]]}
        self.relations = [{"relation": list(VISITS), "directed": True},
                          {"relation": list(AVOIDS), "directed": True},
                          {"relation": list(NEIGHBOR), "directed": False, "storage": "mirrored"}]
        self.eligible = {(r, u, v) for r, u, v in product((VISITS, AVOIDS), self.ids["object"], self.ids["place"])}
        self.eligible.add((NEIGHBOR, 20, 100))
        self.original = {(VISITS, 20, "north"), (VISITS, 100, "south"), (NEIGHBOR, 20, 100)}


class PairedOracle(TypedOracle):
    def __init__(self):
        super().__init__()
        self.relations[0]["reverse"] = list(INVERSE)
        self.rows[INVERSE] = [["south", 100], ["north", 20]]

    def decode(self, edits):
        # Apply the edits to actual physical stores, always resolving indices against the original.
        rows = {rel: set(map(tuple, self.rows.get(rel, []))) for rel in (VISITS, INVERSE, AVOIDS, NEIGHBOR)}
        for edit in edits:
            rel = tuple(edit["relation"])
            assert rel in (VISITS, AVOIDS, NEIGHBOR)
            if edit["op"] == "drop_edge":
                u, v = self.rows[rel][edit["index"]]
                apply = set.remove
            else:
                assert edit["op"] == "add_edge"
                u, v = edit["endpoints"]
                apply = set.add
            apply(rows[rel], (u, v))
            if rel == VISITS:
                apply(rows[INVERSE], (v, u))
            elif rel == NEIGHBOR:
                apply(rows[NEIGHBOR], (v, u))
        assert rows[INVERSE] == {(v, u) for u, v in rows[VISITS]}
        assert rows[NEIGHBOR] == {(v, u) for u, v in rows[NEIGHBOR]}
        logical = {(rel, u, v) for rel in (VISITS, AVOIDS) for u, v in rows[rel]}
        logical.update((NEIGHBOR, min(u, v), max(u, v)) for u, v in rows[NEIGHBOR])
        assert logical <= self.eligible
        return logical


class DeletionOnlyOracle(TypedOracle):
    def info(self):
        return {**super().info(), "edit_ops": ["drop_edge"]}


def load(run, instances, options):
    models = {"directed": DirectedOracle, "typed": TypedOracle, "paired": PairedOracle,
              "unsupported": DeletionOnlyOracle}
    return models[options["kind"]]()
