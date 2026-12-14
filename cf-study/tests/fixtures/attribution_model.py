"""An additive probability oracle with known contributions, no ML dependencies."""

MAIN = ["person", "owns", "item"]
MIRROR = ["item", "related", "item"]
EMPTY = ["item", "similar", "item"]


class Oracle:
    def info(self):
        return {
            "name": "additive", "views": ["graph"], "threshold": 0.5,
            "view_ops": {"graph": ["mask_feature", "drop_edge"]},
            "relations": [
                {"relation": MAIN, "reverse": ["item", "owned_by", "person"]},
                {"relation": MIRROR, "storage": "mirrored"},
                {"relation": EMPTY, "storage": "mirrored"},
            ],
        }

    def keys(self):
        return ["high", "low"]

    def instance(self, key, view, detail):
        assert view == "graph" and detail == "full"
        return {
            "nodes": {"person": 2, "item": 3, "missing": 0},
            "feature_units": {
                "person": [{"unit": "history", "group": "past", "kind": "process"}],
                "item": [{"unit": "embedding", "group": "embeddings", "kind": "code"}] + [
                    {"unit": f"x{i}", "group": "counts", "kind": "process"} for i in range(9)
                ],
                "missing": [{"unit": "history", "group": "past", "kind": "process"}],
            },
            "edge_lists": {
                ",".join(MAIN): [[0, 0], [1, 2]],
                "item,owned_by,person": [[0, 0], [2, 1]],
                ",".join(MIRROR): [[1, 0], [0, 1], [1, 2], [2, 1]],
                ",".join(EMPTY): [],
            },
        }

    def predict(self, key, view, edit_sets):
        assert view == "graph"
        scores = []
        for edits in edit_sets:
            masked = {e["unit"] for e in edits if e["op"] == "mask_feature"}
            dropped = [e["relation"] for e in edits if e["op"] == "drop_edge"]
            assert all(r in (MAIN, MIRROR) for r in dropped)
            score = 0.2 if key == "high" else 0.12
            score += 0.30 * ("history" not in masked) - 0.10 * ("embedding" not in masked)
            score += 0.05 * (MAIN not in dropped)  # MIRROR has edges but cannot affect this model.
            score += 0.01 * sum(f"x{i}" not in masked for i in range(9))
            scores.append(score)
        return scores


def load(run, instances, options):
    return Oracle()
