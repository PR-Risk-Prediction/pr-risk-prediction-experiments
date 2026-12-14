"""Turn a full graph view into the binary inputs shared by KernelSHAP and LIME."""

from dataclasses import dataclass


@dataclass
class Player:
    name: str
    kind: str
    group: str
    edits: list[dict]  # applied together when the player is absent


def players_for(info, graph):
    """Keep the complete adapter schema, even when a PR has no nodes or edges of a given type."""
    if "relations" not in info or not {"nodes", "feature_units", "edge_lists"} <= graph.keys():
        raise ValueError("need relations in info and nodes, feature_units and edge_lists in the full graph")
    ops = info.get("view_ops", {}).get("graph", info.get("edit_ops"))
    if ops is not None and not {"mask_feature", "drop_edge"} <= set(ops):
        raise ValueError("graph attribution requires mask_feature and drop_edge")

    players = []
    for node_type, units in graph["feature_units"].items():
        for unit in units:
            name = unit["unit"]
            edits = [
                {"op": "mask_feature", "node_type": node_type, "node": i, "unit": name}
                for i in range(graph["nodes"].get(node_type, 0))
            ]
            players.append(Player(f"{node_type}.{name}", unit["kind"], unit["group"], edits))

    for family in info["relations"]:
        relation = family["relation"]
        name = ",".join(relation)
        edges = graph["edge_lists"].get(name, [])
        if graph.get("edges", {}).get(name, len(edges)) != len(edges):
            raise ValueError(f"incomplete edge list for {name}")
        # Use the main store's original indices. The adapter also drops every matching reverse edge.
        edits = []
        seen = set()
        for i, (src, dst) in enumerate(edges):
            if family.get("storage") == "mirrored":
                if (dst, src) in seen:
                    continue
                seen.add((src, dst))
            edits.append({"op": "drop_edge", "relation": relation, "index": i})
        players.append(Player(name, "graph", "relations", edits))

    if not players or len({p.name for p in players}) != len(players):
        raise ValueError("the graph must declare a nonempty set of distinct player names")
    return sorted(players, key=lambda p: p.name)


def coalition_edits(players, row):
    edits = []
    for player, present in zip(players, row, strict=True):
        if present not in (0, 1):
            raise ValueError("expected a binary coalition")
        if not present:
            edits.extend(player.edits)
    return edits


def score_rows(model, key, view, players, rows, batch_size):
    """Build only one batch of edit sets at a time, preserving the library's sample order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    scores = []
    for start in range(0, len(rows), batch_size):
        batch = [coalition_edits(players, row) for row in rows[start:start + batch_size]]
        values = model.predict(key, view, batch)
        if len(values) != len(batch) or any(not 0 <= p <= 1 for p in values):
            raise ValueError("expected one probability per coalition")
        scores.extend(values)
    return scores
