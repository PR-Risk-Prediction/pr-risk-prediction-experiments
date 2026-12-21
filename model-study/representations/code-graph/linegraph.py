"""One node per source line, from a file's Joern record.

A line is a node when Joern has an expression node on it that takes part in the control flow, the control dependence or
the data flow of a method (or is the method's own signature). Its edges are the edges between expression nodes on
different lines, so the line graph is Joern's graph folded by line. Folding by line is decisions.md number 8; the
record keeps the expression-level nodes, so a finer node can be tried without Joern.

    cfg   control flow: this line may run right after that one
    cdg   control dependence: this line decides whether that one runs
    ddg   data dependence (Joern's REACHING_DEF): a value set on this line is used on that one
"""

from __future__ import annotations

import difflib

RELATION = {"CFG": "cfg", "CDG": "cdg", "REACHING_DEF": "ddg"}
KINDS = ("signature", "control", "return", "assignment", "call")      # a line of another kind has none of the five
COLUMNS = ["changed", "added", "modified", "distance"] + [f"is_{kind}" for kind in KINDS]


def line_kind(labels):
    """The kind of a line from the (label, call name) pairs of its nodes, by priority; -1 for none of the five."""
    labels = list(labels)
    names = {label for label, _ in labels}
    if "METHOD" in names:
        return 0
    if "CONTROL_STRUCTURE" in names:
        return 1
    if "RETURN" in names:
        return 2
    if any(label == "CALL" and name.startswith("<operator>.assignment") for label, name in labels):
        return 3
    if "CALL" in names:
        return 4
    return -1


def folded(record):
    """(kind of each line with a node, {relation: set of (line, line)}) of a record."""
    nodes = {node[0]: node for node in record["nodes"]}
    labels = {}
    for _, line, label, name, _ in record["nodes"]:
        labels.setdefault(line, []).append((label, name))
    kinds = {line: line_kind(found) for line, found in labels.items()}
    edges = {relation: set() for relation in RELATION.values()}
    for joern_name, relation in RELATION.items():
        for a, b in (record.get("edges") or {}).get(joern_name, []):
            if a in nodes and b in nodes and nodes[a][1] != nodes[b][1]:
                edges[relation].add((nodes[a][1], nodes[b][1]))
    return kinds, edges


def near_the_change(kinds, edges, changed, hops=2):
    """{line: distance} of the changed lines that have a node (0) and every line within `hops` steps of them over the
    union of the three edge kinds, each taken both ways."""
    around = {}
    for pairs in edges.values():
        for a, b in pairs:
            around.setdefault(a, set()).add(b)
            around.setdefault(b, set()).add(a)
    distance = {line: 0 for line in changed if line in kinds}
    frontier = list(distance)
    for step in range(1, hops + 1):
        following = []
        for line in frontier:
            for other in around.get(line, ()):
                if other not in distance:
                    distance[other] = step
                    following.append(other)
        frontier = following
    return distance


def added_lines(base_lines, head_lines, changed):
    """Which changed head lines are new, and which replace a line. A line in a block the diff replaced pairs with the
    old line at the same place in the block; the lines past the old block's length are new. Approximate: git's hunks
    do not say which old line a new one replaces."""
    if base_lines is None:
        return set(changed)
    replaced = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, base_lines, head_lines).get_opcodes():
        if tag == "replace":
            replaced.update(range(j1 + 1, min(j2, j1 + (i2 - i1)) + 1))
    return {line for line in changed if line not in replaced}


def file_lines(record, changed, added, hops=2):
    """What one changed file gives the graph.

    lines      the kept lines, ascending
    distance   {line: 0, 1 or 2}
    kind       {line: index into KINDS or -1}
    edges      {relation: [(line, line), ...]} among the kept lines
    no_node    changed lines that have no node (comments, imports, fields), as a sorted list
    """
    kinds, edges = folded(record)
    distance = near_the_change(kinds, edges, changed, hops)
    kept = sorted(distance)
    keep = set(kept)
    return {"lines": kept, "distance": distance, "kind": {line: kinds[line] for line in kept},
            "added": {line for line in kept if distance[line] == 0 and line in added},
            "edges": {relation: sorted(p for p in pairs if p[0] in keep and p[1] in keep)
                      for relation, pairs in edges.items()},
            "no_node": sorted(line for line in changed if line not in kinds)}
