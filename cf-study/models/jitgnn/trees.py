"""A commit's two syntax trees as one graph that a counterfactual method can edit. No PyTorch here."""
from typing import NamedTuple

import numpy as np
from inputs import METRICS, NOTHING, Table, features, linked, scaled, table_of, whole_graph

VERSIONS = ("before", "after")
RELATIONS = tuple((v, "parent_of", v) for v in VERSIONS)
# The parts of the input that are not links. Leaving one out sets it to nothing in every node, or in the metrics.
METRIC_GROUPS = {"size": ("la", "ld"), "spread": ("nf", "nd", "ns", "ent"), "history": ("ndev", "age", "nuc"),
                 "experience": ("aexp", "arexp", "asexp")}
UNITS = [{"unit": f"{part}_{v}", "kind": "code", "group": "code"} for v in VERSIONS for part in ("words", "changed")]
UNITS += [{"unit": name, "kind": "process", "group": "metrics"} for name in METRIC_GROUPS]


class Edited(NamedTuple):
    """What a set of edits leaves: for each version the two ends of every link, and the parts that are left out."""
    links: tuple
    without: frozenset


def relation_of(edit):
    relation = edit.get("relation")
    parts = tuple(relation.split(",") if isinstance(relation, str) else relation or ())
    if parts not in RELATIONS:
        raise ValueError(f"the links are {[list(r) for r in RELATIONS]}, not {relation!r}")
    return parts


class CommitGraph:
    def __init__(self, files, place_of, metrics):
        """files: (before, after) for each changed file, as AstDiff.many() gives them, or None for an unreadable one.
        place_of gives a word's column. A commit without any changed node gets the authors' node for an empty version
        on both sides. They leave such a commit out."""
        labels, versions, places = [], ([], []), ([], [])
        for n, sides in enumerate(files):
            if sides and (sides[0].labels or sides[1].labels):
                for version, place, side in zip(versions, places, sides, strict=True):
                    version.append((np.arange(len(labels), len(labels) + len(side.labels)), side.parent, side.changed))
                    spot = (side.start, side.end) if side.labels else ([-1], [-1])
                    place.append(np.stack([np.full(len(spot[0]), n), *spot]))
                    labels += side.labels
        empty = np.empty(0, np.int64)
        versions = [version or [(empty, empty, empty)] for version in versions]
        self.labels = [*labels, NOTHING]
        self.table = table_of(self.labels, place_of)
        self.graphs = [whole_graph(version, len(labels)) for version in versions]
        # file, start and end of every node's text. -1 for the authors' node of an empty version
        self.places = [np.concatenate(place, axis=1).T if place else np.full((1, 3), -1) for place in places]
        children = [np.flatnonzero(graph.parent >= 0) for graph in self.graphs]
        self.links = tuple(np.stack([graph.parent[child], child]) for graph, child in
                           zip(self.graphs, children, strict=True))
        self.metrics = dict(zip(METRICS, metrics, strict=True))
        self.kept = {}                              # the features by what is left out. Most edits do not touch them

    def label(self, version, node):
        return self.labels[self.graphs[version].label[node]]

    def edit(self, edits, offered=RELATIONS):
        gone, new, without = {r: [] for r in RELATIONS}, {r: [] for r in RELATIONS}, set()
        for edit in edits:
            if edit["op"] == "mask_feature":
                if edit.get("node_type") != "commit" or edit.get("unit") not in {u["unit"] for u in UNITS}:
                    raise ValueError(f"the commit has the units {[u['unit'] for u in UNITS]}, not {edit!r}")
                without.add(edit["unit"])
                continue
            relation = relation_of(edit)
            if relation not in offered:
                raise ValueError(f"this run offers the links {[list(r) for r in offered]}, not {relation}")
            version = RELATIONS.index(relation)
            if edit["op"] == "drop_edge":
                if not 0 <= int(edit["index"]) < self.links[version].shape[1]:
                    raise ValueError(f"{relation} has {self.links[version].shape[1]} links, no number {edit['index']}")
                gone[relation].append(int(edit["index"]))
            elif edit["op"] == "add_edge":
                a, b = (int(x) for x in edit["endpoints"])
                if a == b or not all(0 <= x < len(self.graphs[version].label) for x in (a, b)):
                    raise ValueError(f"{relation} cannot link the nodes {a} and {b}")
                new[relation].append((a, b))
            else:
                raise ValueError(f"the graph view has no edit {edit!r}")
        links = []
        for relation, there in zip(RELATIONS, self.links, strict=True):
            there = np.delete(there, gone[relation], axis=1) if gone[relation] else there
            links.append(np.concatenate([there, np.array(new[relation]).T], axis=1) if new[relation] else there)
        return Edited(tuple(links), frozenset(without))

    # ----------------------------------------------------------------- what the model reads
    def features(self, version, words, without=frozenset()):
        """The features of one version's nodes, without the left out parts."""
        mine = frozenset(u for u in without if u.endswith(f"_{VERSIONS[version]}"))
        if (version, mine) not in self.kept:
            graph, table = self.graphs[version], self.table
            if f"words_{VERSIONS[version]}" in mine:
                table = Table(np.zeros_like(table.ends), np.empty(0, np.int64))
            if f"changed_{VERSIONS[version]}" in mine:
                graph = graph._replace(changed=np.zeros_like(graph.changed))
            self.kept[version, mine] = features(graph, table, words)
        return self.kept[version, mine]

    def metric_values(self, without=frozenset()):
        left_out = {m for group in without & set(METRIC_GROUPS) for m in METRIC_GROUPS[group]}
        return scaled([0.0 if m in left_out else v for m, v in self.metrics.items()])

    def tables(self, edited, words):
        """Features and links before, features and links after, and the metrics, after the edits."""
        found = []
        for version, ends in enumerate(edited.links):
            found += [self.features(version, words, edited.without), linked(len(self.graphs[version].label), *ends)]
        return [*found, self.metric_values(edited.without)]
