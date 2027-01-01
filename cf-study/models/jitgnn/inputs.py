"""What JITGNN reads: the graphs of graphs.py as numbers, in the authors' way. No PyTorch here.

Every node has a bag of words (the words of its label) and one more column that says whether it was changed. A commit
has two graphs, before and after, with the trees of all its files side by side, and 12 change metrics.

The authors' code (upstream/src/datasets.py) builds the same with a dense table of 100,002 columns for every commit,
several GB for a large one. Here the tables stay sparse, which gives the same numbers (check.py) without the memory.
"""
import csv
import json
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

METRICS = ("la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp")
WORD = re.compile(r"(?u)\b\w\w+\b")                 # scikit-learn's: two letters or more
WORDS = 100_000                                     # the authors keep the most frequent ones
LARGEST_SIDE, LARGEST_COMMIT = 19_000, 29_000       # nodes. The authors skip larger commits
NOTHING = "None"                                    # their single node for a version without kept nodes


class Table(NamedTuple):
    """The words of a list of labels: label i has places[ends[i]:ends[i + 1]]."""
    ends: np.ndarray
    places: np.ndarray


class Graph(NamedTuple):
    """One version of a commit: the kept nodes of all its files."""
    label: np.ndarray       # which label of the table
    parent: np.ndarray      # which node of this graph, or -1
    changed: np.ndarray


class Sparse(NamedTuple):
    """A table with few numbers in it: value[i] is at (row[i], column[i])."""
    row: np.ndarray
    column: np.ndarray
    value: np.ndarray
    shape: tuple


def table_of(labels, place_of):
    """place_of(word) gives a word's place, or None to leave it out. A word counts once per label."""
    ends, places = [0], []
    for label in labels:
        found = {place_of(word) for word in WORD.findall(label)} - {None}
        places += sorted(found)
        ends.append(len(places))
    return Table(np.array(ends, np.int64), np.array(places, np.int64))


def whole_graph(files, nothing):
    """The files' graphs as one. files: (label, parent, changed) for each file, empty ones become the authors' single
    node with the label `nothing`."""
    offset, labels, parents, changed = 0, [], [], []
    for label, parent, red in files:
        if not len(label):
            label, parent, red = np.array([nothing]), np.array([-1]), np.zeros(1, np.uint8)
        labels.append(label)
        parents.append(np.where(parent >= 0, parent + offset, -1))
        changed.append(red)
        offset += len(label)
    return Graph(np.concatenate(labels), np.concatenate(parents), np.concatenate(changed))


def too_large(before, after):
    a, b = len(before.label), len(after.label)
    return a + b > LARGEST_COMMIT or max(a, b) > LARGEST_SIDE


class Graphs:
    """The graphs of many commits, in memory. load() adds a project, use() sets the vocabulary."""

    def __init__(self):
        self.word, self.parts, self.where = {}, [], {}
        self.missing, self.unread, self.vocabulary = [], 0, None

    def load(self, folder):
        for path in sorted(Path(folder).glob("[0-9][0-9][0-9][0-9].npz")):
            with np.load(path) as part:
                text = {k: json.loads(part[k].tobytes()) for k in ("commits", "missing", "labels")}
                table = table_of([*text["labels"], NOTHING], lambda w: self.word.setdefault(w, len(self.word)))
                self.parts.append({"label": part["label"], "parent": part["parent"], "changed": part["changed"],
                                   "side": np.concatenate([[0], part["side_ends"]]).astype(np.int64), "table": table})
                self.missing += text["missing"]
                self.unread += int((part["status"] != 0).sum())
                place = part["commit"]
            for i, commit in enumerate(text["commits"]):
                self.where[commit] = (len(self.parts) - 1, np.flatnonzero(place == i))
        return self

    def commit(self, name):
        """(before, after, the table of their labels), or None when no Java file of the commit has a changed node. The
        authors leave such a commit out."""
        if name not in self.where:
            return None
        part, versions = self.parts[self.where[name][0]], ([], [])
        for f in self.where[name][1]:
            bounds = part["side"][2 * f:2 * f + 3]
            if bounds[0] == bounds[2]:
                continue                            # GumTree sees no change, or cannot read the file
            for version, a, b in zip(versions, bounds, bounds[1:], strict=False):
                version.append((part["label"][a:b], part["parent"][a:b], part["changed"][a:b]))
        if not versions[0]:
            return None
        nothing = len(part["table"].ends) - 2
        return whole_graph(versions[0], nothing), whole_graph(versions[1], nothing), part["table"]

    def learn_words(self, names, size=WORDS):
        """The words that most nodes of these commits have, sorted."""
        nodes = [np.zeros(len(part["table"].ends) - 1, np.int64) for part in self.parts]
        for name in names:
            if found := self.commit(name):
                for graph in found[:2]:
                    np.add.at(nodes[self.where[name][0]], graph.label, 1)
        total = np.zeros(len(self.word), np.int64)
        for count, part in zip(nodes, self.parts, strict=True):
            ends, places = part["table"]
            np.add.at(total, places, np.repeat(count, np.diff(ends)))
        words = list(self.word)
        frequent = sorted(np.flatnonzero(total), key=lambda i: (-total[i], words[i]))[:size]
        return sorted(words[i] for i in frequent)

    def use(self, vocabulary):
        """From now on the tables hold places in this vocabulary."""
        if self.vocabulary is not None:
            raise RuntimeError("the vocabulary is set already")
        place = {word: i for i, word in enumerate(vocabulary)}
        new = np.array([place.get(word, -1) for word in self.word], np.int64)
        for part in self.parts:
            ends, places = part["table"]
            places = new[places]
            known = places >= 0
            places = places[known]
            ends = np.concatenate([[0], np.cumsum(known)])[ends]
            order = np.lexsort((places, np.repeat(np.arange(len(ends) - 1), np.diff(ends))))
            part["table"] = Table(ends, places[order])
        self.vocabulary = vocabulary
        return self


# --------------------------------------------------------------------------- numbers
def features(graph, table, words):
    """One row per node and a last one for the authors' extra node, each divided by its sum. Columns: the words, whether
    the node was changed, and a mark for the extra node. Sorted by row and column."""
    n = len(graph.label)
    first, count = table.ends[graph.label], table.ends[graph.label + 1] - table.ends[graph.label]
    size = np.concatenate([count + graph.changed, [1]])
    ends = np.cumsum(size)
    row = np.repeat(np.arange(n + 1), size)
    is_word = np.ones(ends[-1], bool)
    is_word[ends[:-1][graph.changed > 0] - 1] = is_word[-1] = False         # the last entry of a changed node's row
    column = np.full(ends[-1], words)
    column[-1] = words + 1
    within = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    column[is_word] = table.places[np.repeat(first, count) + within]
    return Sparse(row, column, (1 / size[row]).astype(np.float32), (n + 1, words + 2))


def links(graph):
    """linked() for the parents and children of a graph."""
    child = np.flatnonzero(graph.parent >= 0)
    return linked(len(graph.label), graph.parent[child], child)


def linked(n, one, other):
    """Who passes a message to whom among n nodes, as the authors have it: over every link (one, other) both ways, from
    every node to itself, and from all nodes to the extra node, which gives nothing back. Rows are divided by their
    sums. Sorted by row and column."""
    nodes = np.arange(n + 1)
    row = np.concatenate([other, one, nodes, np.full(n, n)])
    column = np.concatenate([one, other, nodes, nodes[:-1]])
    order = np.lexsort((column, row))
    row, total = row[order], np.bincount(row, minlength=n + 1)
    return Sparse(row, column[order], (1 / total[row]).astype(np.float32), (n + 1, n + 1))


def scaled(metrics):
    """A commit's 12 metrics divided by their sum, as the authors scale them."""
    metrics = np.asarray(metrics, np.float32)
    total = metrics.sum()
    return metrics / total if total else np.zeros_like(metrics)


def read_metrics(folder, projects):
    """{commit: (label, its 12 metrics)} from data/apachejit/projects/."""
    found = {}
    for project in projects:
        with open(Path(folder) / f"apache_{project}.csv", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                found[row["commit_id"]] = (int(row["buggy"] == "True"), [float(row[m] or 0) for m in METRICS])
    return found
