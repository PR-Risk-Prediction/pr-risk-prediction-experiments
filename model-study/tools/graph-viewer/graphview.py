"""
What the graph viewer draws, worked out without drawing anything.

view.py reads one PR's graph from every build it is given, and page.py writes the page. This module turns one graph
dict into the plain structures the page draws:

    columns(graph, schema)        every node type's numeric columns by name
    schema(graph, names)          each node type with its count, numbers and embedding; each edge type with its count
    changes(old, new)             what a build adds to the build it reads, in words
    overview(graph)               the PR, its authors, commits, files and methods in layers, placed for drawing
    node_details(...)             what the page shows for a clicked node: its numbers by name and the text it embeds
    line_view(graph, names, ...)  per method, its head lines with the line nodes marked, and the line edges (Phase 6)
    ast_view(graph, names, kinds) per method, its ast nodes as a tree (Stage 2's S9 graphs)

The layered layout and the ast trees are PR_Risk_Main's graph_visualization/graph_view.py (commit 313df14), copied and
not imported, so this area stands alone. A fix to one copy belongs in the other too. It needs numpy only.
"""

from __future__ import annotations

import difflib
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Node types in the order the page lists them. A type a graph holds beyond these comes after them.
TYPE_ORDER = ("pr", "author", "commit", "file", "method", "ast", "stmt")
NAMES = {"pr": "PR", "author": "author", "commit": "commit", "file": "file", "method": "method",
         "ast": "ast node", "stmt": "line"}
PLURALS = {"pr": "PRs", "author": "authors", "commit": "commits", "file": "files", "method": "methods",
           "ast": "ast nodes", "stmt": "lines"}
ROWS = (("pr", "author"), ("commit",), ("file",), ("method",))
ROW_NAMES = ("PR and authors", "commits", "files", "methods")
# The relations the overview draws, each in the direction messages flow towards the PR. Every relation except
# relates_to and similar_to also has a rev_ copy, its transpose, which would only draw the same line again.
OVERVIEW_EDGES = (("file", "modified_by", "commit"), ("commit", "belongs_to", "pr"), ("author", "authored", "commit"),
                  ("author", "created", "pr"), ("method", "part_of", "file"), ("pr", "similar_to", "pr"),
                  ("file", "relates_to", "file"))
SYMMETRIC = {("pr", "similar_to", "pr"), ("file", "relates_to", "file")}
PART_OF = ("method", "part_of", "file")
CHILD_OF = ("ast", "child_of", "ast")
AST_IN_METHOD = ("ast", "in_method", "method")
LINE_IN_METHOD = ("stmt", "in_method", "method")
LINE_KINDS = ("cfg", "cdg", "ddg")
EDIT_ACTIONS = ("unchanged", "inserted", "deleted", "updated", "moved")     # graph_schema.EDIT_ACTIONS
CHANGE_KINDS = ("added", "modified", "deleted", "renamed")                  # graph_schema.CHANGE_KINDS
TYPE_TOKEN_PREFIX = "t:"
FILE_SCOPE_NAME = "<file-scope>"
EMBEDDING_DIM = 768
# What each node type's embedding is made from, and the build record key of its window.
EMBEDDED = {"pr": ("max_length", "the PR title and body"), "commit": ("max_length", "the commit message"),
            "file": ("code_max_length", "the file's own diff"), "method": ("method_max_length", "the method's diff"),
            "stmt": ("stmt_max_length", "the line's text")}

GAP, GROUP_GAP, TOP_GAP = 1.0, 2.0, 1.6       # least distances between nodes of a layer, in layout units
TEXT_LIMIT = 20000                            # characters of one text the page shows
LISTING_LIMIT = 400                           # a longer method lists only its line nodes, with context
CONTEXT = 3                                   # lines of context around a line node in a short listing
TREE_NODES = 150                              # ast nodes drawn per method

Key = Tuple[str, int]


# --------------------------------------------------------------------------- reading a graph dict
def node_types(graph: dict) -> List[str]:
    """The node stores of a graph, in the page's order."""
    found = [k for k, v in graph.items()
             if isinstance(k, str) and isinstance(v, dict) and ("x" in v or "num_nodes" in v)]
    return sorted(found, key=lambda t: (TYPE_ORDER.index(t) if t in TYPE_ORDER else len(TYPE_ORDER), t))


def node_count(graph: dict, node_type: str) -> int:
    """Nodes of one type. A store may lack num_nodes, and a single author can be a 1-d row."""
    block = graph.get(node_type) or {}
    n = block.get("num_nodes")
    if isinstance(n, (int, np.integer)):
        return max(0, int(n))
    x = block.get("x")
    if x is None:
        return 0
    arr = np.asarray(x)
    if arr.size == 0:
        return 0
    return 1 if arr.ndim == 1 else int(arr.shape[0])


def width_of(graph: dict, node_type: str) -> int:
    """Columns of a node type's x, also when it has no rows."""
    x = (graph.get(node_type) or {}).get("x")
    if x is None:
        return 0
    arr = np.asarray(x)
    if arr.ndim == 2:
        return int(arr.shape[1])
    return int(arr.shape[0]) if arr.ndim == 1 and arr.size else 0


def features(graph: dict, node_type: str) -> np.ndarray:
    """x as a 2-d float array, (0, w) when the type has no rows."""
    x = (graph.get(node_type) or {}).get("x")
    arr = np.asarray(x if x is not None else np.zeros((0, 0)), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1) if arr.size else np.zeros((0, 0))
    return arr


def _edge_index(value) -> np.ndarray:
    if isinstance(value, dict):
        value = value.get("edge_index")
    if value is None:
        return np.zeros((2, 0), dtype=np.int64)
    arr = np.asarray(value, dtype=np.int64)
    if arr.size == 0:
        return np.zeros((2, 0), dtype=np.int64)
    if arr.ndim == 1 and arr.shape[0] == 2:
        arr = arr.reshape(2, 1)
    if arr.ndim != 2:
        return np.zeros((2, 0), dtype=np.int64)
    if arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    return arr if arr.shape[0] == 2 else np.zeros((2, 0), dtype=np.int64)


def edge_stores(graph: dict) -> Dict[Tuple[str, str, str], np.ndarray]:
    """Every edge store of the graph as a (2, E) int64 array, in the graph's order."""
    return {tuple(k): _edge_index(v) for k, v in graph.items() if isinstance(k, tuple) and len(k) == 3}


def valid_pairs(graph: dict, stores: dict, relation) -> List[Tuple[int, int]]:
    ei = stores.get(relation)
    if ei is None or ei.shape[1] == 0:
        return []
    n_src, n_dst = node_count(graph, relation[0]), node_count(graph, relation[2])
    return [(int(a), int(b)) for a, b in zip(ei[0], ei[1]) if 0 <= a < n_src and 0 <= b < n_dst]


def values(graph: dict, node_type: str, name: str) -> list:
    value = (graph.get(node_type) or {}).get(name)
    if value is None:
        return []
    return list(value.tolist() if isinstance(value, np.ndarray) else value)


def number(value) -> float | int:
    """A stored number for the page: an int when it is whole."""
    v = float(value)
    if math.isnan(v) or math.isinf(v):
        return 0
    return int(v) if v.is_integer() else round(v, 6)


# --------------------------------------------------------------------------- columns and schema
def columns(graph: dict, schema=None) -> Dict[str, List[str]]:
    """Every node type's numeric columns by name: from PR_Risk_Main's graph_schema when it is given (it reads the build
    record's extras), else only the extra node types the build record declares."""
    build = graph.get("build") or {}
    if schema is not None:
        try:
            return {t: list(c) for t, c in schema.numeric_columns(build).items()}
        except (AttributeError, ValueError):
            pass
    return {t: list(spec.get("columns") or []) for t, spec in
            ((build.get("extras") or {}).get("node_types") or {}).items()}


def split_width(graph: dict, node_type: str, names: Dict[str, List[str]]) -> Tuple[int, int]:
    """(numeric columns, embedding columns) of a node type. Anything after the named columns is an embedding."""
    width = width_of(graph, node_type)
    named = len(names.get(node_type) or ())
    if named:
        return min(named, width), max(0, width - named)
    if (graph.get("build") or {}).get("text_embeddings") and node_type in ("pr", "commit", "file") \
            and width > EMBEDDING_DIM:
        return width - EMBEDDING_DIM, EMBEDDING_DIM
    return width, 0


def embedding_text(node_type: str, width: int, texts: dict) -> str:
    """What a node type's embedding is, in words, from the build record's text_embeddings."""
    if width <= 0:
        return ""
    key, what = EMBEDDED.get(node_type, (None, None))
    if what is None:
        return f"{width} embedding values"
    tokens = texts.get(key) or texts.get("max_length")
    model = texts.get("model") or "CodeBERT"
    window = f", {tokens} tokens" if tokens else ""
    return f"{width} values: {model}{window} of {what}"


def schema(graph: dict, names: Dict[str, List[str]]) -> dict:
    """Every node type with its count, numeric columns and embedding, and every edge type with its count."""
    texts = (graph.get("build") or {}).get("text_embeddings") or {}
    nodes = []
    for t in node_types(graph):
        numbers, embedding = split_width(graph, t, names)
        named = list(names.get(t) or [])[:numbers]
        nodes.append({"type": t, "count": node_count(graph, t),
                      "numbers": named + [f"x{j}" for j in range(len(named), numbers)],
                      "embedding": embedding, "embedding_text": embedding_text(t, embedding, texts)})
    edges = [{"src": s, "rel": r, "dst": d, "count": int(ei.shape[1])} for (s, r, d), ei in edge_stores(graph).items()]
    return {"nodes": nodes, "edges": edges}


def describe_width(node: dict) -> str:
    parts = [f"{len(node['numbers'])} numbers"] if node["numbers"] else []
    if node["embedding"]:
        parts.append(f"a {node['embedding']}-value embedding")
    return " and ".join(parts) or "no features"


def changes(old: dict, new: dict) -> List[str]:
    """What the new schema adds to the old one or changes in it, in words. Both come from schema()."""
    out = []
    before = {n["type"]: n for n in old["nodes"]}
    for n in new["nodes"]:
        t, b = n["type"], before.get(n["type"])
        name = PLURALS.get(t, t)
        if (b is None or not b["count"]) and n["count"]:
            out.append(f"adds {name}: {n['count']:,} in this PR, each with {describe_width(n)}")
        elif b is not None and b["count"] and not n["count"]:
            out.append(f"has no {name} ({b['count']:,} in the source)")
        elif b is not None and (b["numbers"] != n["numbers"] or b["embedding"] != n["embedding"]):
            added = [c for c in n["numbers"] if c not in b["numbers"]]
            text = f"{NAMES.get(t, t)} nodes now have {describe_width(n)}, where the source has {describe_width(b)}"
            if added and len(added) <= 6:
                text += f" (new: {', '.join(added)})"
            out.append(text)
        elif b is not None and n["embedding"] and b["embedding_text"] != n["embedding_text"]:
            out.append(f"makes the {NAMES.get(t, t)} embedding again: {n['embedding_text']}")
    old_edges = {(e["src"], e["rel"], e["dst"]): e["count"] for e in old["edges"]}
    new_edges = {(e["src"], e["rel"], e["dst"]): e["count"] for e in new["edges"]}
    for (s, r, d), count in new_edges.items():
        if r.startswith("rev_") or not count or old_edges.get((s, r, d)):
            continue
        both = (d, f"rev_{r}", s) in new_edges
        out.append(f"adds {s} {r} {d} edges: {count:,}" + (", each with a rev_ copy the other way" if both else ""))
    for (s, r, d), count in old_edges.items():
        if count and not r.startswith("rev_") and not new_edges.get((s, r, d)):
            out.append(f"has no {s} {r} {d} edges ({count:,} in the source)")
    return out or ["the same nodes, features and edges as its source"]


# --------------------------------------------------------------------------- names and labels
def short_sha(sha) -> str:
    return str(sha or "")[:7]


def base_name(path) -> str:
    return str(path or "").replace("\\", "/").rstrip("/").split("/")[-1]


def method_simple_name(name) -> str:
    """'StoreChangelogReader.processNext(List<X>, Long)' gives 'processNext()'."""
    name = str(name or "")
    if not name or name == FILE_SCOPE_NAME:
        return "file scope"
    head = name.split("(", 1)[0]
    return head.rsplit(".", 1)[-1] + "()"


def _span(graph: dict, node_type: str, name: str, index: int) -> Optional[Tuple[int, int]]:
    arr = (graph.get(node_type) or {}).get(name)
    if arr is None or index >= len(arr):
        return None
    start, end = int(arr[index][0]), int(arr[index][1])
    return None if start < 0 else (start, end)


def _lines(span: Optional[Tuple[int, int]]) -> str:
    if span is None:
        return ""
    return f"{span[0]}" if span[0] == span[1] else f"{span[0]}-{span[1]}"


def method_lines(graph: dict, index: int) -> str:
    """'old 254-261, new 267-275', or one side for an added or deleted method."""
    old, new = _span(graph, "method", "before_span", index), _span(graph, "method", "span", index)
    return ", ".join(([f"old {_lines(old)}"] if old else []) + ([f"new {_lines(new)}"] if new else []))


def column_value(graph: dict, names: Dict[str, List[str]], node_type: str, index: int, column: str) -> Optional[float]:
    cols = names.get(node_type) or []
    if column not in cols:
        return None
    arr = features(graph, node_type)
    j = cols.index(column)
    return float(arr[index, j]) if index < arr.shape[0] and j < arr.shape[1] else None


def is_file_scope(graph: dict, names: Dict[str, List[str]], index: int) -> bool:
    if column_value(graph, names, "method", index, "is_file_scope") == 1:
        return True
    names_list = values(graph, "method", "names")
    return index < len(names_list) and str(names_list[index]) == FILE_SCOPE_NAME


def change_kind(graph: dict, names: Dict[str, List[str]], index: int) -> str:
    """added, modified, deleted or renamed, from a method's change columns."""
    found = [k for k in CHANGE_KINDS if column_value(graph, names, "method", index, f"change_{k}") == 1]
    return found[0] if found else "modified"


def _owners(graph: dict, node_type: str) -> List[int]:
    owners = values(graph, node_type, "owner_pr")
    return [int(owners[i]) if i < len(owners) else 0 for i in range(node_count(graph, node_type))]


@dataclass
class Facts:
    """Counts and links the overview and the details share, worked out once per graph."""
    counts: Dict[str, int]
    stores: Dict[Tuple[str, str, str], np.ndarray]
    owners: Dict[str, List[int]]
    method_file: List[int]
    file_methods: Dict[int, List[int]]
    children: Dict[int, int]          # ast or line nodes per method


def facts(graph: dict) -> Facts:
    counts = {t: node_count(graph, t) for t in node_types(graph)}
    stores = edge_stores(graph)
    owners = {t: _owners(graph, t) for t in ("commit", "file", "author") if t in counts}
    method_file = [-1] * counts.get("method", 0)
    file_methods: Dict[int, List[int]] = defaultdict(list)
    for m, f in valid_pairs(graph, stores, PART_OF):
        method_file[m] = f
        file_methods[f].append(m)
    children: Dict[int, int] = Counter()
    for relation in (AST_IN_METHOD, LINE_IN_METHOD):
        for _, m in valid_pairs(graph, stores, relation):
            children[m] += 1
    return Facts(counts, stores, owners, method_file, dict(file_methods), dict(children))


def owner_of(fx: Facts, node_type: str, index: int) -> int:
    if node_type == "pr":
        return index
    if node_type in fx.owners:
        owners = fx.owners[node_type]
        return owners[index] if index < len(owners) else 0
    if node_type == "method":
        f = fx.method_file[index] if index < len(fx.method_file) else -1
        return owner_of(fx, "file", f) if f >= 0 else 0
    return 0


def label_of(graph: dict, node_type: str, index: int) -> str:
    """The short name drawn beside a node."""
    if node_type == "pr":
        numbers = values(graph, "pr", "pr_numbers")
        return f"PR #{numbers[index]}" if index < len(numbers) else f"PR {index}"
    if node_type == "commit":
        shas = values(graph, "commit", "shas")
        return short_sha(shas[index]) if index < len(shas) and shas[index] else f"C{index}"
    if node_type == "file":
        names = values(graph, "file", "filenames")
        return base_name(names[index]) if index < len(names) and names[index] else f"F{index}"
    if node_type == "author":
        # Authors are stored by e-mail address or login. Drawings, which end up in reports, name them by number, and
        # only the details of a clicked node show the identifier.
        return f"author {index + 1}"
    if node_type == "method":
        names = values(graph, "method", "names")
        return method_simple_name(names[index]) if index < len(names) else f"M{index}"
    return f"{node_type} {index}"


# --------------------------------------------------------------------------- the overview
def _place(desired: Sequence[float], gaps: Sequence[float]) -> List[float]:
    """Positions in the given order, each at least gaps[i] after the one before, as near to `desired` as possible
    (least squares). Taking away the running total of the gaps turns the gaps into a plain order, and the closest
    ordered sequence is found by pooling adjacent values that are out of order."""
    offsets, total = [], 0.0
    for g in gaps:
        total += g
        offsets.append(total)
    blocks: List[List[float]] = []                       # [sum, count] of pooled values
    for d, c in zip(desired, offsets):
        blocks.append([d - c, 1.0])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, n = blocks.pop()
            blocks[-1][0] += s
            blocks[-1][1] += n
    pooled = [s / n for s, n in blocks for _ in range(int(n))]
    return [p + c for p, c in zip(pooled, offsets)]


def _mean(items, default):
    items = list(items)
    return sum(items) / len(items) if items else default


def _layout(nodes: Dict[Key, dict], edges: List[dict], rows: List[List[Key]]) -> Dict[Key, float]:
    """x of every node. Commits keep their order, and every other layer sits under or over the nodes it links to (the
    mean position of its neighbours), with two passes down and up."""
    neighbours: Dict[Key, List[Key]] = defaultdict(list)
    for e in edges:
        neighbours[e["s"]].append(e["d"])
        neighbours[e["d"]].append(e["s"])
    x: Dict[Key, float] = {}
    row_of = {k: r for r, members in enumerate(rows) for k in members}

    def order_key(k: Key):
        n = nodes[k]
        return (n["owner"], n["index"] < 0, n["index"])

    def place_row(members, desired, fixed_order: bool, gap: float) -> None:
        desired = dict(desired)
        for owner in sorted({nodes[k]["owner"] for k in members}):
            group = [k for k in sorted(members, key=order_key) if nodes[k]["owner"] == owner]
            known = [desired[k] for k in group if nodes[k]["index"] >= 0 and desired.get(k) is not None]
            end = max(known) if known else 0.0
            # Nodes linked to nothing drawn, then the "+N" node, close their PR's group.
            for k in [k for k in group if nodes[k]["index"] >= 0 and desired.get(k) is None] + \
                     [k for k in group if nodes[k]["index"] < 0]:
                end += gap
                desired[k] = end
        ordered = sorted(members, key=order_key) if fixed_order else \
            sorted(members, key=lambda k: (nodes[k]["owner"], nodes[k]["index"] < 0, desired[k], order_key(k)))
        gaps = [0.0] + [GROUP_GAP if nodes[a]["owner"] != nodes[b]["owner"] else gap
                        for a, b in zip(ordered, ordered[1:])]
        for k, value in zip(ordered, _place([desired[k] for k in ordered], gaps)):
            x[k] = value

    def from_neighbours(members, towards_rows, default):
        out = {}
        for k in members:
            near = [x[n] for n in neighbours[k] if n in x and row_of.get(n) in towards_rows]
            out[k] = sum(near) / len(near) if near else default.get(k)
        return out

    commit_row = next((r for r, m in enumerate(rows) if m and m[0][0] == "commit"), None)
    if commit_row is None:
        for r, members in enumerate(rows):
            place_row(members, {k: float(i) for i, k in enumerate(sorted(members, key=order_key))}, True,
                      TOP_GAP if r == 0 else GAP)
    else:
        start = {k: float(i) for i, k in enumerate(sorted(rows[commit_row], key=order_key))}
        place_row(rows[commit_row], start, True, GAP)
        below = list(range(commit_row + 1, len(rows)))
        for _ in range(2):
            for r in below:                                  # down: files under commits, methods under files
                place_row(rows[r], from_neighbours(rows[r], {r - 1}, x), False, GAP)
            if below:                                        # up: commits over their files
                place_row(rows[commit_row], from_neighbours(rows[commit_row], {commit_row + 1}, x), True, GAP)
        for r in below:
            place_row(rows[r], from_neighbours(rows[r], {r - 1}, x), False, GAP)
        for r in range(commit_row - 1, -1, -1):
            # PRs over their commits. Authors over the commits they wrote, or beside the PR they opened.
            desired = from_neighbours(rows[r], {commit_row}, {})
            for k in rows[r]:
                if k[0] != "pr" and desired[k] is None:
                    opened = [desired[n] for n in neighbours[k] if n[0] == "pr" and desired.get(n) is not None]
                    desired[k] = _mean(opened, 0.0) + 0.5 if opened else None
            place_row(rows[r], desired, False, TOP_GAP)
    if x:
        low = min(x.values())
        x = {k: v - low for k, v in x.items()}
    return x


def node_id(node_type: str, index: int) -> str:
    return f"{node_type}:{index}"


def _state(graph: dict, names, node_type: str, index: int) -> str:
    """What the border of a drawn node says: a file's or method's change, or the author who opened the PR."""
    if node_type == "file":
        status = values(graph, "file", "status")
        return str(status[index]) if index < len(status) else "modified"
    if node_type == "method":
        return "file scope" if is_file_scope(graph, names, index) else change_kind(graph, names, index)
    if node_type == "author":
        opened = values(graph, "author", "is_pr_author")
        return "opened the PR" if index < len(opened) and opened[index] else ""
    return ""


def overview(graph: dict, names: Dict[str, List[str]], max_row_nodes: int = 30) -> dict:
    """Every PR, author, commit, file and method node in layers, with each layer cut to `max_row_nodes` per PR. The
    rest of a layer is one "+N" node. Methods are drawn only under files that are drawn. ast and line nodes are drawn
    per method instead (ast_view, line_view)."""
    fx = facts(graph)
    types = [t for t in ("pr", "author", "commit", "file", "method") if fx.counts.get(t)]
    pairs = []
    for rel in OVERVIEW_EDGES:
        if rel[0] not in types or rel[2] not in types:
            continue
        seen = set()
        for a, b in valid_pairs(graph, fx.stores, rel):
            if rel in SYMMETRIC:                               # stored both ways: one line is enough
                if a == b or (min(a, b), max(a, b)) in seen:
                    continue
                seen.add((min(a, b), max(a, b)))
            pairs.append(((rel[0], a), (rel[2], b), rel))
    degree: Counter = Counter()
    for s, d, _ in pairs:
        degree[s] += 1
        degree[d] += 1

    def rank(t: str, i: int):
        if t == "file":
            return (-len(fx.file_methods.get(i, [])), -degree[(t, i)], i)
        if t == "method":
            return (-fx.children.get(i, 0), i)
        if t == "pr":
            return (i,)
        return (-degree[(t, i)], i)

    nodes: Dict[Key, dict] = {}
    display: Dict[Key, Key] = {}
    sized = any(fx.children.values())          # methods are sized by their ast or line nodes, when they have some
    for t in types:
        by_owner: Dict[int, List[int]] = defaultdict(list)
        for i in range(fx.counts[t]):
            by_owner[owner_of(fx, t, i)].append(i)
        for owner, members in sorted(by_owner.items()):
            eligible = members
            if t == "method" and "file" in types:
                eligible = [i for i in members if fx.method_file[i] >= 0
                            and display.get(("file", fx.method_file[i])) == ("file", fx.method_file[i])]
            keep = set(sorted(eligible, key=lambda i: rank(t, i))[:max_row_nodes])
            for i in members:
                key = (t, i)
                if i in keep:
                    display[key] = key
                    children = fx.children.get(i, 0) if t == "method" else 0
                    nodes[key] = {"id": node_id(t, i), "type": t, "index": i, "label": label_of(graph, t, i),
                                  "owner": owner, "state": _state(graph, names, t, i), "children": children,
                                  "size": round(min(3.0, 0.6 + 0.12 * math.sqrt(children)), 3)
                                  if t == "method" and sized else 1.0}
                else:
                    display[key] = (t, -1 - owner)
            hidden = len(members) - len(keep)
            if hidden:
                key = (t, -1 - owner)
                nodes[key] = {"id": f"{t}:more{owner}", "type": t, "index": -1, "label": f"+{hidden} {PLURALS[t]}",
                              "owner": owner, "state": "", "children": 0, "size": 1.0, "hidden": hidden}

    merged: Counter = Counter()
    for s, d, rel in pairs:
        a, b = display[s], display[d]
        if a != b:
            merged[(a, b, rel)] += 1
    edges = [{"s": a, "d": b, "rel": rel, "count": n} for (a, b, rel), n in merged.items()]
    rows, row_names = [], []
    for row_types, name in zip(ROWS, ROW_NAMES):
        members = [k for k in nodes if k[0] in row_types]
        if members:
            rows.append(members)
            row_names.append(name)
    x = _layout(nodes, edges, rows)
    for r, members in enumerate(rows):
        for k in members:
            nodes[k]["x"], nodes[k]["row"] = round(x[k], 4), r
    shown = Counter(k[0] for k, n in nodes.items() if n["index"] >= 0)
    notes = [f"{fx.counts[t] - shown[t]:,} of {fx.counts[t]:,} {PLURALS[t]} are drawn as one '+N' node per PR"
             for t in types if shown[t] < fx.counts[t]]
    return {"nodes": [nodes[k] for r in rows for k in r],
            "edges": [{"src": nodes[e["s"]]["id"], "dst": nodes[e["d"]]["id"], "rel": list(e["rel"]),
                       "count": e["count"]} for e in edges],
            "rows": row_names, "notes": notes, "counts": fx.counts, "shown": dict(shown)}


# --------------------------------------------------------------------------- details of one node
def clip(text, limit: int = TEXT_LIMIT) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[:limit] + f"\n... ({len(text) - limit:,} more characters)"


def method_change(graph: dict, index: int, sources) -> Optional[str]:
    """A method's old lines against its new lines as a unified diff, from the export's file contents."""
    if sources is None:
        return None
    f = int(values(graph, "method", "file_index")[index]) if index < len(values(graph, "method", "file_index")) else -1
    old, new = _span(graph, "method", "before_span", index), _span(graph, "method", "span", index)
    base, head = (sources.base(f) if old else []), (sources.head(f) if new else [])
    if (old and base is None) or (new and head is None):
        return None
    before = (base or [])[old[0] - 1:old[1]] if old else []
    after = (head or [])[new[0] - 1:new[1]] if new else []
    diff = list(difflib.unified_diff(before, after, lineterm="", n=3))
    return "\n".join(diff[2:]) if diff else "(no change in these lines)"


def node_details(graph: dict, names: Dict[str, List[str]], node_type: str, index: int, sources=None) -> dict:
    """What the page shows for a clicked node: facts, its stored numbers by name, its embedding and its text."""
    numbers, embedding = split_width(graph, node_type, names)
    arr = features(graph, node_type)
    row = arr[index] if index < arr.shape[0] else np.zeros(0)
    named = names.get(node_type) or []
    stored = [[named[j] if j < len(named) else f"x{j}", number(row[j])] for j in range(min(numbers, row.shape[0]))]
    texts = (graph.get("build") or {}).get("text_embeddings") or {}
    record = getattr(sources, "record", None) or {}
    facts_, text = [], None
    if node_type == "pr":
        repo = f"{graph.get('repo_owner', '?')}/{graph.get('repo_name', '?')}"
        facts_ = [["PR", f"#{graph.get('pr_number', '?')} in {repo}"],
                  ["label", f"{graph.get('label', '?')} (1 means a later fix touched this PR's change)"],
                  ["created", str(graph.get("pr_created_at", "?"))]]
        if record.get("text"):
            title, body = record["text"].get("title") or "", record["text"].get("body") or ""
            text = {"label": "Title and body: the text the PR embedding reads", "body": clip(f"{title}\n\n{body}")}
    elif node_type == "commit":
        shas = values(graph, "commit", "shas")
        sha = str(shas[index]) if index < len(shas) else ""
        facts_ = [["sha", sha or "?"]]
        found = next((c for c in record.get("commits") or [] if c.get("sha") == sha), None)
        if found:
            facts_ += [["date", str(found.get("date", ""))], ["merge commit", str(found.get("merge", ""))]]
            text = {"label": "Message: the text the commit embedding reads", "body": clip(found.get("message"))}
    elif node_type == "file":
        filenames, status, old_paths = (values(graph, "file", k) for k in ("filenames", "status", "old_paths"))
        facts_ = [["path", str(filenames[index]) if index < len(filenames) else "?"],
                  ["status", str(status[index]) if index < len(status) else "?"]]
        if index < len(old_paths) and old_paths[index]:
            facts_.append(["old path", str(old_paths[index])])
        patches = values(graph, "file", "patch")
        if index < len(patches) and patches[index]:
            window = texts.get("code_max_length") or texts.get("max_length")
            text = {"label": f"The file's diff, as stored. CodeBERT reads its first {window} tokens after cleaning"
                    if window else "The file's diff, as stored", "body": clip(patches[index]), "code": True}
    elif node_type == "author":
        ids, opened = values(graph, "author", "identifiers"), values(graph, "author", "is_pr_author")
        facts_ = [["identifier", str(ids[index]) if index < len(ids) else "?"],
                  ["opened the PR", "yes" if index < len(opened) and opened[index] else "no"]]
    elif node_type == "method":
        method_names, file_index = values(graph, "method", "names"), values(graph, "method", "file_index")
        filenames = values(graph, "file", "filenames")
        f = int(file_index[index]) if index < len(file_index) else -1
        facts_ = [["name", str(method_names[index]) if index < len(method_names) else "?"],
                  ["file", base_name(filenames[f]) if 0 <= f < len(filenames) else "?"],
                  ["change", "file scope: the file's lines outside every method"
                   if is_file_scope(graph, names, index) else change_kind(graph, names, index)],
                  ["lines", method_lines(graph, index) or "none"]]
        if not is_file_scope(graph, names, index):
            change = method_change(graph, index, sources)
            if change is not None:
                text = {"label": "The method's old lines against its new lines. Its embedding reads the same diff, "
                                 "cleaned", "body": clip(change), "code": True}
    return {"title": f"{NAMES.get(node_type, node_type)} {label_of(graph, node_type, index)}", "type": node_type,
            "index": index, "facts": facts_, "numbers": stored,
            "embedding": embedding_text(node_type, embedding, texts), "text": text}


# --------------------------------------------------------------------------- line nodes (Phase 6)
def _ranges(lines: Sequence[int], context: int) -> List[List[int]]:
    """Merged [first, last] line ranges around the given lines."""
    out: List[List[int]] = []
    for n in sorted(set(lines)):
        a, b = max(1, n - context), n + context
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def line_view(graph: dict, names: Dict[str, List[str]], store: Optional[dict] = None, sources=None) -> Optional[dict]:
    """
    The line nodes of a graph, grouped by method, for the page's line panel.

    `store` is the PR's code-lines store, when it is at hand: it gives every line's file, also for the few lines no
    method node holds, and all three edge kinds, so the page can show the kinds a variant leaves out. Without it the
    graph's own stmt store and line edges are read.
    """
    if "stmt" not in graph:
        return None
    n = node_count(graph, "stmt")
    cols = list(names.get("stmt") or [])
    x = features(graph, "stmt")
    lines = [int(v) for v in values(graph, "stmt", "lines")]
    owner = [int(v) for v in values(graph, "stmt", "method_index")]
    file_index = [int(v) for v in values(graph, "method", "file_index")]
    keys = np.asarray(store.get("keys", np.zeros((0, 2))), dtype=np.int64).reshape(-1, 2) if store is not None else None
    # The store must hold the graph's lines in the graph's order: then its files and edge kinds belong to them.
    from_store = keys is not None and keys.shape[0] == n and [int(v) for v in keys[:, 1]] == lines
    if from_store and n:
        files = [int(v) for v in keys[:, 0]]
    else:
        files = [file_index[m] if 0 <= m < len(file_index) else -1 for m in owner]
    col = {c: j for j, c in enumerate(cols)}

    def flag(i: int, name: str) -> int:
        j = col.get(name)
        return int(x[i, j] == 1) if j is not None and j < x.shape[1] else 0

    kind_names = [c[len("kind_"):] for c in cols if c.startswith("kind_")]
    distance = []
    for i in range(n):
        ds = [d for d in range(3) if flag(i, f"distance_{d}")]
        distance.append(ds[0] if ds else -1)
    stores = edge_stores(graph)
    in_version = [k for k in LINE_KINDS if ("stmt", k, "stmt") in stores]
    edges = {}
    for kind in LINE_KINDS:
        if kind in in_version:
            ei = stores[("stmt", kind, "stmt")]
        elif from_store and kind in (store.get("edges") or {}):
            ei = _edge_index(np.asarray(store["edges"][kind]))
        else:
            continue
        edges[kind] = [[int(a), int(b)] for a, b in zip(ei[0], ei[1]) if 0 <= a < n and 0 <= b < n]

    method_names = values(graph, "method", "names")
    filenames = values(graph, "file", "filenames")
    grouped: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for i in range(n):
        grouped[(owner[i], -1 if owner[i] >= 0 else files[i])].append(i)
    groups, wanted = [], defaultdict(set)
    for (m, f_alone), members in grouped.items():
        members.sort(key=lambda i: (files[i], lines[i]))
        f = file_index[m] if 0 <= m < len(file_index) else f_alone
        span = None if m < 0 or is_file_scope(graph, names, m) else _span(graph, "method", "span", m)
        if span and span[1] - span[0] + 1 <= LISTING_LIMIT:
            show = [[span[0], span[1]]]
        else:
            show = _ranges([lines[i] for i in members], CONTEXT)
        for a, b in show:
            wanted[f].update(range(a, b + 1))
        path = base_name(filenames[f]) if 0 <= f < len(filenames) else "?"
        if m < 0:
            title, name = f"lines in no method node, {path}", ""
        elif is_file_scope(graph, names, m):
            title, name = f"file scope of {path}", FILE_SCOPE_NAME
        else:
            name = str(method_names[m]) if m < len(method_names) else f"method {m}"
            title = f"{method_simple_name(name)} in {path}"
        groups.append({"method": m, "file": f, "title": title, "name": name, "span": list(span) if span else None,
                       "nodes": members, "show": show, "changed": sum(1 for i in members if distance[i] == 0)})
    groups.sort(key=lambda g: (-g["changed"], -len(g["nodes"]), g["file"], g["method"]))
    text: Dict[int, Dict[int, str]] = {}
    if sources is not None:
        for f, numbers in wanted.items():
            head = sources.head(f)
            if head is None:
                continue
            text[f] = {k: head[k - 1].rstrip().expandtabs(4)[:400] for k in sorted(numbers) if 0 < k <= len(head)}
    return {"count": n, "columns": cols, "kinds": kind_names, "line": lines, "file": files, "method": owner,
            "distance": distance, "changed": [flag(i, "changed") for i in range(n)],
            "added": [flag(i, "added") for i in range(n)], "modified": [flag(i, "modified") for i in range(n)],
            "kind": [[k for k, c in enumerate(kind_names) if flag(i, f"kind_{c}")] for i in range(n)],
            "edges": edges, "in_version": in_version, "available": [k for k in LINE_KINDS if k in edges],
            "from_store": bool(from_store), "groups": groups,
            "files": {f: str(filenames[f]) for f in wanted if 0 <= f < len(filenames)},
            "text": text, "embedding": embedding_text("stmt", split_width(graph, "stmt", names)[1],
                                                       (graph.get("build") or {}).get("text_embeddings") or {})}


# --------------------------------------------------------------------------- ast trees (S9)
ABBREVIATIONS = (("statement", "stmt"), ("expression", "expr"), ("declaration", "decl"), ("declarator", "declr"),
                 ("invocation", "call"), ("argument list", "args"), ("formal parameters", "params"),
                 ("formal parameter", "param"), ("identifier", "id"), ("literal", "lit"), ("annotation", "annot"))


def short_kind(kind: str) -> str:
    """'local_variable_declaration' gives 'local variable decl'."""
    text = (kind or "").replace("_", " ")
    for long, short in ABBREVIATIONS:
        text = text.replace(long, short)
    return text


def node_tokens(graph: dict, node_type: str, index: int) -> List[str]:
    block = graph.get(node_type) or {}
    ptr, idx, table = block.get("tok_ptr"), block.get("tok_idx"), graph.get("tokens") or []
    if ptr is None or idx is None or index + 1 >= len(ptr):
        return []
    return [table[int(j)] for j in idx[int(ptr[index]):int(ptr[index + 1])] if 0 <= int(j) < len(table)]


def readable_tokens(tokens: Sequence[str]) -> str:
    """Sub-tokens as words: type tokens lose their prefix, and literal placeholders are dropped."""
    return " ".join(t[len(TYPE_TOKEN_PREFIX):] if t.startswith(TYPE_TOKEN_PREFIX) else t
                    for t in tokens if not t.startswith("<"))


def _tree_positions(roots: List[int], children: Dict[int, List[int]], keep: set) -> Dict[int, Tuple[float, float]]:
    """A tidy tree: leaves one unit apart in order, each parent centred over its children, depth down."""
    pos: Dict[int, Tuple[float, float]] = {}
    next_x = 0.0
    for root in roots:
        if root not in keep:
            continue
        stack = [(root, 0, False)]
        while stack:
            v, d, done = stack.pop()
            kids = [c for c in children.get(v, []) if c in keep]
            if not kids:
                pos[v] = (next_x, float(d))
                next_x += 1.0
            elif done:
                pos[v] = ((pos[kids[0]][0] + pos[kids[-1]][0]) / 2.0, float(d))
            else:
                stack.append((v, d, True))
                stack.extend((c, d + 1, False) for c in reversed(kids))
        next_x += 1.0                                         # a gap between two trees of one method
    return pos


def _visible(order: List[int], roots: List[int], children: Dict[int, List[int]], depth: Dict[int, int],
             actions: Sequence[str], max_nodes: int) -> Tuple[set, Dict[int, int]]:
    """The nodes to draw, and for each drawn node how many of its descendants are not. A tree within max_nodes is drawn
    whole. A larger one first loses the unchanged subtrees that hold no change, then is cut at the deepest level that
    fits."""
    if len(order) <= max_nodes:
        return set(order), {}
    changed: Dict[int, bool] = {}
    for v in reversed(order):
        changed[v] = (v < len(actions) and actions[v] != "unchanged") or any(changed[c] for c in children.get(v, []))
    keep = {v for v in order if changed[v]} | set(roots)
    if len(keep) > max_nodes:
        levels = Counter(depth[v] for v in keep)
        total, limit = 0, -1
        for d in sorted(levels):
            if total + levels[d] > max_nodes:
                break
            total += levels[d]
            limit = d
        keep = {v for v in keep if depth[v] <= max(limit, 0)}
    size: Dict[int, int] = {}
    for v in reversed(order):
        size[v] = 1 + sum(size[c] for c in children.get(v, []))
    hidden = {}
    for v in keep:
        k = sum(size[c] for c in children.get(v, []) if c not in keep)
        if k:
            hidden[v] = k
    return keep, hidden


def ast_view(graph: dict, names: Dict[str, List[str]], kinds: Optional[List[str]] = None,
             max_nodes: int = TREE_NODES) -> Optional[dict]:
    """Each method's ast nodes as a tree, for the page's ast panel, with the methods that changed most first."""
    n = node_count(graph, "ast")
    if not n:
        return None
    fx = facts(graph)
    arr = features(graph, "ast")
    actions = [EDIT_ACTIONS[int(j)] for j in np.argmax(arr[:, :len(EDIT_ACTIONS)], axis=1)] if arr.shape[0] else []
    cols = names.get("ast") or []
    sibling = cols.index("sibling_index") if "sibling_index" in cols else None
    parent = {c: p for c, p in valid_pairs(graph, fx.stores, CHILD_OF)}
    members: Dict[int, List[int]] = defaultdict(list)
    for a, m in valid_pairs(graph, fx.stores, AST_IN_METHOD):
        members[m].append(a)
    kind_ids = values(graph, "ast", "kind")
    method_names = values(graph, "method", "names")
    out = []
    for m, nodes in members.items():
        own = set(nodes)
        children: Dict[int, List[int]] = defaultdict(list)
        for v in nodes:
            if parent.get(v) in own:
                children[parent[v]].append(v)
        for p in children:
            children[p].sort(key=lambda v: (float(arr[v, sibling]) if sibling is not None else 0.0, v))
        roots = sorted(v for v in nodes if parent.get(v) not in own)
        order, depth, stack = [], {}, [(r, 0) for r in reversed(roots)]
        while stack:
            v, d = stack.pop()
            order.append(v)
            depth[v] = d
            stack.extend((c, d + 1) for c in reversed(children.get(v, [])))
        keep, hidden = _visible(order, roots, children, depth, actions, max_nodes)
        pos = _tree_positions(roots, children, keep)
        drawn = []
        for v in order:
            if v not in keep:
                continue
            k = int(kind_ids[v]) if v < len(kind_ids) else -1
            kind = kinds[k] if kinds and 0 <= k < len(kinds) else f"kind {k}"
            drawn.append({"i": v, "x": pos[v][0], "y": pos[v][1], "kind": short_kind(kind),
                          "words": readable_tokens(node_tokens(graph, "ast", v)), "action": actions[v],
                          "parent": parent[v] if parent.get(v) in keep else -1, "hidden": hidden.get(v, 0)})
        mix = Counter(actions[v] for v in nodes)
        name = str(method_names[m]) if m < len(method_names) else f"method {m}"
        out.append({"method": m, "name": name, "title": method_simple_name(name), "total": len(nodes),
                    "shown": len(drawn), "roots": len(roots), "mix": dict(mix), "nodes": drawn,
                    "changed": len(nodes) - mix.get("unchanged", 0)})
    out.sort(key=lambda t: (-t["changed"], -t["total"], t["method"]))
    return {"count": n, "methods": out, "actions": list(EDIT_ACTIONS), "kinds_named": kinds is not None}


def kind_names(vocabulary: Optional[dict], build: Optional[dict]) -> Tuple[Optional[List[str]], str]:
    """Names for the ast kind ids from PR_Risk_Main's java_kinds.json, or None and the reason. The ids mean what the
    vocabulary recorded in the graph's build says, so a different vocabulary is refused rather than used."""
    if vocabulary is None:
        return None, "PR_Risk_Main's ast_pipeline/java_kinds.json is not at hand"
    wanted = (build or {}).get("kind_vocabulary_digest")
    if wanted and vocabulary.get("digest") != wanted:
        return None, f"the graph was built with kind vocabulary {wanted}, not {vocabulary.get('digest')}"
    return ["<unknown>"] + list(vocabulary.get("kinds") or []), ""


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
