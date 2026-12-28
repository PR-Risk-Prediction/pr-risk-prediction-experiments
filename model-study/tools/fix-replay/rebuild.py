"""
What the model reads of a pull request after some of its Java files are edited.

The PR's stored graph is copied, and whatever depends on the edited files is made again by the code that built it:

    PR node       its size and test numbers, from the new line counts (PR_Risk_Main study/real_pr.py pr_numbers)
    commit nodes  the last commit that changed a file takes the change in that file's line counts, as if its author had
                  written the edited version in that commit
    file nodes    the file's line counts, and its diff from the base to the edited version
    method nodes  the file's methods with their numbers (PR_Risk_Main graph_building/code_nodes.py), and each one's own
                  diff (representations/method-diff/build.py)

Everything else stays: the same files, commits, author, links and texts. New diffs come back as text, for the caller to
embed many at once. A search for counterfactual edits needs this same step.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METHOD_DIFF = os.path.join(HERE, os.pardir, os.pardir, "representations", "method-diff", "build.py")
MODIFIED_BY = ("file", "modified_by", "commit")
PART_OF, HAS_METHOD = ("method", "part_of", "file"), ("file", "rev_part_of", "method")
METHOD_ARRAYS = ("x", "span", "before_span", "degraded")


class NotRebuilt(Exception):
    """Why an edited PR cannot be scored."""


@dataclass
class Edited:
    """An edited PR's graph. The embeddings of `texts`, given as (node type, row, cleaned diff), are still missing."""
    graph: dict
    texts: List[Tuple[str, int, str]] = field(default_factory=list)


def use_pr_risk_main(root: str) -> None:
    for folder in ("study", "HeterogeneousGraphBuilding", "HeterogeneousGraphBuilding/graph_building",
                   "HeterogeneousGraphBuilding/graph_training"):
        path = os.path.join(root, *folder.split("/"))
        if path not in sys.path:
            sys.path.append(path)


def log_scaled(counts) -> np.ndarray:
    """The commit and file nodes' scale for a count (node_encoders_with_embedding.py)."""
    return (np.log1p(np.asarray(counts, dtype=np.float64)) / 10.0).astype(np.float32)


class Rebuilder:
    """Rebuilds edited PRs. Needs PR_Risk_Main's environment. One per process, because it keeps a Java parser."""

    def __init__(self, prrisk_main: str):
        use_pr_risk_main(prrisk_main)
        os.environ.setdefault("PRRISK_MAIN", prrisk_main)
        import pr_diff
        from ast_pipeline.parse import JavaParser
        from ast_pipeline.source_provider import ChangedFile
        from code_nodes import code_nodes_for_file, flags_from_file_node
        from graph_schema import NODE_WIDTHS, PR_COLUMNS
        from real_pr import PR_NUMBERS, pr_numbers
        from text_embedding.clean_text import clean_code_patch

        from mskit.code import MethodFinder
        spec = importlib.util.spec_from_file_location("method_diff_build", METHOD_DIFF)
        self.method_diff = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.method_diff)
        self.tools, self.clean = pr_diff, clean_code_patch
        self.parser, self.finder = JavaParser(strict=True), MethodFinder()
        self.changed_file, self.pr_numbers = ChangedFile, pr_numbers
        self.code_nodes, self.flags = code_nodes_for_file, flags_from_file_node
        self.pr_columns = [(PR_COLUMNS.index(name), name) for name in PR_NUMBERS]
        self.method_width = NODE_WIDTHS["method"]

    # ----------------------------------------------------------------------- the numbers
    def pr_row(self, x: np.ndarray, record: dict, counts: Mapping[str, Tuple[int, int]]) -> np.ndarray:
        """The PR node's features, moved by what the new line counts change. An unedited PR keeps its stored ones."""
        def numbers(new):
            rows = [self.changed_file(row["path"], row["status"],
                                      *new.get(row["path"], (row["additions"], row["deletions"])), row["old_path"])
                    for row in record["change"]["files"]]
            return self.pr_numbers(rows, len(record["commits"]))
        before, after = numbers({}), numbers(counts)
        x = np.array(x, dtype=np.float32)
        for column, name in self.pr_columns:
            x[0, column] += float(after[name]) - float(before[name])
        return x

    @staticmethod
    def commit_rows(graph: dict, record: dict, shifts: Mapping[int, Tuple[int, int]]) -> np.ndarray:
        """The commit nodes' features. `shifts` is {file node: (more lines added, more lines deleted)}."""
        x = np.array(graph["commit"]["x"], dtype=np.float32)
        files, commits = np.asarray(graph[MODIFIED_BY]["edge_index"])
        stored = {commit["sha"]: commit for commit in record["commits"]}
        moved: Dict[int, List[int]] = {}
        for node, (added, deleted) in shifts.items():
            mine = commits[files == node]
            if not len(mine):
                raise NotRebuilt("no commit of the PR changed the file")
            total = moved.setdefault(int(mine.max()), [0, 0])
            total[0] += added
            total[1] += deleted
        for i, (added, deleted) in moved.items():
            row = stored.get(graph["commit"]["shas"][i])
            if row is None:
                raise NotRebuilt("a commit is not in the export")
            # A commit without line counts in the corpus has None here. The graph builder counts it as 0 lines.
            counts = [(row["additions"] or 0) + added, (row["deletions"] or 0) + deleted,
                      (row["total"] or 0) + added + deleted]
            x[i, :3] = log_scaled(np.maximum(counts, 0))
        return x

    # ----------------------------------------------------------------------- one edited PR
    def edited(self, graph: dict, record: dict, base: Mapping[str, bytes],
               versions: Mapping[str, Tuple[bytes, int, int]]) -> Edited:
        """
        The PR with the given files changed. `base` holds their base versions (b"" for a file the PR adds) and
        `versions` their new contents with git's added and deleted lines from the base.
        """
        rows = {row["path"]: row for row in record["change"]["files"]}
        names = list(graph["file"]["filenames"])
        new = dict(graph)
        file_x = np.array(graph["file"]["x"], dtype=np.float32)
        patches = list(graph["file"]["patch"])
        texts: List[Tuple[str, int, str]] = []
        shifts, nodes, method_texts = {}, {}, {}
        for path, (content, added, deleted) in versions.items():
            if path not in names or path not in rows:
                raise NotRebuilt("the file has no node")
            i, row = names.index(path), rows[path]
            before = base[path] if row["status"] != "added" else None
            if content == (before or b""):
                raise NotRebuilt("the edit takes the whole file out of the PR")
            shifts[i] = (added - row["additions"], deleted - row["deletions"])
            file_x[i, :2] = log_scaled([added, deleted])
            patches[i] = self.tools.embeddable(self.tools.file_diff(self.tools.decode(before),
                                                                    self.tools.decode(content)))
            texts.append(("file", i, self.clean(patches[i])))
            old_path = row["old_path"] or None
            ported = bool(old_path) and not old_path.endswith(".java")          # as pr_graph.build_pr_graph
            status = "added" if ported and row["status"] not in ("added", "removed") else row["status"]
            made = self.code_nodes(None if status == "added" else before, content, path, status,
                                   self.flags(file_x[i]), self.parser, old_path=None if ported else old_path)
            nodes[i] = made
            small = {"file": {"filenames": [path]},
                     "method": {"num_nodes": len(made.method_names), "x": made.method_x,
                                "file_index": np.zeros(len(made.method_names), dtype=np.int32),
                                "span": made.method_span, "before_span": made.method_before_span}}
            contents = {path: {"row": row, "base": before, "head": content}}
            method_texts[i] = self.method_diff.method_texts(small, contents, self.finder, self.tools, Counter())

        new["pr"] = {**graph["pr"], "x": self.pr_row(graph["pr"]["x"], record,
                                                     {path: counts for path, (_, *counts) in versions.items()})}
        new["commit"] = {**graph["commit"], "x": self.commit_rows(graph, record, shifts)}
        new["file"] = {**graph["file"], "x": file_x, "patch": patches}
        self._methods(new, graph, nodes, method_texts, texts)
        return Edited(new, texts)

    def _methods(self, new: dict, graph: dict, nodes: Mapping[int, object], method_texts: Mapping[int, List[str]],
                 texts: List[Tuple[str, int, str]]) -> None:
        """The method nodes in file order, as they were built: an edited file's own are new, the others are copied."""
        old = graph["method"]
        width = old["x"].shape[1]
        parts: Dict[str, List[np.ndarray]] = {name: [] for name in METHOD_ARRAYS}
        names: List[str] = []
        index: List[int] = []
        for i in range(len(graph["file"]["filenames"])):
            if i in nodes:
                made = nodes[i]
                count = len(made.method_names)
                x = np.zeros((count, width), dtype=np.float32)
                x[:, :self.method_width] = made.method_x
                texts += [("method", len(index) + k, self.clean(text)) for k, text in enumerate(method_texts[i])]
                arrays = (x, made.method_span, made.method_before_span, made.method_degraded)
                names += made.method_names
            else:
                at = np.flatnonzero(old["file_index"] == i)
                count = len(at)
                arrays = tuple(old[name][at] for name in METHOD_ARRAYS)
                names += [old["names"][k] for k in at]
            for name, array in zip(METHOD_ARRAYS, arrays):
                parts[name].append(array)
            index += [i] * count
        total = len(index)
        new["method"] = {**old, **{name: np.concatenate(parts[name]).astype(old[name].dtype) for name in METHOD_ARRAYS},
                         "num_nodes": total, "names": names, "file_index": np.array(index, dtype=np.int32),
                         "tok_ptr": np.zeros(total + 1, dtype=old["tok_ptr"].dtype)}
        edge = np.array([np.arange(total), index], dtype=np.int64).reshape(2, total)
        new[PART_OF], new[HAS_METHOD] = {"edge_index": edge}, {"edge_index": edge[::-1].copy()}


def differences(stored: dict, made: dict, embedding: int) -> List[str]:
    """What differs between a stored graph and its rebuild without an edit, the embeddings (the last `embedding`
    columns) left out. Empty when the rebuild is right."""
    wrong = []
    for name in ("pr", "commit", "file", "method"):
        a, b = np.asarray(stored[name]["x"]), np.asarray(made[name]["x"])
        if a.shape != b.shape:
            wrong.append(f"{name}: {a.shape[0]} nodes became {b.shape[0]}")
        elif a.size and np.abs(a[:, :-embedding] - b[:, :-embedding]).max() > 1e-6:
            wrong.append(f"{name}: a number changed")
    if list(stored["file"]["patch"]) != list(made["file"]["patch"]):
        wrong.append("file: a diff changed")
    if list(stored["method"]["names"]) != list(made["method"]["names"]):
        wrong.append("method: the names changed")
    for edge in (PART_OF, HAS_METHOD):
        if not np.array_equal(stored[edge]["edge_index"], made[edge]["edge_index"]):
            wrong.append(f"{edge[1]}: the links changed")
    return wrong
