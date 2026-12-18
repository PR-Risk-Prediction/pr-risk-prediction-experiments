"""The shared start of every code structure: a PR's changed files, their changed lines and changed methods.

An AST, CFG, PDG or DFG builder needs the same three things first: both versions of each changed file, the
lines the PR changed in each, and the methods those lines sit in. This module gives them from a corpus
export, so no builder reads git or MongoDB itself.

    from mskit.corpus import Export
    from mskit.code import changed_files, MethodFinder

    finder = MethodFinder()                      # needs tree-sitter and PRRISK_MAIN (S9's Java parser)
    with Export(path) as export:
        for record in export.records():
            files, skipped = changed_files(export, record)
            for f in files:
                for m in finder.changed_methods(f):
                    m.signature, m.kind, m.base, m.head, m.base_lines, m.head_lines

Methods are found with PR_Risk_Main's ast_pipeline.parse (JavaParser, find_methods), the parser S9's
method nodes were built and checked with. A changed line belongs to the innermost method around it, and
lines outside every method (fields, imports) belong to the file scope, as in S9. Java only for now: other
languages come back in `skipped` with the reason.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

FILE_SCOPE = "<file-scope>"


def lines_of(ranges: Sequence[Sequence[int]]) -> Set[int]:
    return {n for first, last in ranges for n in range(first, last + 1)}


@dataclass
class ChangedFile:
    path: str
    old_path: Optional[str]
    status: str                   # added, modified, removed, renamed, copied
    language: str
    base: Optional[bytes]         # None when the file is new, or its content is not stored
    head: Optional[bytes]         # None when the file is removed, or its content is not stored
    changed_base: Set[int] = field(default_factory=set)     # 1-based lines removed or replaced
    changed_head: Set[int] = field(default_factory=set)     # 1-based lines added or replacing

    @property
    def is_added(self) -> bool:
        return self.status == "added"

    @property
    def is_removed(self) -> bool:
        return self.status == "removed"


def changed_files(export, record: dict,
                  languages: Sequence[str] = ("java",)) -> Tuple[List[ChangedFile], List[Tuple[str, str]]]:
    """The PR's changed files in the given languages with both contents, and (path, reason) for the others."""
    change = record.get("change") or {}
    if change.get("status") != "ok":
        return [], [("*", f"change not resolved: {change.get('status')}")]
    files, skipped = [], []
    for row in change.get("files") or []:
        if languages and row["language"] not in languages:
            skipped.append((row["path"], f"language {row['language']}"))
            continue
        if row.get("binary"):
            skipped.append((row["path"], "binary"))
            continue
        need_base = row["status"] != "added"
        need_head = row["status"] != "removed"
        if (need_base and not row.get("base_stored")) or (need_head and not row.get("head_stored")):
            skipped.append((row["path"], "content not stored (too big, or missing from the clone)"))
            continue
        files.append(ChangedFile(
            path=row["path"], old_path=row.get("old_path"), status=row["status"], language=row["language"],
            base=export.blob(row.get("base_blob")) if need_base else None,
            head=export.blob(row.get("head_blob")) if need_head else None,
            changed_base=lines_of(row.get("changed_base") or []),
            changed_head=lines_of(row.get("changed_head") or [])))
    return files, skipped


@dataclass
class MethodChange:
    signature: str                # S9's MethodDecl.signature, for example Fetcher.poll(long)
    kind: str                     # modified, added or removed
    base: object = None           # the MethodDecl in the base version, if the method exists there
    head: object = None           # the MethodDecl in the head version, if the method exists there
    base_lines: Set[int] = field(default_factory=set)        # changed base lines inside it
    head_lines: Set[int] = field(default_factory=set)        # changed head lines inside it

    @property
    def is_file_scope(self) -> bool:
        return self.signature == FILE_SCOPE


def _use_pr_risk_main() -> None:
    root = os.environ.get("PRRISK_MAIN")
    if not root:
        raise RuntimeError("PRRISK_MAIN is not set: the method finder uses PR_Risk_Main's Java parser. "
                           "Set [paths] pr_risk_main in local.toml.")
    package = os.path.join(root, "HeterogeneousGraphBuilding")
    if package not in sys.path:
        sys.path.insert(0, package)


def line_count(source: Optional[bytes]) -> int:
    if not source:
        return 0
    text = source.decode("utf-8", "replace").split("\n")
    return len(text) - 1 if text[-1] == "" else len(text)


def line_owners(methods, n_lines: int) -> List[object]:
    """The innermost method of each line (index 1 to n_lines), the file scope where no method covers it.
    Larger spans are painted first, so a nested method (an anonymous class's method) wins its own lines."""
    scope = methods[-1]
    owners: List[object] = [scope] * (n_lines + 2)
    for m in sorted((m for m in methods if not m.is_file_scope),
                    key=lambda m: -(m.span.end_byte - m.span.start_byte)):
        for line in range(max(1, m.span.start_line), min(n_lines, m.span.end_line) + 1):
            owners[line] = m
    return owners


def unchanged_line_map(n_base: int, n_head: int, changed_base: Set[int], changed_head: Set[int]) -> Dict[int, int]:
    """Base line -> head line for the lines the diff kept. A diff keeps the unchanged lines in the same order on
    both sides, so they pair one to one. Empty when the counts disagree (then pairing falls back to names)."""
    kept_base = [n for n in range(1, n_base + 1) if n not in changed_base]
    kept_head = [n for n in range(1, n_head + 1) if n not in changed_head]
    return dict(zip(kept_base, kept_head)) if len(kept_base) == len(kept_head) else {}


class MethodFinder:
    """Changed methods of one changed Java file, with S9's parser.

    Methods are paired across the two versions the way S9 pairs them in spirit: first by the unchanged lines
    they share (so a method whose parameters changed stays one modified method), then by a signature that is
    unique on both sides. A method that keeps no unchanged line and whose signature changed shows up as one
    removed and one added method."""

    def __init__(self):
        _use_pr_risk_main()
        from ast_pipeline.parse import JavaParser  # noqa: E402 (needs PRRISK_MAIN on the path)
        self.parser = JavaParser()

    def methods(self, source: Optional[bytes], path: str = "") -> list:
        parsed = self.parser.parse(source, path) if source is not None else None
        return parsed.methods() if parsed is not None else []

    def changed_methods(self, f: ChangedFile) -> List[MethodChange]:
        base = self.methods(f.base, f.old_path or f.path)
        head = self.methods(f.head, f.path)
        n_base, n_head = line_count(f.base), line_count(f.head)
        base_owner = line_owners(base, n_base) if base else []
        head_owner = line_owners(head, n_head) if head else []

        # 1. pair by shared unchanged lines, strongest pairs first
        votes: Dict[Tuple[int, int], int] = {}
        if base and head:
            for b_line, h_line in unchanged_line_map(n_base, n_head, f.changed_base, f.changed_head).items():
                key = (id(base_owner[b_line]), id(head_owner[h_line]))
                votes[key] = votes.get(key, 0) + 1
        by_id = {id(m): m for m in base + head}
        partner: Dict[int, object] = {}
        for (b, h), _ in sorted(votes.items(), key=lambda kv: -kv[1]):
            if b in partner or h in partner:
                continue
            if by_id[b].is_file_scope != by_id[h].is_file_scope:
                continue
            partner[b], partner[h] = by_id[h], by_id[b]
        # 2. then by a signature unique on both sides
        def unique(methods):
            counts: Dict[str, int] = {}
            for m in methods:
                counts[m.signature] = counts.get(m.signature, 0) + 1
            return {m.signature: m for m in methods if counts[m.signature] == 1 and id(m) not in partner}
        free_head = unique(head)
        for signature, b in unique(base).items():
            h = free_head.get(signature)
            if h is not None:
                partner[id(b)], partner[id(h)] = h, b

        # 3. the methods that hold changed lines, with their partners
        changes: Dict[int, MethodChange] = {}
        order: List[int] = []

        def change_for(m, side: str) -> MethodChange:
            other = partner.get(id(m))
            b, h = (m, other) if side == "base" else (other, m)
            key = id(h) if h is not None else id(b)
            if key not in changes:
                kind = "modified" if b is not None and h is not None else "added" if h is not None else "removed"
                named = h if h is not None else b
                changes[key] = MethodChange(signature=named.signature, kind=kind, base=b, head=h)
                order.append(key)
            return changes[key]

        for line in sorted(f.changed_base):
            if 0 < line < len(base_owner):
                change_for(base_owner[line], "base").base_lines.add(line)
        for line in sorted(f.changed_head):
            if 0 < line < len(head_owner):
                change_for(head_owner[line], "head").head_lines.add(line)
        return [changes[k] for k in order]
