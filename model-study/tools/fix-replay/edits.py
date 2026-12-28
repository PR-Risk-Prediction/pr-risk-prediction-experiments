"""
Edits to one Java file of a pull request's head, as text.

    merged         a later commit's change to the file, put onto the PR's version by git's three-way merge, which is
                   what `git cherry-pick` does
    random_edit    as many lines removed and added as an edit it is compared with, at random places: whole statements
                   and members of the file are removed, and copies of others are put in
    undone         the PR's own change taken back wherever an edit touches it

Nothing here knows about graphs or models. Lines are counted without the blank ones.
"""

from __future__ import annotations

import difflib
import os
import random
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Where a line sits: in a method that both versions have, among the imports, or anywhere else outside methods
# (fields, and whole methods that only one version has).
STATEMENT, IMPORT, MEMBER = "statement", "import", "member"
# Tree-sitter's nodes whose children are whole statements, or whole members of a type.
BLOCKS = {"block", "constructor_body", "switch_block_statement_group"}
BODIES = {"class_body", "interface_body", "enum_body_declarations"}
# Not copied and not removed: a type brings its own methods, a copied constructor needs the class's name, and a
# switch label is not a statement.
LEFT_ALONE = {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration",
              "annotation_type_declaration", "constructor_declaration", "compact_constructor_declaration",
              "static_initializer", "switch_label", "explicit_constructor_invocation"}
ATTEMPTS = 40                   # draws before a random edit of the right size is given up
SLACK = 0.1                     # how far its line counts may be off, or one line


# --------------------------------------------------------------------------- lines
def to_lines(blob: bytes) -> List[str]:
    """A file's lines, split at newlines only. Bytes that are not UTF-8 survive to_blob."""
    lines = blob.decode("utf-8", "surrogateescape").split("\n")
    return lines[:-1] if lines[-1] == "" else lines


def to_blob(lines: Sequence[str], like: bytes) -> bytes:
    """The lines as a file, with a last newline if `like` ends in one."""
    end = "\n" if lines and (like.endswith(b"\n") or not like) else ""
    return ("\n".join(lines) + end).encode("utf-8", "surrogateescape")


def blocks(old: Sequence[str], new: Sequence[str]) -> List[Tuple[int, int, int, int]]:
    """The stretches that differ, as (old from, old to, new from, new to), from 0 and without the end. The common
    start and end are cut off first: files are long and edits are small."""
    short = min(len(old), len(new))
    start = 0
    while start < short and old[start] == new[start]:
        start += 1
    end = 0
    while end < short - start and old[-1 - end] == new[-1 - end]:
        end += 1
    matcher = difflib.SequenceMatcher(None, old[start:len(old) - end], new[start:len(new) - end], autojunk=False)
    return [(a + start, b + start, c + start, d + start)
            for tag, a, b, c, d in matcher.get_opcodes() if tag != "equal"]


# --------------------------------------------------------------------------- a later commit on the PR's version
def merged(head: bytes, before: bytes, after: bytes, folder: str) -> Optional[bytes]:
    """`head` with the change from `before` to `after` in it, or None when they conflict. `folder` holds the three
    versions for git and is left empty."""
    names = [os.path.join(folder, side) for side in ("head", "before", "after")]
    try:
        for name, blob in zip(names, (head, before, after)):
            with open(name, "wb") as f:
                f.write(blob)
        done = subprocess.run(["git", "merge-file", "-p", "-q", *names], capture_output=True)
    finally:
        for name in names:
            if os.path.exists(name):
                os.remove(name)
    if done.returncode < 0 or done.returncode >= 128:
        raise RuntimeError(f"git merge-file failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout if done.returncode == 0 else None


# --------------------------------------------------------------------------- how big an edit is, and where
@dataclass
class Size:
    """The lines an edit adds, by where they are, and removes, by where they are and whether the PR had added them."""
    added: Counter = field(default_factory=Counter)             # place -> lines
    removed: Counter = field(default_factory=Counter)           # (place, the PR's own line) -> lines
    methods: Set[str] = field(default_factory=set)              # the methods it changes, by signature

    def totals(self) -> Tuple[int, int, int]:
        """(lines added, the PR's own lines removed, older lines removed): what decides how the PR's size changes."""
        own = sum(n for (_, mine), n in self.removed.items() if mine)
        return sum(self.added.values()), own, sum(self.removed.values()) - own


def _place(number: int, line: str, methods, others: Set[str]) -> Tuple[str, Optional[str]]:
    """Where line `number` (from 1) is, and the innermost method around it that the other version has too."""
    around = [m for m in methods if not m.is_file_scope and m.span.start_line <= number <= m.span.end_line
              and m.signature in others]
    if around:
        return STATEMENT, min(around, key=lambda m: m.span.end_byte - m.span.start_byte).signature
    return (IMPORT if line.lstrip().startswith("import ") else MEMBER), None


def size_of(old: Sequence[str], new: Sequence[str], old_methods, new_methods, own_lines: Set[int]) -> Size:
    """The size of the edit from `old` to `new`. `own_lines` are the lines of `old` that the PR added, from 1."""
    size = Size()
    old_names = {m.signature for m in old_methods if not m.is_file_scope}
    new_names = {m.signature for m in new_methods if not m.is_file_scope}
    for a, b, c, d in blocks(old, new):
        for i in range(a, b):
            if old[i].strip():
                place, method = _place(i + 1, old[i], old_methods, new_names)
                size.removed[(place, i + 1 in own_lines)] += 1
                size.methods |= {method} if method else set()
        for j in range(c, d):
            if new[j].strip():
                place, method = _place(j + 1, new[j], new_methods, old_names)
                size.added[place] += 1
                size.methods |= {method} if method else set()
    return size


# --------------------------------------------------------------------------- random edits
@dataclass(frozen=True)
class Unit:
    """Whole lines of a file that can be taken out, or copied elsewhere, and leave a file that still parses."""
    first: int                  # from 1
    last: int                   # included
    place: str
    lines: int                  # without the blank ones
    method: Optional[str]       # the innermost method around it, by signature
    name: Optional[str] = None  # a method's own name: a copy of it gets another one


def _walk(node) -> Iterable:
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def units_of(parsed, lines: Sequence[str]) -> List[Unit]:
    """The statements, imports, fields and methods of a parsed file that fill their lines alone."""
    source = parsed.source
    methods = [m for m in parsed.methods() if not m.is_file_scope]
    found = []
    for parent in _walk(parsed.root):
        if parent.type not in BLOCKS and parent.type not in BODIES and parent.type != "program":
            continue
        for node in parent.children:
            if not node.is_named or node.has_error or node.type in LEFT_ALONE:
                continue
            if parent.type == "program" and node.type != "import_declaration":
                continue
            before = source[source.rfind(b"\n", 0, node.start_byte) + 1:node.start_byte]
            stop = source.find(b"\n", node.end_byte)
            after = source[node.end_byte:stop if stop >= 0 else len(source)].strip()
            if before.strip() or (after and not after.startswith(b"//")):
                continue
            first, last = node.start_point[0] + 1, node.end_point[0] + 1
            if last > first and node.end_point[1] == 0:         # a line comment may end at the next line's start
                last -= 1
            around = [m for m in methods if m.span.start_byte <= parent.start_byte
                      and parent.end_byte <= m.span.end_byte]
            method = min(around, key=lambda m: m.span.end_byte - m.span.start_byte).signature if around else None
            if (parent.type in BLOCKS) != (method is not None):
                continue                                        # an initializer's statements, a local class's members
            name = None
            if node.type == "method_declaration":
                spelled = node.child_by_field_name("name")
                name = source[spelled.start_byte:spelled.end_byte].decode("utf-8", "replace")
            found.append(Unit(first, last, STATEMENT if method else IMPORT if parent.type == "program" else MEMBER,
                              sum(1 for line in lines[first - 1:last] if line.strip()), method, name))
    return [u for u in found if u.lines]


def _overlap(u: Unit, taken: Iterable[Unit]) -> bool:
    return any(u.first <= t.last and t.first <= u.last for t in taken)


def _fill(units: Sequence[Unit], wanted: int, rng: random.Random, taken: Sequence[Unit] = ()) -> List[Unit]:
    """Random units that have `wanted` lines together, or as many as fit, and overlap neither each other nor `taken`."""
    chosen: List[Unit] = []
    for unit in rng.sample(list(units), len(units)):
        if wanted <= 0:
            break
        if unit.lines <= wanted and not _overlap(unit, [*taken, *chosen]):
            chosen.append(unit)
            wanted -= unit.lines
    return chosen


def _copy(unit: Unit, lines: Sequence[str], at: Unit, number: int) -> List[str]:
    """A unit's lines, indented as the unit at the new place. A method's copy gets a new name."""
    text = list(lines[unit.first - 1:unit.last])
    if unit.name:
        for i, line in enumerate(text):
            renamed = re.sub(rf"\b{re.escape(unit.name)}(\s*\()", rf"{unit.name}Copy{number}\1", line, count=1)
            if renamed != line:
                text[i] = renamed
                break

    def indent(line):
        return line[:len(line) - len(line.lstrip())]
    old, new = indent(text[0]), indent(lines[at.first - 1])
    return [new + line[len(old):] if line.startswith(old) else line for line in text]


def _draw(lines: Sequence[str], units: Sequence[Unit], size: Size, own_lines: Set[int],
          rng: random.Random) -> List[str]:
    """One random edit that aims at the given size."""
    def mine(unit):
        """Whether the PR added all of a unit's lines (True), none (False), or some (None)."""
        flags = {n in own_lines for n in range(unit.first, unit.last + 1) if lines[n - 1].strip()}
        return flags.pop() if len(flags) == 1 else None

    removed: List[Unit] = []
    for (place, own), wanted in sorted(size.removed.items()):
        alike = [u for u in units if mine(u) is own]
        there = [u for u in alike if u.place == place]
        near = [u for u in there if place != STATEMENT or u.method in size.methods]
        for pool in (near, there, alike):               # the same methods first, then the file, then any other place
            got = _fill(pool, wanted, rng, removed)
            removed += got
            wanted -= sum(u.lines for u in got)

    after: Dict[int, List[str]] = {}
    count = 0
    for place, wanted in sorted(size.added.items()):
        kept = [u for u in units if u.place == place and not _overlap(u, removed)]
        near = [u for u in kept if place != STATEMENT or u.method in size.methods]
        spots = [u for u in removed if u.place == place]        # where something was taken out, first
        rng.shuffle(spots)
        donors = [u for u in units if u.place == place]
        for _ in range(ATTEMPTS):
            got = _fill(donors, wanted, rng)
            for unit in got:
                spot = spots.pop() if spots else rng.choice(near or kept) if near or kept else None
                if spot is None:
                    break
                count += 1
                after.setdefault(spot.last, []).extend(_copy(unit, lines, spot, count))
            wanted -= sum(u.lines for u in got)
            if wanted <= 0 or not got:
                break

    gone = {n for u in removed for n in range(u.first, u.last + 1)}
    out: List[str] = []
    for number, line in enumerate(lines, 1):
        if number not in gone:
            out.append(line)
        out.extend(after.get(number, ()))
    return out


def close(wanted: Tuple[int, int, int], got: Tuple[int, int, int]) -> bool:
    """Whether every line count is within a line or 10% of the wanted one."""
    return all(abs(a - b) <= max(1, SLACK * a) for a, b in zip(wanted, got))


def random_edit(head: bytes, parsed, size: Size, own_lines: Set[int], methods_of, seed: str,
                avoid: Iterable[bytes] = ()) -> Optional[Tuple[bytes, Size]]:
    """
    The file after a random edit of the given size, and the edit's own size, or None when the file has no room for one.
    The draw depends on `seed` only. `methods_of` gives a version's methods, and None for one that does not parse.
    """
    lines = to_lines(head)
    units = units_of(parsed, lines)
    rng = random.Random(seed)
    known = {head, *avoid}
    for _ in range(ATTEMPTS):
        new_lines = _draw(lines, units, size, own_lines, rng)
        new = to_blob(new_lines, head)
        if new in known:
            continue
        methods = methods_of(new)
        if methods is None:
            continue
        got = size_of(lines, new_lines, parsed.methods(), methods, own_lines)
        if close(size.totals(), got.totals()):
            return new, got
    return None


# --------------------------------------------------------------------------- the PR's own change taken back
def undone(base: bytes, head: bytes, edited: bytes) -> bytes:
    """The head with the base's lines put back in every stretch of the PR's change that the edit touches."""
    old, new, other = to_lines(base), to_lines(head), to_lines(edited)
    touched = [(a, max(b, a + 1)) if b > a else (a - 1, a + 1) for a, b, _, _ in blocks(new, other)]
    out: List[str] = []
    at = 0
    for a, b, c, d in blocks(old, new):
        out += new[at:c]
        hit = any(first < max(d, c + 1) and c < last for first, last in touched)
        out += old[a:b] if hit else new[c:d]
        at = d
    return to_blob(out + new[at:], head)
