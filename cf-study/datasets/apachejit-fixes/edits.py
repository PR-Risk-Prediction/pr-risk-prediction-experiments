"""Edits to one Java file, as text. The rules are those of the model study's fix replay.

    merged          another commit's change to the file, put on by git's three-way merge, as `git cherry-pick` does
    random_edit     as many lines put in and taken out as the edit it is compared with, at random places: whole
                    statements and members are taken out, and copies of others are put in
    undone          the commit's own change taken back wherever an edit touches it
    hunks, patched  an edit as the stretches of lines it replaces, and the file with them replaced

Lines are counted without the blank ones.
"""
import difflib
import random
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field

from java import IMPORT, MEMBER, STATEMENT

ATTEMPTS = 40                   # draws before a random edit of the right size is given up
SLACK = 0.1                     # how far its line counts may be off, or one line


# --------------------------------------------------------------------------- lines
def to_lines(text):
    lines = text.split("\n")
    return lines[:-1] if lines[-1] == "" else lines


def to_text(lines, like):
    """The lines as a file, with a last newline if `like` ends in one."""
    return "\n".join(lines) + ("\n" if lines and (like.endswith("\n") or not like) else "")


def blocks(old, new):
    """The stretches that differ, as (old from, old to, new from, new to), from 0 and without the end. The common
    start and end are cut off first: files are long and edits are small."""
    short, start, end = min(len(old), len(new)), 0, 0
    while start < short and old[start] == new[start]:
        start += 1
    while end < short - start and old[-1 - end] == new[-1 - end]:
        end += 1
    matcher = difflib.SequenceMatcher(None, old[start:len(old) - end], new[start:len(new) - end], autojunk=False)
    return [(a + start, b + start, c + start, d + start)
            for tag, a, b, c, d in matcher.get_opcodes() if tag != "equal"]


def hunks(old, new):
    """An edit as [[from line, to line, the lines that stand there now]], counted from 0 and without the end."""
    old, new = old.split("\n"), new.split("\n")
    return [[a, b, new[c:d]] for a, b, c, d in blocks(old, new)]


def patched(text, changes):
    lines = text.split("\n")
    for start, end, now in reversed(changes):
        lines[start:end] = now
    return "\n".join(lines)


# --------------------------------------------------------------------------- another commit's change
def merged(head, before, after, folder):
    """`head` with the change from `before` to `after` in it, or None when they conflict. git works in `folder`."""
    names = [folder / side for side in ("head", "before", "after")]
    for name, text in zip(names, (head, before, after), strict=True):
        name.write_bytes(text.encode("utf-8"))
    done = subprocess.run(["git", "merge-file", "-p", "-q", *map(str, names)], capture_output=True)
    if done.returncode < 0 or done.returncode >= 128:
        raise RuntimeError(f"git merge-file failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout.decode("utf-8") if done.returncode == 0 else None


def undone(base, head, edited):
    """The head with the base's lines put back in every stretch of the commit's change that the edit touches."""
    old, new, other = to_lines(base), to_lines(head), to_lines(edited)
    touched = [(a, max(b, a + 1)) if b > a else (a - 1, a + 1) for a, b, _, _ in blocks(new, other)]
    out, at = [], 0
    for a, b, c, d in blocks(old, new):
        out += new[at:c]
        hit = any(first < max(d, c + 1) and c < last for first, last in touched)
        out += old[a:b] if hit else new[c:d]
        at = d
    return to_text(out + new[at:], head)


# --------------------------------------------------------------------------- how big an edit is, and where
@dataclass
class Size:
    """The lines an edit puts in, by where they are, and takes out, by where they are and whether the commit had added
    them."""

    added: Counter = field(default_factory=Counter)             # place -> lines
    removed: Counter = field(default_factory=Counter)           # (place, the commit's own line) -> lines
    methods: set = field(default_factory=set)                   # the methods it changes, by signature

    def totals(self):
        """(lines put in, the commit's own lines taken out, older lines taken out)"""
        own = sum(n for (_, mine), n in self.removed.items() if mine)
        return sum(self.added.values()), own, sum(self.removed.values()) - own


def place_of(number, line, methods, others):
    """Where line `number` (from 1) is, and the innermost method around it that the other version has too."""
    around = [m for m in methods if m.first <= number <= m.last and m.signature in others]
    if around:
        return STATEMENT, min(around, key=lambda m: m.end - m.start).signature
    return (IMPORT if line.lstrip().startswith("import ") else MEMBER), None


def size_of(old, new, old_methods, new_methods, own_lines):
    """The size of the edit from `old` to `new`. `own_lines` are the lines of `old` that the commit added, from 1."""
    size = Size()
    old_names, new_names = ({m.signature for m in methods} for methods in (old_methods, new_methods))
    for a, b, c, d in blocks(old, new):
        for i in range(a, b):
            if old[i].strip():
                place, method = place_of(i + 1, old[i], old_methods, new_names)
                size.removed[place, i + 1 in own_lines] += 1
                size.methods |= {method} if method else set()
        for j in range(c, d):
            if new[j].strip():
                place, method = place_of(j + 1, new[j], new_methods, old_names)
                size.added[place] += 1
                size.methods |= {method} if method else set()
    return size


# --------------------------------------------------------------------------- random edits
def overlaps(unit, taken):
    return any(unit.first <= t.last and t.first <= unit.last for t in taken)


def fill(units, wanted, rng, taken=()):
    """Random units that have `wanted` lines together, or as many as fit, and overlap neither each other nor `taken`."""
    chosen = []
    for unit in rng.sample(units, len(units)):
        if wanted <= 0:
            break
        if unit.lines <= wanted and not overlaps(unit, [*taken, *chosen]):
            chosen.append(unit)
            wanted -= unit.lines
    return chosen


def copied(unit, lines, at, number):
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


def drawn(lines, units, size, own_lines, rng):
    """One random edit that aims at the given size."""
    def mine(unit):
        """Whether the commit added all of a unit's lines (True), none (False), or some (None)."""
        flags = {n in own_lines for n in range(unit.first, unit.last + 1) if lines[n - 1].strip()}
        return flags.pop() if len(flags) == 1 else None

    removed = []
    for (place, own), wanted in sorted(size.removed.items()):
        alike = [u for u in units if mine(u) is own]
        there = [u for u in alike if u.place == place]
        near = [u for u in there if place != STATEMENT or u.method in size.methods]
        for pool in (near, there, alike):               # the same methods first, then the file, then any other place
            got = fill(pool, wanted, rng, removed)
            removed += got
            wanted -= sum(u.lines for u in got)

    after, count = {}, 0
    for place, wanted in sorted(size.added.items()):
        kept = [u for u in units if u.place == place and not overlaps(u, removed)]
        near = [u for u in kept if place != STATEMENT or u.method in size.methods]
        spots = [u for u in removed if u.place == place]        # where something was taken out, first
        rng.shuffle(spots)
        donors = [u for u in units if u.place == place]
        for _ in range(ATTEMPTS):
            got = fill(donors, wanted, rng)
            for unit in got:
                spot = spots.pop() if spots else rng.choice(near or kept) if near or kept else None
                if spot is None:
                    break
                count += 1
                after.setdefault(spot.last, []).extend(copied(unit, lines, spot, count))
            wanted -= sum(u.lines for u in got)
            if wanted <= 0 or not got:
                break

    gone = {n for u in removed for n in range(u.first, u.last + 1)}
    out = []
    for number, line in enumerate(lines, 1):
        if number not in gone:
            out.append(line)
        out.extend(after.get(number, ()))
    return out


def close(wanted, got):
    """Whether every line count is within a line or 10% of the wanted one."""
    return all(abs(a - b) <= max(1, SLACK * a) for a, b in zip(wanted, got, strict=True))


def random_edit(head, parsed, size, own_lines, read, seed, avoid=()):
    """(the file after a random edit of the given size, the edit's own size), or None when the file has no room for one.

    The draw depends on `seed` only. read() gives a version's parse, or None for one that parses worse than the head.
    """
    lines, rng, known = to_lines(head), random.Random(seed), {head, *avoid}
    units = parsed.units()
    for _ in range(ATTEMPTS):
        now = drawn(lines, units, size, own_lines, rng)
        text = to_text(now, head)
        version = None if text in known else read(text)
        if version is not None:
            got = size_of(lines, now, parsed.methods, version.methods, own_lines)
            if close(size.totals(), got.totals()):
                return text, got
    return None
