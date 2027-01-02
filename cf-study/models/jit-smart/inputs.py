"""What JIT-Smart reads of a commit: its changed lines, in one of two input modes. Standard library only.

    paper         the authors' input. A clean commit's lines come from the dataset's unordered sets, and a
                  bug-inducing commit's from the label file, in its order (defective lines first) and with repeats. The
                  form of the input therefore depends on the label, in the test split too.
    label-blind   every commit is built the same way, from the sets: sorted, one line per distinct
                  alphanumeric content, without lines that are empty after the authors' cleaning.

README.md, "The two input modes", says why there are two.
"""
import json
import random
import re

MODES = ("paper", "label-blind")
METRICS = ["la", "ld", "nf", "ns", "nd", "entropy", "ndev", "lt", "nuc", "age", "exp", "rexp", "sexp", "fix"]
MARK = {"added": "[ADD]", "removed": "[DEL]"}
UNKNOWN = "<unk>"           # how the views name [ADD] and [DEL], which only this model's tokenizer knows
PLACEHOLDER = re.compile("<STR>|<NUM>")
MAX_LINES, MAX_LINE_TOKENS, MAX_MESSAGE_TOKENS, MAX_TOKENS = 256, 64, 64, 512


def read_commits(path, split=None, keys=None):
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if (split is None or row["split"] == split) and (keys is None or row["key"] in keys):
                yield row


def fold(line):
    """The authors' remove_punctuation, with which they match a label's line to the commit's lines."""
    return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fa5]", "", line)


def clean(line):
    """The authors' preprocess_code_line: what the model sees of a line."""
    for mark in "(){}[].:;,":
        line = line.replace(mark, " ")
    line = line.replace(" _ ", "_")
    for pattern in ("``.*``", "'.*'", '".*"'):
        line = re.sub(pattern, "<STR>", line)
    return " ".join(re.sub(r"\d+", "<NUM>", line).split())


def source_lines(commit, mode):
    """The commit's {"added": [...], "removed": [...]} as handed to the authors' code."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    source = {}
    for kind in ("added", "removed"):
        lines = list(commit[kind])
        # The authors iterate over a set, whose order changes with every process. A shuffle seeded by the
        # commit is as arbitrary, but the same everywhere.
        random.Random(commit["commit"] + kind).shuffle(lines)
        if mode == "label-blind":
            lines = sorted({fold(line): line for line in sorted(lines) if clean(line)}.values())
        source[kind] = lines
    return source


def label_rows(commit, mode):
    """The rows of the authors' label table for this commit. Empty for a clean commit."""
    if mode == "paper" or not commit["lines"]:
        return commit["lines"]
    buggy = {(row["kind"], fold(row["text"])) for row in commit["lines"] if row["label"]}
    source = source_lines(commit, mode)
    rows = [{"kind": kind, "file": "", "text": line, "label": int((kind, fold(line)) in buggy)}
            for kind in ("added", "removed") for line in source[kind]]
    return [{**row, "idx": i} for i, row in enumerate(rows)]


def model_lines(commit, mode):
    """The cleaned lines the model reads, in order: [{"kind", "text"}]. Mirrors convert_examples_to_features."""
    source, rows = source_lines(commit, mode), label_rows(commit, mode)
    if rows:
        by_fold = {kind: {fold(line): line for line in source[kind]} for kind in source}
        source = {kind: [by_fold[kind][fold(r["text"])] for r in rows
                         if r["kind"] == kind and fold(r["text"]) in by_fold[kind]] for kind in source}
    lines = [{"kind": kind, "text": clean(line)} for kind in ("added", "removed") for line in source[kind]]
    return [line for line in lines if line["text"]]


def token_spans(text, pieces, decoder):
    """The tokens of a text with the characters each covers, without the space before a word.

    decoder is the tokenizer's byte_decoder. Not editable: spaces, [ADD] and [DEL], characters split over several
    tokens, and with them the rest of the text, whose places are then unknown.
    """
    tokens, at = [], 0
    for piece in pieces:
        covered = None
        if piece not in MARK.values() and all(c in decoder for c in piece):
            covered = bytes(decoder[c] for c in piece).decode("utf-8", "replace")
        if at is None or covered is None or text[at:at + len(covered)] != covered:
            at = None
            tokens.append({"piece": UNKNOWN if piece in MARK.values() else piece, "text": "", "start": None,
                           "end": None, "editable": False})
            continue
        word, end = covered.lstrip(" "), at + len(covered)
        tokens.append({"piece": piece, "text": word, "start": end - len(word), "end": end,
                       "editable": bool(word.strip())})
        at = end
    return tokens


def code_spans(text, pieces, decoder):
    """token_spans of a cleaned line. <STR> and <NUM> stand for code that the model never sees: not editable."""
    hidden = [found.span() for found in PLACEHOLDER.finditer(text)]
    return [{**t, "editable": t["editable"] and not any(t["start"] < end and start < t["end"] for start, end in hidden)}
            for t in token_spans(text, pieces, decoder)]


def edited_line(text, edits):
    """A cleaned line after edits, cleaned again: the model never sees a bracket or a number, edited or not."""
    return clean(replace_spans(text, edits))


def replace_spans(text, edits):
    """text after non-overlapping replacements {"start", "end", "text"}."""
    limit = len(text)
    for edit in sorted(edits, key=lambda e: e["start"], reverse=True):
        start, end = int(edit["start"]), int(edit["end"])
        if not 0 <= start < end <= limit:
            raise ValueError(f"the span {start}:{end} is outside the text or overlaps another edit")
        if "\n" in edit["text"] or "\r" in edit["text"]:
            raise ValueError("an edit may not add a line break")
        text, limit = text[:start] + edit["text"] + text[end:], start
    return text
