"""
The code view of a PR: each changed file's diff as the code embedding reads it, token by token.

The seniors' file encoder embeds clean_code_patch(diff), cut at 128 CodeBERT tokens, where diff is the
file's own PR diff from base to head (PR_Risk_Main, graph_building/pr_diff.py). This module maps every
token of that window back to a line and columns of the PR's final (head) file, and applies edits to the
head file, so that a code-edit method can change a token and the adapter can re-embed the new diff.

The same reading covers the PR's own text, which the seniors' PR encoder embeds as the cleaned title
followed by the description (node_encoders_with_embedding.get_pr_text_embedding), cut at 128 tokens.

It needs no PyTorch. The seniors' cleaning and the CodeBERT tokenizer are passed in, so the tests run
without PR_Risk_Main, and window_lines checks its reading against the real cleaning every time.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

ADDED, CONTEXT, REMOVED = "added", "context", "removed"
TITLE, DESCRIPTION = "title", "description"
# What the seniors' title cleaning puts in place of an issue key (clean_pr_title). The author never wrote
# it, so its characters are not edited.
PLACEHOLDER = re.compile(r"<ISSUE_ID>")
# Decision D6: a method may change the code the PR adds and the unchanged code around it, which are both
# in the final file. Removed code is gone from the final file.
EDITABLE = (ADDED, CONTEXT)
MAX_LENGTH = 128                       # CodeBERT tokens the seniors' encoder reads, <s> and </s> included
HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
# The lines the seniors' clean_code_patch drops (graph_building/text_embedding/clean_text.py). A removed
# line "-- x" reads "--- x" in the diff and an added "++ x" reads "+++ x", so the cleaning drops those
# code lines as well. window_lines checks against the real function, so a change there fails loudly.
DROPPED = ("diff --git ", "index ", "--- ", "+++ ", "@@", "new file mode", "deleted file mode",
           "similarity index", "rename from", "rename to", "Binary files", "GIT binary patch", "literal ",
           "delta ", "\\ No newline at end of file")


@dataclass(frozen=True)
class Line:
    """One line of the embedded text, and where it came from."""

    kind: str                      # added, context or removed
    head_line: int | None       # 1-based line in the head file, for added and context lines
    base_line: int | None       # 1-based line in the base file, for removed and context lines
    text: str                      # the code as the cleaning leaves it: marker gone, trailing spaces gone


@dataclass(frozen=True)
class Token:
    """One CodeBERT token of the window, and where it sits."""

    position: int                  # its place in the model's input (0 is <s>)
    piece: str                     # the subword as the tokenizer names it ("Ġ" marks a leading space)
    text: str                      # the characters it covers in the embedded text
    kind: str | None            # its line's kind, or None for a token that spans a line break
    head_line: int | None       # 1-based line in the head file (added and context lines)
    base_line: int | None       # 1-based line in the base file (removed and context lines)
    start: int | None           # 0-based columns of text in that line, end exclusive
    end: int | None
    editable: bool                 # on one added or context line, and not only white space

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass(frozen=True)
class TextToken:
    """One CodeBERT token of the PR text's window, and where it sits."""

    position: int                  # its place in the model's input (0 is <s>)
    piece: str                     # the subword as the tokenizer names it
    text: str                      # the characters it covers
    field: str | None           # title or description, or None for a token across the gap between them
    start: int | None           # 0-based characters in that field, end exclusive
    end: int | None
    editable: bool                 # in one field, and not only white space

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def window_lines(diff: str, clean: Callable[[str], str]) -> list[Line]:
    """
    The lines of clean(diff), the text the file encoder embeds, each with its kind and line numbers. Walks
    the diff the way the seniors' cleaning does and checks the result against clean(diff), so that a change
    to their cleaning fails here instead of mapping tokens to the wrong lines.
    """
    lines: list[Line] = []
    base = head = 0
    for raw in diff.splitlines():
        hunk = HUNK.match(raw)
        if hunk:
            base, head = int(hunk.group(1)), int(hunk.group(2))
            continue
        marker = raw[:1]
        if marker == "+":
            line: Line | None = Line(ADDED, head, None, raw[1:].rstrip())
            head += 1
        elif marker == "-":
            line = Line(REMOVED, None, base, raw[1:].rstrip())
            base += 1
        elif marker == " ":
            line = Line(CONTEXT, head, base, raw[1:].rstrip())
            head += 1
            base += 1
        else:
            line = None                # "\ No newline at end of file"
        if line is not None and not raw.startswith(DROPPED):
            lines.append(line)
    while lines and lines[0].text == "":
        lines.pop(0)
    while lines and lines[-1].text == "":
        lines.pop()
    if "\n".join(line.text for line in lines) != clean(diff):
        raise ValueError("the code view reads this diff differently from the seniors' clean_code_patch")
    return lines


def encode(tokenizer, text: str, max_length: int) -> tuple[list[str], list[tuple[int, int]], list[int]]:
    """
    The subwords, character offsets and special-token flags of text, tokenized as the seniors' encoder
    tokenizes it (cut at max_length). Special tokens are told by the flags, not by empty offsets, because
    CodeBERT's tokenizer also gives empty offsets to the tokens that hold one space of indentation.
    """
    encoded = tokenizer(text, truncation=True, max_length=max_length, return_offsets_mapping=True,
                        return_special_tokens_mask=True)
    pieces = tokenizer.convert_ids_to_tokens(encoded["input_ids"])
    return pieces, [tuple(o) for o in encoded["offset_mapping"]], list(encoded["special_tokens_mask"])


def window_tokens(lines: Sequence[Line], tokenizer, max_length: int = MAX_LENGTH) -> tuple[list[Token], bool]:
    """
    The CodeBERT tokens of the embedded text that fit in the encoder's window, and whether the text was
    cut short. The tokenizer is called as the seniors' encoder calls it (truncation at max_length).
    """
    text = "\n".join(line.text for line in lines)
    starts, offset = [], 0
    for line in lines:
        starts.append(offset)
        offset += len(line.text) + 1
    pieces, offsets, special = encode(tokenizer, text, max_length)
    tokens: list[Token] = []
    covered = 0
    for position, (piece, (a, b), is_special) in enumerate(zip(pieces, offsets, special, strict=True)):
        if is_special:
            continue                   # <s> and </s>
        covered = max(covered, b)
        if a == b:
            # A space of indentation is a token of its own whose offsets the tokenizer trims to nothing.
            tokens.append(Token(position, piece, "", None, None, None, None, None, False))
            continue
        first = bisect.bisect_right(starts, a) - 1
        last = bisect.bisect_right(starts, b - 1) - 1
        span = text[a:b]
        if first != last:
            tokens.append(Token(position, piece, span, None, None, None, None, None, False))
            continue
        line = lines[first]
        start, end = a - starts[first], b - starts[first]
        tokens.append(Token(position, piece, span, line.kind, line.head_line, line.base_line, start, end,
                            line.kind in EDITABLE and bool(span.strip())))
    return tokens, covered < len(text)


def breaks_line(text: str) -> bool:
    """Whether text holds a line break as str.splitlines counts them (the diff's own line rule)."""
    return len(f"x{text}x".splitlines()) > 1


def replace_spans(content: str, edits: Sequence[dict], where: str) -> str:
    """content with each edit's start to end replaced by its text. Edits must not overlap or add line breaks."""
    spans = sorted((int(e["start"]), int(e["end"]), str(e["text"])) for e in edits)
    for (_, end_a, _), (start_b, _, _) in zip(spans, spans[1:], strict=False):
        if start_b < end_a:
            raise ValueError(f"two edits overlap in {where}")
    for start, end, text in reversed(spans):
        if not 0 <= start <= end <= len(content):
            raise ValueError(f"characters {start} to {end} are outside {where} ({len(content)} characters)")
        if breaks_line(text):
            raise ValueError("an edit may not add a line break")
        content = content[:start] + text + content[end:]
    return content


def apply_edits(head_text: str, edits: Sequence[dict]) -> str:
    """
    The head file with the edits made. An edit {"line": L, "start": a, "end": b, "text": t} replaces
    columns a to b (0-based, end exclusive) of 1-based line L. Edits on one line must not overlap, and no
    edit may add or remove a line break, so line numbers stay those of the head file.
    """
    lines = head_text.splitlines(keepends=True)
    by_line: dict[int, list[dict]] = {}
    for edit in edits:
        by_line.setdefault(int(edit["line"]), []).append(edit)
    for number, line_edits in by_line.items():
        if not 1 <= number <= len(lines):
            raise ValueError(f"line {number} is outside the file, which has {len(lines)} lines")
        raw = lines[number - 1]
        content = (raw.splitlines() or [""])[0]
        lines[number - 1] = replace_spans(content, line_edits, f"line {number}") + raw[len(content):]
    return "".join(lines)


def pr_text(clean_title: str, description: str) -> str:
    """The text the seniors' PR encoder embeds: the cleaned title, then the description when there is one."""
    return f"{clean_title} {description}" if description else clean_title


def text_tokens(clean_title: str, description: str, tokenizer,
                max_length: int = MAX_LENGTH) -> tuple[list[TextToken], bool]:
    """The CodeBERT tokens of the PR text that fit in the encoder's window, and whether the text was cut."""
    text = pr_text(clean_title, description)
    opens = len(clean_title) + 1                      # where the description starts in the text
    issue_ids = list(PLACEHOLDER.finditer(clean_title))
    pieces, offsets, special = encode(tokenizer, text, max_length)
    tokens: list[TextToken] = []
    covered = 0
    for position, (piece, (a, b), is_special) in enumerate(zip(pieces, offsets, special, strict=True)):
        if is_special:
            continue
        covered = max(covered, b)
        if a == b:
            tokens.append(TextToken(position, piece, "", None, None, None, False))
            continue
        span = text[a:b]
        if b <= len(clean_title):
            field, offset = TITLE, 0
        elif description and a >= opens:
            field, offset = DESCRIPTION, opens
        else:
            tokens.append(TextToken(position, piece, span, None, None, None, False))
            continue
        start, end = a - offset, b - offset
        placeholder = field == TITLE and any(m.start() < end and start < m.end() for m in issue_ids)
        tokens.append(TextToken(position, piece, span, field, start, end, bool(span.strip()) and not placeholder))
    return tokens, covered < len(text.rstrip())


def apply_text_edits(clean_title: str, description: str, edits: Sequence[dict]) -> tuple[str, str]:
    """The title and description with the edits made, each edit naming its field and characters in it."""
    fields = {TITLE: clean_title, DESCRIPTION: description}
    by_field: dict[str, list[dict]] = {}
    for edit in edits:
        if edit.get("field") not in fields:
            raise ValueError(f"an edit of the PR text names its field, {TITLE} or {DESCRIPTION}, "
                             f"not {edit.get('field')!r}")
        by_field.setdefault(edit["field"], []).append(edit)
    for field, field_edits in by_field.items():
        fields[field] = replace_spans(fields[field], field_edits, f"the {field}")
    return fields[TITLE], fields[DESCRIPTION]
