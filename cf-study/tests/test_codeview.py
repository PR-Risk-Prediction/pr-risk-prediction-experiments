"""
The code view's reading of a diff (models/pr-hetero-gnn/codeview.py). It needs no PyTorch: the tokenizer
is a small stand-in with the CodeBERT tokenizer's calling convention. The cleaning and the diff are the
seniors' clean_code_patch and PR_Risk_Main's pr_diff when local.toml names a PR_Risk_Main checkout. The
cleaning is read from its source, because its module imports PyTorch. Without a checkout those tests skip.
"""

import ast
import importlib.util
import re
import sys

import pytest

from cfstudy.config import STUDY, load_local

ADAPTER = STUDY / "models" / "pr-hetero-gnn"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module                 # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


codeview = load_module("codeview", ADAPTER / "codeview.py")
MAIN = load_local().path("pr_risk_main")
BUILD = MAIN / "HeterogeneousGraphBuilding" / "graph_building" if MAIN else None
needs_main = pytest.mark.skipif(not (BUILD and (BUILD / "pr_diff.py").is_file()),
                                reason="needs a PR_Risk_Main checkout with pr_diff.py (local.toml [paths])")


def seniors_cleaning():
    """clean_code_patch from its source, without the module's other imports."""
    source = (BUILD / "text_embedding" / "clean_text.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    [function] = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "clean_code_patch"]
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "clean_text.py", "exec"), namespace)
    return namespace["clean_code_patch"]


class WordTokenizer:
    """
    Words, single symbols and runs of white space. A space before a word joins its piece ("Ġ"), and the
    offsets leave that space out, as CodeBERT's tokenizer does.
    """

    # A space followed by another space is a token of its own, as in CodeBERT's indentation.
    PATTERN = re.compile(r" ?[A-Za-z_0-9]+| ?[^\sA-Za-z_0-9]| (?= )|\s+")

    def __init__(self):
        self.vocab = ["<s>", "</s>"]

    def __call__(self, text, truncation=False, max_length=None, return_offsets_mapping=False,
                 return_special_tokens_mask=False):
        ids, offsets = [0], [(0, 0)]
        for match in self.PATTERN.finditer(text):
            a, b = match.span()
            piece = match.group()
            if piece.startswith(" ") and not piece.isspace():
                a += 1
            if piece == " ":
                a = b                      # CodeBERT trims a lone space's offsets to nothing
            ids.append(len(self.vocab))
            self.vocab.append(piece.replace(" ", "Ġ").replace("\n", "Ċ"))
            offsets.append((a, b))
        ids.append(1)
        offsets.append((0, 0))
        if truncation and max_length and len(ids) > max_length:
            ids, offsets = ids[:max_length - 1] + [1], offsets[:max_length - 1] + [(0, 0)]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        if return_special_tokens_mask:
            out["special_tokens_mask"] = [1 if i in (0, 1) else 0 for i in ids]
        return out

    def convert_ids_to_tokens(self, ids):
        return [self.vocab[i] for i in ids]


BASE = "class A {\n  int len = s.length();\n-- note\n  if (len > n)\n    return copy(s, n);\n}\n"
HEAD = "class A {\n  int len = s.length();\n  if (len >= n)\n    log(len);\n    return copy(s, n);\n}\n"


@needs_main
def test_lines_follow_the_diff_and_its_cleaning():
    pr_diff = load_module("pr_diff", BUILD / "pr_diff.py")
    diff = pr_diff.file_diff(BASE, HEAD)
    lines = codeview.window_lines(diff, seniors_cleaning())
    kinds = [(line.kind, line.head_line, line.base_line, line.text) for line in lines]
    assert ("context", 2, 2, "  int len = s.length();") in kinds
    assert ("removed", None, 4, "  if (len > n)") in kinds
    assert ("added", 3, None, "  if (len >= n)") in kinds
    assert ("added", 4, None, "    log(len);") in kinds
    assert ("context", 5, 5, "    return copy(s, n);") in kinds
    # The removed line "-- note" reads "--- note" in the diff, and the seniors' cleaning drops it.
    assert not any("note" in line.text for line in lines)


@needs_main
def test_a_changed_cleaning_is_caught():
    pr_diff = load_module("pr_diff", BUILD / "pr_diff.py")
    with pytest.raises(ValueError, match="clean_code_patch"):
        codeview.window_lines(pr_diff.file_diff(BASE, HEAD), lambda diff: diff)


def lines_of(*rows):
    return [codeview.Line(kind, head, base, text) for kind, head, base, text in rows]


def test_tokens_land_on_head_lines_and_columns():
    lines = lines_of(("context", 2, 2, "  int len = s.length();"), ("removed", None, 4, "  if (len > n)"),
                     ("added", 3, None, "  if (len >= n)"))
    tokens, cut = codeview.window_tokens(lines, WordTokenizer())
    assert not cut
    head = {2: "  int len = s.length();", 3: "  if (len >= n)"}
    for token in tokens:
        if token.editable:
            assert head[token.head_line][token.start:token.end] == token.text
    assert [t.text for t in tokens if t.kind == "removed" and t.editable] == []
    assert any(t.text == ">=" or t.text == ">" for t in tokens if t.kind == "added")
    assert all(not t.editable for t in tokens if not t.text.strip())          # white space is not an edit


def test_the_window_is_cut_where_the_encoder_stops():
    lines = lines_of(("added", 1, None, "a b c d e f g h i j"))
    tokens, cut = codeview.window_tokens(lines, WordTokenizer(), max_length=6)
    assert cut and [t.text for t in tokens] == ["a", "b", "c", "d"]           # 6 minus <s> and </s>
    tokens, cut = codeview.window_tokens(lines, WordTokenizer(), max_length=64)
    assert not cut and len(tokens) == 10


def test_edits_change_columns_and_keep_line_endings():
    text = "int a = 1;\r\nint b = 2;\r\n"
    edited = codeview.apply_edits(text, [{"line": 2, "start": 4, "end": 5, "text": "c"},
                                         {"line": 2, "start": 8, "end": 9, "text": "3"}])
    assert edited == "int a = 1;\r\nint c = 3;\r\n"


@pytest.mark.parametrize("edit, message", [
    ({"line": 9, "start": 0, "end": 1, "text": "x"}, "outside the file"),
    ({"line": 1, "start": 3, "end": 40, "text": "x"}, "outside line"),
    ({"line": 1, "start": 0, "end": 1, "text": "x\ny"}, "line break"),
])
def test_edits_that_would_move_lines_are_refused(edit, message):
    with pytest.raises(ValueError, match=message):
        codeview.apply_edits("int a = 1;\n", [edit])


def test_overlapping_edits_are_refused():
    with pytest.raises(ValueError, match="overlap"):
        codeview.apply_edits("int a = 1;\n", [{"line": 1, "start": 0, "end": 5, "text": "x"},
                                              {"line": 1, "start": 4, "end": 6, "text": "y"}])


@needs_main
def test_an_edited_context_line_shows_as_removed_and_added():
    pr_diff = load_module("pr_diff", BUILD / "pr_diff.py")
    edited = codeview.apply_edits(HEAD, [{"line": 5, "start": 16, "end": 17, "text": "t"}])   # copy(s, n) -> copy(t, n)
    lines = codeview.window_lines(pr_diff.file_diff(BASE, edited), seniors_cleaning())
    assert ("removed", "    return copy(s, n);") in [(line.kind, line.text) for line in lines]
    assert ("added", "    return copy(t, n);") in [(line.kind, line.text) for line in lines]


def test_pr_text_tokens_name_their_field_and_characters():
    title, description = "fix race in <ISSUE_ID> fetcher", "The fetcher could lose a record."
    tokens, cut = codeview.text_tokens(title, description, WordTokenizer())
    assert not cut
    fields = {"title": title, "description": description}
    for token in tokens:
        if token.editable:
            assert fields[token.field][token.start:token.end] == token.text
    assert {t.field for t in tokens if t.editable} == {"title", "description"}
    assert codeview.pr_text(title, "") == title                  # no description: the title alone


def test_pr_text_edits_change_one_field_each():
    title, description = codeview.apply_text_edits("fix race", "It could lose data.", [
        {"field": "title", "start": 4, "end": 8, "text": "leak"},
        {"field": "description", "start": 14, "end": 18, "text": "keep"}])
    assert (title, description) == ("fix leak", "It could lose keep.")
    with pytest.raises(ValueError, match="names its field"):
        codeview.apply_text_edits("t", "d", [{"field": "body", "start": 0, "end": 1, "text": "x"}])


def test_a_space_token_with_no_offsets_keeps_its_place_in_the_window():
    lines = lines_of(("added", 1, None, "a  b"))           # the second space is a token of its own
    tokens, cut = codeview.window_tokens(lines, WordTokenizer())
    assert [t.position for t in tokens] == list(range(1, len(tokens) + 1))
    assert [(t.text, t.editable) for t in tokens if t.kind is None] == [("", False)]


def test_the_issue_key_placeholder_in_a_title_is_not_edited():
    tokens, _ = codeview.text_tokens("<ISSUE_ID> fix race", "", WordTokenizer())
    assert [t.text for t in tokens if t.editable] == ["fix", "race"]
