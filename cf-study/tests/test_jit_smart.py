"""JIT-Smart's input modes (models/jit-smart/inputs.py). They need no PyTorch."""

import importlib.util

import pytest

from cfstudy.config import STUDY

spec = importlib.util.spec_from_file_location("jit_smart_inputs", STUDY / "models" / "jit-smart" / "inputs.py")
inputs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inputs)

LINES = [("added", "int b = 2;", 1), ("added", "}", 0), ("added", "call(a);", 0), ("added", "call(a);", 0),
         ("removed", "old(x);", 0)]


def commit(buggy):
    rows = [{"kind": k, "file": "A.java", "idx": i, "text": t, "label": y} for i, (k, t, y) in enumerate(LINES)]
    return {"commit": "abc", "added": ["call ( a ) ;", "int b = 2 ;", "}"], "removed": ["old ( x ) ;"],
            "lines": rows if buggy else []}


def test_paper_mode_builds_a_buggy_commit_from_its_labels():
    texts = [line["text"] for line in inputs.model_lines(commit(True), "paper")]
    assert texts == ["int b = <NUM>", "call a", "call a", "old x"]      # label-file order, with the repeat
    assert len(inputs.model_lines(commit(False), "paper")) == 3


def test_label_blind_mode_does_not_depend_on_the_label():
    assert inputs.model_lines(commit(True), "label-blind") == inputs.model_lines(commit(False), "label-blind")
    rows = inputs.label_rows(commit(True), "label-blind")
    assert [(r["idx"], r["text"], r["label"]) for r in rows] == [
        (0, "call ( a ) ;", 0), (1, "int b = 2 ;", 1), (2, "old ( x ) ;", 0)]
    assert inputs.label_rows(commit(False), "label-blind") == []


def test_clean_commits_get_the_same_order_every_time():
    assert inputs.source_lines(commit(False), "paper") == inputs.source_lines(commit(False), "paper")
    with pytest.raises(ValueError, match="mode must be"):
        inputs.source_lines(commit(False), "other")


def test_cleaning_matches_the_authors():
    assert inputs.clean('log.info("x" + y, 10);') == "log info <STR> + y <NUM>"


DECODER = {**{c: ord(c) for c in map(chr, range(33, 127))}, "Ġ": 32, "Ã": 0xC3, "©": 0xA9}


def shown(tokens):
    return [(t["piece"], t["text"], t["start"], t["end"], t["editable"]) for t in tokens]


def test_a_token_leaves_out_the_space_before_it():
    line = "int b = <NUM>"
    tokens = inputs.code_spans(line, ["int", "Ġb", "Ġ=", "Ġ<", "NUM", ">"], DECODER)
    assert shown(tokens)[:3] == [("int", "int", 0, 3, True), ("Ġb", "b", 4, 5, True), ("Ġ=", "=", 6, 7, True)]
    assert [t["editable"] for t in tokens[3:]] == [False] * 3           # <NUM> hides the number
    edit = {"start": tokens[1]["start"], "end": tokens[1]["end"], "text": "c"}
    assert inputs.edited_line(line, [edit]) == "int c = <NUM>"


def test_tokens_that_cannot_be_placed_are_read_only():
    assert shown(inputs.token_spans("a é b", ["a", "ĠÃ", "©", "Ġb"], DECODER)) == [
        ("a", "a", 0, 1, True), ("ĠÃ", "", None, None, False), ("©", "", None, None, False),
        ("Ġb", "", None, None, False)]
    assert shown(inputs.token_spans("x [ADD]", ["x", "[ADD]"], DECODER))[1] == ("<unk>", "", None, None, False)
    assert shown(inputs.token_spans("a  b", ["a", "Ġ", "Ġb"], DECODER))[1:] == [
        ("Ġ", "", 2, 2, False), ("Ġb", "b", 3, 4, True)]


def test_an_edited_line_is_cleaned_like_any_other():
    for text, seen in (("(", "int = y"), ("10", "int <NUM> = y"), ("c", "int c = y")):
        assert inputs.edited_line("int b = y", [{"start": 4, "end": 5, "text": text}]) == seen


def test_replacements_are_applied_from_the_end_and_may_not_overlap():
    edits = [{"start": 0, "end": 1, "text": "xyz"}, {"start": 2, "end": 3, "text": ""}]
    assert inputs.replace_spans("a b", edits) == "xyz "
    with pytest.raises(ValueError, match="overlaps"):
        inputs.replace_spans("abc", [{"start": 0, "end": 2, "text": "x"}, {"start": 1, "end": 3, "text": "y"}])
    with pytest.raises(ValueError, match="line break"):
        inputs.replace_spans("abc", [{"start": 0, "end": 1, "text": "\n"}])
