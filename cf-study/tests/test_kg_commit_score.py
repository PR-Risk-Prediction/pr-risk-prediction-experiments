"""models/kg-commit/score_cf.py counts removed flags, what the changes touch and whether they point at the real fix."""
import importlib.util
import json
import lzma
from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parents[1] / "models" / "kg-commit"
spec = importlib.util.spec_from_file_location("kg_commit_score_cf", MODEL / "score_cf.py")
score_cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score_cf)


def link(op, kind, **more):
    return {"op": op, "relation": ["commit", kind, kind], **more}


def record(key, found=True, edits=1, start=0.8, end=0.4, **more):
    return {"key": key, "found": found, "original_score": start, "final_score": end, "seconds": 2.0, "scored": 50,
            "edits": [link("drop_edge", "makes", index=i) for i in range(edits)] if found else [], **more}


def row(run, key, touched, lines=None, added=None, fix=None):
    return {"run": run, "key": key, "touched": touched, "lines": lines or {}, "fix": fix or {"A.java": [2, 90]},
            "added": added or {"A.java": [1, 2, 3, 4]}}


def test_what_a_changed_link_stands_for():
    words, in_code = ["fix", "buffer"], {"buffer"}
    kinds = [score_cf.touched(e, words, in_code) for e in (
        link("drop_edge", "makes", index=0), link("add_edge", "makes", endpoints=[0, 3]),
        link("drop_edge", "mentions", index=1), link("drop_edge", "mentions", index=0),
        link("drop_edge", "touches", index=0), link("drop_edge", "made_by", index=0))]
    assert kinds == ["kind dropped", "kind added", "code word", "message word", "file", "author"]
    assert [score_cf.TOUCHED[k][1] for k in kinds] == [True, True, True, False, False, False]


def test_the_lines_behind_the_links_are_those_of_the_final_files():
    places = [{"file": "A.java", "start_line": 3, "end_line": 4, "side": "after"},
              {"file": "A.java", "start_line": 4, "end_line": 4, "side": "after"},
              {"file": "B.java", "start_line": 9, "end_line": 9, "side": "before"},
              {"file": "C.java", "start_line": None, "end_line": None, "side": "after"}]
    found = score_cf.row_of("seed0", "p@1", ["kind dropped", "kind dropped"], [], places, {}, {})
    assert found["lines"] == {"A.java": [3, 4]} and found["touched"] == {"kind dropped": 2}


def test_a_changed_link_has_a_name():
    nodes = {"makes": ["Insert If", "Delete If"], "mentions": ["fix", "buffer"]}
    assert score_cf.name_of(link("drop_edge", "makes", index=1), nodes) == "Delete If"
    assert score_cf.name_of(link("add_edge", "makes", endpoints=["p@1", "Update Call"]), nodes) == "Update Call"


@pytest.mark.parametrize("text, code", [("  return x;", True), ("", False), ("  }", False), ("});", False),
                                        ("// a note", False), ("  * @param x", False), ("/** One.", False),
                                        ("@Override", True), ("import java.util.List;", True)])
def test_a_line_of_code(text, code):
    assert score_cf.is_code(text) == code


def test_the_lines_of_a_fix(tmp_path):
    """Changed lines count from 1, and a fix that only adds lines stands at the line it follows."""
    (tmp_path / "edits").mkdir()
    versions = [{"kind": "random", "files": {"B.java": [[0, 9, []]]}},
                {"kind": "real", "files": {"A.java": [[4, 6, ["x"]], [9, 9, ["new"]], [0, 0, ["top"]]]}}]
    with lzma.open(tmp_path / "edits" / "p.jsonl.xz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"key": "p@1", "versions": versions}) + "\n")
    assert score_cf.fix_lines(tmp_path) == {"p@1": {"A.java": [1, 5, 6, 9]}}


def test_by_chance_is_the_share_of_draws_that_hit_the_fix():
    """One of four added lines is in the fix: one drawn line hits it in 1 of 4 draws, two in half of them."""
    assert [score_cf.by_chance(4, 1, n) for n in (1, 2, 4)] == [pytest.approx(x) for x in (0.25, 0.5, 1)]
    assert score_cf.by_chance(4, 0, 3) == 0


def test_only_lines_that_the_commit_added_count():
    """Line 90 is in the fix, and line 50 was pointed at, but the commit added neither."""
    found = score_cf.real_fix([row("seed0", "apache/a@1", {}, {"A.java": [1, 50, 90]}),
                               row("seed0", "apache/a@2", {}, {"A.java": [50, 90]}),
                               row("seed0", "apache/a@3", {}, {"A.java": [2, 3]})])
    assert (found["point at a line"], found["on a line of the fix"], found["lines pointed at"]) == (2, 1, 1.5)
    assert found["by chance"] == pytest.approx((0.25 + 0.5) / 2)
    gain, low, high = found["better than chance"]
    assert gain == pytest.approx((-0.25 + 0.5) / 2) and low <= gain <= high


def test_the_tables():
    skipped = {"key": "apache/b@9", "found": False, "skipped": "not flagged", "edits": []}
    runs = {"seed0": [record("apache/a@1", edits=3), record("apache/a@2", found=False), record("apache/b@1"), skipped],
            "seed1": [record("apache/a@1"), *(record(k, found=False) for k in ("apache/a@2", "apache/b@1")), skipped]}
    runs = {run: {r["key"]: r for r in found} for run, found in runs.items()}
    links = [row("seed0", "apache/a@1", {"kind dropped": 2, "file": 1}, {"A.java": [2]}),
             row("seed0", "apache/b@1", {"message word": 1}),
             row("seed1", "apache/a@1", {"kind dropped": 1}, {"A.java": [3]})]
    t = score_cf.tables(runs, links)
    assert (t["commits"], t["in at least one run"], t["in every run"]) == (3, 2, 1)
    assert [(r["commits"], r["removed"], r["edits"]) for r in t["runs"].values()] == [(3, 2, 2), (3, 1, 1)]
    assert t["runs"]["seed0"]["score drop"] == pytest.approx(0.4)
    assert t["projects"] == {"a": {"flagged": 2, "removed per run": 1}, "b": {"flagged": 1, "removed per run": 0.5}}
    assert t["touched"]["kind dropped"] == {"flags": 2, "links": 3} and t["touched"]["only code"] == 1
    assert [t["real fix"][k] for k in ("point at a line", "in a file of the fix", "on a line of the fix")] == [2, 2, 1]
    assert t["real fix"]["by chance"] == pytest.approx(1 / 4)
    assert t["agreement"]["links shared by two runs"] == pytest.approx(1 / 3)       # one of three links, in one commit
    text = score_cf.markdown(t)
    assert "| mean | 1.5 | 50.0% |" in text and "In 2 of them" in text


def test_a_record_with_an_error_stops_the_count():
    with pytest.raises(SystemExit, match="errors"):
        score_cf.run_table({"p@1": record("p@1"), "p@2": {"key": "p@2", "error": "boom"}})
