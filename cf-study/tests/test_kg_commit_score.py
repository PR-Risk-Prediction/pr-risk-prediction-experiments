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


def attributed(key, **values):
    names = {"kinds": "commit,makes,change", "text": "commit.code_text", "words": "commit,mentions,word",
             "history": "commit.history", "files": "commit,touches,file"}
    return {"key": key, "found": False, "edits": [], "base_value": 0.1, "full_value": 0.7, "fit_score": 0.8,
            "attributions": {name: 0.0 for name in score_cf.INPUTS} | {names[k]: v for k, v in values.items()}}


def test_what_raises_a_score_is_shared_out_over_the_inputs():
    """What lowers the score does not count, and every commit weighs the same."""
    found, top = score_cf.weigh({"p@1": attributed("p@1", kinds=0.3, text=0.1, history=-0.5),
                                 "p@2": attributed("p@2", history=0.01, words=0.03), "p@3": {"skipped": "not flagged"}})
    shares = {name: round(numbers["share"], 4) for name, numbers in found["inputs"].items() if numbers["share"]}
    assert found["commits"] == 2 and top == {"p@1": "commit,makes,change", "p@2": "commit,mentions,word"}
    assert shares == {"commit,makes,change": 0.375, "commit.code_text": 0.125, "commit,mentions,word": 0.375,
                      "commit.history": 0.125}
    assert found["kinds"]["Code"] == pytest.approx({"share": 0.875, "top": 1})
    assert sum(numbers["share"] for numbers in found["kinds"].values()) == pytest.approx(1)


def test_the_tables_of_lime_and_kernelshap(tmp_path):
    for name, values in (("lime", {"kinds": 0.3}), ("kernel-shap", {"text": 0.3, "files": 0.1})):
        folder = tmp_path / "kg-commit-attribution" / name
        folder.mkdir(parents=True)
        (folder / "explanations.jsonl").write_text(json.dumps(attributed("p@1", **values)) + "\n", "utf-8")
    args = type("Args", (), {"records": tmp_path, "results": tmp_path / "out"})
    score_cf.attribution(args)
    numbers = json.loads((tmp_path / "out" / "summary.json").read_text("utf-8"))
    assert numbers["same top input"] == 0 and numbers["methods"]["LIME"]["commits"] == 1
    assert "| Code | 100.0% | 100.0% | 75.0% | 100.0% |" in (tmp_path / "out" / "summary.md").read_text("utf-8")


def token_record(key, size=None, broken=None, **more):
    """A record of mlm-edits: the smallest flip that parses, and the smallest that does not."""
    flip = {"found": size is not None, "size": size, "final_score": 0.4, "edits": [{"file": 0, "line": 2}]}
    refused = {"refused_size": broken, "refused_score": 0.3, "refused_edits": [{"file": 0, "line": 3}]}
    return {"key": key, "original_score": 0.8, "seconds": 60, "scored": 3000, **(flip if size else {"found": False}),
            **(refused if broken else {"refused_edits": None}), **more}


def test_the_paper_takes_the_smallest_flip_and_ours_the_smallest_that_parses():
    assert score_cf.smallest_flips(token_record("p@1")) == {}
    only_broken = score_cf.smallest_flips(token_record("p@1", broken=1))
    assert list(only_broken) == ["paper"] and only_broken["paper"][0] == 1
    both = score_cf.smallest_flips(token_record("p@1", size=2, broken=1))
    assert (both["paper"][0], both["parses"][0]) == (1, 2)
    assert score_cf.smallest_flips(token_record("p@1", size=1))["paper"][0] == 1


def test_the_table_of_the_token_edits():
    found = {r["key"]: r for r in (token_record("apache/a@1", size=2, broken=1), token_record("apache/a@2", broken=1),
                                   token_record("apache/b@1"))}
    def flip(key, line, **more):
        found = row("", key, {}, {"A.java": [line]})
        return found | {"lines to choose from": found.pop("added"), "its own line": line == 2, **more}

    rows = [flip("apache/a@1", 3, kind="paper", size=1, drop=0.5),
            flip("apache/a@2", 2, kind="paper", size=1, drop=0.5),
            flip("apache/a@1", 2, kind="parses", size=2, drop=0.4)]
    t = score_cf.token_table(found, rows)
    assert (t["commits"], t["paper"]["removed"], t["parses"]["removed"]) == (3, 2, 1)
    assert t["projects"] == {"a": {"tried": 2, "paper": 2, "parses": 1}, "b": {"tried": 1, "paper": 0, "parses": 0}}
    assert (t["paper"]["edits"], t["parses"]["edits"], t["paper"]["real fix"]["on a line of the fix"]) == (1, 2, 1)
    assert (t["paper"]["change a line of the commit"], t["paper"]["real fix"]["by chance"]) == (1, 0.25)
    assert "| Flags removed | 2 (66.7%" in score_cf.token_markdown(t)


def test_what_is_left_of_100_flagged_commits():
    """A link of the message or too many links drop out, and so does a token edit that breaks the code."""
    links = [row("seed0", "apache/a@1", {"kind dropped": 2}, {"A.java": [2]}),
             row("seed0", "apache/a@2", {"kind dropped": 1, "message word": 1}, {"A.java": [2]}),
             row("seed0", "apache/a@3", {"code word": 6}, {"A.java": [2]})]
    tokens = [{"kind": kind, "key": key, "size": 1, "lines": {"A.java": [2]}, "fix": {"A.java": [2]},
               "lines to choose from": {"A.java": [1, 2]}}
              for kind, key in (("paper", "apache/a@1"), ("paper", "apache/a@2"), ("parses", "apache/a@1"))]
    t = score_cf.useful(links, tokens, {"links": 10, "tokens": 4})
    assert list(t["OFS and OBS"].values()) == [30, 20, None, 10, 10, pytest.approx(2.5)]
    assert list(t["token edits"].values()) == [50, 50, 25, 25, 25, pytest.approx(12.5)]
    assert "| the code still parses | cannot be checked | 25.0 |" in score_cf.useful_markdown(t)


def test_token_edits_without_any_flip_still_give_a_table():
    t = score_cf.token_table({"apache/a@1": token_record("apache/a@1")}, [])
    assert t["paper"]["removed"] == 0 and "| Flags removed | 0 (0.0%" in score_cf.token_markdown(t)
