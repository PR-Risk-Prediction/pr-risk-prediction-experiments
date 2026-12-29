"""The fix replay (tools/fix-replay): the text edits, the graph rebuild and the report on small made-up inputs, with
stand-ins for the Java parser and PR_Risk_Main. test_ms_replay_command.py checks the harness side."""

import csv
import gzip
import json
import lzma
import random
import shutil
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from modelstudy.config import STUDY

np = pytest.importorskip("numpy")
sys.path.insert(0, str(STUDY / "tools" / "fix-replay"))
import cases  # noqa: E402
import edits  # noqa: E402
import rebuild  # noqa: E402
import report  # noqa: E402

import scoring  # noqa: E402

BASE = b"class A {\n  int f() {\n    return 1;\n  }\n}\n"
HEAD = b"class A {\n  int f() {\n    int x = 2;\n    log(x);\n    return x;\n  }\n}\n"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def method(first, last, name="f()"):
    """A method as mskit.code gives it: its lines, and bytes that grow with them."""
    return SimpleNamespace(is_file_scope=False, signature=name,
                           span=SimpleNamespace(start_line=first, end_line=last, start_byte=first * 100,
                                                end_byte=last * 100 + 99))


# --------------------------------------------------------------------------- text edits
def test_lines_keep_what_a_file_holds():
    for blob in (HEAD, b"a\r\nb\r\n", b"no newline at the end", b"caf\xe9\n", b""):
        assert edits.to_blob(edits.to_lines(blob), blob) == blob


def test_blocks_find_only_what_differs():
    old, new = edits.to_lines(BASE), edits.to_lines(HEAD)
    assert edits.blocks(old, new) == [(2, 3, 2, 5)]
    assert edits.blocks(old, old) == []


@needs_git
def test_a_later_change_goes_onto_the_prs_version_or_conflicts(tmp_path):
    before = HEAD.replace(b"class A {\n", b"import x;\nclass A {\n")        # the file moved on after the PR
    line, fixed = b"    log(x);\n", b"    if (x > 0) log(x);\n"
    after = before.replace(line, fixed)
    assert edits.merged(HEAD, before, after, str(tmp_path)) == HEAD.replace(line, fixed)
    other = HEAD.replace(line, b"    trace(x);\n")               # the fix's line is not in this version
    assert edits.merged(other, before, after, str(tmp_path)) is None
    assert list(tmp_path.iterdir()) == []


def test_a_size_tells_the_prs_own_lines_from_older_ones():
    changed = HEAD.replace(b"    log(x);\n    return x;\n", b"\n    return x + 1;\n")
    old, new = edits.to_lines(HEAD), edits.to_lines(changed)
    size = edits.size_of(old, new, [method(2, 6)], [method(2, 6)], own_lines={3, 4})
    assert size.totals() == (1, 1, 1)               # one line added, log(x) was the PR's own, "return x;" was older
    assert size.methods == {"f()"} and set(size.added) == {edits.STATEMENT}
    # The same edit in a method that the other version does not have is a change of members, not of statements.
    outside = edits.size_of(old, new, [method(2, 6)], [method(2, 6, "g()")], own_lines=set())
    assert set(outside.added) == {edits.MEMBER} and outside.methods == set()


def test_a_random_edit_takes_the_size_it_is_given():
    lines = ["class A {", "  void f() {"] + [f"    step{i}();" for i in range(20)] + ["  }", "}"]
    head = ("\n".join(lines) + "\n").encode()
    units = [edits.Unit(i, i, edits.STATEMENT, 1, "f()") for i in range(3, 23)]
    size = edits.Size(Counter({edits.STATEMENT: 3}), Counter({(edits.STATEMENT, True): 1, (edits.STATEMENT, False): 2}),
                      {"f()"})
    own = {3, 4, 5, 6}
    new = edits._draw(lines, units, size, own, random.Random(1))
    got = edits.size_of(lines, new, [method(2, 23)], [method(2, 23)], own)
    assert edits.close(size.totals(), got.totals()) and new != lines
    assert new == edits._draw(lines, units, size, own, random.Random(1))        # the seed decides the draw
    assert edits.to_blob(new, head).count(b"\n") == head.count(b"\n")


def test_what_one_place_cannot_fill_comes_from_another():
    lines = ["import a;", "import b;", "import c;", "class A {", "}"]
    units = [edits.Unit(i, i, edits.IMPORT, 1, None) for i in (1, 2, 3)]
    size = edits.Size(Counter(), Counter({(edits.MEMBER, False): 2}), set())
    new = edits._draw(lines, units, size, set(), random.Random(3))
    assert len(new) == 3 and new[-2:] == ["class A {", "}"]


def test_sizes_are_close_within_a_line_or_a_tenth():
    assert edits.close((3, 0, 20), (4, 1, 22)) and not edits.close((3, 0, 20), (5, 0, 20))
    assert not edits.close((3, 0, 20), (3, 0, 23))


def test_the_prs_own_change_is_taken_back_where_an_edit_touches_it():
    head = BASE.replace(b"return 1;", b"return 2;").replace(b"class A {\n", b"class A {\n  int y;\n")
    edited = head.replace(b"return 2;", b"return 3;")
    assert edits.undone(BASE, head, edited) == head.replace(b"return 2;", b"return 1;")     # the field stays
    assert edits.undone(BASE, head, head) == head


# --------------------------------------------------------------------------- the cases
def test_only_the_wanted_prs_source_files_are_linked(tmp_path):
    table = tmp_path / "lines.csv.gz"
    rows = [("1", "f1", "src/A.java", "src/A.java"), ("1", "f1", "src/A.java", "old/A.java"),
            ("1", "f1", "test/ATest.java", "test/ATest.java"), ("2", "f2", "src/B.java", "src/B.java"),
            ("1", "f3", "src/C.java", "docs/C.md")]
    with gzip.open(table, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pr_number", "bug_fixing_commit", "path", "origin_path"])
        writer.writerows(rows)
    links, fixes = cases.load_links(str(table), {1}, lambda path: path.endswith(".java") and "Test" not in path)
    assert links == {(1, "f1"): {"src/A.java": {"src/A.java", "old/A.java"}}}
    assert fixes == {"f1", "f2", "f3"}                    # every fix of the table is kept out of the ordinary commits


def test_an_ordinary_commit_has_to_be_about_as_big():
    assert cases.about_as_big((10, 0, 4), (15, 5, 0)) and cases.about_as_big((40, 0, 0), (80, 0, 0))
    assert not cases.about_as_big((10, 0, 0), (30, 0, 0)) and not cases.about_as_big((40, 0, 0), (81, 0, 0))
    assert cases.distance((3, 1, 2), (3, 1, 2)) == 0 < cases.distance((3, 1, 2), (4, 1, 2))


@needs_git
def test_git_counts_the_changed_lines_of_many_files_at_once(tmp_path):
    pairs = [(BASE, HEAD), (HEAD, HEAD), (b"", BASE), (BASE, BASE.replace(b"1", b"2"))]
    assert cases.line_counts(pairs, str(tmp_path)) == [(3, 1), (0, 0), (5, 0), (1, 1)]


@pytest.mark.parametrize("subject,is_fix", [("KAFKA-1: Fix the offset", True), ("Hotfix: typo", True),
                                            ("Prefix the topic name", False), ("Add a debug option", False)])
def test_a_commit_that_says_it_fixes_something_is_not_ordinary(subject, is_fix):
    assert bool(cases.FIX_WORDS.search(subject)) is is_fix


# --------------------------------------------------------------------------- the graph rebuild
def commit_graph():
    return {"commit": {"x": np.zeros((3, 10), np.float32), "shas": ["a", "b", "c"]},
            rebuild.MODIFIED_BY: {"edge_index": np.array([[0, 0, 1], [0, 2, 1]])}}       # file 0: commits 0 and 2


def test_the_last_commit_that_changed_a_file_takes_the_change():
    record = {"commits": [{"sha": s, "additions": 10, "deletions": 5, "total": 15} for s in "abc"]}
    x = rebuild.Rebuilder.commit_rows(commit_graph(), record, {0: (4, -2), 1: (1, 0)})
    assert np.allclose(x[2, :3], np.log1p([14, 3, 17]) / 10) and np.allclose(x[1, :3], np.log1p([11, 5, 16]) / 10)
    assert not x[0].any() and not x[:, 3:].any()
    with pytest.raises(rebuild.NotRebuilt, match="no commit"):
        rebuild.Rebuilder.commit_rows(commit_graph(), record, {7: (1, 1)})


def test_a_commit_without_line_counts_counts_as_empty():
    # Some commits have no counts in the corpus. The graph builder stored them as 0 lines.
    record = {"commits": [{"sha": s, "additions": None, "deletions": None, "total": None} for s in "abc"]}
    x = rebuild.Rebuilder.commit_rows(commit_graph(), record, {0: (4, -2), 1: (0, 0)})
    assert np.allclose(x[2, :3], np.log1p([4, 0, 2]) / 10) and not x[1].any()


def rebuilt_graph():
    g = {name: {"x": np.arange(12, dtype=np.float32).reshape(2, 6)} for name in ("pr", "commit", "file", "method")}
    g["file"]["patch"], g["method"]["names"] = ["d1", "d2"], ["f()", "g()"]
    for edge in (rebuild.PART_OF, rebuild.HAS_METHOD):
        g[edge] = {"edge_index": np.array([[0, 1], [0, 0]])}
    return g


def test_a_rebuild_is_compared_with_the_stored_graph():
    stored, made = rebuilt_graph(), rebuilt_graph()
    made["file"]["x"][0, -1] += 1                         # an embedding: compared after it is made, not here
    assert rebuild.differences(stored, made, embedding=2) == []
    made["pr"]["x"][0, 0] += 1
    made["method"]["names"][1] = "h()"
    assert rebuild.differences(stored, made, embedding=2) == ["pr: a number changed", "method: the names changed"]
    made["commit"]["x"] = np.zeros((3, 6))
    assert "commit: 2 nodes became 3" in rebuild.differences(stored, made, embedding=2)


# --------------------------------------------------------------------------- the parts of a score
def test_every_number_belongs_to_one_part_of_the_score():
    assert scoring.part_of("pr", "total_churn") == scoring.part_of("method", "n_moved") == scoring.SIZE
    assert scoring.part_of("method", "n_catch") == scoring.part_of("method", "n_params_after") == scoring.CODE
    for node_type, column in (("pr", "test_inclusion"), ("file", "is_source"), ("method", "change_renamed"),
                              ("method", "is_file_scope")):
        assert scoring.part_of(node_type, column) == scoring.OTHER


def test_the_direct_path_reads_a_mean_and_a_maximum_except_for_the_pr():
    model = SimpleNamespace(readout_types=("commit", "file", "pr"), number_path={"pr": 1, "file": 2})
    names = {"pr": ["total_churn", "num_commits"], "file": ["additions", "deletions", "is_test"], "commit": ["x"]}
    assert scoring.path_columns(model, names) == [
        ("file", "additions", "mean"), ("file", "deletions", "mean"), ("file", "additions", "max"),
        ("file", "deletions", "max"), ("pr", "total_churn", "")]
    assert scoring.path_columns(SimpleNamespace(readout_types=("pr",), number_path={}), names) == []


# --------------------------------------------------------------------------- the report
def work_folder(tmp_path, real, chance=0.0, prs=40, ordinary=None, through="size"):
    """A scored replay: a real fix lowers the score by about `real`, a random edit by about `chance`, and an ordinary
    commit, which every other PR has, by about `ordinary` (as much as a random edit by default). `through` is the part
    of the score that changes."""
    rng = np.random.default_rng(0)
    (tmp_path / "cases").mkdir()
    scored, edits_made, names, values = [], [], [], []
    for pr in range(prs):
        key = f"apache/kafka#{pr}"
        kinds = [("", "same", 0, 0.0), ("f1", "real", 0, real), ("f1", "random", 0, chance),
                 ("f1", "random", 1, chance)]
        if pr % 2:
            kinds.append(("f1", "ordinary", 0, chance if ordinary is None else ordinary))
        for fix, kind, n, fall in kinds:
            change = -4 * (fall + (rng.normal(0, 0.002) if fix else 0))
            margin = 0.4 + change
            for seed in (42, 43):
                scored.append({"key": key, "fix": fix, "kind": kind, "n": n, "seed": seed, "threshold": 0.59,
                               "score": 1 / (1 + np.exp(-margin)), "size": 0, "code": 0, "other": 0, "gnn": 0.3,
                               "text": 0, "constant": 0.1, through: change})
            edits_made.append({"key": key, "fix": fix, "kind": kind, "n": n, "source": "", "size": [3, 1, 2],
                               "files": []})
            names.append("|".join([key, fix, kind, str(n)]))
            values.append([change])
    with open(tmp_path / "scores.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scoring.FIELDS)
        writer.writeheader()
        writer.writerows(scored)
    with lzma.open(tmp_path / "cases" / "cases.jsonl.xz", "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(case) + "\n" for case in edits_made)
    (tmp_path / "cases" / "cohort.csv").write_text("key,fix,status\n", encoding="utf-8")
    (tmp_path / "cases" / "cases.json").write_text(json.dumps(
        {"prs": prs + 5, "prs_with_a_fix": prs + 2, "fixes": prs + 9, "replayed_prs": prs,
         "status": {"replayed": prs, "conflict": 9}}), encoding="utf-8")
    (tmp_path / "scores.json").write_text(json.dumps(
        {"prs": prs, "prs_left_out": {}, "cases_not_rebuilt": {}, "largest_embedding_difference": 1e-7,
         "largest_score_difference": 1e-7}), encoding="utf-8")
    np.savez_compressed(tmp_path / "contributions.npz", values=np.array(values, dtype=np.float32),
                        columns=np.array(["pr|total_churn|"]), cases=np.array(names))
    return tmp_path


def test_a_model_that_lowers_its_score_for_real_fixes_only_passes(tmp_path):
    pytest.importorskip("scipy")
    folder = work_folder(tmp_path, real=0.03)
    out = tmp_path / "results"
    found = report.write({"experiment": "toy", "cell": "m"}, str(folder), str(out))
    assert found["rule"] == {"alpha": 0.05, "a12": 0.56, "resamples": 10_000, "falls": True,
                             "falls_more_than_random": True, "falls_more_than_ordinary": True, "reacts": True,
                             "advantage": min(found["against"][kind]["difference"] for kind in ("random", "ordinary"))}
    assert found["kinds"]["real"]["mean"] == pytest.approx(0.0288, abs=0.001) and found["models"] == 2
    assert found["kinds"]["real"]["cleared"] == 1.0 and found["kinds"]["random"]["cleared"] < 0.2
    assert found["against"]["ordinary"]["prs"] == 20 and "undo" not in found["kinds"]
    parts = found["kinds"]["real"]["parts"]
    assert parts["size"]["mean"] == pytest.approx(parts["total"]["mean"]) and parts["gnn"]["mean"] == 0
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "**The model reacts to real fixes.**" in text and "`total_churn` of the PR" in text
    assert "The added layer" not in text                    # this model has none
    assert "\u2014" not in text and "\u2013" not in text
    with open(out / "replays.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40 * 3 + 20 and set(rows[0]) == set(report.REPLAY_FIELDS)
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["cell"] == "m"


def test_an_added_layer_has_its_own_line_among_the_parts(tmp_path):
    pytest.importorskip("scipy")
    found = report.summarise(str(work_folder(tmp_path, real=0.03, through="text")))
    parts = found["kinds"]["real"]["parts"]
    assert parts["text"]["mean"] == pytest.approx(parts["total"]["mean"]) and parts["size"]["mean"] == 0
    assert "| The added layer, which reads the code's text of the whole PR | +0.1" in report.text("toy", found)


@pytest.mark.parametrize("real,chance", [(0.0, 0.0), (0.03, 0.03), (-0.03, -0.06)])
def test_a_model_that_falls_no_more_than_for_random_edits_or_rises_does_not(tmp_path, real, chance):
    pytest.importorskip("scipy")
    found = report.summarise(str(work_folder(tmp_path, real=real, chance=chance)))
    assert found["rule"]["reacts"] is False


def test_a_model_that_also_falls_for_ordinary_commits_does_not_react(tmp_path):
    pytest.importorskip("scipy")
    found = report.summarise(str(work_folder(tmp_path, real=0.03, ordinary=0.03)))
    rule = found["rule"]
    assert rule["falls"] and rule["falls_more_than_random"] and not rule["falls_more_than_ordinary"]
    assert rule["reacts"] is False and rule["advantage"] == pytest.approx(0, abs=0.002)
    text = report.text("toy", found)
    assert "| It falls more than for an ordinary later commit of about that size | p below 0.05" in text


def test_the_statistics_are_the_usual_ones():
    assert report.a12([2, 3], [1, 2]) == pytest.approx(0.875) and report.a12([1, 1], [1, 1]) == 0.5
    low, high = report.interval([0.0, 1.0] * 50)
    assert low == pytest.approx(0.40, abs=0.02) and high == pytest.approx(0.60, abs=0.02)
    pytest.importorskip("scipy")
    assert report.signed_rank([1, 2, 3], [1, 2, 3]) == 1.0
    assert report.signed_rank(range(1, 21), [0] * 20) < 0.001
