"""features/moves.py: which inputs of a graph differ once a fix is put in. Synthetic graphs."""

import copy
import csv
import json
import pickle
import sys

import pytest

from modelstudy.config import STUDY

np = pytest.importorskip("numpy")
sys.path.insert(0, str(STUDY / "features"))
import moves  # noqa: E402

COLUMNS = {"pr": ("total_churn", "test_inclusion"), "commit": ("additions",), "file": ("additions", "is_config"),
           "method": ("n_if", "n_call")}


def graph():
    """One PR with a file and two methods. The last two columns of a file and a method are its text's embedding."""
    links = {link: {"edge_index": np.zeros((2, 1), dtype=int)} for link in moves.LINKS}
    return {"pr": {"x": np.array([[10.0, 1.0]])}, "commit": {"x": np.array([[10.0]])},
            "file": {"x": np.array([[10.0, 0.0, 0.5, 0.5]])},
            "method": {"x": np.array([[1.0, 2.0, 0.1, 0.2], [0.0, 3.0, 0.3, 0.4]]), "names": ["a()", "b()"],
                       "file_index": np.array([0, 0])}, **links}


def test_only_what_differs_has_moved():
    before, after = graph(), graph()
    assert moves.moved(before, after, COLUMNS) == set()
    after["pr"]["x"][0, 0], after["method"]["x"][1, 0], after["method"]["x"][1, 2] = 11, 1, 0.9
    assert moves.moved(before, after, COLUMNS) == {"pr:total_churn", "method:n_if", "method:text"}
    rounded = graph()
    rounded["file"]["x"][0, 3] += 1e-6                                  # rounding of an embedding is no move
    assert moves.moved(before, rounded, COLUMNS) == set()


def test_a_new_method_is_counted_apart_from_the_methods_that_were_there():
    before, after = graph(), graph()
    after["method"] = {"x": np.array([[7.0, 7.0, 0.7, 0.7], [1.0, 2.0, 0.1, 0.2], [0.0, 3.0, 0.3, 0.4]]),
                       "names": ["new()", "a()", "b()"], "file_index": np.array([0, 0, 0])}
    after[moves.LINKS[-1]] = {"edge_index": np.zeros((2, 3), dtype=int)}
    assert moves.moved(before, after, COLUMNS) == {"method:nodes", "link:method part_of file"}


def test_two_methods_of_one_signature_are_kept_apart():
    before = graph()
    before["method"]["names"] = ["a()", "a()"]
    after = copy.deepcopy(before)
    after["method"]["x"][1, 1] = 9
    assert moves.moved(before, after, COLUMNS) == {"method:n_call"}


def with_lines(rows, links):
    """The PR as a code graph: each row is a line's flags (changed, kind_if), then its text's embedding."""
    made = graph()
    made["build"] = {"extras": {"node_types": {"stmt": {"columns": ["changed", "kind_if"]}}}}
    made["stmt"] = {"x": np.array(rows, dtype=float).reshape(-1, 4)}
    for name in ("ddg", "rev_ddg"):
        made["stmt", name, "stmt"] = {"edge_index": np.zeros((2, links), dtype=int)}
    return made


def test_lines_are_compared_by_how_many_have_a_flag():
    before = with_lines([[1, 0, .1, .2], [0, 1, .3, .4]], links=1)
    assert moves.moved_lines(before, with_lines([[0, 1, .3, .4], [1, 0, .1, .2]], links=1)) == set()    # only shifted
    checked = with_lines([[1, 0, .1, .2], [0, 1, .3, .4], [1, 1, .5, .6]], links=3)                     # an if more
    assert moves.moved_lines(before, checked) == {"stmt:changed", "stmt:kind_if", "stmt:text", "link:stmt ddg stmt"}
    assert moves.moved_lines(before, with_lines([[1, 0, .1, .2], [0, 1, .3, .9]], links=1)) == {"stmt:text"}
    none = with_lines([], links=0)
    assert moves.moved_lines(none, none) == set()


def test_only_the_prs_of_the_slice_and_only_real_fixes_count(tmp_path, monkeypatch):
    fixed = graph()
    fixed["pr"]["x"][0, 0] = 12
    rows = []
    for key in ("r#1", "r#2"):
        for kind, made in (("before", graph()), ("real", fixed), ("random", fixed)):
            name = f"{key[-1]}_{kind}.pkl"
            (tmp_path / name).write_bytes(pickle.dumps(made))
            rows.append({"key": key, "kind": kind, "file": name})
    for name, found in (("versions.csv", rows), ("slice.csv", [{"key": "r#1"}])):
        with open(tmp_path / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(found[0]))
            writer.writeheader()
            writer.writerows(found)
    schema = tmp_path / "main" / "HeterogeneousGraphBuilding"
    schema.mkdir(parents=True)
    (schema / "graph_schema.py").write_text(f"def numeric_columns():\n    return {COLUMNS!r}\n", encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    lines = tmp_path / "lines"                                          # the same PR as a code graph
    lines.mkdir()
    for kind, made in (("before", with_lines([[1, 0, 0, 0]], 0)), ("real", with_lines([[1, 1, 0, 0]], 2))):
        (lines / f"1_{kind}.pkl").write_bytes(pickle.dumps(made))
    (lines / "versions.csv").write_text("key,kind,file\nr#1,before,1_before.pkl\nr#1,real,1_real.pkl\n",
                                        encoding="utf-8")
    stored = tmp_path / "stored"                                        # Joern had given the unedited PR one link more
    stored.mkdir()
    (stored / "PR_1.pkl").write_bytes(pickle.dumps(with_lines([[1, 0, 0, 0]], 1)))
    (stored / "index.csv").write_text("key,status,file\nr#1,ok,PR_1.pkl\nr#2,none,\n", encoding="utf-8")
    record = {"hops": 2, "stmt": {**dict.fromkeys(("prs", "java_files", "changed_lines", "changed_lines_with_node"), 1),
                                  "changed_lines_without_node": {}, "lines": 2, "edges": {"ddg": 5}, "extra": 0}}
    (lines / "build.json").write_text(json.dumps(record), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["moves.py", str(tmp_path), str(tmp_path / "slice.csv"), "--pr-risk-main",
                                      str(tmp_path / "main"), "--lines", str(lines), "--stored", str(stored),
                                      "--code-lines", str(lines),
                                      "--save", str(tmp_path / "out" / "moves.json")])
    real = sys.modules.pop("graph_schema", None)                        # the script must meet the stand-in, and the
    try:                                                                # other tests must not
        assert moves.main() == 0
    finally:
        sys.modules.pop("graph_schema", None)
        if real is not None:
            sys.modules["graph_schema"] = real
    saved = json.loads((tmp_path / "out" / "moves.json").read_text(encoding="utf-8"))
    assert (saved["fixes"], saved["prs"]) == (1, 1)
    assert saved["moved"]["pr:total_churn"] == 1 and saved["moved"]["file:text"] == 0
    assert (saved["lines"]["fixes"], saved["lines"]["builds"]) == (1, ["lines"])
    assert saved["lines"]["moved"] == {"stmt:changed": 0, "stmt:kind_if": 1, "stmt:text": 0, "link:stmt ddg stmt": 1}
    assert saved["lines"]["without_an_edit"] == {"prs": 1, "moved": {
        "stmt:changed": 0, "stmt:kind_if": 0, "stmt:text": 0, "link:stmt ddg stmt": 1}}
    assert saved["code_lines"]["lines"] == 2 and "extra" not in saved["code_lines"]
