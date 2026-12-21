"""The code-graph builder: Joern's export reader and the line graph on small hand-made records, and the whole builder
with stand-ins for Joern, CodeBERT and the export."""

import csv
import json
import sys

import pytest

np = pytest.importorskip("numpy")

from mskit import graphs  # noqa: E402
from mskit.outputs import write_index  # noqa: E402
from mskit.spec import read_csv  # noqa: E402
from test_ms_builders import WIDTH, Words, builder  # noqa: E402
from test_ms_method_diff import FILES, HEAD_A, KEY, FakeExport, source_graph, write_graph  # noqa: E402

CODE_GRAPH = "code-graph"


@pytest.fixture(scope="module")
def tools():
    """cpg.py and linegraph.py, the modules next to the builder."""
    from pathlib import Path
    folder = str(Path(__file__).resolve().parents[1] / "representations" / CODE_GRAPH)
    sys.path.insert(0, folder)
    try:
        import cpg
        import linegraph
        yield cpg, linegraph
    finally:
        sys.path.remove(folder)


# --------------------------------------------------------------------------- Joern's export
def write_table(folder, kind, name, header, rows):
    with open(folder / f"{kind}_{name}_header.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(header)
    with open(folder / f"{kind}_{name}_data.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def joern_export(folder):
    """What joern-export --repr=all --format=neo4jcsv writes for the two methods of A.java (file 0), shortened to
    the columns the reader looks at, plus a method of a library and a method of file 1 (a Windows path)."""
    folder.mkdir()
    method = [":ID", ":LABEL", "NAME:string", "FILENAME:string", "LINE_NUMBER:int", "LINE_NUMBER_END:int",
              "IS_EXTERNAL:boolean"]
    write_table(folder, "nodes", "METHOD", method, [
        ["1", "METHOD", "f", "f00000/A.java", "3", "5", "false"],
        ["2", "METHOD", "g", "f00000/A.java", "6", "8", "false"],
        ["3", "METHOD", "h", "src\\f00001\\B.java", "2", "3", "false"],
        ["99", "METHOD", "println", "<empty>", "", "", "true"]])
    plain = [":ID", ":LABEL", "LINE_NUMBER:int"]
    write_table(folder, "nodes", "RETURN", plain, [["12", "RETURN", "4"], ["22", "RETURN", "7"]])
    write_table(folder, "nodes", "METHOD_PARAMETER_IN", plain, [["13", "METHOD_PARAMETER_IN", "3"]])
    write_table(folder, "nodes", "METHOD_RETURN", plain, [["14", "METHOD_RETURN", "5"]])
    write_table(folder, "nodes", "CALL", [":ID", ":LABEL", "NAME:string", "LINE_NUMBER:int"],
                [["31", "CALL", "<operator>.assignment", "3"]])
    pair = [":START_ID", ":END_ID", ":TYPE"]
    write_table(folder, "edges", "CONTAINS", pair, [
        ["1", "12", "CONTAINS"], ["1", "13", "CONTAINS"], ["1", "14", "CONTAINS"], ["2", "22", "CONTAINS"],
        ["3", "31", "CONTAINS"], ["99", "12", "CONTAINS"]])
    write_table(folder, "edges", "CFG", pair, [["1", "12", "CFG"], ["12", "14", "CFG"], ["2", "22", "CFG"],
                                               ["3", "31", "CFG"]])
    write_table(folder, "edges", "CDG", pair, [])
    write_table(folder, "edges", "REACHING_DEF", pair + ["variable:string"], [["13", "12", "REACHING_DEF", "x"]])
    return folder


def record_a():
    """The record of A.java the export above gives: ids are local to the file, ordered by line."""
    return {"schema": 1, "status": "ok", "methods": [[0, "f", 3, 5], [1, "g", 6, 8]],
            "nodes": [[0, 3, "METHOD", "", 0], [1, 3, "METHOD_PARAMETER_IN", "", 0], [2, 4, "RETURN", "", 0],
                      [3, 6, "METHOD", "", 1], [4, 7, "RETURN", "", 1]],
            "edges": {"CFG": [[0, 2], [3, 4]], "CDG": [], "REACHING_DEF": [[1, 2]]}}


def test_the_export_reader_gives_each_file_its_methods_nodes_and_edges(tmp_path, tools):
    cpg, _ = tools
    found, info = cpg.read_export(str(joern_export(tmp_path / "export")))
    assert sorted(found) == [0, 1]
    first = found[0]
    assert first["methods"] == [[0, "f", 3, 5], [1, "g", 6, 8]]          # the library method and METHOD_RETURN are out
    assert first["nodes"] == record_a()["nodes"]
    assert first["edges"] == record_a()["edges"]
    assert found[1]["nodes"] == [[0, 2, "METHOD", "", 0], [1, 3, "CALL", "<operator>.assignment", 0]]
    assert found[1]["edges"]["CFG"] == [[0, 1]]
    assert info["methods"] == 3 and info["reaching_def"] == 1


def test_a_failing_file_is_found_by_halving_the_batch(tools):
    cpg, _ = tools
    calls = []

    def run(files):
        calls.append(sorted(files))
        if any(content == b"bad" for _, content in files.values()):
            raise cpg.JoernError("joern-parse exited with 1: Exception in thread main")
        return {i: {"schema": 1, "status": "ok", "methods": [], "nodes": [], "edges": {}} for i in files}

    files = {i: (f"F{i}.java", b"bad" if i == 5 else b"ok") for i in range(8)}
    found = cpg.extract(files, run)
    assert sorted(found) == list(range(8))
    assert [i for i, r in found.items() if r["status"].startswith("failed")] == [5]
    assert "exited with 1" in found[5]["status"]
    assert len(calls) <= 1 + 2 * 3 + 1          # the batch, then one half per level down to the file, and its pair


def test_a_batch_that_runs_clean_is_returned_whole(tools):
    cpg, _ = tools
    found = cpg.extract({0: ("A.java", b"x")}, lambda files: {0: record_a()})
    assert found[0] == record_a()
    assert cpg.extract({}, lambda files: 1 / 0) == {}


# --------------------------------------------------------------------------- the line graph
def test_a_changed_line_keeps_its_neighbours_and_the_kinds_of_its_lines(tools):
    _, linegraph = tools
    found = linegraph.file_lines(record_a(), {4, 6, 7, 8, 9}, {7})
    assert found["lines"] == [3, 4, 6, 7]
    assert found["distance"] == {3: 1, 4: 0, 6: 0, 7: 0}
    assert found["kind"] == {3: 0, 4: 2, 6: 0, 7: 2}                      # signature, return
    assert found["edges"] == {"cfg": [(3, 4), (6, 7)], "cdg": [], "ddg": [(3, 4)]}
    assert found["no_node"] == [8, 9]
    assert found["added"] == {7}


def test_the_hops_bound_what_is_kept(tools):
    _, linegraph = tools
    chain = {"schema": 1, "status": "ok", "methods": [[0, "m", 1, 6]],
             "nodes": [[i, i + 1, "CALL", "foo", 0] for i in range(6)],
             "edges": {"CFG": [[i, i + 1] for i in range(5)], "CDG": [], "REACHING_DEF": []}}
    assert linegraph.file_lines(chain, {1}, set(), hops=2)["lines"] == [1, 2, 3]
    assert linegraph.file_lines(chain, {1}, set(), hops=0)["lines"] == [1]
    assert linegraph.file_lines(chain, {4}, set(), hops=1)["distance"] == {4: 0, 3: 1, 5: 1}
    # every edge kind carries a hop, and in both directions
    mixed = {"schema": 1, "status": "ok", "methods": [[0, "m", 1, 4]],
             "nodes": [[i, i + 1, "CALL", "foo", 0] for i in range(4)],
             "edges": {"CFG": [[0, 1]], "CDG": [[2, 1]], "REACHING_DEF": [[2, 3]]}}
    assert linegraph.file_lines(mixed, {1}, set(), hops=3)["distance"] == {1: 0, 2: 1, 3: 2, 4: 3}


def test_kinds_come_from_the_expression_nodes_of_a_line_by_priority(tools):
    _, linegraph = tools
    kind = linegraph.line_kind
    assert kind([("CALL", "<operator>.assignment"), ("CALL", "foo")]) == 3
    assert kind([("CALL", "foo")]) == 4
    assert kind([("CALL", "foo"), ("RETURN", "")]) == 2
    assert kind([("CONTROL_STRUCTURE", ""), ("RETURN", "")]) == 1
    assert kind([("METHOD", ""), ("CALL", "foo")]) == 0
    assert kind([("IDENTIFIER", "")]) == -1


def test_added_and_modified_lines_are_told_apart_by_the_block_they_sit_in(tools):
    _, linegraph = tools
    assert linegraph.added_lines(["a", "b"], ["a", "B", "c", "d"], {2, 3, 4}) == {3, 4}
    assert linegraph.added_lines(None, ["a", "b"], {1, 2}) == {1, 2}
    assert linegraph.added_lines(["a"], ["a", "x"], {2}) == {2}


# --------------------------------------------------------------------------- the builder
def make_source(folder):
    path = write_graph(folder, KEY, source_graph(FILES, stage2=True))
    write_index(str(folder), [{"key": KEY, "status": "ok", "file": str(path)}])
    (folder / "build.json").write_text(json.dumps({"graphs": str(folder), "graph_builds": {".": {"b": 1}}}))
    return folder


class JavaExport(FakeExport):
    """The method-diff tests' export, with the language its file rows carry in a real one."""

    def records(self, keys):
        for record in super().records(keys):
            for row in record["change"]["files"]:
                row.update(language="java", binary=False)
            yield record


class FakeJoern:
    def __init__(self, record=None, fail=False):
        self.calls = []
        self.record = record or record_a()
        self.fail = fail

    def __call__(self, files, home, memory, timeout):
        from cpg import JoernError
        self.calls.append(sorted(path for path, _ in files.values()))
        if self.fail:
            raise JoernError("joern-parse exited with 1: java.lang.OutOfMemoryError")
        return {i: self.record if content == HEAD_A else {**self.record, "status": "no methods", "methods": [],
                                                             "nodes": [], "edges": {}}
                for i, (_, content) in files.items()}


def run(tmp_path, monkeypatch, joern, name="out", **params):
    source = make_source(tmp_path / "source")
    module = builder(CODE_GRAPH, monkeypatch, CodeBert=Words, Export=JavaExport, run_joern=joern)
    spec = tmp_path / f"{name}.json"
    settings = {"source": str(source), "edges": "pdg", "cache": str(tmp_path / "cache"), **params}
    spec.write_text(json.dumps({"out": str(tmp_path / name), "export": "unused", "params": settings}),
                    encoding="utf-8")
    monkeypatch.setenv("JOERN_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["build.py", "--spec", str(spec)])
    module.main()
    return tmp_path / name


def built(out):
    row = read_csv(str(out / "index.csv"))[0]
    return graphs.load_graph(str(out / row["file"])) if row["file"] else None


def test_a_changed_file_gives_a_node_per_line_with_its_edges_and_its_method(tmp_path, monkeypatch, tools):
    _, linegraph = tools
    out = run(tmp_path, monkeypatch, FakeJoern())
    graph = built(out)
    stmt = graph["stmt"]
    assert stmt["num_nodes"] == 4
    assert stmt["lines"].tolist() == [3, 4, 6, 7]
    assert stmt["method_index"].tolist() == [0, 0, 1, 1]                   # A.f owns lines 3 to 5, A.g lines 6 to 8
    assert stmt["x"].shape == (4, len(linegraph.COLUMNS) + WIDTH)
    assert stmt["x"][:, :9].tolist() == [
        [0, 0, 0, 1, 1, 0, 0, 0, 0],      # line 3: the signature of A.f, one step from the change
        [1, 0, 1, 0, 0, 0, 1, 0, 0],      # line 4: the return that was rewritten
        [1, 0, 1, 0, 1, 0, 0, 0, 0],      # line 6: the signature of A.g, which replaces the old field line
        [1, 1, 0, 0, 0, 0, 1, 0, 0]]      # line 7: a new return
    words = Words()
    texts = ["int f() {", "return 2;", "int g() {", "return 3;"]
    assert np.array_equal(stmt["x"][:, 9:], words.embed(words.tokens(texts, 64)))
    pairs = lambda relation: graph[("stmt",) + relation]["edge_index"].tolist()    # noqa: E731
    assert pairs(("ddg", "stmt")) == [[0], [1]] and pairs(("rev_ddg", "stmt")) == [[1], [0]]
    assert pairs(("cdg", "stmt")) == [[], []]
    assert ("stmt", "cfg", "stmt") not in graph
    assert graph[("stmt", "in_method", "method")]["edge_index"].tolist() == [[0, 1, 2, 3], [0, 0, 1, 1]]
    assert graph[("method", "rev_in_method", "stmt")]["edge_index"].tolist() == [[0, 0, 1, 1], [0, 1, 2, 3]]


def test_the_build_declares_its_node_and_edge_types_and_says_what_it_did(tmp_path, monkeypatch, tools):
    _, linegraph = tools
    out = run(tmp_path, monkeypatch, FakeJoern())
    record = built(out)["build"]
    assert record["extras"]["node_types"] == {"stmt": {"columns": linegraph.COLUMNS, "embedding": 768}}
    assert record["extras"]["edge_types"] == [
        ["stmt", "cdg", "stmt"], ["stmt", "rev_cdg", "stmt"], ["stmt", "ddg", "stmt"], ["stmt", "rev_ddg", "stmt"],
        ["stmt", "in_method", "method"], ["method", "rev_in_method", "stmt"]]
    assert record["text_embeddings"]["stmt_max_length"] == 64
    assert record["config"]["text_embeddings"] == record["text_embeddings"]
    assert [step["step"] for step in record["model_study"]] == ["code-graph"]
    counts = json.loads((out / "build.json").read_text())["stmt"]
    assert (counts["prs"], counts["files"], counts["lines"], counts["joern_files"]) == (1, 1, 4, 1)
    assert counts["changed_lines"] == 5 and counts["changed_lines_without_node"] == 2     # lines 8 and 9
    assert counts["edges"] == {"cdg": 0, "ddg": 1}
    files = read_csv(str(out / "files.csv"))
    assert [(r["file"], r["status"], r["lines"]) for r in files] == [("src/A.java", "ok", "4")]


def test_the_three_edge_choices_share_the_nodes_and_one_joern_run(tmp_path, monkeypatch):
    joern = FakeJoern()
    graphs_by_edges = {}
    for edges in ("pdg", "dfg", "cfg"):
        graphs_by_edges[edges] = built(run(tmp_path, monkeypatch, joern, name=edges, edges=edges))
    assert len(joern.calls) == 1                                           # the cache served the other two
    nodes = [g["stmt"]["lines"].tolist() for g in graphs_by_edges.values()]
    assert nodes[0] == nodes[1] == nodes[2] == [3, 4, 6, 7]
    assert graphs_by_edges["dfg"][("stmt", "ddg", "stmt")]["edge_index"].tolist() == [[0], [1]]
    assert ("stmt", "cdg", "stmt") not in graphs_by_edges["dfg"]
    assert graphs_by_edges["cfg"][("stmt", "cfg", "stmt")]["edge_index"].tolist() == [[0, 2], [1, 3]]
    assert graphs_by_edges["cfg"]["build"]["extras"]["edge_types"][0] == ["stmt", "cfg", "stmt"]


def test_a_file_joern_cannot_read_leaves_its_pr_out_with_the_reason(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, FakeJoern(fail=True))
    row = read_csv(str(out / "index.csv"))[0]
    assert row["file"] == "" and row["status"].startswith("joern failed: src/A.java: failed: ")
    assert "OutOfMemoryError" in row["status"]
    assert [r["status"][:6] for r in read_csv(str(out / "files.csv"))] == ["failed"]
    assert not list((tmp_path / "cache").rglob("*.json.gz"))               # failures are tried again next time


def test_joern_is_not_needed_when_every_file_is_cached(tmp_path, monkeypatch):
    run(tmp_path, monkeypatch, FakeJoern(), name="first")
    monkeypatch.delenv("JOERN_HOME", raising=False)
    module = builder(CODE_GRAPH, monkeypatch, CodeBert=Words, Export=JavaExport,
                     run_joern=lambda *a: pytest.fail("Joern was run"))
    spec = tmp_path / "again.json"
    spec.write_text(json.dumps({"out": str(tmp_path / "again"), "export": "unused",
                                "params": {"source": str(tmp_path / "source"), "edges": "pdg",
                                           "cache": str(tmp_path / "cache")}}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["build.py", "--spec", str(spec)])
    module.main()
    assert built(tmp_path / "again")["stmt"]["num_nodes"] == 4


def test_other_granularities_and_edge_names_stop_the_build(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="decisions.md"):
        run(tmp_path, monkeypatch, FakeJoern(), granularity="expression")
    with pytest.raises(SystemExit, match="params.edges"):
        run(tmp_path, monkeypatch, FakeJoern(), name="x", edges="ast")
