"""Phase 6: line nodes from Joern (code-lines) and the graphs made from them (code-graph).

The rules are checked on a real Joern 2.0.329 export of a small Java class (fixtures/code-lines), and the two builders
run end to end with stand-ins for Joern, the corpus export and CodeBERT, so no test needs Joern or PyTorch.
"""

import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

STUDY = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "code-lines"
sys.path.insert(0, str(STUDY / "representations" / "code-lines"))
import joern  # noqa: E402
import lines as L  # noqa: E402

from mskit import graphs  # noqa: E402
from mskit.outputs import write_index  # noqa: E402
from mskit.spec import read_csv  # noqa: E402

PATH = "src/demo/Foo.java"
SOURCE = (FIXTURE / "Foo.java").read_text(encoding="utf-8").split("\n")


def fixture_rows(name="p1/0/Foo.java"):
    """export.sc's real output for the first copy of Foo.java, under another file name if asked."""
    rows, keep = [], False
    for row in (FIXTURE / "export.tsv").read_text(encoding="utf-8").splitlines():
        if row.startswith("M\t"):
            keep = row.split("\t")[2] == "p1/0/Foo.java"
            row = row.replace("p1/0/Foo.java", name)
        if keep:
            rows.append(row)
    return rows


def foo():
    return L.read_export(fixture_rows())["p1/0/Foo.java"]


# --------------------------------------------------------------------------- the rules
def test_statement_lines_leave_out_comments_braces_and_joerns_own_nodes():
    kinds, _ = L.file_lines(foo())
    assert sorted(kinds) == [5, 6, 7, 8, 10, 12, 14, 15]       # 9 is a comment, 11, 13 and 16 are braces
    assert kinds[7] >= {"loop", "local"} and "if" in kinds[8] and kinds[10] == {"jump"}
    assert kinds[15] >= {"return", "call"} and kinds[5] == {"parameter"}


def test_edges_join_lines_and_control_flow_passes_through_joerns_rewritten_loop():
    _, edges = L.file_lines(foo())
    assert {(12, 7), (10, 7), (7, 14)} <= edges["cfg"]          # back edges and the exit, through iterator calls
    assert edges["cdg"] == {(7, 8), (8, 10), (8, 12)}
    assert {(6, 12), (12, 14), (14, 15)} <= edges["ddg"]
    assert all(a != b for kind in L.EDGE_KINDS for a, b in edges[kind])
    assert not any(b == 5 for _, b in edges["ddg"])              # nothing flows into the header's exit nodes


def test_the_neighbourhood_counts_steps_both_ways_over_every_kind():
    _, edges = L.file_lines(foo())
    distance = L.neighbourhood({8}, edges, 2)
    assert distance[8] == 0 and distance[7] == 1 and distance[12] == 1 and distance[5] == 1
    assert distance[14] == 2 and distance[15] == 2                      # 15 through the parameter line 5
    assert 15 not in L.neighbourhood({10}, edges, 2)                    # three steps from line 10
    assert L.neighbourhood({8}, edges, 0) == {8: 0}


def test_changed_lines_are_added_or_modified_as_git_groups_them():
    patch = "\n".join([
        "diff --git a/src/A.java b/src/B.java", "similarity index 90%",
        "rename from src/A.java", "rename to src/B.java",
        "--- a/src/A.java", "+++ b/src/B.java", "@@ -1,6 +1,7 @@", " a", "-b", "+B", " c", "+new", " d",
        "-gone", " e"])
    assert L.change_kinds(patch) == {"src/B.java": {2: "modified", 4: "added"}}
    assert L.change_kinds("") == {}


def method_store(spans, scope_file=None):
    """A method store with the given head spans [(file index, first, last)], and a file scope node if asked."""
    rows = [(f, a, b, 0.0) for f, a, b in spans] + ([(scope_file, 1, 400, 1.0)] if scope_file is not None else [])
    x = np.zeros((len(rows), 39 + 4), dtype=np.float32)
    x[:, L.SCOPE_FLAG] = [r[3] for r in rows]
    return {"num_nodes": len(rows), "x": x, "file_index": np.array([r[0] for r in rows]),
            "span": np.array([[r[1], r[2], 0, 0] for r in rows])}


def test_a_line_belongs_to_its_innermost_method_then_to_the_file_scope():
    table = L.owner_table(method_store([(0, 5, 16), (0, 8, 10), (1, 3, 9)], scope_file=0))
    assert L.owner_of(table, 0, 9) == 1 and L.owner_of(table, 0, 12) == 0 and L.owner_of(table, 0, 40) == 3
    assert L.owner_of(table, 1, 4) == 2 and L.owner_of(table, 1, 40) == -1


def test_one_prs_lines_numbers_edges_and_the_lines_without_a_node():
    sources = {0: {"text": SOURCE, "changed": {8, 9, 12}, "marks": {8: "modified", 9: "modified", 12: "added"}}}
    found = L.pr_lines({0: foo()}, sources, L.owner_table(method_store([(0, 5, 16)])), 2)
    assert [line for _, line in found["keys"]] == [5, 6, 7, 8, 10, 12, 14, 15]
    row = dict(zip(L.COLUMNS, found["numbers"][3], strict=True))            # line 8
    assert row["changed"] == row["modified"] == row["distance_0"] == row["kind_if"] == 1.0 and row["added"] == 0.0
    assert dict(zip(L.COLUMNS, found["numbers"][5], strict=True))["added"] == 1.0    # line 12
    assert dict(zip(L.COLUMNS, found["numbers"][7], strict=True))["distance_2"] == 1.0   # line 15
    assert found["texts"][3] == "if (x > limit) {" and set(found["method_index"]) == {0}
    assert found["unmatched"] == [(0, 9, "comment")]
    assert (3, 4) in found["edges"]["cdg"]                                 # 8 -> 10, as positions


def test_what_a_line_without_a_node_is():
    assert [L.category(t) for t in ("  ", "// x", " * doc", "import a.b;", "@Override", "});", "int y")] == \
        ["blank", "comment", "comment", "import", "annotation", "punctuation", "other"]


# --------------------------------------------------------------------------- the builders, with stand-ins
class Words:
    """In place of CodeBERT: a token per word, and a vector made from the words that were read."""

    device = "cpu"

    def tokens(self, texts, max_length):
        return [[len(word) for word in text.split()][:max_length] for text in texts]

    def embed(self, ids):
        return np.stack([np.full(768, float(sum(row)), dtype=np.float32) for row in ids]) if ids else \
            np.zeros((0, 768), dtype=np.float32)


class FakeExport:
    """Two PRs: #1 changes lines 8, 9 and 12 of Foo.java, #2 changes no Java file."""

    def __init__(self, folder):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def records(self, keys):
        files = {"apache/kafka#1": [{"path": PATH, "language": "java", "status": "modified", "head_stored": True,
                                     "head_blob": "h1", "changed_head": [[8, 9], [12, 12]]}],
                 "apache/kafka#2": [{"path": "README.md", "language": "markdown", "status": "modified",
                                     "head_stored": True, "head_blob": "h2", "changed_head": [[1, 1]]}]}
        for key in keys:
            yield {"key": key, "change": {"status": "ok", "files": files[key]}}

    def blob(self, oid):
        return "\n".join(SOURCE).encode("utf-8")

    def patch(self, key):
        return "\n".join(["diff --git a/src/demo/Foo.java b/src/demo/Foo.java", "--- a/src/demo/Foo.java",
                          "+++ b/src/demo/Foo.java", "@@ -8,4 +8,5 @@", "-            if (x >= limit) {",
                          "+            if (x > limit) {", "+                // a comment",
                          "                 continue;",
                          "             }", "@@ -12,1 +12,1 @@"])


def builder(name, monkeypatch, **stand_ins):
    spec = importlib.util.spec_from_file_location("build_" + name.replace("-", "_"),
                                                  STUDY / "representations" / name / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key, value in stand_ins.items():
        monkeypatch.setattr(module, key, value)
    return module


def run(module, tmp_path, monkeypatch, name, **params):
    out, spec = tmp_path / name, tmp_path / f"{name}.json"
    spec.write_text(json.dumps({"out": str(out), "params": params, "export": str(tmp_path / "data" / "export")}),
                    encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["build.py", "--spec", str(spec)])
    module.main()
    return out


def method_graphs(folder):
    """A source build like graphs-methods: two PR graphs with file and method nodes."""
    folder.mkdir(parents=True)
    rows = []
    for pr, names, spans in ((1, [PATH], [(0, 5, 16), (0, 17, 23)]), (2, ["README.md"], [])):
        store = method_store(spans)
        store.update({"names": np.array(["m"] * store["num_nodes"]), "before_span": store["span"].copy()})
        graph = {"file": {"x": np.zeros((len(names), 778), dtype=np.float32), "num_nodes": len(names),
                          "filenames": names}, "method": store, "build": {"schema_digest": "s"}}
        path = folder / f"PR_{pr}.pkl"
        path.write_bytes(pickle.dumps(graph))
        rows.append({"key": f"apache/kafka#{pr}", "status": "ok", "file": str(path)})
    write_index(str(folder), rows)
    (folder / "build.json").write_text(json.dumps({"graphs": str(folder), "graph_builds": {}}), encoding="utf-8")
    return folder


def test_the_builders_make_line_nodes_once_and_graphs_for_each_variant(tmp_path, monkeypatch):
    home = tmp_path / "joern-cli"
    (home / "lib").mkdir(parents=True)
    (home / "lib" / "io.joern.joern-cli-2.0.329.jar").write_bytes(b"")
    monkeypatch.setenv("JOERN_HOME", str(home))
    calls = []

    def fake_joern(batch, home, java_home, work):
        calls.append([key for key, _ in batch])
        return {key: fixture_rows(joern.joern_name(key, files[0][0], files[0][1])) for key, files in batch}, {"m"}

    monkeypatch.setattr(joern, "run_batch", fake_joern)
    source = method_graphs(tmp_path / "methods")
    module = builder("code-lines", monkeypatch, CodeBert=Words, Export=FakeExport)
    out = run(module, tmp_path, monkeypatch, "lines", source=str(source), hops=2, max_length=64)
    assert calls == [["apache/kafka#1"]]                                  # PR 2 has no Java change
    made = json.loads((out / "build.json").read_text())
    assert made["stmt"]["lines"] == 8 and made["stmt"]["changed_lines"] == 3
    assert made["stmt"]["changed_lines_without_node"] == {"comment": 1}
    assert made["stmt"]["joern_invalid_cfg_methods"] == 1 and made["stmt"]["joern_read_prs"] == 1
    assert made["columns"] == list(L.COLUMNS)
    stores = {r["key"]: r for r in read_csv(str(out / "index.csv"))}
    with open(out / stores["apache/kafka#1"]["file"], "rb") as f:
        store = pickle.load(f)
    assert store["embedding"].shape == (8, 768) and store["edges"]["cdg"].shape == (2, 3)
    assert list(store["method_index"]) == [0] * 8

    again = run(module, tmp_path, monkeypatch, "lines-again", source=str(source), hops=2, max_length=64)
    assert len(calls) == 1 and (again / "index.csv").is_file()            # Joern's output came from the cache

    graph_builder = builder("code-graph", monkeypatch)
    pdg = run(graph_builder, tmp_path, monkeypatch, "pdg", source=str(source), lines=str(out), edges=["cdg", "ddg"])
    rows = {r["key"]: r for r in read_csv(str(pdg / "index.csv"))}
    one = graphs.load_graph(str(pdg / rows["apache/kafka#1"]["file"]))
    two = graphs.load_graph(str(pdg / rows["apache/kafka#2"]["file"]))
    width = len(L.COLUMNS) + 768
    assert one["stmt"]["x"].shape == (8, width) and two["stmt"]["x"].shape == (0, width)
    assert one[("stmt", "cdg", "stmt")]["edge_index"].shape == (2, 3) and ("stmt", "cfg", "stmt") not in one
    ddg = one[("stmt", "ddg", "stmt")]["edge_index"]
    assert np.array_equal(one[("stmt", "rev_ddg", "stmt")]["edge_index"], ddg[::-1])
    assert one[("stmt", "in_method", "method")]["edge_index"].shape == (2, 8)
    extras = one["build"]["extras"]
    assert extras["node_types"]["stmt"]["columns"] == list(L.COLUMNS)
    assert ["stmt", "rev_cdg", "stmt"] in extras["edge_types"] and ["stmt", "cfg", "stmt"] not in extras["edge_types"]
    assert one["build"]["text_embeddings"]["stmt_max_length"] == 64
    cfg = run(graph_builder, tmp_path, monkeypatch, "cfg", source=str(source), lines=str(out), edges=["cfg"])
    assert json.loads((cfg / "build.json").read_text())["stmt"]["lines"] == 8


def test_only_one_node_per_line_is_built(tmp_path, monkeypatch):
    monkeypatch.setenv("JOERN_HOME", str(tmp_path))
    module = builder("code-lines", monkeypatch, CodeBert=Words, Export=FakeExport)
    with pytest.raises(SystemExit, match="decisions.md, 8"):
        run(module, tmp_path, monkeypatch, "lines", source=str(tmp_path), granularity="expression")
    assert os.environ["JOERN_HOME"] == str(tmp_path)


def test_joerns_invalid_control_flow_warnings_name_their_methods():
    log = ("2026-12-23 15:09:18.079 WARN CdgPass: Found CDG edge starting at BLOCK node. This is most likely caused by "
           "an invalid CFG. Method: org.apache.kafka.controller.ConfigurationControlManager.checkConfigResource:"
           "org.apache.kafka.common.requests.ApiError(org.apache.kafka.common.config.ConfigResource) number of "
           "outgoing CFG edges from BLOCK node: 2\n")
    assert joern.INVALID_CFG.findall(log * 2) == [
        "org.apache.kafka.controller.ConfigurationControlManager.checkConfigResource:"
        "org.apache.kafka.common.requests.ApiError(org.apache.kafka.common.config.ConfigResource)"] * 2
