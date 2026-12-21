"""The method-diff builder, with stand-ins for CodeBERT, the export, PR_Risk_Main's diff code and its Java parser."""

import difflib
import json
import pickle
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from mskit import graphs  # noqa: E402
from mskit.outputs import write_index  # noqa: E402
from mskit.spec import read_csv  # noqa: E402
from test_ms_builders import WIDTH, Words, builder  # noqa: E402

KEY = "apache/kafka#1"
BASE_A = b"import x;\nclass A {\n  int f() {\n    return 1;\n  }\n  int field = 4;\n}\n"
HEAD_A = (b"import x;\nclass A {\n  int f() {\n    return 2;\n  }\n  int g() {\n    return 3;\n  }\n"
          b"  int field = 5;\n}\n")
BASE_B = b"class B {\n  void h() {\n  }\n}\n"
FILES = ["src/A.java", "src/B.java"]


def file_diff(base, head, context=3):
    lines = list(difflib.unified_diff(base.splitlines(), head.splitlines(), n=context, lineterm=""))
    return "\n".join(lines[2:])


TOOLS = SimpleNamespace(decode=lambda blob: "" if blob is None else blob.decode("utf-8"), file_diff=file_diff,
                        embeddable=lambda diff: diff if diff.strip() else "")


def method(first, last, scope=False):
    return SimpleNamespace(is_file_scope=scope, span=SimpleNamespace(start_line=first, end_line=last,
                                                                      start_byte=first * 100, end_byte=last * 100 + 99))


class Finder:
    """In place of the Java parser: the methods of the two versions of A.java and of B.java's base."""

    def methods(self, source, path):
        found = {BASE_A: [method(3, 5), method(1, 7, True)],
                 HEAD_A: [method(3, 5), method(6, 8), method(1, 10, True)],
                 BASE_B: [method(2, 3), method(1, 4, True)]}
        return found.get(source, [])


class FakeExport:
    def __init__(self, folder):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def records(self, keys):
        row = lambda path, status, base, head, changed_base, changed_head: {   # noqa: E731
            "path": path, "old_path": None, "status": status, "base_blob": base, "head_blob": head,
            "base_stored": base is not None, "head_stored": head is not None, "changed_base": changed_base,
            "changed_head": changed_head}
        change = {"status": "ok", "base": "b" * 40, "head": "c" * 40,
                  "files": [row(FILES[0], "modified", "a1", "a2", [[4, 4], [6, 6]], [[4, 4], [6, 8], [9, 9]]),
                            row(FILES[1], "removed", "b1", None, [[2, 3]], [])]}
        for key in sorted(keys):
            yield {"key": key, "change": change}

    def blob(self, oid):
        return {"a1": BASE_A, "a2": HEAD_A, "b1": BASE_B}.get(oid)


def numbers(rows):
    x = np.zeros((len(rows), 39), dtype=np.float32)
    for i, (_, scope) in enumerate(rows):
        x[i, 0] = i + 1
        x[i, 21] = 1 if scope else 0
    return x


def edge(pairs):
    return {"edge_index": np.array(pairs, dtype=np.int64).reshape(-1, 2).T}


def source_graph(filenames, stage2=False):
    """A source graph (empty method store), or a Stage 2 one with the method nodes of the fixture."""
    build = graphs.record_texts({"config": {"repo": "apache/kafka"}, "base": "b" * 40, "head": "c" * 40}, max_length=2)
    graph = {"pr": {"x": np.ones((1, 13 + WIDTH), dtype=np.float32)},
             "file": {"x": np.zeros((len(filenames), 10 + WIDTH), dtype=np.float32), "patch": [""] * len(filenames),
                      "filenames": filenames},
             "ast": {"x": np.zeros((0, 10), dtype=np.float32), "num_nodes": 0},
             ("method", "part_of", "file"): edge([]), ("file", "rev_part_of", "method"): edge([]),
             "build": build,
             "method": {"x": np.zeros((0, 39), dtype=np.float32), "num_nodes": 0, "names": [],
                        "file_index": np.zeros(0, dtype=np.int32), "span": np.zeros((0, 4), dtype=np.int32),
                        "before_span": np.zeros((0, 4), dtype=np.int32), "degraded": np.zeros(0, dtype=np.uint8),
                        "tok_ptr": np.zeros(1, dtype=np.int32), "tok_idx": np.zeros(0, dtype=np.int32)}}
    if stage2:
        rows = [("A.f", False), ("A.g", False), ("<file-scope>", True), ("B.h", False)]
        absent = [-1, -1, -1, -1]
        graph["method"] = {
            "x": numbers(rows), "num_nodes": 4, "names": [name for name, _ in rows],
            "file_index": np.array([0, 0, 0, 1], dtype=np.int32),
            "span": np.array([[3, 5, 300, 599], [6, 8, 600, 899], [1, 10, 0, 999], absent], dtype=np.int32),
            "before_span": np.array([[3, 5, 300, 599], absent, [1, 7, 0, 799], [2, 3, 100, 399]], dtype=np.int32),
            "degraded": np.zeros(4, dtype=np.uint8), "tok_ptr": np.zeros(5, dtype=np.int32),
            "tok_idx": np.zeros(0, dtype=np.int32)}
        graph[("method", "part_of", "file")] = edge([(0, 0), (1, 0), (2, 0), (3, 1)])
        graph[("file", "rev_part_of", "method")] = edge([(0, 0), (0, 1), (0, 2), (1, 3)])
    return graph


def write_graph(folder, key, graph):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"PR_{key.partition('#')[2]}.pkl"
    path.write_bytes(pickle.dumps(graph))
    return path


def make_source(folder, filenames=FILES):
    path = write_graph(folder, KEY, source_graph(filenames))
    write_index(str(folder), [{"key": KEY, "status": "ok", "file": str(path)}])
    (folder / "build.json").write_text(json.dumps({"graphs": str(folder), "graph_builds": {".": {"b": 1}}}))
    return folder


def run(tmp_path, monkeypatch, source_files=FILES):
    source = make_source(tmp_path / "source", source_files)
    write_graph(tmp_path / "s9", KEY, source_graph(FILES, stage2=True))
    module = builder("method-diff", monkeypatch, CodeBert=Words, Export=FakeExport, MethodFinder=Finder,
                     clean_code_patch=lambda main: str.strip, diff_tools=lambda main: TOOLS)
    out = tmp_path / "out"
    spec = tmp_path / "spec.json"
    params = {"source": str(source), "methods": str(tmp_path / "s9"), "max_length": 6}
    spec.write_text(json.dumps({"out": str(out), "export": "unused", "params": params}), encoding="utf-8")
    monkeypatch.setenv("PRRISK_MAIN", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["build.py", "--spec", str(spec)])
    module.main()
    return out


def test_each_method_gets_the_embedding_of_its_own_diff(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch)
    row = read_csv(str(out / "index.csv"))[0]
    graph = graphs.load_graph(str(out / row["file"]))
    stage2 = source_graph(FILES, stage2=True)

    expected = [
        file_diff("  int f() {\n    return 1;\n  }", "  int f() {\n    return 2;\n  }"),           # modified
        file_diff("", "  int g() {\n    return 3;\n  }"),                                          # added
        file_diff("import x;\nclass A {\n  int field = 4;\n}", "import x;\nclass A {\n  int field = 5;\n}"),   # scope
        file_diff("  void h() {\n  }", ""),                                                        # removed
    ]
    words = Words()
    method = graph["method"]
    assert method["x"].shape == (4, 39 + WIDTH)
    assert np.array_equal(method["x"][:, :39], stage2["method"]["x"])
    assert np.array_equal(method["x"][:, 39:], words.embed(words.tokens([t.strip() for t in expected], 6)))
    assert method["names"] == stage2["method"]["names"]
    assert np.array_equal(method["span"], stage2["method"]["span"])
    assert np.array_equal(method["before_span"], stage2["method"]["before_span"])
    assert np.array_equal(method["tok_ptr"], np.zeros(5)) and len(method["tok_idx"]) == 0
    assert graph["ast"]["num_nodes"] == 0
    assert np.array_equal(graph[("method", "part_of", "file")]["edge_index"],
                          stage2[("method", "part_of", "file")]["edge_index"])
    assert np.array_equal(graph[("file", "rev_part_of", "method")]["edge_index"],
                          stage2[("file", "rev_part_of", "method")]["edge_index"])


def test_the_build_record_and_counts_say_what_was_done(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch)
    graph = graphs.load_graph(str(out / read_csv(str(out / "index.csv"))[0]["file"]))
    record = graph["build"]
    assert record["extras"] == {"method_embedding_dim": WIDTH}
    assert record["text_embeddings"]["method_max_length"] == 6
    assert record["text_embeddings"]["max_length"] == 2
    assert record["config"]["text_embeddings"] == record["text_embeddings"]
    assert [step["step"] for step in record["model_study"]] == ["method-diff"]
    counts = json.loads((out / "build.json").read_text())["methods"]
    assert (counts["prs"], counts["methods"], counts["file_scope"]) == (1, 4, 1)
    assert counts["blank"] == 0
    assert counts["changed_lines_checked"] > 0 and counts["changed_lines_not_in_a_diff"] == 0


def test_a_pr_whose_files_differ_from_stage_2s_is_left_out_with_its_reason(tmp_path, monkeypatch):
    out = run(tmp_path, monkeypatch, source_files=[FILES[0], "src/Other.java"])
    row = read_csv(str(out / "index.csv"))[0]
    assert row["status"] == "file list differs from S9's" and not row["file"]
    assert not list((out / "graphs").rglob("PR_*.pkl"))
