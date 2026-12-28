"""The graph viewer (tools/graph-viewer): a small graph holding every node type the study builds, in the builders'
pickle format, is drawn, and the page it writes is read back. test_ms_view_command.py checks the harness side."""

import json
import pickle
import re
import sys

import pytest

from modelstudy.config import STUDY

np = pytest.importorskip("numpy")
sys.path.insert(0, str(STUDY / "tools" / "graph-viewer"))
sys.path.insert(0, str(STUDY / "representations" / "code-lines"))
import graphview as gv  # noqa: E402
import lines as L  # noqa: E402
import page  # noqa: E402
import view  # noqa: E402

PR_RISK_MAIN = STUDY.parents[1] / "PR_Risk_Main"
METHOD_COLUMNS = 39
TEXTS = {"model": "microsoft/codebert-base", "max_length": 128, "code_max_length": 512, "method_max_length": 512,
         "stmt_max_length": 64}
HEAD_A = ["class A {", "  int f() {", "    int x = 2;", "    return x;", "  }", "}"]


def edges(pairs):
    return {"edge_index": np.array(pairs, dtype=np.int64).reshape(-1, 2).T.copy()}


def both(graph, src, rel, dst, pairs):
    graph[(src, rel, dst)] = edges(pairs)
    graph[(dst, f"rev_{rel}", src)] = edges([(b, a) for a, b in pairs])


def stmt_row(changed=0, added=0, modified=0, distance=0, kinds=()):
    row = [changed, added, modified] + [float(distance == d) for d in range(3)]
    return row + [float(k in kinds) for k in L.KINDS]


def toy_graph(methods=True, lines=True, commits=2):
    """A graph with every node type of the study's line graphs, in the builders' format."""
    g = {"pr_number": 7, "repo_owner": "apache", "repo_name": "kafka", "label": 1, "graph_version": "6.0-code-nodes",
         "pr": {"x": np.ones((1, 13 + 768), np.float32), "num_nodes": 1, "pr_numbers": [7]},
         "commit": {"x": np.zeros((commits, 10 + 768), np.float32), "num_nodes": commits,
                    "shas": [f"{c}" * 40 for c in range(commits)], "owner_pr": [0] * commits},
         "file": {"x": np.zeros((2, 10 + 768), np.float32), "num_nodes": 2, "filenames": ["src/A.java", "src/B.java"],
                  "status": ["modified", "added"], "old_paths": [None, None], "owner_pr": [0, 0],
                  "patch": ["@@ -3 +3 @@\n-    return 1;\n+    int x = 2;", "+class B {}"]},
         "author": {"x": np.zeros((1, 8), np.float32), "num_nodes": 1, "identifiers": ["someone@example.com"],
                    "is_pr_author": [True], "owner_pr": [0]},
         "build": {"text_embeddings": dict(TEXTS), "extras": {},
                   "model_study": [{"step": "file-diff", "max_length": 512}]}}
    both(g, "file", "modified_by", "commit", [(0, 0), (1, commits - 1)])
    both(g, "commit", "belongs_to", "pr", [(c, 0) for c in range(commits)])
    both(g, "author", "authored", "commit", [(0, c) for c in range(commits)])
    both(g, "author", "created", "pr", [(0, 0)])
    if methods:
        x = np.zeros((2, METHOD_COLUMNS + 768), np.float32)
        x[1, 35] = 1                                           # change_added: method 1 is new
        g["method"] = {"x": x, "num_nodes": 2, "names": ["A.f()", "B.g()"], "file_index": np.array([0, 1]),
                       "span": np.array([[2, 5, 0, 0], [1, 1, 0, 0]]),
                       "before_span": np.array([[2, 4, 0, 0], [-1, -1, -1, -1]])}
        both(g, "method", "part_of", "file", [(0, 0), (1, 1)])
        g["build"]["extras"]["method_embedding_dim"] = 768
    if lines:
        numbers = [stmt_row(1, 1, 0, 0, ("local",)), stmt_row(0, 0, 0, 1, ("return",)), stmt_row(1, 1, 0, 0)]
        g["stmt"] = {"x": np.concatenate([np.array(numbers, np.float32), np.zeros((3, 768), np.float32)], axis=1),
                     "num_nodes": 3, "lines": np.array([3, 4, 1]), "method_index": np.array([0, 0, 1])}
        both(g, "stmt", "cfg", "stmt", [(0, 1)])
        both(g, "stmt", "in_method", "method", [(0, 0), (1, 0), (2, 1)])
        g["build"]["extras"]["node_types"] = {"stmt": {"columns": list(L.COLUMNS), "embedding": 768}}
        g["build"]["extras"]["edge_types"] = [["stmt", "cfg", "stmt"], ["stmt", "rev_cfg", "stmt"],
                                              ["stmt", "in_method", "method"], ["method", "rev_in_method", "stmt"]]
    return g


class Texts:
    """Stands in for the export: file A's head and base, nothing for B."""
    record = {"text": {"title": "Fix A", "body": "why"}, "commits": [{"sha": "0" * 40, "message": "first"}]}

    def head(self, f):
        return HEAD_A if f == 0 else None

    def base(self, f):
        return ["class A {", "  int f() {", "    return 1;", "  }", "}"] if f == 0 else None


def schema_module():
    return view.load_schema(str(PR_RISK_MAIN)) if (PR_RISK_MAIN / "HeterogeneousGraphBuilding").is_dir() else None


def test_the_schema_names_each_column_and_says_what_each_embedding_reads():
    graph = toy_graph()
    names = gv.columns(graph, schema_module())
    found = {n["type"]: n for n in gv.schema(graph, names)["nodes"]}
    assert list(found) == ["pr", "author", "commit", "file", "method", "stmt"]
    assert found["stmt"]["numbers"] == list(L.COLUMNS) and found["stmt"]["embedding"] == 768
    assert "64 tokens of the line's text" in found["stmt"]["embedding_text"]
    assert "512 tokens of the file's own diff" in found["file"]["embedding_text"]
    assert (len(found["pr"]["numbers"]), found["pr"]["embedding"]) == (13, 768)
    if schema_module() is not None:
        assert found["pr"]["numbers"][0] == "total_churn" and len(found["method"]["numbers"]) == METHOD_COLUMNS
    relations = {(e["src"], e["rel"], e["dst"]): e["count"] for e in gv.schema(graph, names)["edges"]}
    assert relations[("stmt", "cfg", "stmt")] == 1 and relations[("method", "rev_in_method", "stmt")] == 3


def test_without_pr_risk_main_an_embedding_is_still_told_from_the_numbers():
    graph = toy_graph()
    assert gv.split_width(graph, "pr", gv.columns(graph, None)) == (13, 768)
    assert gv.split_width(graph, "author", gv.columns(graph, None)) == (8, 0)


def test_a_version_is_described_by_what_it_adds_to_its_source():
    names = gv.columns(toy_graph(), schema_module())
    source = gv.schema(toy_graph(methods=True, lines=False), names)
    told = gv.changes(source, gv.schema(toy_graph(), names))
    assert told[0] == "adds lines: 3 in this PR, each with 21 numbers and a 768-value embedding"
    assert "adds stmt cfg stmt edges: 1, each with a rev_ copy the other way" in told
    assert gv.changes(source, source) == ["the same nodes, features and edges as its source"]


def test_the_overview_places_every_node_folds_long_layers_and_names_no_author():
    graph = toy_graph(commits=3)
    names = gv.columns(graph, schema_module())
    ov = gv.overview(graph, names, max_row_nodes=2)
    ids = {n["id"] for n in ov["nodes"]}
    assert all("x" in n and "row" in n for n in ov["nodes"])
    assert all(e["src"] in ids and e["dst"] in ids for e in ov["edges"])
    folded = [n for n in ov["nodes"] if n["index"] < 0]
    assert [n["label"] for n in folded] == ["+1 commits"]
    assert ov["notes"] == ["1 of 3 commits are drawn as one '+N' node per PR"]
    assert ov["rows"] == ["PR and authors", "commits", "files", "methods"]
    assert "someone@example.com" not in json.dumps(ov)
    assert next(n for n in ov["nodes"] if n["type"] == "author")["label"] == "author 1"
    method = next(n for n in ov["nodes"] if n["id"] == "method:1")
    assert method["children"] == 1
    if schema_module() is not None:                         # PR_Risk_Main names the columns that hold the state
        assert method["state"] == "added"


def test_a_clicked_node_shows_its_numbers_by_name_and_the_text_it_embeds():
    graph = toy_graph()
    names = gv.columns(graph, schema_module())
    author = gv.node_details(graph, names, "author", 0, Texts())
    assert ["identifier", "someone@example.com"] in author["facts"] and len(author["numbers"]) == 8
    method = gv.node_details(graph, names, "method", 0, Texts())
    assert method["text"]["body"].splitlines()[:3] == ["@@ -1,3 +1,4 @@", "   int f() {", "-    return 1;"]
    assert gv.node_details(graph, names, "commit", 0, Texts())["text"]["body"] == "first"
    assert gv.node_details(graph, names, "file", 0, Texts())["text"]["code"] is True


def test_line_nodes_are_grouped_by_method_with_their_code_and_edges():
    graph = toy_graph()
    view_ = gv.line_view(graph, gv.columns(graph, schema_module()), None, Texts())
    assert view_["count"] == 3 and view_["distance"] == [0, 1, 0] and view_["added"] == [1, 0, 1]
    assert view_["in_version"] == ["cfg"] and view_["edges"] == {"cfg": [[0, 1]]} and not view_["from_store"]
    first = view_["groups"][0]
    assert (first["title"], first["nodes"], first["show"], first["changed"]) == ("f() in A.java", [0, 1], [[2, 5]], 1)
    assert view_["text"][0][3] == "    int x = 2;" and view_["kinds"][view_["kind"][1][0]] == "return"


def test_the_line_store_adds_the_other_edge_kinds_only_when_it_holds_these_lines():
    graph = toy_graph()
    names = gv.columns(graph, schema_module())
    store = {"keys": np.array([[0, 3], [0, 4], [1, 1]]), "edges": {k: np.array([[0], [1]]) for k in L.EDGE_KINDS}}
    full = gv.line_view(graph, names, store, Texts())
    assert full["from_store"] and full["available"] == ["cfg", "cdg", "ddg"] and full["in_version"] == ["cfg"]
    assert full["file"] == [0, 0, 1]
    other = {"keys": np.array([[0, 9], [0, 4], [1, 1]]), "edges": store["edges"]}
    assert not gv.line_view(graph, names, other, Texts())["from_store"]


def test_ast_nodes_become_one_tree_per_method():
    graph = toy_graph(lines=False)
    actions = np.zeros((3, 10), np.float32)
    actions[[0, 1, 2], [0, 1, 0]] = 1                          # unchanged, inserted, unchanged
    graph["ast"] = {"x": actions, "num_nodes": 3, "kind": np.array([1, 2, 1])}
    both(graph, "ast", "child_of", "ast", [(1, 0), (2, 0)])
    both(graph, "ast", "in_method", "method", [(0, 0), (1, 0), (2, 0)])
    tree = gv.ast_view(graph, gv.columns(graph, schema_module()), ["<unknown>", "method_declaration", "identifier"])
    method = tree["methods"][0]
    assert (method["method"], method["total"], method["roots"], method["changed"]) == (0, 3, 1, 1)
    root = next(n for n in method["nodes"] if n["parent"] == -1)
    assert root["kind"] == "method decl" and root["y"] == 0
    assert {n["action"] for n in method["nodes"]} == {"unchanged", "inserted"}


def test_the_page_keeps_its_data_inside_its_script():
    data = {"title": "a <b> title", "texts": ["</script><!-- and <script>"], "versions": []}
    html = page.render(data)
    found = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S).group(1)
    assert json.loads(found) == data and "</script><!--" not in found and "a &lt;b&gt; title" in html


def write_build(folder, key, graph, name="graphs"):
    """A build folder as GraphWriter leaves it: the pickle under graphs/<repo>/, and index.csv."""
    repo, _, pr = key.partition("#")
    path = folder / name / repo.replace("/", "_") / f"PR_{pr}.pkl"
    path.parent.mkdir(parents=True)
    with open(path, "wb") as f:
        pickle.dump(graph, f)
    (folder / "index.csv").write_text(f"key,status,file\n{key},ok,{path.relative_to(folder).as_posix()}\n",
                                      encoding="utf-8")


def test_a_page_draws_every_version_of_a_pr_with_its_line_store(tmp_path):
    key = "apache/kafka#7"
    reps = tmp_path / "reps"
    write_build(reps / "methods-1", key, toy_graph(lines=False))
    lines_graph = toy_graph()
    lines_graph["build"]["model_study"].append({"step": "code-graph", "edges": ["cfg"], "lines": "code-lines-1"})
    write_build(reps / "code-graph-1", key, lines_graph)
    write_build(reps / "code-lines-1", key, {"keys": np.array([[0, 3], [0, 4], [1, 1]]),
                                             "edges": {k: np.array([[0], [1]]) for k in L.EDGE_KINDS}}, name="lines")
    (reps / "pr-extras-1").mkdir()
    (reps / "pr-extras-1" / "index.csv").write_text(
        f"key,status,file\n{key},ok,{(reps / 'code-graph-1' / 'graphs' / 'apache_kafka' / 'PR_7.pkl').as_posix()}\n",
        encoding="utf-8")
    out = tmp_path / "PR_7.html"
    entry = {"builder": "b", "about": "", "params": {}, "inputs": {}, "built": True}
    spec = {"kind": "view", "export": None, "pr_risk_main": str(PR_RISK_MAIN), "experiment": {"name": "t"},
            "prs": [{"key": key, "out": str(out)}],
            "versions": [{**entry, "name": "methods", "sources": [], "folder": str(reps / "methods-1"), "graphs": "x"},
                         {**entry, "name": "lines", "sources": ["methods"], "folder": str(reps / "code-lines-1"),
                          "graphs": None},
                         {**entry, "name": "cfg", "sources": ["methods", "lines"], "folder": str(reps / "code-graph-1"),
                          "graphs": "x"},
                         {**entry, "name": "cfg-extras", "sources": ["cfg"], "folder": str(reps / "pr-extras-1"),
                          "graphs": "x"},
                         {**entry, "name": "later", "sources": ["cfg"], "folder": str(reps / "nothing"), "built": False,
                          "graphs": None}]}
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    assert view.main(["--spec", str(tmp_path / "spec.json")]) == 0
    text = out.read_text(encoding="utf-8")
    data = json.loads(re.search(r'id="data">(.*?)</script>', text, re.S).group(1))
    states = {v["name"]: v["state"] for v in data["versions"]}
    assert states == {"methods": "drawn", "lines": "not a graph", "cfg": "drawn", "cfg-extras": "same",
                      "later": "not built"}
    cfg = next(v for v in data["versions"] if v["name"] == "cfg")
    assert cfg["compared_with"] == "methods" and cfg["changes"][0].startswith("adds lines: 3")
    assert cfg["lines"]["from_store"] and cfg["lines"]["available"] == ["cfg", "cdg", "ddg"]
    assert next(v for v in data["versions"] if v["name"] == "cfg-extras")["same_as"] == "cfg"
    assert "someone@example.com" not in json.dumps([v.get("overview") for v in data["versions"]])
