"""Our own part of models/jitgnn, without PyTorch and mostly without Java and GumTree: reading commits, storing graphs,
the model's input tables and the adapter's edits. check.py in the model's folder compares the rest with the authors'
code."""
import csv
import importlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

MODEL = Path(__file__).resolve().parents[1] / "models" / "jitgnn"
MODULES = ("fetch_upstream", "graphs", "inputs", "trees", "jitgnn", "api", "train", "check", "sample")
GUMTREE = MODEL / "upstream" / "gumtree-3.0.0" / "lib" / "gumtree.jar"


@pytest.fixture
def model(monkeypatch):
    """Import one of the model's modules. Other models have modules of the same names, so none of them stays."""
    for name in MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(MODEL))
    yield importlib.import_module
    for name in MODULES:
        sys.modules.pop(name, None)


def side(graphs, *nodes):
    """Nodes as (label, parent, changed)."""
    labels, parent, changed = zip(*nodes, strict=True) if nodes else ((), (), ())
    numbers = np.arange(len(nodes), dtype=np.int32)
    return graphs.Side(list(labels), np.array(parent, np.int32), numbers, numbers + 1, np.array(changed, np.uint8))


def git(folder, *args):
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", "-C", str(folder), *identity, *args], check=True, capture_output=True,
                          text=True).stdout.strip()


@pytest.fixture
def history(tmp_path):
    """A clone with a few commits: {name: commit}."""
    clone = tmp_path / "clones" / "kafka_repo"
    clone.mkdir(parents=True)
    git(clone, "init", "-q", "-b", "main")
    long = "class B {\n" + "".join(f"    int field{i};\n" for i in range(20)) + "}\n"
    commits = {}

    def commit(name, **files):
        for path, text in files.items():
            path = clone / path.replace("_", ".")
            path.unlink() if text is None else path.write_text(text, encoding="utf-8", newline="")
        git(clone, "add", "-A")
        git(clone, "commit", "-q", "-m", name)
        commits[name] = git(clone, "rev-parse", "HEAD")

    commit("add", A_java="class A {}\n", B_java=long, notes_txt="nothing\n")
    commit("change", A_java="class A { int ä; }\n", notes_txt="more\n")
    git(clone, "mv", "B.java", "C.java")
    commit("rename", C_java=long.replace("field3;", "other;"))
    git(clone, "checkout", "-q", "-b", "side", commits["change"])
    commit("delete", A_java=None)
    git(clone, "checkout", "-q", "main")
    git(clone, "merge", "-q", "--no-ff", "-m", "merge", "side")
    commits["merge"] = git(clone, "rev-parse", "HEAD")
    return clone, commits


def test_a_commits_java_files_are_read_as_the_authors_read_them(model, history, tmp_path):
    graphs, (folder, commits) = model("graphs"), history
    old = tmp_path / "old"                                                  # a second clone, with a commit of its own
    old.mkdir()
    git(old, "init", "-q")
    (old / "Old.java").write_text("class Old {}\n", encoding="utf-8", newline="")
    git(old, "add", "-A")
    git(old, "commit", "-q", "-m", "old")
    commits = {**commits, "old": git(old, "rev-parse", "HEAD")}
    project = graphs.Project([folder, old])
    found = project.changes([*commits.values(), "f" * 40])
    assert "f" * 40 not in found                                            # in no clone
    texts = {name: {path: (project.text(a), project.text(b)) for path, a, b in found[c]} for name, c in commits.items()}
    assert "+class Old {}" in project.show(commits["old"])
    project.close()
    assert texts["old"] == {"Old.java": ("", "class Old {}\n")}
    assert texts["add"]["A.java"] == ("", "class A {}\n") and set(texts["add"]) == {"A.java", "B.java"}
    assert texts["change"] == {"A.java": ("class A {}\n", "class A { int ä; }\n")}
    assert set(texts["rename"]) == {"C.java"}                               # one renamed file, not two
    assert "field3;" in texts["rename"]["C.java"][0] and "other;" in texts["rename"]["C.java"][1]
    assert texts["delete"] == {"A.java": ("class A { int ä; }\n", "")}
    assert texts["merge"] == {}


def test_clones_are_found_by_their_usual_names(model, tmp_path, monkeypatch):
    graphs = model("graphs")
    for name in ("kafka_repo", "hadoop", "hadoop-hdfs.git"):
        (tmp_path / name).mkdir()
    assert graphs.find_clones([tmp_path], "kafka") == [tmp_path / "kafka_repo"]
    assert graphs.find_clones([tmp_path], "hadoop-hdfs") == [tmp_path / "hadoop-hdfs.git", tmp_path / "hadoop"]
    assert graphs.find_clones([tmp_path], "hadoop") == [tmp_path / "hadoop"]
    assert graphs.find_clones([tmp_path], "hive") == []
    monkeypatch.setenv("JITGNN_CLONES", str(tmp_path))
    assert graphs.clone_folders() == [tmp_path]
    monkeypatch.delenv("JITGNN_CLONES")
    with pytest.raises(SystemExit, match="JITGNN_CLONES"):
        graphs.clone_folders()


def test_graphs_are_built_in_parts_and_a_second_run_keeps_them(model, history, tmp_path, monkeypatch):
    graphs, inputs, (folder, commits) = model("graphs"), model("inputs"), history
    asked = []

    class Fake:
        def __init__(self, threads, memory):
            self.memory = memory

        def stream(self, pairs):
            """The last files first, as they may come. One node per version, or none for an empty one."""
            pairs = list(pairs)
            asked.append(len(pairs))
            for n, pair in reversed(list(enumerate(pairs))):
                if "ä" in pair[0] and self.memory < 2:
                    yield n, graphs.NO_MEMORY, None, None
                elif "field0" in pair[0] + pair[1] and not pair[0]:
                    yield n, graphs.SYNTAX_ERROR, None, None
                else:
                    yield n, graphs.GOOD, *(side(graphs, (f"File: size{len(t)}", -1, 1)) if t else side(graphs)
                                            for t in pair)

    monkeypatch.setattr(graphs, "AstDiff", Fake)
    monkeypatch.setattr(graphs, "PART", 2)
    names = [commits[n] for n in ("add", "merge", "change", "delete")] + ["f" * 40]
    out = tmp_path / "graphs" / "kafka"
    counts = graphs.build(names, [folder], out, 1, 1, say=lambda *a, **k: None)
    assert (counts["parts"], counts["commits"], counts["missing"], counts["files"]) == (2, 3, 1, 2)
    assert counts["syntax errors"] == counts["needed more memory"] == counts["parts left for another run"] == 1
    assert sorted(p.name for p in out.iterdir()) == ["0000.npz", "0002.npz"]
    counts = graphs.build(names, [folder], out, 1, 2, say=lambda *a, **k: None)
    assert counts["kept"] == 2 and counts["parts"] == 1 and asked == [4, 2]

    found = inputs.Graphs().load(out)
    assert found.missing == ["f" * 40] and found.unread == 1 and set(found.where) == set(names)
    assert found.commit(commits["merge"]) is None and found.commit("f" * 40) is None and found.commit("0" * 40) is None
    before, after, table = found.commit(commits["add"])                     # A.java is new, B.java was not read
    words = list(found.word)
    assert [words[i] for i in table.places[table.ends[before.label[0]]:table.ends[before.label[0] + 1]]] == ["None"]
    assert before.changed.tolist() == [0] and after.changed.tolist() == [1]


# ------------------------------------------------------------------------------------------ the input tables
def table_by_hand(graph, labels, vocabulary):
    """features() and links() written out node by node, from the description in the authors' data code."""
    n = len(labels)
    words, linked = np.zeros((n + 1, len(vocabulary) + 2)), np.zeros((n + 1, n + 1))
    for i, (label, red) in enumerate(zip(labels, graph.changed, strict=True)):
        for word in set(label.replace(":", " ").split()) & set(vocabulary):
            words[i, vocabulary.index(word)] = 1
        words[i, len(vocabulary)] = red
        if graph.parent[i] >= 0:
            linked[i, graph.parent[i]] = linked[graph.parent[i], i] = 1
    words[n, -1] = 1
    linked[n, :n] = 1
    linked += np.eye(n + 1)
    return [t / np.maximum(t.sum(axis=1, keepdims=True), 1e-9) for t in (words, linked)]


def dense(table):
    full = np.zeros(table.shape)
    np.add.at(full, (table.row, table.column), table.value)
    assert sorted(zip(table.row, table.column, strict=True)) == list(zip(table.row, table.column, strict=True))
    return full


def test_the_tables_say_what_the_authors_tables_say(model):
    inputs = model("inputs")
    labels = ["Block", "SimpleName: offset", "ReturnStatement", "SimpleName: count", "a", "InfixExpression: offset"]
    vocabulary = ["Block", "ReturnStatement", "SimpleName", "offset"]       # count and InfixExpression are too rare
    graph = inputs.Graph(np.array([0, 1, 2, 3, 4, 5]), np.array([-1, 0, 0, 2, -1, 4]), np.array([0, 1, 1, 0, 0, 1]))
    place = {w: i for i, w in enumerate(vocabulary)}
    table = inputs.table_of(labels, place.get)
    words, linked = table_by_hand(graph, labels, vocabulary)
    assert np.allclose(dense(inputs.features(graph, table, len(vocabulary))), words)
    assert np.allclose(dense(inputs.links(graph)), linked)
    assert words[4].sum() == 0                                              # no known word, not changed: an empty row
    assert np.allclose(inputs.scaled([3, 1] + [0] * 10), [0.75, 0.25] + [0] * 10) and not inputs.scaled([0] * 12).any()


def test_files_are_put_side_by_side_and_an_empty_version_gets_one_node(model):
    inputs = model("inputs")
    nothing = np.empty(0, np.int32)
    files = [(np.array([4, 5]), np.array([-1, 0]), np.array([0, 1])), (nothing, nothing, nothing),
             (np.array([6, 7]), np.array([-1, 0]), np.array([1, 1]))]
    graph = inputs.whole_graph(files, 9)
    assert graph.label.tolist() == [4, 5, 9, 6, 7] and graph.parent.tolist() == [-1, 0, -1, -1, 3]
    assert graph.changed.tolist() == [0, 1, 0, 1, 1]
    large = inputs.Graph(np.zeros(19_001), None, None)
    assert inputs.too_large(large, graph) and not inputs.too_large(graph, graph)


def test_the_vocabulary_counts_nodes_and_keeps_the_most_frequent_words(model, tmp_path):
    graphs, inputs = model("graphs"), model("inputs")
    after = side(graphs, ("Block", -1, 1), ("SimpleName: zeta", 0, 1), ("SimpleName: alpha alpha", 0, 1), ("x", 0, 1))
    graphs.write_part(tmp_path / "0000.npz", ["one", "two"], [], [(0, "A.java", 0, side(graphs), after),
                                                                  (1, "A.java", 0, side(graphs), after)])
    found = inputs.Graphs().load(tmp_path)
    # one commit: SimpleName 2 nodes, the others 1 each (None is the empty version). Equal counts go by the alphabet
    assert found.learn_words(["one"], size=3) == ["Block", "None", "SimpleName"]
    assert found.learn_words(["one", "two"], size=99) == ["Block", "None", "SimpleName", "alpha", "zeta"]
    found.use(["SimpleName", "zeta"])
    _, graph, table = found.commit("two")
    words = dense(inputs.features(graph, table, 2))[:, :2]
    assert np.allclose(words, [[0, 0], [1 / 3, 1 / 3], [0.5, 0], [0, 0], [0, 0]])
    with pytest.raises(RuntimeError, match="set already"):
        found.use([])


# ------------------------------------------------------------------------------------------ the adapter
def words_as_tree(graphs, text, changed):
    """A stand-in for GumTree's tree: the first word of a file is the parent of the others."""
    words = text.replace("{", " ").replace("}", " ").replace(";", " ").split() if changed else []
    place, nodes = 0, []
    for i, word in enumerate(words):
        place = text.index(word, place)
        nodes.append((word, place, place + len(word), 0 if i else -1))
        place += len(word)
    numbers = [np.array(x, np.int32) for x in zip(*[n[1:] for n in nodes], strict=True)] or [np.empty(0, np.int32)] * 3
    return graphs.Side([n[0] for n in nodes], numbers[2], numbers[0], numbers[1], np.ones(len(nodes), np.uint8))


@pytest.fixture
def adapter(model, history, tmp_path, monkeypatch):
    """The adapter with stand-ins for GumTree and the trained model. The score is the share of linked nodes."""
    graphs, (folder, commits) = model("graphs"), history
    trees, inputs = model("trees"), model("inputs")

    class Fake:
        def __init__(self, threads):
            pass

        def many(self, pairs, task=graphs.GRAPHS):
            if task == graphs.ERRORS:                       # }} stands for code that the parser itself fails on
                return [None if "}}" in pair[1] else tuple(text.count("{{") for text in pair) for pair in pairs]
            return [[words_as_tree(graphs, text, a != b) for text in (a, b)] for a, b in pairs]

        def close(self):
            pass

    class Model:
        epoch, seen = 3, []

        def open(self, files, metrics):
            return trees.CommitGraph(files, {"class": 0, "int": 1, "b": 2}.get, metrics)

        def score(self, commit, edited=None):
            edited = edited or commit.edit([])
            self.seen.append((commit, edited, commit.tables(edited, 3)))
            return sum(ends.shape[1] for ends in edited.links) / 100

    monkeypatch.setattr(graphs, "AstDiff", Fake)
    score = Model()
    monkeypatch.setitem(sys.modules, "jitgnn", SimpleNamespace(Trained=lambda run, device, cores: score))
    data = tmp_path / "apachejit"
    (data / "projects").mkdir(parents=True)
    (data / "sets").mkdir()
    (tmp_path / "apachejit-fixes").mkdir()
    keys = [f"apache/kafka@{commits[n]}" for n in ("add", "change", "delete")]
    other = "apache/hive@" + "a" * 40
    rows = [{"key": k, "project": k[7:].split("@")[0], "commit": k.split("@")[1], "label": 1} for k in [*keys, other]]
    for place in (data, tmp_path / "apachejit-fixes"):
        (place / "instances.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (data / "sets" / "balanced_train.txt").write_text(keys[0] + "\n", encoding="utf-8")
    with open(data / "projects" / "apache_kafka.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["commit_id", "buggy", *inputs.METRICS])
        out.writerows([k.split("@")[1], "True", 5, 2, *range(10)] for k in keys)
    made = []

    def load(**options):
        made.append(model("api").load("run", str(tmp_path / "apachejit-fixes" / "instances.jsonl"),
                                      {"clones": [str(folder.parent)], **options}))
        return made[-1]

    yield load, keys, score
    for handler in made:
        handler.close()


def test_the_adapter_serves_commits_the_model_has_not_seen(adapter):
    load, keys, _ = adapter
    assert load().keys() == keys[1:]                                        # no training commit, no lost project
    assert load(trained_on=True).keys() == keys
    made = load()
    shown = made.instance(keys[1], "code", detail="full")["files"]
    assert [(f["path"], f["status"], f["after"]) for f in shown] == [("A.java", "M", "class A { int ä; }\n")]
    assert "+class A { int ä; }" in shown[0]["diff"] and "windows" not in made.instance(keys[1], "code")
    assert made.instance(keys[2], "code")["files"][0]["editable"] is False  # the commit deletes it
    for call in (lambda: load(edit="before"), lambda: made.instance(keys[1], "text"),
                 lambda: made.parses(keys[1], "graph", [[]])):
        with pytest.raises(ValueError):
            call()


def test_code_edits_reach_the_graphs_and_a_rewrite_moves_the_line_counts(adapter):
    load, keys, score = adapter
    made = load()
    rewrite = {"op": "rewrite", "file": 0, "text": "class A {\n    int b;\n    int c;\n}\n"}
    replace = {"op": "replace", "file": 0, "line": 1, "start": 14, "end": 15, "text": "b"}
    assert made.predict(keys[1], "code", [[], [rewrite], [replace]]) == [0.04, 0.06, 0.04]
    (same, *_), (new, *_), (token, *_) = score.seen
    assert [same.label(1, i) for i in range(4)] == ["class", "A", "int", "ä"]
    assert [new.label(1, i) for i in range(6)] == ["class", "A", "int", "b", "int", "c"]
    assert token.label(1, 3) == "b" and token.metrics == same.metrics
    assert list(same.metrics.values())[:3] == [5, 2, 0]
    assert list(new.metrics.values())[:3] == [5 + 4 - 1, 2, 0]              # four added lines instead of one
    broken, unreadable = {**rewrite, "text": "class {{"}, {**rewrite, "text": "class }}"}
    assert made.parses(keys[1], "code", [[], [rewrite], [broken], [unreadable]]) == [None, True, False, False]
    place, = made.locate(keys[1], "code", [replace])
    assert (place["file"], place["start_line"], place["side"]) == ("A.java", 1, "after")
    with pytest.raises(ValueError, match="cannot be edited"):
        made.predict(keys[2], "code", [[rewrite]])


def test_links_can_be_dropped_and_added_and_inputs_left_out(adapter):
    load, keys, score = adapter
    before, after = ["before", "parent_of", "before"], ["after", "parent_of", "after"]
    made = load(edit="all")
    assert [r["relation"] for r in made.info()["relations"]] == [before, after]
    shown = made.instance(keys[1], "graph", detail="full")
    assert shown["nodes"] == {"before": 2, "after": 4, "commit": 1}
    assert shown["edge_lists"] == {",".join(before): [[0, 1]], ",".join(after): [[0, 1], [0, 2], [0, 3]]}
    assert shown["labels"]["after"] == ["class", "A", "int", "ä"]
    drop = {"op": "drop_edge", "relation": after, "index": 1}
    add = {"op": "add_edge", "relation": after, "endpoints": [2, 3]}
    words = {"op": "mask_feature", "node_type": "commit", "node": 0, "unit": "words_after"}
    size = {"op": "mask_feature", "node_type": "commit", "node": 0, "unit": "size"}
    assert made.predict(keys[1], "graph", [[], [drop, add], [drop, drop], [words, size]]) == [0.04, 0.04, 0.03, 0.04]
    plain, moved, _, silent = (tables for _, _, tables in score.seen)
    linked = [(dense(tables[3]) > 0)[:4, :4].astype(int).tolist() for tables in (plain, moved)]
    assert linked == [[[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]],
                      [[1, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 1]]]
    assert np.allclose(dense(plain[2])[:4, :4], [[0.5, 0, 0, 0.5], [0, 0, 0, 1], [0, 0.5, 0, 0.5], [0, 0, 0, 1]])
    assert np.allclose(dense(silent[2])[:4, :4], [[0, 0, 0, 1]] * 4)        # only the change marks are left
    assert np.allclose(dense(silent[0]), dense(plain[0]))                   # the other tree keeps its words
    assert plain[4][0] > 0 and not silent[4][:2].any() and silent[4].sum() == pytest.approx(1)
    dropped, *both = made.locate(keys[1], "graph", [drop]) + made.locate(keys[1], "graph", [add, size])
    assert dropped == {"file": "A.java", "start_line": 1, "end_line": 1, "side": "after", "node": "int"}
    assert [place["node"] for place in both] == ["int", "ä"]


def test_a_run_offers_the_links_it_says(adapter):
    load, keys, _ = adapter
    made = load()                                                           # the tree after the commit only
    assert [r["relation"][0] for r in made.info()["relations"]] == ["after"]
    assert list(made.instance(keys[1], "graph", detail="full")["edge_lists"]) == ["after,parent_of,after"]
    after = ["after", "parent_of", "after"]
    for edit in ({"op": "drop_edge", "relation": ["before", "parent_of", "before"], "index": 0},
                 {"op": "drop_edge", "relation": after, "index": 3},
                 {"op": "drop_edge", "relation": after, "index": -1},
                 {"op": "add_edge", "relation": after, "endpoints": [1, 1]},
                 {"op": "add_edge", "relation": after, "endpoints": [0, 4]},
                 {"op": "mask_feature", "node_type": "commit", "node": 0, "unit": "author"},
                 {"op": "drop_edge", "relation": ["file", "has", "line"], "index": 0}):
        with pytest.raises(ValueError):
            made.predict(keys[1], "graph", [[edit]])
    assert made.predict(keys[2], "graph", [[]]) == [0.03]                   # the deleted file: only the tree before


def test_lambda_is_chosen_on_flagged_validation_commits_only(model, tmp_path):
    sample = model("sample")
    rows = [("validation", "v1", 0.5), ("validation", "v2", 0.49), ("test", "t1", 0.9), ("validation", "v3", 0.8)]
    (tmp_path / "predictions.csv").write_text(
        "set,commit,label,score\n" + "".join(f"{s},{c},1,{p}\n" for s, c, p in rows), encoding="utf-8")
    (tmp_path / "instances.jsonl").write_text(
        "".join(json.dumps({"key": f"apache/kafka@{c}", "commit": c}) + "\n" for _, c, _ in rows), encoding="utf-8")
    assert sample.flagged(tmp_path, tmp_path / "instances.jsonl") == ["apache/kafka@v1", "apache/kafka@v3"]


def test_lines_are_found_from_the_positions_that_java_counts(model):
    api = model("api")
    text = "a\n\U0001f600b\nc"
    assert [api.line_at(text, i) for i in (0, 2, 4, 6)] == [1, 2, 2, 3]     # the smiley counts as two
    assert [api.line_at("ab\ncd\n", i) for i in (0, 2, 3, 5)] == [1, 1, 2, 2]


@pytest.mark.skipif(not (shutil.which("java") and GUMTREE.is_file()), reason="needs Java and GumTree")
def test_many_threads_give_the_graphs_of_one(model):
    """GumTree makes its types of nodes when it first meets them, and two threads can make the same one twice. Then
    equal code looks changed. This hits the first files after a start, so start a few times."""
    graphs = model("graphs")
    text = """class A { int f = %d; @Deprecated void m(int a, String... b) throws Exception {
        if (a > f && b != null) { f++; } else { for (int i = 0; i < a; i++) { while (true) { break; } } }
        try { synchronized (this) { b[0] = a == 1 ? "x" : (String) new Object(); } } catch (Exception e) { throw e; }
        switch (a) { case 1: return; default: assert a > 0; } Runnable r = () -> m(2); r.run(); %s } }"""
    pairs = [(text % (n, ""), text % (n, "f = 3;")) for n in range(16)]

    def graphs_of(threads):
        diff = graphs.AstDiff(threads, 1)
        found = [[(s.labels, s.parent.tolist(), s.changed.tolist()) for s in sides] for sides in diff.many(pairs)]
        diff.close()
        return found

    one = graphs_of(1)
    assert all(sum(after[2]) and not sum(before[2]) for before, after in one)       # only the added statement
    assert all(graphs_of(8) == one for _ in range(3))


REWRITTEN = ("""import java.util.List;
/** Counts. */
public class Counter implements Runnable {
  private static final String NAME = "a  counter, é", EMPTY = "";
  private int n = 0;
  public int add(List<Integer> values, int from) {
    int sum = from;
    for (Integer value : values) {
      if (value != null && value > 0) { sum += value; } else { skipped(value, EMPTY); }
    }
    log.info(NAME + sum);
    return sum;
  }
  void skipped(Integer value, String why) { n++; }
  @Override public void run() { add(null, 1); }
}
""", """import java.util.*;
public class Counter implements Runnable {
  private static final String NAME = "a  counter, è: ", EMPTY = "";
  private final Object lock = new Object() { @Override public String toString() { return "lock"; } };
  private long n = 0;
  public long add(Collection<Integer> values, long start) throws Error {
    long total = start;
    synchronized (lock) {
      for (Integer value : values) {
        if (value == null || value <= 0) { skipped(value, "not a number"); continue; }
        total += value;
      }
    }
    log.debug(NAME + total, n);
    return total;
  }
  @Override public void run() { add(List.of(), 1); }
  private void skipped(Integer value, String reason) { n++; if (value != null) { log.warn(reason); } }
}
""")


@pytest.mark.skipif(not (shutil.which("java") and GUMTREE.is_file()), reason="needs Java and GumTree")
def test_the_graphs_are_gumtrees_own(model):
    """AstDiff.java compares two subtrees with code of its own, because GumTree's is slow. Nothing else may change."""
    graphs, check = model("graphs"), model("check")
    pairs = [REWRITTEN, REWRITTEN[::-1]]
    diff = graphs.AstDiff(1, 1)
    ours = [[check.shape(s.labels, s.parent, s.changed) for s in sides] for sides in diff.many(pairs)]
    diff.close()
    assert all(sum(nodes.values()) > 20 for sides in ours for nodes, _ in sides)
    assert ours == [check.their_graphs(check.authors("gumtree"), *pair) for pair in pairs]


@pytest.mark.skipif(not (shutil.which("java") and GUMTREE.is_file()), reason="needs Java and GumTree")
def test_what_is_remembered_between_edits_of_a_file_changes_nothing(model):
    """From the second edit of a file on, AstDiff.java remembers what it found. A blank more at the end of the file
    before makes it a file that it was never asked about."""
    before, after = REWRITTEN
    texts = [after[:word.start()] + "value" + after[word.end():] for word in re.finditer(r"[a-zA-Z]\w+", after)]
    edits = [(file, text) for text in texts for file in (before, before.replace("sum", "total"))]
    diff = model("graphs").AstDiff(4, 1)
    remembered = diff.many(edits * 2)
    fresh = diff.many([(file + " " * n, text) for n, (file, text) in enumerate(edits, 1)])
    diff.close()
    graphs = [sides and [(s.labels, s.parent.tolist(), s.start.tolist(), s.changed.tolist()) for s in sides]
              for sides in remembered + fresh]
    assert len({str(graph) for graph in graphs}) > 40
    assert graphs[:len(edits)] == graphs[len(edits):-len(edits)] == graphs[-len(edits):]


@pytest.mark.skipif(not (shutil.which("java") and GUMTREE.is_file()), reason="needs Java and GumTree")
def test_a_java_that_died_is_started_again(model):
    diff = model("graphs").AstDiff(1, 1)
    first = diff.many([REWRITTEN])[0]
    diff.process.kill()
    diff.process.wait()
    assert diff.many([REWRITTEN])[0][0].labels == first[0].labels
    diff.close()


TWO_GRAPHS = ("""class Sketch extends Base {
  public static final long P = (1L << 31) - 1;
  Sketch(int rows, int columns, long total, long hash[], long table[][]) {
    this.rows = rows;
    this.columns = columns;
    this.eps = 2.0 / columns;
    this.sure = 1 - 1 / Math.pow(2, rows);
    this.hash = hash;
    this.table = table;
    this.total = total;
  }
  public static Sketch read(In in) throws Error {
    dis.readInt();
    }
  }""", """import C;
import B;
import Serializable;
class Sketch extends Base implements Serializable {
  private static final long P = (1L << 31) - 1;
  private Sketch() {
  }
  public static Sketch read(In in) throws Error {
    Sketch sketch = new Sketch();
    sketch.read0(in);
    return sketch;
  }
  private void read0(In in) throws Error {
    int version = dis.readInt();
    if (version != Version.V1.number()) {
      throw new Error("Unexpected version (" + version + ")");
    }
    this.total = dis.readLong();
    this.rows = dis.readInt();
    this.columns = dis.readInt();
  }""")


@pytest.mark.skipif(not (shutil.which("java") and GUMTREE.is_file()), reason="needs Java and GumTree")
def test_of_two_equally_good_graphs_it_is_always_the_same(model):
    """GumTree can pair this.rows = ... of these versions in two ways. Without numbered nodes either comes out."""
    diff = model("graphs").AstDiff(1, 1)
    found = {str([(s.labels, s.changed.tolist()) for s in sides]) for sides in diff.many([TWO_GRAPHS] * 30)}
    diff.close()
    assert len(found) == 1
