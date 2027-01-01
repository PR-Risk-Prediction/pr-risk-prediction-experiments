"""Our own part of models/jitgnn, without Java, GumTree or PyTorch: reading commits, storing graphs, the model's input
tables and the adapter's edits. check.py in the model's folder compares the rest with the authors' code."""
import csv
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

MODEL = Path(__file__).resolve().parents[1] / "models" / "jitgnn"
MODULES = ("fetch_upstream", "graphs", "inputs", "jitgnn", "api", "train")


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
@pytest.fixture
def adapter(model, history, tmp_path, monkeypatch):
    """The adapter with a stand-in for GumTree and the model: it scores the changed files and the metrics by size."""
    graphs, (folder, commits) = model("graphs"), history

    class Fake:
        def __init__(self, threads):
            pass

        def many(self, pairs):
            return [None if "{{" in b else (a, b) for a, b in pairs]

        def close(self):
            pass

    monkeypatch.setattr(graphs, "AstDiff", Fake)
    score = SimpleNamespace(epoch=3, seen=[])
    score.score_files = lambda files, metrics: score.seen.append((files, metrics)) or len(files) / 10
    monkeypatch.setitem(sys.modules, "jitgnn", SimpleNamespace(Trained=lambda run, device: score))
    data = tmp_path / "data"
    (data / "projects").mkdir(parents=True)
    (data / "sets").mkdir()
    keys = [f"apache/kafka@{commits[n]}" for n in ("add", "change", "delete")]
    other = "apache/hive@" + "a" * 40
    rows = [{"key": k, "project": k[7:].split("@")[0], "commit": k.split("@")[1], "label": 1} for k in [*keys, other]]
    (data / "instances.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (data / "sets" / "balanced_train.txt").write_text(keys[0] + "\n", encoding="utf-8")
    with open(data / "projects" / "apache_kafka.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["commit_id", "buggy", *model("inputs").METRICS])
        out.writerows([k.split("@")[1], "True", 5, 2, *range(10)] for k in keys)
    made = model("api").load("run", str(data / "instances.jsonl"), {"clones": [str(folder.parent)]})
    yield made, keys, score
    made.close()


def test_the_adapter_serves_commits_the_model_has_not_seen(adapter):
    made, keys, _ = adapter
    assert made.keys() == keys[1:]                                          # no training commit, no lost project
    made.options["trained_on"] = True
    assert made.keys() == keys
    shown = made.instance(keys[1], "code", detail="full")["files"]
    assert [(f["path"], f["editable"], f["after"]) for f in shown] == [("A.java", True, "class A { int ä; }\n")]
    assert "+class A { int ä; }" in shown[0]["diff"]
    assert made.instance(keys[2], "code")["files"][0]["editable"] is False  # the commit deletes it


def test_edits_reach_the_graphs_and_a_rewrite_moves_the_line_counts(adapter):
    made, keys, score = adapter
    rewrite = {"op": "rewrite", "file": 0, "text": "class A {\n    int b;\n    int c;\n}\n"}
    replace = {"op": "replace", "file": 0, "line": 1, "start": 14, "end": 15, "text": "b"}
    made.predict(keys[1], "code", [[], [rewrite], [replace]])
    (same, kept), (new, moved), (token, still) = score.seen
    assert same == [("class A {}\n", "class A { int ä; }\n")] and kept[:3] == [5, 2, 0]
    assert new[0][1] == rewrite["text"] and moved[:3] == [5 + 4 - 1, 2, 0]  # four added lines instead of one
    assert token[0][1] == "class A { int b; }\n" and still == kept
    assert made.parses(keys[1], "code", [[], [rewrite], [{**rewrite, "text": "class {{"}]]) == [None, True, False]
    place, = made.locate(keys[1], "code", [replace])
    assert (place["file"], place["start_line"], place["side"]) == ("A.java", 1, "after")
    with pytest.raises(ValueError, match="cannot be edited"):
        made.predict(keys[2], "code", [[rewrite]])
    with pytest.raises(ValueError, match="view"):
        made.instance(keys[1], "graph")
