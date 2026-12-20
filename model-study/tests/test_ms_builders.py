"""The graph builders that change embeddings, with a stand-in for CodeBERT, so they run without PyTorch."""

import importlib.util
import json
import pickle
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from mskit import graphs  # noqa: E402
from mskit.outputs import write_index  # noqa: E402
from mskit.spec import read_csv  # noqa: E402

STUDY = Path(__file__).resolve().parents[1]
WIDTH = 768


class Words:
    """In place of CodeBERT: a token per word, and a vector that depends on exactly the words that were read."""

    device = "cpu"

    def tokens(self, texts, max_length):
        return [[len(word) for word in text.split()][:max_length] for text in texts]

    def embed(self, ids):
        return np.stack([np.full(WIDTH, sum((i + 1) * n for i, n in enumerate(row)) / 100, dtype=np.float32)
                         for row in ids])


def builder(name, monkeypatch, **stand_ins):
    spec = importlib.util.spec_from_file_location("build_" + name.replace("-", "_"),
                                                  STUDY / "representations" / name / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for key, value in stand_ins.items():
        monkeypatch.setattr(module, key, value)
    return module


def source_build(folder, patches, window=2):
    """A graph build whose file diffs were embedded at `window` tokens. patches: {key: [diff, ...]}."""
    words, rows = Words(), []
    folder.mkdir(parents=True)
    for key, diffs in patches.items():
        numbers = np.arange(10 * len(diffs), dtype=np.float32).reshape(len(diffs), 10)
        texts = {"model": "words", "max_length": window}
        graph = {"pr": {"x": np.ones((1, 13 + WIDTH), dtype=np.float32)},
                 "file": {"x": np.concatenate([numbers, words.embed(words.tokens(diffs, window))], axis=1),
                          "patch": diffs},
                 "build": graphs.record_texts({"config": {"repo": "apache/kafka"}, "schema_digest": "s"}, **texts)}
        path = folder / (key.replace("/", "_").replace("#", "_") + ".pkl")
        path.write_bytes(pickle.dumps(graph))
        rows.append({"key": key, "status": "ok", "file": str(path)})
    rows.append({"key": "apache/kafka#99", "status": "no graph"})
    write_index(str(folder), rows)
    (folder / "build.json").write_text(json.dumps({"graphs": str(folder), "graph_builds": {".": {"b": 1}}}))
    return folder


def run(module, tmp_path, monkeypatch, **params):
    out = tmp_path / "out"
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"out": str(out), "params": params}), encoding="utf-8")
    monkeypatch.setenv("PRRISK_MAIN", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["build.py", "--spec", str(spec)])
    module.main()
    return out


def test_file_diff_changes_the_embedding_and_nothing_else(tmp_path, monkeypatch):
    patches = {"apache/kafka#1": ["one three five seven nine", ""], "apache/kafka#2": ["a bb ccc"]}
    source = source_build(tmp_path / "source", patches)
    module = builder("file-diff", monkeypatch, CodeBert=Words, clean_code_patch=lambda main: str.strip)
    out = run(module, tmp_path, monkeypatch, source=str(source), max_length=4)

    rows = {r["key"]: r for r in read_csv(str(out / "index.csv"))}
    assert rows["apache/kafka#99"]["status"] == "no graph"
    old = graphs.load_graph(str(source / "apache_kafka_1.pkl"))
    new = graphs.load_graph(str(out / rows["apache/kafka#1"]["file"]))
    words = Words()
    assert np.array_equal(new["file"]["x"][:, :10], old["file"]["x"][:, :10])
    assert np.array_equal(new["file"]["x"][:, 10:], words.embed(words.tokens(patches["apache/kafka#1"], 4)))
    assert not new["file"]["x"][1, 10:].any()                                  # a file without a diff keeps zeros
    assert np.array_equal(new["pr"]["x"], old["pr"]["x"])

    record = new["build"]
    assert record["text_embeddings"] == {"model": "words", "max_length": 2, "code_max_length": 4}
    assert record["config"]["text_embeddings"] == record["text_embeddings"]
    assert record["config_digest"] != old["build"]["config_digest"]            # never taken for the source's build
    built = json.loads((out / "build.json").read_text())
    assert built["texts"] == {"diffs": 3, "blank": 1, "fill_the_window": 1}
    assert built["source_check"]["window"] == 2 and built["source_check"]["largest_difference"] == 0


def test_file_diff_stops_when_the_source_does_not_embed_to_what_it_stores(tmp_path, monkeypatch):
    source = source_build(tmp_path / "source", {"apache/kafka#1": ["one two three"]})
    path = source / "apache_kafka_1.pkl"
    graph = graphs.load_graph(str(path))
    graph["file"]["patch"] = ["other text than was embedded"]
    path.write_bytes(pickle.dumps(graph))
    module = builder("file-diff", monkeypatch, CodeBert=Words, clean_code_patch=lambda main: str.strip)
    with pytest.raises(SystemExit, match="do not embed to the vectors it stores"):
        run(module, tmp_path, monkeypatch, source=str(source), max_length=4)
    assert not (tmp_path / "out" / "graphs").exists()                          # nothing was written
