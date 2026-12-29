"""tools/fix-replay/line_nodes.py: line nodes for edited PRs, with stand-ins for Joern, the export and CodeBERT."""

import json
import pickle
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from modelstudy.config import STUDY  # noqa: E402
from modelstudy.runner import write_csv  # noqa: E402

sys.path.insert(0, str(STUDY / "tools" / "fix-replay"))
import line_nodes as LN  # noqa: E402

import mskit.corpus  # noqa: E402
from mskit import graphs  # noqa: E402
from mskit.spec import read_csv  # noqa: E402
from test_ms_code_lines import PATH, SOURCE, FakeExport, Words, builder, fixture_rows, method_graphs, run  # noqa: E402

KEY, HEAD = "apache/kafka#1", "\n".join(SOURCE).encode()


class Exported(FakeExport):
    """The same two PRs. The base version of Foo.java is the head without its last changed line."""

    def records(self, keys):
        for record in super().records(sorted(keys)):
            for row in record["change"]["files"]:
                row.setdefault("base_blob", "base")
            yield record


@pytest.fixture()
def built(tmp_path, monkeypatch):
    """The builds behind a code graph, made with stand-ins, and what Joern is asked afterwards."""
    home = tmp_path / "joern-cli"
    (home / "lib").mkdir(parents=True)
    (home / "lib" / "io.joern.joern-cli-2.0.329.jar").write_bytes(b"")
    monkeypatch.setenv("JOERN_HOME", str(home))
    asked = []

    def fake_joern(batch, home, java_home, work):
        asked.append([key for key, _ in batch])
        return {key: [row for i, path, _, _ in files for row in fixture_rows(LN.joern.joern_name(key, i, path))]
                for key, files in batch}, set()

    import joern
    monkeypatch.setattr(joern, "run_batch", fake_joern)
    monkeypatch.setattr(LN.joern, "run_batch", fake_joern)
    source = method_graphs(tmp_path / "methods")
    lines = run(builder("code-lines", monkeypatch, CodeBert=Words, Export=FakeExport), tmp_path, monkeypatch, "lines",
                source=str(source), hops=2, max_length=64)
    pdg = run(builder("code-graph", monkeypatch), tmp_path, monkeypatch, "pdg", source=str(source), lines=str(lines),
              edges=["cdg", "ddg"])
    (pdg / "spec.json").write_text(json.dumps({"builder": "code-graph", "params": {
        "source": str(source), "lines": str(lines), "edges": ["cdg", "ddg"]}}), encoding="utf-8")
    last = tmp_path / "last"                                    # pr-extras without a column makes no copy
    last.mkdir()
    (last / "spec.json").write_text(json.dumps({"builder": "pr-extras", "params": {"source": str(pdg)}}),
                                    encoding="utf-8")
    write_csv(last / "index.csv", [{**row, "file": str(pdg / row["file"])} for row in
                                   read_csv(str(pdg / "index.csv"))], ["key", "status", "file"])
    asked.clear()
    monkeypatch.setattr(mskit.corpus, "Export", Exported)
    return SimpleNamespace(source=source, pdg=pdg, last=last, asked=asked, stored=graphs.load_graph(str(
        pdg / next(r["file"] for r in read_csv(str(pdg / "index.csv")) if r["key"] == KEY))),
        spec={"graphs": str(last), "export": str(tmp_path / "data" / "export")})


def item(built, kind, n=0):
    with open(built.source / "PR_1.pkl", "rb") as f:
        return {"key": KEY, "fix": "" if kind == "same" else "f1", "kind": kind, "n": n, "problem": "",
                "graph": pickle.load(f)}


def test_a_code_graph_names_the_builds_behind_it(built):
    parts = LN.origin(str(built.last))
    assert parts["methods"] == str(built.source) and parts["edges"] == ["cdg", "ddg"]
    assert LN.origin(str(built.source)) is None                 # a method graph needs no Joern


def test_an_unedited_pr_comes_back_and_an_edited_one_gets_new_lines(built):
    maker = LN.LineNodes(built.spec, LN.origin(str(built.last)))
    text = HEAD + b"\n// a comment at the end"
    items = [item(built, "same"), item(built, "real"), item(built, "random", 1)]
    texts = {LN.name_of(items[0]): {PATH: HEAD}, LN.name_of(items[1]): {PATH: text}, LN.name_of(items[2]): {}}
    maker.read(texts)
    maker.add(items)
    assert [i["problem"] for i in items] == ["", "", ""] and maker.off == {KEY: (0.0, 0.0)}
    for made in items:                                          # the links of the variant, the PR's own build record
        assert made["graph"]["build"] == built.stored["build"]
        assert ("stmt", "cfg", "stmt") not in made["graph"] and ("stmt", "rev_ddg", "stmt") in made["graph"]
    same, stored = items[0]["graph"], built.stored
    numbers = len(LN.lines.COLUMNS)
    assert np.array_equal(same["stmt"]["x"][:, :numbers], stored["stmt"]["x"][:, :numbers])
    assert np.array_equal(same[("stmt", "ddg", "stmt")]["edge_index"], stored[("stmt", "ddg", "stmt")]["edge_index"])
    assert len(items[0]["line_texts"]) == len(same["stmt"]["x"]) and not same["stmt"]["x"][:, numbers:].any()
    # Two versions of the PR were read, never in one batch. The third is the unedited one.
    assert len(built.asked) == 2 and all(len(batch) == 1 for batch in built.asked)
    maker.read({(KEY, "f1", "real", 0): {PATH: text}})
    assert len(built.asked) == 2                                # it came from the cache


def test_a_pr_whose_lines_do_not_come_back_is_left_out(built, monkeypatch):
    maker = LN.LineNodes(built.spec, LN.origin(str(built.last)))
    whole = LN.lines.pr_lines
    monkeypatch.setattr(LN.lines, "pr_lines", lambda *args: {**whole(*args), "method_index": [-1] * 8})
    same = item(built, "same")
    maker.read({LN.name_of(same): {PATH: HEAD}})
    maker.add([same])
    assert "of its lines differ" in same["problem"]


def test_scoring_makes_embeds_and_checks_the_line_nodes(built, monkeypatch):
    monkeypatch.setattr(LN.making, "read", lambda folder: [(KEY, [
        {"key": KEY, "fix": "", "kind": "same", "n": 0, "files": [{"path": PATH, "text": HEAD.decode()}]}])])
    scoring = SimpleNamespace(
        CODE="code", embed=lambda items, bert=None: (3, "cpu"), embedding_difference=lambda item, path: 0.0,
        part_of=lambda node_type, column: "other", rebuilt=None,
        rebuilt_prs=lambda export, root, groups, files, workers: [[item(built, "same")] for _ in groups])
    LN.into(scoring, built.spec)
    made = scoring.rebuilt({**built.spec, "pr_risk_main": ""}, "cases", 1)
    count, _ = scoring.embed(made, Words())
    assert count == 3 + len({text for _, text in made[0]["line_texts"]})
    path = str(built.pdg / "graphs" / "apache_kafka" / "PR_1.pkl")
    assert scoring.embedding_difference(made[0], path) == 0.0
    made[0]["graph"]["stmt"]["x"][3, -1] += 0.5
    assert scoring.embedding_difference(made[0], path) == pytest.approx(0.5)
    made[0]["line_keys"] = made[0]["line_keys"].copy()              # a line that only one of them has is not compared
    made[0]["line_keys"][3] = (0, 999)
    assert scoring.embedding_difference(made[0], path) == 0.0
    assert scoring.part_of("stmt", "kind_if") == "code" and scoring.part_of("pr", "total_churn") == "other"
    with pytest.raises(SystemExit, match="holds no line nodes"):
        LN.into(scoring, {"graphs": str(built.source)})


def test_changed_lines_are_marked_as_the_export_marks_them():
    base = b"a\nb\nc\nd\n"
    assert LN.marks_of(base, base) == ()
    assert LN.marks_of(base, b"a\nB\nc\nd\nnew\n") == ((2, "modified"), (5, "added"))
    assert LN.marks_of(b"", b"x\ny\n") == ((1, "added"), (2, "added"))


def test_a_version_is_named_by_what_joern_reads():
    one = LN.JavaFile(0, "A.java", b"x", ((1, "added"),))
    assert LN.version_key([one]) == LN.version_key([LN.JavaFile(0, "A.java", b"x", ((1, "modified"),))])
    for other in (LN.JavaFile(1, "A.java", b"x", one.marks), LN.JavaFile(0, "A.java", b"y", one.marks),
                  LN.JavaFile(0, "A.java", b"x", ((2, "added"),))):
        assert LN.version_key([other]) != LN.version_key([one])


def test_a_batch_holds_one_version_of_a_pr():
    versions = [(f"pr{p}", f"pr{p}-{v}", ["file"] * 2) for p, count in enumerate((3, 1, 2)) for v in range(count)]
    batches = LN.rounds(versions, files_per_batch=4)
    assert sorted(key for batch in batches for key, _ in batch) == sorted(key for _, key, _ in versions)
    for batch in batches:
        prs = [key.split("-")[0] for key, _ in batch]
        assert len(prs) == len(set(prs)) and sum(len(files) for _, files in batch) <= 4
    assert LN.rounds([], 4) == []


def test_the_shares_of_lines_and_links_that_differ():
    def store(keys, links, method=0):
        return {"keys": np.array(keys).reshape(-1, 2), "numbers": np.ones((len(keys), 2)),
                "method_index": np.full(len(keys), method), "edges": {"ddg": np.array(links).reshape(-1, 2).T}}
    a = store([(0, 1), (0, 2), (0, 3)], [(0, 1), (1, 2)])
    assert LN.differences(a, a, ["ddg"]) == (0.0, 0.0)
    assert LN.differences(a, store([(0, 1), (0, 2), (0, 3)], [(0, 1)]), ["ddg"]) == (0.0, 0.5)
    assert LN.differences(a, store([(0, 1), (0, 2)], [(0, 1)]), ["ddg"]) == (pytest.approx(1 / 3), 0.5)
    assert LN.differences(a, store([(0, 1), (0, 2), (0, 3)], [(0, 1), (1, 2)], method=1), ["ddg"])[0] == 1.0


# --------------------------------------------------------------------------- representations/fix-lines
def test_fix_lines_gives_every_pair_its_line_nodes(built, tmp_path, monkeypatch):
    pairs, rows = tmp_path / "pairs", []
    for kind, name in (("before", "before"), ("real", "f1_real0")):
        path = pairs / "graphs" / "apache_kafka" / "PR_1" / f"{name}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((built.source / "PR_1.pkl").read_bytes())
        rows.append({"key": KEY, "fix": "" if kind == "before" else "f1", "kind": kind, "n": 0,
                     "file": path.relative_to(pairs).as_posix()})
    write_csv(pairs / "versions.csv", rows, list(rows[0]))
    write_csv(pairs / "fixes.csv", [{"fix": "f1", "made": "2020", "prs": KEY}], ["fix", "made", "prs"])
    write_csv(pairs / "index.csv", [{"key": KEY, "status": "ok"}, {"key": "apache/kafka#9", "status": "not rebuilt"}],
              ["key", "status"])
    edited = {(KEY, "", "same", 0): {PATH: HEAD}, (KEY, "f1", "real", 0): {PATH: HEAD + b"\n// more"}}
    module = builder("fix-lines", monkeypatch, CodeBert=Words)
    monkeypatch.setitem(sys.modules, "line_nodes", LN)
    monkeypatch.setattr(LN, "edited_texts", lambda folder: edited)
    out = run(module, tmp_path, monkeypatch, "fix-lines", source=str(built.last), pairs=str(pairs), cases="cases")

    assert read_csv(str(out / "versions.csv")) == [{**row, "n": "0"} for row in rows]
    assert (out / "fixes.csv").read_bytes() == (pairs / "fixes.csv").read_bytes()
    assert {r["key"]: r["status"] for r in read_csv(str(out / "index.csv"))} == {KEY: "ok",
                                                                                 "apache/kafka#9": "not rebuilt"}
    made = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert made["versions"] == {"before": 1, "real": 1, "random": 0, "ordinary": 0}
    assert made["came_back"]["links"]["largest_share_that_differs"] == 0
    before = graphs.load_graph(str(out / rows[0]["file"]))
    assert np.array_equal(before["stmt"]["x"], built.stored["stmt"]["x"]) and before["build"] == built.stored["build"]

    with pytest.raises(SystemExit, match="holds no line nodes"):
        run(module, tmp_path, monkeypatch, "wrong", source=str(built.source), pairs=str(pairs), cases="cases")


def test_a_pr_is_never_split_between_chunks(monkeypatch):
    module = builder("fix-lines", monkeypatch)
    rows = [{"key": key} for key in "aaabbbbc"]
    assert ["".join(r["key"] for r in chunk) for chunk in module.chunks(rows, 2)] == ["aaa", "bbbb", "c"]
