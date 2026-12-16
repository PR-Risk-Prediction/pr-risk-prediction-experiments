import json

import pytest

from cfstudy import score
from cfstudy.config import ConfigError
from cfstudy.score import Row, bootstrap, describe, located, make_row, player_of, positive_shares, wilson
from cfstudy.windows import window_of

AUTHOR = {"op": "drop_edge", "relation": ["author", "created", "pr"]}
COMMIT = {"op": "drop_edge", "relation": ["commit", "belongs_to", "pr"]}
FILE = {"op": "drop_edge", "relation": ["file", "modified_by", "commit"]}
QUIET = {"echo": lambda *_: None}


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_edits_are_named_as_the_attribution_methods_name_their_inputs():
    assert player_of(AUTHOR, "graph") == "author,created,pr"
    assert player_of({"op": "mask_feature", "node_type": "pr", "unit": "num_commits"}, "graph") == "pr.num_commits"
    assert player_of({"op": "replace"}, "code") == "code-token"
    assert player_of({"op": "replace"}, "text") == "text-token"


def test_locations_give_files_and_lines():
    files, lines = located([{"file": "A.java", "start_line": 3, "end_line": 4},
                            {"file": "B.java", "start_line": None}, {"node": "author"}])
    assert files == {"A.java", "B.java"}
    assert lines == {("A.java", 3), ("A.java", 4)}


def test_every_kind_of_record_becomes_a_row():
    base = {"key": "k", "original_score": 0.7, "threshold": 0.5, "seconds": 2.0, "scored": 9}
    flipped = make_row("m", {**base, "found": True, "final_score": 0.4, "view": "graph", "edits": [AUTHOR]},
                       {"pr": "7", "label": "1"})
    assert (flipped.status, flipped.size, flipped.label, flipped.players) == ("flipped", 1, 1, ["author,created,pr"])
    assert (flipped.drop, flipped.evaluations) == (pytest.approx(0.3), 9)
    attempt = make_row("m", {**base, "found": False, "view": "code", "best_score": 0.6,
                             "best_edits": [{"op": "replace", "file": 0, "line": 12}]}, {})
    assert (attempt.status, attempt.size, attempt.attempt_score, len(attempt.attempt)) == ("no flip", None, 0.6, 1)
    assert make_row("m", {**base, "error": "ValueError: no"}, {}).status == "error"
    attribution = make_row("m", {**base, "attributions": {"pr.text_embedding": 0.2}, "forward_passes": 50}, {})
    assert (attribution.status, attribution.evaluations) == ("attribution", 50)


def test_the_intervals_are_known_and_repeatable():
    low, high = wilson(5, 10)
    assert (low, high) == (pytest.approx(0.2366, abs=1e-4), pytest.approx(0.7634, abs=1e-4))
    assert wilson(0, 0) is None
    values = [0, 1, 1, 0, 1, 1, 1, 0]

    def mean_of(idx):
        return sum(values[i] for i in idx) / len(idx)

    first = bootstrap(mean_of, len(values))
    assert first == bootstrap(mean_of, len(values))
    assert first[0] <= 5 / 8 <= first[1]


def test_only_the_attribution_that_raises_the_score_counts():
    row = Row("m", "k", "1", 1, 0.7, 0.5, "attribution",
              attributions={"pr.text_embedding": 0.3, "author,created,pr": 0.1, "file.code_embedding": -0.5})
    shares = positive_shares(row, {"pr.text_embedding": "text", "author,created,pr": "author",
                                   "file.code_embedding": "code"})
    assert (shares["text"], shares["author"], shares["code"]) == (pytest.approx(0.75), pytest.approx(0.25), 0)


def test_an_explanation_reads_as_words():
    edits = [AUTHOR, COMMIT, COMMIT, {"op": "mask_feature", "node_type": "pr", "unit": "num_commits"}]
    row = make_row("m", {"key": "k", "original_score": 0.7, "threshold": 0.5, "found": True, "final_score": 0.4,
                         "view": "graph", "edits": edits}, {})
    assert describe(row) == ("remove 2 commit-PR links; remove 1 author-PR link; hide pr.num_commits "
                             "(score 0.7000 to 0.4000)")


def test_a_window_keeps_the_final_file_lines_it_shows():
    instance = {"files": [{"file": 0, "path": "A.java", "status": "modified", "embedded": True, "cut": True,
                           "tokens": [{"head_line": 4}, {"head_line": 4}, {"head_line": None}, {"head_line": 5}]}]}
    assert window_of(instance) == [{"file": 0, "path": "A.java", "old_path": None, "status": "modified",
                                    "embedded": True, "cut": True, "lines": [4, 5]}]


@pytest.fixture
def toy(tmp_path):
    """Five PRs (four flagged), two counterfactual methods, one attribution method and an answer key."""
    study = tmp_path / "study"
    dataset = study / "datasets" / "prs"
    dataset.mkdir(parents=True)
    (dataset / "component.toml").write_text('description = "five PRs"\n\n[dataset]\n'
                                            'instances = "datasets/prs/instances.jsonl"\n', encoding="utf-8")
    write_jsonl(dataset / "instances.jsonl", [{"key": f"r#{n}", "pr": str(n), "label": label, "split": "test"}
                                              for n, label in ((1, 1), (2, 1), (3, 0), (4, 0), (5, 1))])
    base = {"threshold": 0.5, "seconds": 1.0, "scored": 4, "view": "graph"}
    scores = {"r#1": 0.8, "r#2": 0.7, "r#3": 0.6, "r#4": 0.9, "r#5": 0.2}

    def graph(key, edits=None, files=()):
        record = {**base, "key": key, "original_score": scores[key], "found": edits is not None}
        if edits is not None:
            record.update(final_score=0.4, edits=edits, locations=[{"file": f, "node": "file"} for f in files])
        return record

    write_jsonl(study / "runs" / "a" / "explanations.jsonl", [
        graph("r#1", [AUTHOR]), graph("r#2", [AUTHOR, FILE], ["Fixed.java"]), graph("r#3"), graph("r#4", [AUTHOR]),
        {**base, "key": "r#5", "original_score": 0.2, "skipped": "not flagged", "found": False}])
    write_jsonl(study / "runs" / "b" / "explanations.jsonl", [
        graph("r#1", [AUTHOR, AUTHOR, FILE], ["Other.java"]), graph("r#2"), graph("r#3"),
        {**base, "key": "r#4", "original_score": 0.9, "error": "ValueError: no"}])
    write_jsonl(study / "runs" / "c" / "explanations.jsonl", [
        {**base, "key": k, "original_score": s, "found": False, "edits": [],
         "attributions": {"pr.text_embedding": 0.2, "author,created,pr": 0.15,
                          "file.code_embedding": 0.05 if k == "r#1" else -0.1}} for k, s in scores.items()])
    key = tmp_path / "key"
    key.mkdir()
    (key / "lines.csv").write_text("pr_number,path,line\n2,Fixed.java,10\n2,Fixed.java,11\n1,Other.java,5\n",
                                   encoding="utf-8")
    (key / "links.csv").write_text("pr_number,path,status\n2,Fixed.java,mapped\n1,Gone.java,not_real_change\n"
                                   "1,Other2.java,mapped\n", encoding="utf-8")
    (key / "change.csv").write_text("pr_number,path\n1,Other.java\n1,Other2.java\n2,Fixed.java\n2,Test.java\n",
                                    encoding="utf-8")
    write_jsonl(study / "windows.jsonl", [
        {"key": "r#1", "files": [{"file": 0, "path": "Other.java", "embedded": True, "cut": True, "lines": [5, 6]}]},
        {"key": "r#2", "files": [{"file": 0, "path": "Fixed.java", "embedded": True, "cut": False, "lines": [1, 2]}]},
    ])
    spec = tmp_path / "toy.toml"
    answer = "\n".join(f'{name} = "{(key / f"{name}.csv").as_posix()}"' for name in ("lines", "links", "change"))
    spec.write_text(f'name = "toy"\ndataset = "prs"\nwindows = "windows.jsonl"\n\n[answer_key]\n{answer}\n\n'
                    '[[methods]]\nname = "A"\nrecords = "runs/a"\nunit = "edges"\n\n'
                    '[[methods]]\nname = "B"\nrecords = "runs/b"\nunit = "edges"\n\n'
                    '[[methods]]\nname = "Attr"\nrecords = "runs/c"\n\n'
                    '[categories]\n"author,created,pr" = "author"\n"file,modified_by,commit" = "structure"\n'
                    '"pr.text_embedding" = "text"\n"file.code_embedding" = "code"\n', encoding="utf-8")
    return score.load_spec(spec, study=study)


def test_the_tables_agree_with_a_count_by_hand(toy, tmp_path):
    out = tmp_path / "out"
    tables = score.run(toy, out, **QUIET)
    summary = {row["method"]: row for row in tables["summary"]}
    assert (summary["A"]["flips"], summary["A"]["validity"], summary["A"]["size median"]) == (3, 0.75, 1)
    assert (summary["B"]["flips"], summary["B"]["errors"], summary["B"]["validity"]) == (1, 1, 0.25)
    assert summary["Attr"]["explains by"] == "attribution"

    action = {(r["method"], r["PRs"], r["measure"]): r for r in tables["actionability"]}
    a = action[("A", "all", "share of flips that change it")]
    assert (a["Author"], a["Links"], a["no code"], a["removes the author-PR link"]) == (1.0, 0.333, 1.0, 1.0)
    attribution = action[("Attr", "all", "mean share of the positive attribution")]
    assert (attribution["PR text"], attribution["Code itself"]) == (pytest.approx(0.554), pytest.approx(0.031))

    fix = {(r["method"], r["explanations"]): r for r in tables["fix_proximity"]}
    assert (fix[("A", "flips")]["true defects with an answer"], fix[("A", "flips")]["hit a fixed file"]) == (2, 1)
    assert fix[("A", "flips")]["file precision by chance"] == 0.5
    assert (fix[("B", "flips")]["point at a file"], fix[("B", "flips")]["file hit rate"]) == (1, 0.0)

    window = tables["windows"][0]
    assert (window["fixed lines"], window["inside the 128-token window"], window["share inside"]) == (3, 1, 0.333)

    pair = tables["paired"][0]
    assert (pair["both flip"], pair["only A"], pair["only B"], pair["neither"]) == (1, 2, 0, 1)
    assert (pair["validity A minus B"], pair["median of A minus B"], pair["A smaller"]) == (0.5, -2, 1)

    assert [row["PR"] for row in tables["examples"][::3]] == ["1", "2", "4"]
    assert (out / "per_pr" / "attr.csv").is_file()
    assert "## PR 1: true defect" in (out / "examples.md").read_text(encoding="utf-8")


def test_the_per_input_table_counts_each_input(toy, tmp_path):
    rows = {r["input"]: r for r in score.run(toy, tmp_path / "out", **QUIET)["inputs"]}
    a, b = "A: flips that change it (3 flips)", "B: flips that change it (1 flips)"
    assert (rows["author,created,pr"][a], rows["file,modified_by,commit"][a]) == (1.0, 0.333)
    assert (rows["author,created,pr"][b], rows["pr.text_embedding"][b]) == (1.0, 0.0)
    text = rows["pr.text_embedding"]
    assert (text["Attr: share of the attribution"], text["Attr: PRs where it is the top input"]) == (
        pytest.approx(0.554), 1.0)


def test_a_raw_edit_counts_under_the_input_it_reaches(toy, tmp_path):
    toy.edit_inputs = {"text-token": "pr.text_embedding"}
    toy.categories["text-token"] = "text"
    record = {"key": "r#3", "original_score": 0.6, "threshold": 0.5, "view": "text", "found": True,
              "final_score": 0.4, "edits": [{"op": "replace", "old": "a", "text": "b"}]}
    path = toy.methods[1].records
    path.write_text(path.read_text(encoding="utf-8").replace('"key": "r#3"', '"key": "r#9"') + json.dumps(record)
                    + "\n", encoding="utf-8")
    rows = {r["input"]: r for r in score.run(toy, tmp_path / "out", **QUIET)["inputs"]}
    assert "text-token" not in rows
    assert rows["pr.text_embedding"]["B: flips that change it (2 flips)"] == 0.5


def test_an_input_without_a_category_stops_the_scoring(toy, tmp_path):
    del toy.categories["file,modified_by,commit"]
    with pytest.raises(ConfigError, match="file,modified_by,commit"):
        score.run(toy, tmp_path / "out", **QUIET)


def test_a_scoring_file_with_a_wrong_category_or_folder_is_refused(tmp_path):
    spec = tmp_path / "bad.toml"
    spec.write_text('dataset = "prs"\n[[methods]]\nname = "A"\nrecords = "nowhere"\n[categories]\n"x" = "colour"\n',
                    encoding="utf-8")
    with pytest.raises(ConfigError, match="no records at.*colour"):
        score.load_spec(spec, study=tmp_path)
