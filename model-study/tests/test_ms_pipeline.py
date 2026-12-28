"""The harness end to end on a tiny export, with standard-library components only: build, slice, train,
import, score, and the caching rules."""

import csv
import json

import pytest

from modelstudy import metrics as M
from modelstudy import runner, score
from modelstudy.config import ConfigError, load_experiment
from ms_helpers import local_for, make_export, write_experiment


@pytest.fixture()
def setup(tmp_path):
    make_export(tmp_path / "data")
    return tmp_path, local_for(tmp_path)


def quiet(*_):
    pass


def test_build_train_and_score(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp), local=local)
    assert experiment.problems() == []
    folders = runner.build(experiment, local, echo=quiet)
    assert all(runner.is_built(f) for f in folders.values())
    failed = runner.train(experiment, local, echo=quiet)
    assert failed == []
    root = runner.runs_dir(experiment, local)
    rows = runner.read_csv(root / "slice.csv")
    assert len(rows) == 59                                  # one PR has an unresolved change
    assert "apache/kafka#1005" not in {r["key"] for r in rows}

    summary = score.score(experiment, local, reps=50, echo=quiet)
    test = [r for r in rows if r["split"] == "test"]
    want = M.roc_auc([int(r["label"]) for r in test], [float(r["total_churn"]) for r in test])
    assert summary["cells"]["by-size"]["test"]["roc_auc"]["mean"] == pytest.approx(want)
    decision = summary["selection"]["decisions"]["smallest-first"]
    assert decision["passes"] is False and summary["selection"]["selected"] is None
    assert decision["gains"]["by-size"] < 0
    assert (root / "scores" / "summary.md").is_file()
    assert "smallest-first - by-size" in summary["paired"]


def test_selection_phase_never_reads_test(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp, phase="selection"), local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    summary = score.score(experiment, local, echo=quiet)
    assert "test" not in summary["cells"]["by-size"]
    assert "intervals" not in summary
    text = (runner.runs_dir(experiment, local) / "scores" / "summary.md").read_text(encoding="utf-8")
    assert "## Test" not in text


def cut_again(tmp, **changes):
    """The toy experiment on its training PRs only: 40% train, 20% choose, the rest are held out."""
    path = write_experiment(tmp, phase=changes.get("phase", "selection"))
    text = path.read_text(encoding="utf-8")
    path.write_text(text + f"\n[split]\ntrain = {changes.get('train', 0.4)}\nval = {changes.get('val', 0.2)}\n",
                    encoding="utf-8")
    return path


def test_a_split_cuts_the_training_prs_again_in_time_order_and_reads_no_other(setup):
    tmp, local = setup
    experiment = load_experiment(cut_again(tmp), local=local)
    assert experiment.problems() == []
    runner.build(experiment, local, echo=quiet)
    assert runner.train(experiment, local, echo=quiet) == []
    root = runner.runs_dir(experiment, local)
    rows = runner.read_csv(root / "slice.csv")
    export = {r["key"]: r["split"] for r in runner.read_csv(tmp / "data" / "prism-kafka" / "export" / "index.csv")}
    assert {export[r["key"]] for r in rows} == {"train"} and len(rows) == 35     # one of the 36 is unresolved
    assert [sum(r["split"] == s for r in rows) for s in ("train", "val", "test")] == [14, 7, 14]
    newest = {s: max((r["created_at"], r["key"]) for r in rows if r["split"] == s) for s in ("train", "val")}
    oldest = {s: min((r["created_at"], r["key"]) for r in rows if r["split"] == s) for s in ("val", "test")}
    assert newest["train"] < oldest["val"] and newest["val"] < oldest["test"]

    summary = score.score(experiment, local, echo=quiet)
    held = [r for r in rows if r["split"] == "test"]
    labels = [int(r["label"]) for r in held]
    by_size = summary["cells"]["by-size"]["test"]["roc_auc"]["mean"]
    assert by_size == pytest.approx(M.roc_auc(labels, [float(r["total_churn"]) for r in held]))
    gain = summary["cells"]["smallest-first"]["test"]["roc_auc"]["mean"] - by_size
    assert summary["selection"]["decisions"]["smallest-first"]["gains"]["by-size"] == pytest.approx(gain)
    paired = summary["paired"]["smallest-first - by-size"]
    assert paired["difference"] == pytest.approx(gain) and paired["interval"][0] <= gain <= paired["interval"][1]
    assert summary["averaged"]["by-size"] == pytest.approx(by_size)              # one seed: its average is itself
    text = (root / "scores" / "summary.md").read_text(encoding="utf-8")
    assert "Held-out ROC-AUC" in text and "## Test" not in text and "alidation ROC-AUC" not in text
    assert {r["split"] for r in runner.read_csv(root / "scores" / "runs.csv")} == {"val", "held-out"}


def test_a_split_that_could_read_other_prs_or_leaves_none_is_refused(setup):
    tmp, local = setup
    for changes, words in (({"phase": "test"}, 'phase must be "selection"'), ({"train": 0.8}, "leave some to score")):
        assert any(words in p for p in load_experiment(cut_again(tmp, **changes), local=local).problems())


def test_beside_a_split_only_a_run_on_the_same_split_can_be_imported(setup):
    tmp, local = setup
    experiment = load_experiment(cut_again(tmp), local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    root, cell = runner.runs_dir(experiment, local), experiment.cell("smallest-first")
    rows, source = runner.read_csv(root / "slice.csv"), root / "by-size" / "seed42"
    out = runner.import_run(experiment, cell, 42, source, rows, local)
    assert runner.read_csv(out / "predictions.csv") == runner.read_csv(source / "predictions.csv")
    other = [{**r, "split": "test"} if r["split"] == "val" else r for r in rows]
    with pytest.raises(ConfigError, match=r"the slice says test.*same \[split\]"):
        runner.import_run(experiment, cell, 42, source, other, local)


def test_an_interval_counts_the_seeds_as_well_as_the_prs():
    labels = [0, 1] * 40
    steady = [[y + 0.9 * ((7 * i) % 11) / 11 for i, y in enumerate(labels)]] * 3
    shaky = [[y * k + 0.9 * ((7 * i) % 11) / 11 for i, y in enumerate(labels)] for k in (0.1, 0.4, 0.9)]
    one, three = score.change_between(labels, [shaky[1]], [steady[0]]), score.change_between(labels, shaky, steady)
    assert one["interval"][0] < one["difference"] < one["interval"][1]
    aucs = [M.roc_auc(labels, s) for s in shaky]
    assert three["difference"] == pytest.approx(M.mean(aucs) - M.roc_auc(labels, steady[0]))
    seeds = M.sd(aucs) ** 2 / 2                                                 # the steady model adds nothing
    width = (three["interval"][1] - three["interval"][0]) / 2
    assert width == pytest.approx(1.96 * (M.paired_auc_variance(labels, shaky, steady) + seeds) ** 0.5)


def test_builds_and_runs_are_reused_and_stale_runs_refused(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp), local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    said = []
    runner.build(experiment, local, echo=said.append)
    assert all("built already" in line for line in said)
    said.clear()
    assert runner.train(experiment, local, echo=said.append) == []
    assert any("done already" in line for line in said)

    changed = load_experiment(write_experiment(tmp, sign=1), local=local)    # the candidate's params changed
    failed = runner.train(changed, local, echo=quiet)
    assert failed == ["smallest-first/seed42"]
    assert runner.train(changed, local, force=True, echo=quiet) == []


def test_a_new_param_makes_a_new_build_folder(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp), local=local)
    before = runner.build_dir(experiment, "size", local)
    experiment.representations["size"].params = {"features": "review"}
    assert runner.build_dir(experiment, "size", local) != before


def test_a_rebuilt_graph_folder_makes_a_new_build(setup):
    tmp, local = setup
    graphs = tmp / "graphs"
    graphs.mkdir()
    experiment = load_experiment(write_experiment(tmp), local=local)
    experiment.representations["size"].params = {"features": "size", "graphs": str(graphs)}
    before = runner.build_dir(experiment, "size", local)
    (graphs / "build_config.json").write_text('{"pipeline_digest": "new"}', encoding="utf-8")
    assert runner.build_dir(experiment, "size", local) != before


CHAIN = """
dataset = "prism-kafka"
feature_spec = "{spec}"

[[representations]]
name = "graphs"
builder = "pr-extras"
params = {{ source = "@files" }}

[[representations]]
name = "files"
builder = "_template"
params = {{ column = "{column}" }}

[[representations]]
name = "table"
builder = "stage1-table"
params = {{ graphs = "nowhere" }}

[[cells]]
name = "gnn"
model = "hetero-gnn"
inputs = ["graphs"]
role = "reference"
"""


def chain(tmp, spec="seniors-41", column="total_churn"):
    path = tmp / "chain.toml"
    path.write_text(CHAIN.format(spec=spec, column=column), encoding="utf-8")
    return path


def test_sources_build_first_and_a_change_upstream_reaches_downstream(setup):
    tmp, local = setup
    experiment = load_experiment(chain(tmp), local=local)
    assert experiment.problems() == []
    assert experiment.build_order(["graphs"]) == ["files", "graphs"]
    identity, params = runner.build_job(experiment, "graphs", local)
    source = runner.build_dir(experiment, "files", local)
    assert params["source"] == str(source) and identity["params"]["source"] == f"@{source.name}"
    other = load_experiment(chain(tmp, column="num_commits"), local=local)
    assert runner.build_dir(other, "files", local) != source
    assert runner.build_dir(other, "graphs", local) != runner.build_dir(experiment, "graphs", local)


def test_a_circle_or_an_unknown_source_is_refused(setup):
    tmp, local = setup
    experiment = load_experiment(chain(tmp), local=local)
    experiment.representations["files"].params["source"] = "@graphs"
    assert any("in a circle" in p for p in experiment.problems())
    experiment.representations["files"].params["source"] = "@nowhere"
    assert any("not one of" in p for p in experiment.problems())


def test_one_line_gives_every_component_the_spec_and_only_the_parts_it_reads(setup):
    tmp, local = setup
    spec = tmp / "spec.toml"
    spec.write_text('[keep]\npr = ["total_churn"]\n[add]\npr = ["files_changed"]\n', encoding="utf-8")
    experiment = load_experiment(chain(tmp, spec=spec.as_posix()), local=local)
    assert "feature_spec" not in experiment.representations["files"].params        # _template reads no specs
    identity, params = runner.build_job(experiment, "graphs", local)
    assert identity["params"]["feature_spec"] == {"add": {"pr": ["files_changed"]}}
    _, table = runner.build_job(experiment, "table", local)
    assert table["feature_spec"]["keep"]["pr"] == ["total_churn", "files_changed"]
    seen, given = runner.train_params(experiment.cell("gnn"), experiment)
    assert given["feature_spec"]["path"] == str(spec) and "path" not in seen["feature_spec"]


def test_removing_an_input_rebuilds_no_graph_but_changes_the_run(setup):
    tmp, local = setup
    spec = tmp / "spec.toml"
    text = '[keep]\nauthor = {author}\n[add]\npr = []\n'
    spec.write_text(text.format(author='"all"'), encoding="utf-8")
    before = load_experiment(chain(tmp, spec=spec.as_posix()), local=local)
    folder, seen = runner.build_dir(before, "graphs", local), runner.train_params(before.cell("gnn"), before)[0]
    table = runner.build_dir(before, "table", local)
    spec.write_text(text.format(author="[]"), encoding="utf-8")
    after = load_experiment(chain(tmp, spec=spec.as_posix()), local=local)
    assert runner.build_dir(after, "graphs", local) == folder
    assert runner.build_dir(after, "table", local) != table
    assert runner.train_params(after.cell("gnn"), after)[0] != seen


def test_a_wrong_spec_is_reported(setup):
    tmp, local = setup
    experiment = load_experiment(chain(tmp, spec="no-such-spec"), local=local)
    assert any("no feature spec no-such-spec" in p for p in experiment.problems())


def test_review_set_leaves_out_merge_time_and_later_columns(setup):
    tmp, local = setup
    path = tmp / "review.toml"
    text = write_experiment(tmp).read_text(encoding="utf-8")
    path.write_text(text.replace('features = "size"', 'features = "review"'), encoding="utf-8")
    experiment = load_experiment(path, local=local)
    folder = runner.build(experiment, local, only=["size"], echo=quiet)["size"]
    header = next(csv.reader(open(folder / "table.csv", encoding="utf-8")))
    assert "pr_merged_at" not in header and "author_followers" not in header
    assert {"total_churn", "stored_files", "num_commits", "bug_fix"} <= set(header)


def test_imports_convert_pr_risk_main_predictions(setup):
    tmp, local = setup
    experiment = load_experiment(write_experiment(tmp), local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    rows = runner.read_csv(runner.runs_dir(experiment, local) / "slice.csv")
    source = tmp / "elsewhere"
    source.mkdir()
    with open(source / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "pr_number", "label", "prob_buggy"])
        for r in rows:
            if r["split"] != "train":
                writer.writerow([r["split"], r["pr"], r["label"], "0.5"])
    (source / "run.json").write_text(json.dumps({"git_sha": "abc", "seed": 42}), encoding="utf-8")
    out = runner.import_run(experiment, experiment.cell("by-size"), 42, source, rows, local)
    converted = runner.read_csv(out / "predictions.csv")
    assert converted[0]["key"].startswith("apache/kafka#")
    assert json.loads((out / "run.json").read_text(encoding="utf-8"))["source_run"]["git_sha"] == "abc"

    rows.append({"key": "apache/kafka#99999", "split": "test", "label": "1"})
    with pytest.raises(ConfigError, match="has no score"):
        runner.import_run(experiment, experiment.cell("by-size"), 42, source, rows, local)


def test_expected_values_are_checked(setup):
    tmp, local = setup
    path = write_experiment(tmp)
    path.write_text(path.read_text(encoding="utf-8") + '\n[expect]\n"by-size" = 0.1\n', encoding="utf-8")
    experiment = load_experiment(path, local=local)
    runner.build(experiment, local, echo=quiet)
    runner.train(experiment, local, echo=quiet)
    summary = score.score(experiment, local, reps=20, echo=quiet)
    assert summary["expect"]["by-size"]["passes"] is False
