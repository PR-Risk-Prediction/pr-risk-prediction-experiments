"""Write the experiment tracker: every planned model, how far it is, and its results once it has been scored.

    ../PR_Risk_Main/.venv/Scripts/python.exe model-study/workbooks/tracker.py          (from the repository root)

experiments.toml holds the plan in plain words. Once a model's experiment file exists, its status comes from its
builds and runs on this machine and its numbers from the harness's scorer, so no result is ever typed in. A model
that has not run here but was scored on another machine takes its numbers from results/<experiment>/, which git keeps.

The tracker never scores an experiment in its test phase: reading the test split stays a decision for the person who
runs `modelstudy score`. Their numbers show up here after that.

The workbook goes beside this script and is committed. It is made in PR_Risk_Main's environment (openpyxl).
Everything but write() needs the standard library only, so the tests run in the tooling environment.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
import tomllib
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path[:0] = [p for p in (str(STUDY), str(HERE)) if p not in sys.path]
from modelstudy import metrics as M  # noqa: E402
from modelstudy import runner  # noqa: E402
from modelstudy import score as scoring  # noqa: E402
from modelstudy.config import (  # noqa: E402
    Cell,
    ConfigError,
    Experiment,
    Local,
    load_experiment,
    load_feature_spec,
    load_local,
)

STATUS = {                                  # word: (pill, what it means)
    "Planned": ("gray", "Not started."),
    "Waiting": ("amber", "Needs something else first. The note says what."),
    "Building": ("blue", "Its graphs or tables are being made."),
    "Ready to run": ("purple", "Its graphs or tables are made. Training has not started or is not complete."),
    "Running": ("blue", "Training."),
    "Done": ("green", "Trained with every seed."),
    "Failed": ("red", "Stopped with an error."),
}
ROLE_PILL = {"Reference": "blue", "Candidate": "purple"}        # any other role is gray
LINE_PILL = {"Read": "blue", "Cut": "amber", "Kept": "green", "Left out": "gray"}
ISSUE_STATUS = {"Fixed": "green", "Avoided": "green", "Known limit": "amber", "Counted": "blue", "Checked": "gray"}
ISSUE_COLUMNS = [("#", 4), ("Problem", 26), ("What we saw", 46), ("What it would do to the line graphs", 38),
                 ("What we did", 50), ("Where", 24), ("Status", 13)]
REPLAY_COLUMNS = [("Edit", 38), ("What it is", 58), ("Pull requests", 10), ("Edits", 8),
                  ("Fall of the score (minus: it rises)", 14), ("95% interval", 19),
                  ("Pull requests whose score falls", 14), ("Risky flags that clear", 12),
                  ("Real fixes lower it more by", 14), ("95% interval", 19), ("p", 12), ("A12", 8)]
# The table of the ways to learn from real fixes shares the replay tab's columns
TRIAL_HEADER = ("How the model learnt", "What it fails on", "ROC-AUC", "Change", "Fall for a real fix", "95% interval",
                "More than for a random edit, by", "p", "More than for an ordinary commit, by", "95% interval", "p",
                "A12")
GRAPHS_HEADER = ("Model", "What it fails on", "Pull requests", "With an ordinary commit", "Fall for a real fix",
                 "95% interval", *TRIAL_HEADER[6:])
# The tab of the graph's inputs: its tables share these columns
INPUT_COLUMNS = [("Node", 14), ("Input", 27), ("What it says", 58), ("Read by", 11), ("About the code?", 11),
                 ("How a code change reaches it", 15), ("What has to change", 60), ("Real fixes that move it", 13)]
# The draft's tab: its tables share these columns
DRAFT_WIDTHS = (6, 38, 46, 10, 14, 17, 13, 13, 17, 17, 16, 16, 16, 16)
DRAFT_RULES = ("#", "Rule", "The run that tests it", "Numbers it reads", "Status", "The rule fails if",
               "Validation ROC-AUC", "Change from the draft", "95% interval of the change", "Does the rule hold?",
               "Decisions that change without the code text", "Same change in logistic regression",
               "Same change in boosted trees")
DRAFT_MODELS = ("ID", "Model", "Code it reads", "Layers", "Status", "Reads from",
                "Validation ROC-AUC with the 41 inputs, old trainer",
                "Validation ROC-AUC with the 41 inputs, new trainer",
                "Validation ROC-AUC with the draft, new trainer", "Change from the 41 inputs",
                "95% interval of the change",
                "Gain over the best reference", "Beats every reference by 0.02",
                "Decisions that change without the code text")
VERDICTS = {"Holds": "green", "Holds, but close": "amber", "Fails, but close": "amber", "Fails": "red",
            "Passes": "green", "Close": "amber", "Does not pass": "red"}
CLOSE = 0.01                                # a change this near its limit is called close
ACTIVE = 30 * 60                            # seconds: a log written this recently belongs to a job still running
MODEL_KEYS = {"id", "name", "experiment", "cell", "beats", "role", "code", "nodes", "reads_from", "layers", "features",
              "seeds", "where", "status", "note"}
STAGE1_NAMES = {"size-only": "Logistic regression on size", "lr-41": "Logistic regression on the 41 inputs",
                "xgb-41": "XGBoost on the 41 inputs", "gnn-A": "GNN on the numbers only (Stage 1 model A)",
                "gnn-B": "GNN with CodeBERT embeddings (Stage 1 model B)"}


# --------------------------------------------------------------------------- the plan
def read_plan(path: Path = HERE / "experiments.toml", inputs: Path = STUDY / "features" / "graph_inputs.toml") -> dict:
    """The plan, with every model holding its group's values and its group's name, and what the graph's inputs are."""
    with open(path, "rb") as f:
        plan = tomllib.load(f)
    with open(inputs, "rb") as f:
        plan["inputs"] = tomllib.load(f)
    plan["models"] = [{"status": "Planned", "note": "", "beats": [],
                       **{k: v for k, v in group.items() if k not in ("name", "question", "models")},
                       **model, "group": group["name"]}
                      for group in plan["groups"] for model in group["models"]]
    for row in (plan.get("draft") or {}).get("models", []):
        if "with_41" in row:                                    # the same model with the 41 inputs, same trainer
            row["with_41"] = {"rule": f"{row['id']} with the 41 inputs", "experiment": row["experiment"],
                              "cell": row["with_41"], "spec": "seniors-41", "status": row["status"]}
    for row in draft_rows(plan):
        row.update({"status": row.get("status", "Planned"), "note": row.get("note", "")})
    return plan


def draft_rows(plan: dict) -> list[dict]:
    """The rows of the draft's tab that are runs: those that test its rules, those of the further tests, then the
    models trained again, and the same models with the 41 inputs where those are trained again too."""
    draft = plan.get("draft") or {}
    return [*draft.get("rules", []), *(row for test in draft.get("tests", []) for row in test["rows"]),
            *draft.get("models", []), *(row["with_41"] for row in draft.get("models", []) if row.get("with_41"))]


def plan_problems(plan: dict, experiments: Path = STUDY / "experiments", local: Local | None = None) -> list[str]:
    """What is wrong with the plan, as messages for a person."""
    found, ids = [], [m["id"] for m in plan["models"]]
    if len(ids) != len(set(ids)):
        found.append("two models have the same id")
    for step in plan["steps"]:
        if step["status"] not in STATUS:
            found.append(f"step {step['name']!r}: unknown status {step['status']!r}")
    for i, issue in enumerate((plan.get("issues") or {}).get("rows", []), 1):
        if issue.get("status") not in ISSUE_STATUS:
            found.append(f"issue {i}: status must be one of {sorted(ISSUE_STATUS)}")
        missing = {"problem", "seen", "effect", "done", "where"} - set(issue)
        if missing:
            found.append(f"issue {i}: missing {sorted(missing)}")
    for item in (plan.get("replay") or {}).get("sets", []):
        if not (STUDY / "results" / "fix-replay" / item["run"] / "summary.json").is_file():
            found.append(f"replay: results/fix-replay/{item['run']} has no summary.json")
    for run, _ in ((plan.get("replay") or {}).get("graphs") or {}).get("rows", []):
        if not (STUDY / "results" / "fix-replay" / run / "summary.json").is_file():
            found.append(f"replay: results/fix-replay/{run} has no summary.json")
    trial = (plan.get("replay") or {}).get("trial")
    if trial:
        name = trial["experiment"]
        for run in (name, *(f"fix-replay/{name}.{cell}" for cell, _ in trial["rows"])):
            if not (STUDY / "results" / run / "summary.json").is_file():
                found.append(f"replay: results/{run} has no summary.json")
    for model in plan["models"]:
        where = f"{model['id']}:"
        if set(model) - MODEL_KEYS - {"group"}:
            found.append(f"{where} unknown keys {sorted(set(model) - MODEL_KEYS - {'group'})}")
        if model["status"] not in STATUS:
            found.append(f"{where} unknown status {model['status']!r}")
        for ref in model["beats"]:
            if ref not in ids:
                found.append(f"{where} is compared with {ref}, which is not a model of the plan")
        path = experiments / f"{model.get('experiment')}.toml"
        if model.get("cell") and path.is_file():
            names = [c.name for c in load_experiment(path, local=local).cells]
            if model["cell"] not in names:
                found.append(f"{where} {path.name} has no cell called {model['cell']}")
    if plan.get("inputs"):
        found += input_problems(plan["inputs"], plan["draft"]["keeps"])
    return found + (draft_problems(plan["draft"], ids, experiments, local) if plan.get("draft") else [])


def input_problems(inputs: dict, keeps: list[dict], results: Path = STUDY / "results") -> list[str]:
    """What is wrong with the table of the graph's inputs. Every input of the feature spec has one row, every reason of
    the draft has its words, and every number that the replay builds again was measured."""
    found, spec = [], load_feature_spec(inputs["spec"])["keep"]
    path = results / inputs["moves"]
    record = runner.read_json(path) or {}
    measured = {**record.get("moved", {}), **record.get("lines", {}).get("moved", {})}
    if not measured:
        found.append(f"graph inputs: results/{inputs['moves']} is missing")
    for node in inputs["nodes"]:
        names = [n for row in node["rows"] for n in row["inputs"] if n != "text"]
        kept, where = spec.get(node["type"], "all"), f"graph inputs, {node['name']}:"
        size = next(item["of"] for item in keeps if item["type"] == node["type"])
        if len(names) != len(set(names)) or (len(names) != size if kept == "all" else set(names) != set(kept)):
            found.append(f"{where} its rows are not the inputs of {inputs['spec']}")
        if measured:
            found += [f"{where} {n} was not measured" for row in node["rows"] for n in row["inputs"]
                      if f"{node['type']}:{n}" not in measured]
    found += [f"graph inputs: unknown label {row['reach']!r}"
              for row in (*(r for node in inputs["nodes"] for r in node["rows"]), *inputs["links"])
              if row["reach"] not in inputs["reach"]]
    if set(inputs["left_out"]) != {reason for item in keeps for reason, _ in item["left_out"]}:
        found.append("graph inputs: the reasons for leaving inputs out are not the draft's")
    if inputs.get("left"):
        why = (runner.read_json(results / inputs["left"]["reasons"]) or {}).get("why", {})
        for item in keeps:
            out = {n for _, names in item["left_out"] for n in names}
            rows = next((node["rows"] for node in inputs["left"]["nodes"] if node["type"] == item["type"]), [])
            told = [row["input"] for row in rows if "why" not in row]
            if sorted(told) != sorted(out):
                found.append(f"graph inputs, {item['node']}: the rows of what is left out are not the draft's")
            found += [f"graph inputs, {item['node']}: no reason for leaving out {n}" for n in sorted(out)
                      if f"{item['type']}:{n}" not in why]
    return found


def draft_problems(draft: dict, ids: list[str], experiments: Path, local: Local | None) -> list[str]:
    """What is wrong with the draft's part of the plan. It must match the feature specs and the experiment files."""
    found, spec = [], load_feature_spec(draft["spec"])["keep"]
    for item in draft["keeps"]:
        kept, left = spec.get(item["type"], "all"), [n for _, names in item["left_out"] for n in names]
        if kept != "all" and (len(kept) + len(left) != item["of"] or set(kept) & set(left)):
            found.append(f"draft, {item['node']}: keeps {len(kept)} and leaves out {len(left)} of {item['of']}")
    for row in draft_rows({"draft": draft}):
        where, path = f"draft, {row.get('id') or row['rule']}:", experiments / f"{row.get('experiment')}.toml"
        if row["status"] not in STATUS:
            found.append(f"{where} unknown status {row['status']!r}")
        found += [f"{where} {row[key]} is not a model of the plan" for key in ("id", "model")
                  if key in row and row[key] not in ids]
        if row.get("cell"):
            experiment = load_experiment(path, local=local) if path.is_file() else None
            cell = next((c for c in experiment.cells if c.name == row["cell"]), None) if experiment else None
            if cell is None:
                found.append(f"{where} {path.name} has no cell called {row['cell']}")
                continue
            if cell.is_import:                                  # its list is in the experiment that trained it
                continue
            # a GNN reads the list its cell names, a simple model the one of its table
            params = [cell.params, *(experiment.representations[n].params for n in cell.inputs)]
            if row.get("spec", draft["spec"]) != next((p["feature_spec"] for p in params if "feature_spec" in p), None):
                found.append(f"{where} {cell.name} reads another feature list")
    return found


# --------------------------------------------------------------------------- how far a model is
def active(folder: Path) -> bool:
    """Whether a log in this folder was written recently enough to belong to a running job."""
    return any(time.time() - log.stat().st_mtime < ACTIVE for log in folder.rglob("*.log"))


def cell_state(experiment: Experiment, cell: Cell, local: Local) -> tuple[str | None, str]:
    """(status, remark) of one cell from its builds and runs on this machine. Status None: nothing has started."""
    root = runner.runs_dir(experiment, local)
    try:
        folders = runner.build_folders(experiment, local)
    except ConfigError:                                         # the export is on another machine
        folders = {}
    builds = [folders[n] for n in experiment.build_order(cell.inputs)] if folders and cell.inputs else []
    built = bool(builds) and all(runner.is_built(folders[n]) for n in cell.inputs)
    rows = runner.read_csv(root / "slice.csv") if (root / "slice.csv").is_file() else []
    count = dict.fromkeys(("done", "changed", "running", "failed"), 0)
    for seed in cell.seeds:
        out = root / cell.name / f"seed{seed}"
        if (runner.read_json(out / "run.json") or {}).get("status") == "finished":
            changed = built and not cell.is_import and runner.run_state(
                out, runner.fingerprint(cell, seed, rows, folders, experiment)) == "stale"
            count["changed" if changed else "done"] += 1
        elif out.is_dir():
            count["running" if active(out) else "failed"] += 1

    progress = f"{count['done']} of {len(cell.seeds)} seeds done."
    if count["done"] == len(cell.seeds):
        return "Done", ""
    if count["running"]:
        return "Running", progress
    if count["failed"]:
        return "Failed", f"See train.log in runs/{root.name}/{cell.name}. {progress}"
    if count["changed"]:
        return "Ready to run", "Its settings or code changed after it ran, so it has to run again."
    if count["done"]:
        return "Ready to run", progress
    if built:
        return "Ready to run", ""
    if any(b.is_dir() and not runner.is_built(b) and active(b) for b in builds):
        return "Building", ""
    return None, ""


def state(experiment: Experiment, cell: str | None, local: Local) -> tuple[str | None, str]:
    """The state of one cell, or of a whole experiment: Done when every cell is, else the first that is not."""
    states = [cell_state(experiment, c, local) for c in experiment.cells if cell in (None, c.name)]
    return next((s for s in states if s[0] != "Done"), ("Done", ""))


# --------------------------------------------------------------------------- results
def summary_of(experiment: Experiment, local: Local) -> dict | None:
    """The scorer's summary, scored again when a run is newer than it. A test-phase one is only read."""
    root = runner.runs_dir(experiment, local)
    path = root / "scores" / "summary.json"
    found = runner.read_json(path)
    runs = [p.stat().st_mtime for p in root.glob("*/seed*/run.json")]
    current = found and found.get("phase") == experiment.phase and path.stat().st_mtime >= max(runs, default=0)
    if current or experiment.phase == "test":
        return found
    try:
        return scoring.score(experiment, local, echo=lambda *_: None)
    except ConfigError:                                         # nothing has run yet
        return None


def has_run_here(experiment: Experiment, cell: str | None, local: Local) -> bool:
    root = runner.runs_dir(experiment, local)
    return any(any((root / c.name).glob("seed*")) for c in experiment.cells if cell in (None, c.name))


def kept_summary(name: str, experiment: Experiment | None = None, cell: str | None = None,
                 results: Path = STUDY / "results") -> dict | None:
    """The scores git keeps of an experiment, when they hold every seed of the cell (or of all its cells)."""
    summary = runner.read_json(results / name / "summary.json")
    if summary and experiment:
        for c in experiment.cells:
            if cell in (None, c.name) and not set(c.seeds) <= set(summary["cells"].get(c.name, {}).get("seeds", [])):
                return None
    return summary


def results_of(summary: dict, cell: str) -> dict | None:
    """One cell's numbers: means over seeds, and the share of decisions that change without the code text. They are on
    validation, or on the held-out part of an experiment that cuts the training PRs again."""
    item = summary["cells"].get(cell)
    if item is None:
        return None
    checks, on = [c["flips"] / c["n"] for c in item["code_check"].values()], item[scoring.judged(summary)]["roc_auc"]
    found = {"seeds": len(item["seeds"]), "val": on["mean"], "val_sd": on["sd"] if len(item["seeds"]) > 1 else None,
             "code_flips": sum(checks) / len(checks) if checks else None}
    for pair, change in (summary.get("paired") or {}).items() if summary.get("split") else ():
        name, reference = pair.split(" - ")
        if name == cell:
            found.setdefault("against", {})[reference] = {
                "interval": change["interval"],
                "averaged": summary["averaged"][cell] - summary["averaged"][reference]}
    if summary["phase"] == "test":
        low, high = (summary.get("intervals") or {}).get(cell) or (None, None)
        found.update({"test": item["test"]["roc_auc"]["mean"], "low": low, "high": high,
                      "pr_auc": item["test"]["pr_auc"]["mean"], "mcc": item["test"]["mcc"]["mean"],
                      "recall20": item["test"]["recall_at_20_effort"]["mean"]})
    return found


def collect(plan: dict, local: Local, experiments: Path = STUDY / "experiments",
            results: Path = STUDY / "results") -> dict:
    """Fill the plan's models with their status, a remark and their results from the harness."""
    loaded: dict[str, tuple[Experiment, dict | None] | None] = {}
    for model in (*plan["models"], *draft_rows(plan)):
        name = model.get("experiment")
        if name not in loaded:
            path = experiments / f"{name}.toml"
            experiment = load_experiment(path, local=local) if name and path.is_file() else None
            loaded[name] = (experiment, summary_of(experiment, local)) if experiment else None
        if loaded[name] is None:
            continue
        experiment, summary = loaded[name]
        status, remark = state(experiment, model.get("cell"), local)
        if status != "Done" and not has_run_here(experiment, model.get("cell"), local):
            kept = kept_summary(experiment.name, experiment, model.get("cell"), results)
            if kept:                                            # scored on another machine
                status, remark, summary = "Done", "", kept
        # "Waiting" in the plan is a person's hold. Finished builds do not lift it, a started run does.
        if not (model["status"] == "Waiting" and status == "Ready to run"):
            model["status"] = status or model["status"]
        model["note"] = " ".join(part for part in (model["note"], remark) if part)
        if status == "Done" and summary and model.get("cell"):
            model["results"] = results_of(summary, model["cell"])
    check = loaded.get("stage1-check")
    for item in plan.get("checks", []):
        summary = runner.read_json(local.runs_root / item["run"] / "scores" / "summary.json") \
            or kept_summary(item["run"], results=results)
        item["rows"] = [(label, results_of(summary, cell)) for cell, label in item["models"]] if summary else []
    plan["setup_check"] = (check[1] or kept_summary("stage1-check", results=results) or {}).get("expect") \
        if check else None
    if plan.get("draft"):
        compare_draft(plan, results)
    if plan.get("inputs"):
        inputs = plan["inputs"]
        inputs["measured_on"] = runner.read_json(results / inputs["moves"])
        if inputs.get("left"):
            inputs["why_out"] = (runner.read_json(results / inputs["left"]["reasons"]) or {}).get("why", {})
            cells = (runner.read_json(results / inputs["left"]["gains"] / "summary.json") or {}).get("cells", {})
            scored = {name: cell["test"]["roc_auc"]["mean"] for name, cell in cells.items()}
            inputs["gains"] = {name: value - scored["draft"] for name, value in scored.items() if name != "draft"}
    for item in (plan.get("replay") or {}).get("sets", []):
        item["summary"] = runner.read_json(results / "fix-replay" / item["run"] / "summary.json")
    graphs = (plan.get("replay") or {}).get("graphs")
    if graphs:
        graphs["replays"] = {run: runner.read_json(results / "fix-replay" / run / "summary.json")
                             for run, _ in graphs["rows"]}
    trial = (plan.get("replay") or {}).get("trial")
    if trial:
        trial["scores"] = runner.read_json(results / trial["experiment"] / "summary.json")
        trial["replays"] = {cell: runner.read_json(results / "fix-replay" / f"{trial['experiment']}.{cell}" /
                                                   "summary.json") for cell, _ in trial["rows"]}
    return plan


# --------------------------------------------------------------------------- the draft against the 41 inputs
def kept_scores(model: dict, results: Path) -> tuple[list[str], list[int], list[list[float]]] | None:
    """The validation pull requests, their labels and a model's scores per seed, from the predictions git keeps."""
    keys, labels, seeds = None, None, []
    for path in sorted((results / model["experiment"] / "predictions" / model["cell"]).glob("seed*.csv")):
        rows = sorted((r for r in runner.read_csv(path) if r["split"] == "val"), key=lambda r: r["key"])
        if keys not in (None, [r["key"] for r in rows]):
            return None
        keys, labels = [r["key"] for r in rows], [int(r["label"]) for r in rows]
        seeds.append([float(r["score"]) for r in rows])
    return (keys, labels, seeds) if seeds else None


def compare_draft(plan: dict, results: Path) -> None:
    """
    Give every scored row of the draft's tab the 95% interval of its change in validation ROC-AUC: a rule's run against
    the draft, a model against itself with the 41 inputs. A GNN is only compared with one from the same trainer. The
    interval counts two kinds of chance: which pull requests are in the split, and the training seeds. Three seeds say
    little about one model, so the GNNs share one spread between seeds.
    """
    draft, by_id = plan["draft"], {m["id"]: m for m in plan["models"]}
    for row in draft["rules"]:
        if row.get("model"):                                    # a model of the plan as it is, already scored there
            row.update({k: by_id[row["model"]].get(k) for k in ("experiment", "cell", "status", "results")})
    twins = [row["with_41"] for row in draft["models"] if row.get("with_41")]
    scored = {(m["experiment"], m["cell"]): m["results"]
              for m in (*plan["models"], *draft["rules"], *draft["models"], *twins) if m.get("results")}

    def spread(r: dict) -> float:
        return r["val_sd"] ** 2 * r["seeds"] / (r["seeds"] - 1) if r["seeds"] > 1 else 0.0

    gnns = [spread(r) for r in scored.values() if r["code_flips"] is not None and r["seeds"] > 1]

    def interval(new: dict, old: dict) -> str | None:
        a, b = (kept_scores(m, results) if m.get("results") else None for m in (new, old))
        if not a or not b or a[:2] != b[:2]:
            return None
        noise = M.paired_auc_variance(a[1], a[2], b[2]) + sum(
            (sum(gnns) / len(gnns) if r["code_flips"] is not None and gnns else spread(r)) / r["seeds"]
            for r in (new["results"], old["results"]))
        change, reach = new["results"]["val"] - old["results"]["val"], 1.96 * math.sqrt(noise)
        return f"{change - reach:+.3f} to {change + reach:+.3f}"

    simple = (runner.read_json(results / draft["simple_models"]) or {}).get("parts", {})
    for row in draft["rules"][1:]:
        row["interval"] = interval(row, draft["rules"][0])
        row["simple"] = [simple.get(row.get("part"), {}).get(kind, {}).get("change")
                         for kind in ("logistic regression", "boosted trees")]
    for row in draft["models"]:
        same = with_41(row, by_id[row["id"]])
        row["interval"] = interval(row, same) if same else None
    for test in draft.get("tests", []):                         # scored on other pull requests: the scorer's interval
        for row in test["rows"]:
            against = (row.get("results") or {}).get("against", {}).get(test["rows"][0].get("cell"), {})
            low, high = against.get("interval") or (None, None)
            row["interval"] = f"{low:+.3f} to {high:+.3f}" if low is not None else None
            row["averaged"] = against.get("averaged")


def with_41(row: dict, model: dict) -> dict | None:
    """What a draft model is compared with: itself with the 41 inputs, trained the same way. Simple models (they have no
    layers) do not have the GNN's trainer, so theirs is the model of the plan."""
    return row.get("with_41") or (None if model.get("layers") else model)


def numbers_of(spec: str, keeps: list[dict]) -> int:
    """How many numbers a feature list holds, over the node types it names."""
    keep = load_feature_spec(spec)["keep"]
    return sum(item["of"] if keep[item["type"]] == "all" else len(keep[item["type"]])
               for item in keeps if item["type"] in keep)


# --------------------------------------------------------------------------- the workbook
COLUMNS = [("ID", 6), ("Experiment", 18), ("Model", 40), ("Code it reads", 32), ("Nodes in the graph", 27),
           ("Reads from", 16), ("Layers", 9), ("Features", 18), ("Role", 12), ("Seeds", 12), ("Runs on", 11),
           ("Status", 14), ("Note", 56), ("Run name", 32)]
RESULTS = [("ID", 6), ("Model", 37), ("Reads from", 16), ("Layers", 9), ("Status", 14), ("Seeds run", 9),
           ("Validation ROC-AUC", 12), ("Spread over seeds (SD)", 12), ("Gain over the best reference", 14),
           ("Beats every reference by 0.02", 14), ("Decisions that change without the code text", 19),
           ("Test ROC-AUC", 12), ("95% interval", 15), ("Test PR-AUC", 12), ("Test MCC", 10),
           ("Recall at 20% effort", 12)]


def column(columns: list[tuple[str, int]], name: str) -> int:
    return [c[0] for c in columns].index(name) + 1


def draft_places(draft: dict) -> tuple[int, int, list[int], int]:
    """The first row of each of the draft tab's tables: what it keeps, the rules, each further test, the models. Between
    two tables are the first one's notes, a gap, and the title and header of the second."""
    rules = 6 + len(draft["keeps"]) + 4
    tests, row = [], rules + len(draft["rules"]) + 5
    for test in draft.get("tests", []):
        tests.append(row)
        row += len(test["rows"]) + len(test["notes"]) + 3
    return 6, rules, tests, row


def test_header(test: dict) -> tuple[str, ...]:
    """The header of a further test, whose runs are compared with its first row. A row fails a rule (`fails`) or passes
    a bar (`passes`), each with its `limit`. Just below a bar is called close."""
    what = ("Model", "What it is", "It passes if", "Does it pass?") if any("passes" in r for r in test["rows"]) else \
        ("Rule", "The run that tests it", "The rule fails if", "Does the rule hold?")
    return ("#", what[0], what[1], "Numbers it reads", "Status", what[2], "Held-out ROC-AUC",
            f"Change from {test.get('base', 'the draft')}", "95% interval of the change", what[3],
            "Decisions that change without the code text", "Change with each version's models averaged")


def write(plan: dict, path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    from style import FONT, Sheet

    pills = {word: kind for word, (kind, _) in STATUS.items()}
    trained = [m for m in plan["models"] if m.get("cell")]
    wb = Workbook()
    wb.remove(wb.active)

    # ---------------------------------------------------------------- Overview
    s = Sheet(wb, "Overview", "green", (2, 25, 96, 13, 11, 14))
    today = datetime.now()
    s.title(plan["title"], f"Updated on {today.day} {today:%B %Y}. Made by model-study/workbooks/tracker.py in the "
                           "experiments repository. Every result comes from the scored runs.")
    row = 4
    for label, text in plan["about"]:
        s.put(row, 2, label, bold=True, wrap=True)
        s.put(row, 3, text, wrap=True)
        row += 1

    s.section(row + 1, "Experiments", col=2)
    s.header(row + 2, ["Experiment", "Question", "Total", "Done", "Status"], col=2)
    row = first = row + 3
    group_col, status_col = (get_column_letter(column(COLUMNS, n)) for n in ("Experiment", "Status"))
    counted = [(group["name"], group["question"], None) for group in plan["groups"]]
    draft = plan.get("draft")
    if draft:
        _, rules, tests, models = draft_places(draft)
        counted += [(f"{draft['tab']}: {name}", question, f"'{draft['tab']}'!$E${start}:$E${start + len(rows) - 1}")
                    for name, question, start, rows in (
                        ("the rules", "Do the rules behind the draft feature list hold?", rules, draft["rules"]),
                        *((test["name"], test["question"], start, test["rows"])
                          for test, start in zip(draft.get("tests", []), tests, strict=True)),
                        ("every model", "Do the answers stay the same when the models read the draft instead of the "
                                        "41 inputs?", models, draft["models"])) if rows]
    for name, question, cells in counted:
        def count(word: str | None = None, cell: str = f"$B{row}", cells: str | None = cells) -> str:
            if cells:                                           # the draft's tab: the status cells of one table
                return f'COUNTIF({cells},"{word}")' if word else f"ROWS({cells})"
            test = f',Experiments!${status_col}:${status_col},"{word}"' if word else ""
            return f"COUNTIFS(Experiments!${group_col}:${group_col},{cell}{test})"

        s.put(row, 2, name, bold=True, wrap=True)
        s.put(row, 3, question, wrap=True)
        s.put(row, 4, f"={count()}", center=True)
        s.put(row, 5, f"={count('Done')}", center=True)
        s.put(row, 6, f'=IF({count("Done")}={count()},"Done",IF({count("Failed")}>0,"Failed",'
                      f'IF({count("Running")}+{count("Building")}>0,"Running",'
                      f'IF({count("Ready to run")}>0,"Ready to run",IF({count("Waiting")}>0,"Waiting",'
                      f'IF({count("Done")}>0,"Ready to run","Planned"))))))', center=True)
        row += 1
    s.live_pills(6, first, row - 1, pills, dropdown=False)

    s.section(row + 1, "Preparation", col=2)
    s.header(row + 2, ["Step", "What it gives", "When", "Where", "Status"], col=2)
    row = first = row + 3
    for step in plan["steps"]:
        name = s.put(row, 2, step["name"], bold=True, wrap=True)
        if step.get("link"):
            name.hyperlink = step["link"]
            name.font = Font(name=FONT, size=10, bold=True, underline="single", color="0B5394")
        s.put(row, 3, step["gives"], wrap=True)
        s.put(row, 4, step["when"] or None, center=True)
        s.put(row, 5, step["where"], center=True)
        s.put(row, 6, step["status"], center=True)
        row += 1
    s.live_pills(6, first, row - 1, pills)

    s.section(row + 1, "Words used", col=2)
    row += 2
    for label, text in plan["words"]:
        s.put(row, 2, label, bold=True, wrap=True)
        s.put(row, 3, text, wrap=True)
        row += 1
    s.section(row + 1, "Status words", col=2)
    row += 2
    for word, (kind, text) in STATUS.items():
        s.pill(row, 2, word, kind)
        s.put(row, 3, text, wrap=True)
        row += 1

    # ---------------------------------------------------------------- Experiments
    s = Sheet(wb, "Experiments", "blue", [w for _, w in COLUMNS])
    s.title("Experiments", "One row per model. Every GNN also reads the PR's title and description and its commit "
                           "messages, as CodeBERT embeddings.")
    s.header(4, [name for name, _ in COLUMNS], filtered=True)
    s.ws.row_dimensions[4].height = 34
    for i, m in enumerate(plan["models"], 5):
        s.put(i, 1, m["id"], bold=True, center=True)
        s.put(i, 2, m["group"], wrap=True)
        s.put(i, 3, m["name"], bold=True, wrap=True)
        for name, key in (("Code it reads", "code"), ("Nodes in the graph", "nodes"), ("Reads from", "reads_from"),
                          ("Features", "features"), ("Note", "note")):
            s.put(i, column(COLUMNS, name), m.get(key) or None, wrap=True)
        for name, key in (("Layers", "layers"), ("Seeds", "seeds"), ("Runs on", "where"), ("Status", "status")):
            value = m.get(key) or None
            s.put(i, column(COLUMNS, name), int(value) if str(value).isdigit() else value, center=True)
        s.pill(i, column(COLUMNS, "Role"), m["role"], ROLE_PILL.get(m["role"], "gray"))
        s.put(i, column(COLUMNS, "Run name"),
              " / ".join(m[k] for k in ("experiment", "cell") if m.get(k)) or None, wrap=True)
    last = 4 + len(plan["models"])
    s.live_pills(column(COLUMNS, "Status"), 5, last, pills)
    s.ws.freeze_panes = "D5"
    s.ws.auto_filter.ref = f"A4:{get_column_letter(len(COLUMNS))}{last}"

    # ---------------------------------------------------------------- Results
    s = Sheet(wb, "Results", "purple", [w for _, w in RESULTS])
    s.title("Results", "Means over seeds. A model passes when its validation ROC-AUC beats every reference by 0.02. "
                       "The test columns are filled once, for the final test.")
    s.header(4, [name for name, _ in RESULTS])
    s.ws.row_dimensions[4].height = 58
    place = {m["id"]: i for i, m in enumerate(trained, 5)}
    at = {name: column(RESULTS, name) for name, _ in RESULTS}
    val, gain = (get_column_letter(at[n]) for n in ("Validation ROC-AUC", "Gain over the best reference"))
    id_col = get_column_letter(column(COLUMNS, "ID"))
    for m in trained:
        i, r = place[m["id"]], m.get("results") or {}

        def cell(name: str, value, fmt: str | None = None, row: int = i) -> None:
            s.put(row, at[name], value, fmt, center=True)

        s.put(i, at["ID"], m["id"], bold=True, center=True)
        s.put(i, at["Model"], m["name"], wrap=True)
        s.put(i, at["Reads from"], m.get("reads_from"), wrap=True)
        cell("Layers", m.get("layers"))
        cell("Status", f"=INDEX(Experiments!${status_col}:${status_col},"
                       f"MATCH($A{i},Experiments!${id_col}:${id_col},0))")
        cell("Seeds run", r.get("seeds"))
        cell("Validation ROC-AUC", r.get("val"), "0.000")
        cell("Spread over seeds (SD)", r.get("val_sd"), "0.000")
        gained = passes = None
        if m["beats"]:                                          # blank until every reference has a score
            refs = ",".join(f"${val}${place[ref]}" for ref in m["beats"])
            gained = f'=IF(AND(ISNUMBER({val}{i}),COUNT({refs})={len(m["beats"])}),{val}{i}-MAX({refs}),"")'
            passes = f'=IF(ISNUMBER({gain}{i}),IF({gain}{i}>=0.02,"Yes","No"),"")'
        cell("Gain over the best reference", gained, "+0.0000;-0.0000;0.0000")
        cell("Beats every reference by 0.02", passes)
        cell("Decisions that change without the code text", r.get("code_flips"), "0.0%")
        cell("Test ROC-AUC", r.get("test"), "0.000")
        cell("95% interval", f"{r['low']:.3f} to {r['high']:.3f}" if r.get("low") is not None else None)
        cell("Test PR-AUC", r.get("pr_auc"), "0.000")
        cell("Test MCC", r.get("mcc"), "0.000")
        cell("Recall at 20% effort", r.get("recall20"), "0.000")
    last = 4 + len(trained)
    s.live_pills(at["Status"], 5, last, pills, dropdown=False)
    s.live_pills(at["Beats every reference by 0.02"], 5, last, {"Yes": "green", "No": "gray"}, dropdown=False)
    s.ws.freeze_panes = "C5"

    if plan.get("setup_check"):
        row = last + 2
        s.section(row, "Setup check (C1): Stage 1's test ROC-AUC, scored again", col=2)
        s.header(row + 1, ["Model", "Stage 1", "New setup", "Same"], col=2)
        for i, (name, v) in enumerate(plan["setup_check"].items(), row + 2):
            s.put(i, 2, STAGE1_NAMES.get(name, name), wrap=True)
            s.put(i, 3, v["expected"], "0.0000", center=True)
            s.put(i, 4, v["got"], "0.0000", center=True)
            s.pill(i, 5, "Yes" if v["passes"] else "No", "green" if v["passes"] else "red")

        row += 2 + len(plan["setup_check"])
    else:
        row = last + 1

    for item in plan.get("checks", []):
        rows = [(label, r) for label, r in item.get("rows", []) if r]
        if not rows:
            continue
        s.section(row + 1, item["name"], col=2)
        s.remark(row + 2, 2, item["remark"])
        names = ["Model", "Validation ROC-AUC", "Seeds", "Decisions changed without code"]
        s.header(row + 3, names, col=2)
        s.ws.row_dimensions[row + 3].height = 44
        for i, (label, r) in enumerate(rows, row + 4):
            s.put(i, 2, label, wrap=True)
            s.put(i, 3, r["val"], "0.000", center=True)
            s.put(i, 4, r["seeds"], center=True)
            s.put(i, 5, r["code_flips"], "0.0%", center=True)
        row += 4 + len(rows)

    if draft:
        write_draft(Sheet(wb, draft["tab"], "purple", DRAFT_WIDTHS), plan, pills, "Results", place, val)

    if plan.get("inputs"):
        write_inputs(Sheet(wb, plan["inputs"]["tab"], "teal", [w for _, w in INPUT_COLUMNS]), plan["inputs"],
                     draft["keeps"])

    if plan.get("replay"):
        write_replay(Sheet(wb, plan["replay"]["tab"], "purple", [w for _, w in REPLAY_COLUMNS]), plan["replay"])

    # ---------------------------------------------------------------- problems met with a tool
    issues = plan.get("issues")
    if issues:
        s = Sheet(wb, issues["tab"], "teal", [w for _, w in ISSUE_COLUMNS])
        s.title(issues["title"], issues["note"])
        s.header(4, [name for name, _ in ISSUE_COLUMNS])
        for i, issue in enumerate(issues["rows"], 5):
            s.put(i, 1, i - 4, center=True)
            s.put(i, 2, issue["problem"], wrap=True, bold=True)
            for j, key in enumerate(("seen", "effect", "done", "where"), 3):
                s.put(i, j, issue[key], wrap=True)
            s.pill(i, 7, issue["status"], ISSUE_STATUS[issue["status"]])
        s.ws.freeze_panes = "C5"

    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def write_draft(s, plan: dict, pills: dict, results_tab: str, place: dict[str, int], val: str) -> None:
    """The draft's tab. `place` has each model's row in the results tab, and `val` is its validation ROC-AUC column."""
    draft, by_id = plan["draft"], {m["id"]: m for m in plan["models"]}
    first_kept, first_rule, first_tests, first_model = draft_places(draft)
    signed, last_col = "+0.000;-0.000;0.000", len(DRAFT_WIDTHS)
    s.title(draft["title"], draft["note"])

    def lines(text: str, width: int) -> int:                    # how many lines a wrapped text takes, roughly
        return math.ceil(len(text) * 1.05 / width)

    # ------------------------------------------------ what the draft keeps
    def across(row: int, value: str | None) -> None:            # one cell over the columns F to the last
        s.put(row, 6, value, wrap=True)
        s.ws.merge_cells(start_row=row, start_column=6, end_row=row, end_column=last_col)

    spec = load_feature_spec(draft["spec"])["keep"]
    s.section(first_kept - 2, "What the draft keeps", col=2)
    s.header(first_kept - 1, ["Node", "The numbers it keeps", "Kept", "Of", "What it leaves out"], col=2)
    s.ws.merge_cells(start_row=first_kept - 1, start_column=6, end_row=first_kept - 1, end_column=last_col)
    for i, item in enumerate(draft["keeps"], first_kept):
        kept = spec.get(item["type"], "all")
        names = item.get("keeps") or ", ".join(kept) or "None"
        left = " ".join(f"{reason}: {', '.join(out)}." for reason, out in item["left_out"]) or "Nothing"
        s.put(i, 2, item["node"], bold=True, wrap=True)
        s.put(i, 3, names, wrap=True)
        s.put(i, 4, item["of"] if kept == "all" else len(kept), center=True)
        s.put(i, 5, item["of"], center=True)
        across(i, left)
        s.ws.row_dimensions[i].height = 5 + 13 * max(lines(names, DRAFT_WIDTHS[2]), lines(left, sum(DRAFT_WIDTHS[5:])))
    s.remark(first_kept + len(draft["keeps"]), 2, draft["beside"])

    # ------------------------------------------------ do the rules hold?
    def tested(first: int, title: str, header: tuple, rows: list[dict], notes: tuple, last_word: bool) -> None:
        """A table of runs, each compared with its first row. A close call is named unless this table has the last word
        on it."""
        s.section(first - 2, title, col=2)
        s.header(first - 1, header)
        s.ws.row_dimensions[first - 1].height = 58
        base, last = f"$G${first}", first + len(rows) - 1
        for i, row in enumerate(rows, first):
            r, limit = row.get("results") or {}, row.get("limit")
            s.put(i, 1, i - first or None, center=True)
            s.put(i, 2, row["rule"], bold=True, wrap=True)
            s.put(i, 3, row["run"], wrap=True)
            s.put(i, 4, row.get("numbers", numbers_of(row["spec"], draft["keeps"])), center=True)
            s.put(i, 5, row["status"], center=True)
            s.put(i, 6, row.get("fails") or row.get("passes"), center=True)
            s.put(i, 7, r.get("val"), "0.000", center=True)
            change = verdict = None
            if i > first and (limit is not None or last_word):
                change = f'=IF(AND(ISNUMBER(G{i}),ISNUMBER({base})),G{i}-{base},"")'
            if row.get("passes"):
                verdict = (f'=IF(ISNUMBER(H{i}),IF(H{i}>{limit},"Passes",'
                           f'IF(H{i}>={limit - CLOSE:.2f},"Close","Does not pass")),"")')
            elif limit is not None:
                fails, holds = '"Fails"', '"Holds"'
                if not last_word:
                    fails = f'IF(H{i}<{limit + CLOSE:.2f},"Fails, but close","Fails")'
                    holds = f'IF(H{i}>{limit - CLOSE:.2f},"Holds, but close","Holds")'
                verdict = f'=IF(ISNUMBER(H{i}),IF(H{i}{">" if limit < 0 else ">="}{limit},{fails},{holds}),"")'
            s.put(i, 8, change, signed, center=True)
            s.put(i, 9, row.get("interval"), center=True)
            s.put(i, 10, verdict, center=True)
            s.put(i, 11, r.get("code_flips"), "0.0%", center=True)
            for j, value in enumerate([row.get("averaged")] if last_word else row.get("simple") or [None, None], 12):
                s.put(i, j, value, signed, center=True)
        s.live_pills(5, first, last, pills)
        s.live_pills(10, first, last, VERDICTS, dropdown=False)
        for i, note in enumerate(notes, last + 1):
            s.remark(i, 2, note)

    tested(first_rule, "Do the rules hold? Tested on M4 (method nodes, every node type, 3 layers)", DRAFT_RULES,
           draft["rules"], (draft["rules_note"], draft["simple_note"]), last_word=False)
    for test, first in zip(draft.get("tests", []), first_tests, strict=True):
        tested(first, test["title"], test_header(test), test["rows"], test["notes"], last_word=True)

    # ------------------------------------------------ every model again
    s.section(first_model - 2, "Every model again, with the draft", col=2)
    s.header(first_model - 1, DRAFT_MODELS)
    s.ws.row_dimensions[first_model - 1].height = 58
    here = {row["id"]: i for i, row in enumerate(draft["models"], first_model)}
    for row in draft["models"]:
        i, model, r = here[row["id"]], by_id[row["id"]], row.get("results") or {}
        s.put(i, 1, row["id"], bold=True, center=True)
        s.put(i, 2, row.get("name") or model["name"], bold=True, wrap=True)
        s.put(i, 3, model.get("code"), wrap=True)
        s.put(i, 4, model.get("layers"), center=True)
        s.put(i, 5, row["status"], center=True)
        s.put(i, 6, model.get("reads_from"), center=True)
        old, same = f"{results_tab}!${val}${place[row['id']]}", with_41(row, model)
        s.put(i, 7, f'=IF(ISNUMBER({old}),{old},"")', "0.000", center=True)
        s.put(i, 8, ((row.get("with_41") or {}).get("results") or {}).get("val"), "0.000", center=True)
        s.put(i, 9, r.get("val"), "0.000", center=True)
        base = "G" if same is model else "H"
        s.put(i, 10, f'=IF(AND(ISNUMBER({base}{i}),ISNUMBER(I{i})),I{i}-{base}{i},"")' if same else None, signed,
              center=True)
        s.put(i, 11, row.get("interval"), center=True)
        gained = passes = None
        if model["beats"]:                                      # the references with the 41 inputs, and with the draft
            refs = ",".join([f"{results_tab}!${val}${place[ref]}" for ref in model["beats"]]
                            + [f"$H${here[ref['id']]}" for ref in draft["models"]
                               if ref["id"] in model["beats"] and ref.get("with_41")]
                            + [f"$I${here[ref]}" for ref in model["beats"] if ref in here])
            gained = f'=IF(AND(ISNUMBER(I{i}),COUNT({refs})={refs.count(",") + 1}),I{i}-MAX({refs}),"")'
            passes = f'=IF(ISNUMBER(L{i}),IF(L{i}>=0.02,"Yes","No"),"")'
        s.put(i, 12, gained, signed, center=True)
        s.put(i, 13, passes, center=True)
        s.put(i, 14, r.get("code_flips"), "0.0%", center=True)
    last = first_model + len(draft["models"]) - 1
    s.live_pills(5, first_model, last, pills)
    s.live_pills(13, first_model, last, {"Yes": "green", "No": "gray"}, dropdown=False)
    for i, note in enumerate(draft["models_notes"], last + 1):
        s.remark(i, 2, note)
    s.ws.freeze_panes = "C4"


def share_moved(node_type: str, names: list[str], measured: dict | None) -> float | str:
    """The share of the real fixes that move these inputs, or its range."""
    keys = [f"{node_type}:{n}" for n in names]
    part = next((p for p in (measured or {}, (measured or {}).get("lines") or {})
                 if all(key in p.get("moved", {}) for key in keys)), None)
    if part is None:
        return "Not measured"
    shares = [part["moved"][key] / part["fixes"] for key in keys]
    low, high = min(shares), max(shares)
    return high if f"{low:.0%}" == f"{high:.0%}" else f"{low:.0%} to {high:.0%}"


def write_code_graphs(s, row: int, inputs: dict) -> int:
    """What each code graph version holds and how its lines are chosen, with the numbers of the code-lines build.
    Returns the next free row."""
    versions, found = inputs["code_graphs"], inputs["measured_on"]["code_lines"]
    numbers = {node["type"]: sum(len(r["inputs"]) for r in node["rows"] if r["inputs"] != ["text"])
               for node in inputs["nodes"]}
    texts = sum(any(r["inputs"] == ["text"] for r in node["rows"]) for node in inputs["nodes"])
    s.section(row, versions["title"], col=2)
    s.remark(row + 1, 2, versions["note"])
    s.header(row + 2, ["Version", "What joins its lines", "Numbers", "Texts", "Links between lines",
                       "What it adds to the graph"], col=2)
    row += 3
    for item in versions["rows"]:
        lines = bool(item["links"])
        for col, (value, how) in enumerate((
                (item["name"], {"bold": True, "wrap": True}), (item["linked"], {"wrap": True}),
                (sum(numbers.values()) - (0 if lines else numbers["stmt"]), {"center": True}),
                (texts - (not lines), {"center": True}),
                (sum(found["edges"][kind] for kind in item["links"]) if lines else None,
                 {"fmt": "#,##0", "center": True}),
                (item["adds"], {"wrap": True})), 2):
            s.put(row, col, value, **how)
        row += 1

    chosen = versions["lines"]
    without = sum(found["changed_lines_without_node"].values())
    counts = {"changed": (found["changed_lines_with_node"], found["lines"]),
              "background": (found["lines"] - found["changed_lines_with_node"], found["lines"]),
              "without": (without, found["changed_lines"])}
    words = {"prs": f"{found['prs']:,}", "files": f"{found['java_files']:,}", "hops": found["hops"]}
    s.section(row + 1, chosen["title"], col=2)
    s.remark(row + 2, 2, chosen["note"].format(**words))
    s.header(row + 3, ["Step", "What happens", "Lines", "Share", "Result", "Why"], col=2)
    row += 4
    for item in chosen["rows"]:
        count, of = counts.get(item.get("count"), (None, None))
        s.put(row, 2, item["step"], bold=True, wrap=True)
        s.put(row, 3, item["what"].format(**words), wrap=True)
        s.put(row, 4, count, "#,##0", center=True)
        s.put(row, 5, count / of if count else None, "0%", center=True)
        s.pill(row, 6, item["result"], LINE_PILL[item["result"]])
        s.put(row, 7, item.get("why"), wrap=True)
        row += 1
    return row


def write_inputs(s, inputs: dict, keeps: list[dict]) -> None:
    """What the graph holds: every input with what it says and whether a code change can move it, the links, and what
    the draft left out."""
    measured, labels = inputs.get("measured_on"), inputs["reach"]
    s.title(inputs["title"], inputs["note"])

    counts = {label: sum(len(row["inputs"]) for node in inputs["nodes"] if node["type"] != "stmt"
                         for row in node["rows"] if row["reach"] == label and row["inputs"] != ["text"])
              for label in labels}
    s.section(4, "Can a code change move it?", col=2)
    s.header(5, ["How a code change reaches it", "What it means", f"{inputs['main_model']}'s numbers"], col=2)
    row = 6
    for label, (colour, means) in labels.items():
        s.pill(row, 2, label, colour)
        s.put(row, 3, means, wrap=True)
        s.put(row, 4, counts[label], center=True)
        row += 1
    total, moves, main = sum(counts.values()), counts["Indirect"], inputs["main_model"]
    texts = [share_moved(t, ["text"], measured) for t in ("method", "file")]
    remarks = [f"{main} reads {total} numbers, and the text of every changed file and method. Editing lines can move "
               f"{moves} of the numbers and both texts. The other {total - moves} have to stay locked in a "
               "counterfactual, unless it may add or remove whole files.",
               f"Moving an input is not enough. {main}'s score does not fall when a bug is really fixed: see the tab "
               "Real-fix replay."]
    if measured:
        remarks.insert(1, f"A real fix reaches the text of a method ({texts[0]:.0%} of the fixes) more often than the "
                          f"text of a file ({texts[1]:.0%}), because a file node reads only the first 512 tokens of "
                          "the whole file's diff.")
    for text in remarks:
        s.remark(row, 2, text)
        row += 1

    if (measured or {}).get("code_lines"):
        row = write_code_graphs(s, row + 1, inputs)

    s.section(row + 1, "In the graph")
    row += 2
    on_lines = (measured or {}).get("lines") or {}
    still = on_lines.get("without_an_edit") or {"prs": 1, "moved": {}}
    words = {"line_fixes": on_lines.get("fixes"), "line_prs": on_lines.get("prs"),
             **{kind: f"{still['moved'].get(f'link:stmt {kind} stmt', 0) / still['prs']:.0%}"
                for kind in ("ddg", "cdg", "cfg")}}
    for text in inputs["measured"] if measured else ():
        s.remark(row, 1, text.format(**measured, **words))
        row += 1
    s.header(row, [name for name, _ in INPUT_COLUMNS])
    s.ws.row_dimensions[row].height = 44
    row += 1

    def line(node: str, name: str, item: dict, models: str, moved) -> None:
        nonlocal row
        s.put(row, 1, node, bold=True, wrap=True)
        s.put(row, 2, name, wrap=True)
        s.put(row, 3, item["says"], wrap=True)
        s.put(row, 4, models, center=True)
        s.put(row, 5, "Yes" if item.get("code", True) else "No", center=True)
        s.pill(row, 6, item["reach"], labels[item["reach"]][0])
        s.put(row, 7, item["how"], wrap=True)
        s.put(row, 8, moved, "0%", center=True)
        row += 1

    for node in inputs["nodes"]:
        for item in node["rows"]:
            names = item["inputs"]
            name = "text (an embedding)" if names == ["text"] else item.get("label") or ", ".join(names)
            line(node["name"], name, item, node["models"], share_moved(node["type"], names, measured))
    for item in inputs["links"]:
        line("Link", item["relation"], item, item["models"], share_moved("link", [item["relation"]], measured))

    s.section(row + 1, "Left out of the graph", col=2)
    s.header(row + 2, ["Why it is out", "The numbers", "How many", "About the code?", "Can a code change move it?",
                       "What that means"], col=2)
    s.ws.row_dimensions[row + 2].height = 44
    row += 3
    for reason, item in inputs["left_out"].items():
        names = {node["node"]: out for node in keeps for why, out in node["left_out"] if why == reason}
        s.put(row, 2, reason, bold=True, wrap=True)
        s.put(row, 3, " ".join(f"{node}: {', '.join(out)}." for node, out in names.items()), wrap=True)
        s.put(row, 4, sum(map(len, names.values())), center=True)
        s.put(row, 5, item["code"], center=True)
        s.put(row, 6, item["moves"], center=True)
        s.put(row, 7, item["why"], wrap=True)
        row += 1
    if inputs.get("left") and inputs.get("why_out"):
        write_left(s, row + 1, inputs, keeps)
    s.ws.freeze_panes = "C4"


def why_out(record: dict | None) -> str:
    """The selection script's reason for one input, as a sentence."""
    text = re.sub(r"\b(pr|author|commit|file|method):", "", (record or {}).get("why", "not recorded"))
    text = re.sub(r"^the others together predict it .*", "the other numbers together already predict it", text)
    text = text.replace("the PR's", "the pull request's").replace("the PR", "the pull request")
    after = {1: ", so nobody knows it at review." if "later" in text or "after" in text else ".",
             2: ". Editing the code cannot change it."}.get((record or {}).get("step"), ".")
    return text[0].upper() + text[1:].replace("dropped", "out") + after


def write_left(s, row: int, inputs: dict, keeps: list[dict]) -> int:
    """Every input that is left out, node by node, with its own reason. Returns the next free row."""
    left, labels = inputs["left"], inputs["reach"]
    group_of = {(item["type"], n): reason for item in keeps for reason, names in item["left_out"] for n in names}
    s.section(row, left["title"])
    counts = ", ".join(f"{item['node']} {sum(len(names) for _, names in item['left_out'])} of {item['of']}"
                       for item in keeps)
    for i, text in enumerate([f"Numbers left out: {counts}. The author's node is out as a whole.", *left["notes"]], 1):
        s.remark(row + i, 1, text)
    row += len(left["notes"]) + 2
    s.header(row, ["Node", "Left out", "What it says", "About the code?", "Its group", "How a code change reaches it",
                   "Why it is out", "Gain if its group comes back"])
    s.ws.row_dimensions[row].height = 44
    for node in left["nodes"]:
        for item in node["rows"]:
            row += 1
            group = item.get("group") or group_of[node["type"], item["input"]]
            about, name = inputs["left_out"][group], item["input"]
            s.put(row, 1, node["name"], bold=True, wrap=True)
            s.put(row, 2, "text (an embedding)" if name == "text" else name, wrap=True, bold=name.startswith("the "))
            s.put(row, 3, item["says"], wrap=True)
            s.put(row, 4, about["code"], center=True)
            s.put(row, 5, about.get("short", group), wrap=True)
            s.pill(row, 6, item["reach"], labels[item["reach"]][0])
            record = inputs["why_out"].get(f"{node['type']}:{name}")
            s.put(row, 7, item["why"] + "." if "why" in item else why_out(record), wrap=True)
            s.put(row, 8, inputs["gains"].get(about["back"]) if about.get("back") else "Not tried", "+0.000;-0.000",
                  center=True)
    return row + 1


def write_replay(s, replay: dict) -> None:
    """The replay of real fixes: a table for each set of pull requests, from the summaries the tool wrote."""
    fall = "+0.0000;-0.0000;0.0000"
    s.title(replay["title"], replay["note"])
    s.remark(3, 1, replay["rule"])
    row = 5
    for item in replay["sets"]:
        found = item.get("summary")
        if not found:
            continue
        cases = found["cases"]
        s.section(row, item["name"])
        s.remark(row + 1, 1, f"{cases['fixes']} later fixes change source files of {cases['prs_with_a_fix']} of these "
                             f"{cases['prs']} buggy pull requests. {cases['status']['replayed']} could be put on, in "
                             f"{cases['replayed_prs']} pull requests. Most of the others conflict with their code.")
        s.header(row + 2, [name for name, _ in REPLAY_COLUMNS])
        s.ws.row_dimensions[row + 2].height = 44
        row += 3
        for kind, name, what in replay["edits"]:
            one, other = found["kinds"].get(kind), found["against"].get(kind)
            if not one:
                continue
            s.put(row, 1, name, wrap=True, bold=kind == "real")
            s.put(row, 2, what, wrap=True)
            values = [(one["prs"], None), (one["edits"], None), (one["mean"], fall), (between(one["interval"]), None),
                      (one["prs_falling"], "0%"), (one["cleared"], "0%"),
                      *(((other["difference"], fall), (between(other["interval"]), None), (chance(other), "0.000"),
                         (other["a12"], "0.00")) if other else [(None, None)] * 4)]
            for col, (value, fmt) in enumerate(values, 3):
                s.put(row, col, value, fmt, center=True)
            row += 1
        reacts = found["rule"]["reacts"]
        s.put(row, 1, replay["question"], bold=True)
        s.pill(row, 2, "Yes" if reacts else "No", "green" if reacts else "red")
        row += 2
    if (replay.get("trial") or {}).get("scores"):
        row = write_trial(s, row, replay["trial"])
    if (replay.get("graphs") or {}).get("replays"):
        row = write_graphs(s, row, replay["graphs"])
    for text in replay["means"]:
        s.remark(row, 1, text)
        row += 1


def between(pair) -> str:
    return f"{pair[0]:+.4f} to {pair[1]:+.4f}"


def chance(other: dict) -> float | str:
    return "below 0.001" if other["p"] < 0.001 else other["p"]


def failed_parts(rule: dict) -> list[str]:
    """The parts of the replay's rule that a model fails, in words."""
    no_more = "It does not fall clearly more than for"
    return [words for failed, words in (
        (not rule["falls"], "A real fix does not clearly lower the score"),
        (not rule["falls_more_than_random"], f"{no_more} random edits"),
        (not rule["falls_more_than_ordinary"], f"{no_more} ordinary commits")) if failed]


def beside_others(against: dict) -> list[tuple]:
    """The last columns of a row: real fixes against random edits and against ordinary commits."""
    random, ordinary, fall = against["random"], against["ordinary"], "+0.0000;-0.0000;0.0000"
    return [(random["difference"], fall), (chance(random), "0.000"), (ordinary["difference"], fall),
            (between(ordinary["interval"]), None), (chance(ordinary), "0.000"), (ordinary["a12"], "0.00")]


def write_graphs(s, row: int, graphs: dict) -> int:
    """The replay of every code graph, one row each. Returns the next free row."""
    s.section(row, graphs["title"])
    s.remark(row + 1, 1, graphs["note"])
    s.header(row + 2, GRAPHS_HEADER)
    s.ws.row_dimensions[row + 2].height = 44
    row, any_passes = row + 3, False
    for run, name in graphs["rows"]:
        found = graphs["replays"].get(run)
        if not found:
            continue
        real, fails = found["kinds"]["real"], failed_parts(found["rule"])
        any_passes = any_passes or not fails
        s.put(row, 1, name, wrap=True, bold=True)
        s.put(row, 2, ". ".join(fails) + "." if fails else "Nothing", wrap=True)
        for col, (value, fmt) in enumerate([
                (real["prs"], None), (found["against"]["ordinary"]["prs"], None),
                (real["mean"], "+0.0000;-0.0000;0.0000"), (between(real["interval"]), None),
                *beside_others(found["against"])], 3):
            s.put(row, col, value, fmt, center=True)
        row += 1
    s.put(row, 1, graphs["question"], bold=True)
    s.pill(row, 2, "Yes" if any_passes else "No", "green" if any_passes else "red")
    return row + 2


def write_trial(s, row: int, trial: dict) -> int:
    """The ways to learn from real fixes: every setting's scores beside its replay. The first row learnt from none.
    Returns the next free row."""
    scores, reference = trial["scores"], trial["rows"][0][0]
    lowest, base = scores["rule"]["min_gain"], results_of(scores, reference)["val"]
    fall = "+0.0000;-0.0000;0.0000"
    s.section(row, trial["title"])
    s.remark(row + 1, 1, trial["note"])
    s.header(row + 2, TRIAL_HEADER)
    s.ws.row_dimensions[row + 2].height = 44
    row += 3
    any_passes = False
    for cell, name in trial["rows"]:
        found, scored = trial["replays"].get(cell), results_of(scores, cell)
        if not found or not scored:
            continue
        change = scored["val"] - base
        fails = [f"It loses more than {-lowest:.2f} ROC-AUC"] * (change < lowest) + failed_parts(found["rule"])
        any_passes = any_passes or (cell != reference and not fails)
        real = found["kinds"]["real"]
        s.put(row, 1, name, wrap=True, bold=True)
        s.put(row, 2, ". ".join(fails) + "." if fails else "Nothing", wrap=True)
        for col, (value, fmt) in enumerate([
                (scored["val"], "0.000"), (None if cell == reference else change, "+0.000;-0.000;0.000"),
                (real["mean"], fall), (between(real["interval"]), None), *beside_others(found["against"])], 3):
            s.put(row, col, value, fmt, center=True)
        row += 1
    s.put(row, 1, trial["question"], bold=True)
    s.pill(row, 2, "Yes" if any_passes else "No", "green" if any_passes else "red")
    return row + 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(HERE / "Model_Study_Experiments_Kafka.xlsx"))
    args = parser.parse_args()
    local = load_local()
    plan = read_plan()
    problems = plan_problems(plan, local=local)
    if problems:
        sys.exit("experiments.toml: " + "\n".join(problems))
    collect(plan, local)
    write(plan, Path(args.out))
    done = sum(m["status"] == "Done" for m in plan["models"])
    print(f"{len(plan['models'])} rows ({done} done) written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
