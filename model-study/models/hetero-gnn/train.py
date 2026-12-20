"""Train PR_Risk_Main's heterogeneous GNN on a prgraph build and the experiment's slice.

    params:
      feature_spec   the inputs the model reads (features/specs/). Removed inputs are masked by train_gnn.py;
                     added ones must already be in the graphs (representations/pr-extras)
      code_check     also score every validation and test PR with the code's text zeroed, into
                     predictions_code_zeroed.csv (default true, for graphs of version 6)
      ...            any other train_gnn.py option, without the leading dashes. A true value is a switch, false
                     leaves it out. Config E, the seniors' code-embedding model, is:
                         params = { readout = "pr_only", drop_groups = "method,ast,identifiers" }

What it runs is study/run_gnn.py's command for one run: the slice written as per-repository split files
(--split_strategy pr_csv), train-only normalisation, early stopping, deterministic training and the seed.
The model's own files (best_model.pt, normalisation.json, its run.json and predictions.csv) stay in gnn/,
and its predictions are converted to the harness's keys.

train_gnn.py also evaluates the test split and writes those numbers to gnn/run.json and gnn/trainer.log. In a
selection-phase experiment this script stops showing its output at that point: do not read them, because the
scorer reports validation only, as the rule says.
"""

import csv
import json
import os
import subprocess
import sys
import time

from mskit.graphs import load_graph, source_graphs
from mskit.outputs import write_predictions, write_run
from mskit.spec import load

TEST_STARTS = "Evaluating best model on test set"        # train_gnn.py's line before its test results
FIXED = {"split_strategy": "pr_csv", "normalize": "train", "early_stopping": True, "deterministic": True,
         "num_workers": "0"}


def option_args(params):
    args = []
    for name, value in params.items():
        flag = "--" + name
        if value is True:
            args.append(flag)
        elif value is False or value is None:
            continue
        else:
            args += [flag, str(value)]
    return args


def write_split(rows, folder):
    """The slice as PR_Risk_Main's split folders: <owner>_<repo>/{train,val,test}.csv."""
    by_repo = {}
    for row in rows:
        by_repo.setdefault(row["repo"], []).append(row)
    for repo, mine in by_repo.items():
        target = os.path.join(folder, repo.replace("/", "_"))
        os.makedirs(target, exist_ok=True)
        for split in ("train", "val", "test"):
            with open(os.path.join(target, split + ".csv"), "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["pr_number", "created_at", "label"])
                for row in mine:
                    if row["split"] == split:
                        writer.writerow([row["pr"], row["created_at"], row["label"]])


def run_trainer(command, cwd, log_path, hide_test):
    """Run train_gnn.py. Everything goes to gnn/trainer.log; with hide_test, the screen stops before the test
    results."""
    hidden = False
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        for line in proc.stdout:
            log.write(line)
            if hide_test and not hidden and TEST_STARTS in line:
                hidden = True
                print(f"(test results are not shown in a selection-phase run; they are in {log_path})", flush=True)
            if not hidden:
                print(line, end="", flush=True)
        return proc.wait()


def code_check(training, gnn_dir, files, rows, cpu):
    """
    Score the run's validation and test PRs as its model was trained, then with the embeddings of the code's text
    zeroed (PR_Risk_Main feature_groups.CODE_TEXT). Returns the zeroed scores and how closely the first pass
    repeats the run's own predictions, which must be exact for the second to mean anything.
    """
    for folder in (training, os.path.dirname(training)):
        if folder not in sys.path:
            sys.path.insert(0, folder)
    import torch
    from code_graph_data import code_graph_to_hetero_data
    from trained_run import TrainedRun

    run = TrainedRun(gnn_dir, torch.device("cuda" if torch.cuda.is_available() and not cpu else "cpu"))
    stored = {}
    for split in ("val", "test"):
        part = run.predictions[split]
        repos = part["repo"].tolist() if "repo" in part else [None] * len(part["pr"])
        stored.update({(split, repo, int(pr)): float(p) for repo, pr, p in zip(repos, part["pr"], part["prob"])})
    zeroed, worst = [], 0.0
    for split in ("val", "test"):
        mine = [row for row in rows if row["split"] == split]
        for start in range(0, len(mine), 200):
            chunk = mine[start:start + 200]
            graphs = [code_graph_to_hetero_data(load_graph(files[row["key"]])) for row in chunk]
            kept = [(row, g) for row, g in zip(chunk, graphs) if g is not None]
            run.prepare([g for _, g in kept])
            full = run.score([g for _, g in kept])
            without = run.score(run.without_code_text([g for _, g in kept]))
            for (row, _), a, b in zip(kept, full, without):
                wrote = stored.get((split, row["repo"], int(row["pr"])), stored.get((split, None, int(row["pr"]))))
                worst = max(worst, abs(float(a) - wrote)) if wrote is not None else worst
                zeroed.append({"key": row["key"], "split": split, "label": row["label"], "score": float(b)})
    return zeroed, worst


def main():
    started = time.time()
    spec = load()
    root = os.environ.get("PRRISK_MAIN")
    if not root:
        raise SystemExit("PRRISK_MAIN is not set. Set [paths] pr_risk_main in local.toml.")
    training = os.path.join(root, "HeterogeneousGraphBuilding", "graph_training")
    if spec.params.get("code_check", True) or spec.params.get("feature_spec"):
        # Say it before training for an hour: both need PR_Risk_Main's graph_schema.extras change.
        with open(os.path.join(training, "trained_run.py"), encoding="utf-8") as f:
            if "def without_code_text" not in f.read():
                raise SystemExit(f"{root} is too old for feature specs and the code-input check. Update it to a "
                                 "version with graph_schema.extras, or set code_check = false and no feature_spec.")
    graph_input = spec.input()
    with open(os.path.join(graph_input["dir"], "build.json"), encoding="utf-8") as f:
        graphs = json.load(f)["graphs"]
    rows = spec.slice_rows()
    split_dir = os.path.join(spec.out, "split")
    write_split(rows, split_dir)
    gnn_dir = os.path.join(spec.out, "gnn")
    cache = os.path.join(os.path.dirname(spec.out), "dataset_cache.pkl")     # shared by the cell's seeds
    options = {**FIXED, **spec.params}
    feature_spec = options.pop("feature_spec", None)
    check = options.pop("code_check", True)
    if feature_spec:
        options["feature_spec"] = feature_spec["path"]
    if spec.get("device") == "cpu":
        options["no_cuda"] = True
    command = [sys.executable, os.path.join(training, "train_gnn.py"), "--graph_dir", graphs,
               "--pr_split_dir", split_dir, "--seed", str(spec["seed"]), "--checkpoint_dir", gnn_dir,
               "--dataset_cache_file", cache, *option_args(options)]
    print("$ " + " ".join(command), flush=True)
    os.makedirs(gnn_dir, exist_ok=True)
    code = run_trainer(command, training, os.path.join(gnn_dir, "trainer.log"), spec.get("phase") == "selection")
    if code:
        raise SystemExit(f"train_gnn.py failed with exit code {code}")

    by_number = {}
    for row in rows:
        by_number[(row["repo"], int(row["pr"]))] = row
    repos = sorted({row["repo"] for row in rows})
    predictions = []
    with open(os.path.join(gnn_dir, "predictions.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            repo = row.get("repo") or (repos[0] if len(repos) == 1 else None)
            match = by_number.get((repo, int(row["pr_number"])))
            if match is not None:
                predictions.append({"key": match["key"], "split": row["split"], "label": row["label"],
                                    "score": row["prob_buggy"]})
    write_predictions(spec.out, predictions)
    with open(os.path.join(gnn_dir, "run.json"), encoding="utf-8") as f:
        gnn = json.load(f)
    git = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    checked = None
    if check and gnn.get("graph_version"):
        files, _ = source_graphs(graph_input["dir"])
        zeroed, worst = code_check(training, gnn_dir, files, [r for r in rows if r["key"] in files],
                                   spec.get("device") == "cpu")
        write_predictions(spec.out, zeroed, name="predictions_code_zeroed.csv")
        checked = {"prs": len(zeroed), "largest_reload_difference": worst}
        print(f"code check: {len(zeroed)} PRs rescored without the code's text; reloaded scores differ from the "
              f"run's by at most {worst:.1e}", flush=True)
        if worst > 1e-4:
            raise SystemExit("the reloaded model does not repeat its own predictions, so the code check is void")
    write_run(spec.out, started, packages=("torch", "torch-geometric"), seed=spec["seed"], command=command,
              pr_risk_main=git, feature_spec=feature_spec and feature_spec["name"], code_check=checked,
              best_epoch=gnn.get("best_epoch"), epoch_seconds=gnn.get("epoch_seconds"),
              n_train=gnn.get("n_train"), n_val=gnn.get("n_val"), model_config=gnn.get("model_config"),
              dropped_groups=gnn.get("dropped_groups"))


if __name__ == "__main__":
    main()
