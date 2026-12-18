"""Train PR_Risk_Main's heterogeneous GNN on a prgraph build and the experiment's slice.

    params: any train_gnn.py option, without the leading dashes. A true value is a switch, false leaves it
    out. Config E, the seniors' code-embedding model, is:
        params = { readout = "pr_only", drop_groups = "method,ast,identifiers" }

What it runs is study/run_gnn.py's command for one run: the slice written as per-repository split files
(--split_strategy pr_csv), train-only normalisation, early stopping, deterministic training and the seed.
The model's own files (best_model.pt, normalisation.json, its run.json and predictions.csv) stay in gnn/,
and its predictions are converted to the harness's keys.

train_gnn.py also evaluates the test split and writes those numbers to gnn/run.json and the log. In a
selection-phase experiment, do not read them: the scorer reports validation only, as the rule says.
"""

import csv
import json
import os
import subprocess
import sys
import time

from mskit.outputs import write_predictions, write_run
from mskit.spec import load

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


def main():
    started = time.time()
    spec = load()
    root = os.environ.get("PRRISK_MAIN")
    if not root:
        raise SystemExit("PRRISK_MAIN is not set. Set [paths] pr_risk_main in local.toml.")
    training = os.path.join(root, "HeterogeneousGraphBuilding", "graph_training")
    graph_input = spec.input()
    with open(os.path.join(graph_input["dir"], "build.json"), encoding="utf-8") as f:
        graphs = json.load(f)["graphs"]
    rows = spec.slice_rows()
    split_dir = os.path.join(spec.out, "split")
    write_split(rows, split_dir)
    gnn_dir = os.path.join(spec.out, "gnn")
    cache = os.path.join(os.path.dirname(spec.out), "dataset_cache.pkl")     # shared by the cell's seeds
    options = {**FIXED, **spec.params}
    if spec.get("device") == "cpu":
        options["no_cuda"] = True
    command = [sys.executable, os.path.join(training, "train_gnn.py"), "--graph_dir", graphs,
               "--pr_split_dir", split_dir, "--seed", str(spec["seed"]), "--checkpoint_dir", gnn_dir,
               "--dataset_cache_file", cache, *option_args(options)]
    print("$ " + " ".join(command), flush=True)
    code = subprocess.run(command, cwd=training).returncode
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
    write_run(spec.out, started, packages=("torch", "torch-geometric"), seed=spec["seed"], command=command,
              pr_risk_main=git, best_epoch=gnn.get("best_epoch"), epoch_seconds=gnn.get("epoch_seconds"),
              n_train=gnn.get("n_train"), n_val=gnn.get("n_val"), model_config=gnn.get("model_config"),
              dropped_groups=gnn.get("dropped_groups"))


if __name__ == "__main__":
    main()
