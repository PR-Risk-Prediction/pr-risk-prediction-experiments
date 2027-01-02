"""Train JIT-Smart on JIT-Defects4J with the authors' own training and test code.

    python -m cfstudy exec models/jit-smart -- python train.py --mode paper
    python -m cfstudy exec models/jit-smart -- python train.py --mode label-blind

The settings are those of the authors' train_jitsmart.sh. The run folder, by default
runs/models/jit-smart/<mode>-seed<seed>/, holds model.pt (the epoch with the best validation F1),
predictions.csv and metrics.json (the authors' test), run.json and train.log. Use --limit for a smoke run.
"""
import argparse
import json
import logging
import math
import pickle
import re
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import transformers
from inputs import METRICS, MODES, label_rows, read_commits, source_lines
from jitsmart import CODEBERT, Tokenizer, add_upstream, scaler_of
from transformers import RobertaConfig, RobertaTokenizer

STUDY = Path(__file__).resolve().parents[2]
FILE_OF = {"train": "train", "val": "valid", "test": "test"}
LINE_COLUMNS = ["project", "file", "change type", "commit hash", "idx", "code line", "label"]
LINE_RESULT = re.compile(r"Top-10-ACC: (\S+),\s*Top-5-ACC: (\S+), Recall20%Effort: (\S+), "
                         r"Effort@20%LOC: (\S+), IFA: (\S+)")
COMMIT_RESULT = re.compile(r"F1: (\S+), AUC: (\S+), Recall@20%Effort: (\S+), Effort@20%Recall: (\S+), POpt: (\S+)")


def balanced(rows, limit):
    """The first commits of each class, half and half, for a smoke run."""
    if not limit:
        return rows
    half = {label: [r for r in rows if r["label"] == label][: limit // 2] for label in (0, 1)}
    return half[0] + half[1]


def write_inputs(folder, rows, name, mode):
    """The three pickles the authors' TextDataset reads for one split."""
    folder.mkdir(parents=True, exist_ok=True)
    codes = [{f"{kind}_code": lines for kind, lines in source_lines(r, mode).items()} for r in rows]
    changes = ([r["commit"] for r in rows], [r["label"] for r in rows], [r["message"] for r in rows], codes)
    with open(folder / f"changes_{name}.pkl", "wb") as f:
        pickle.dump(changes, f)
    # fix goes in as text, as in the published file, so the authors' bool() reads it as they did.
    pd.DataFrame([{"commit_hash": r["commit"], **r["features"], "fix": str(bool(r["features"]["fix"]))}
                  for r in rows])[["commit_hash", *METRICS]].to_pickle(folder / f"features_{name}.pkl")
    kinds = {"added": "added", "removed": "deleted"}
    pd.DataFrame([[r["project"], x["file"], kinds[x["kind"]], r["commit"], x["idx"], x["text"], x["label"]]
                  for r in rows for x in label_rows(r, mode)],
                 columns=LINE_COLUMNS).to_pickle(folder / f"{name}_buggy_commit_lines_df.pkl")


def authors_arguments(args, inputs):
    def files(name):
        return [str(inputs / f"{part}_{name}.pkl") for part in ("changes", "features")]

    lines = [str(inputs / f"{name}_buggy_commit_lines_df.pkl") for name in FILE_OF.values()]
    return ["run.py", "--output_dir", str(args.out), "--model_name_or_path", args.encoder,
            "--tokenizer_name", args.encoder, "--do_train", "--do_test", "--evaluate_during_training",
            "--train_data_file", *files("train"), "--eval_data_file", *files("valid"),
            "--test_data_file", *files("test"), "--buggy_lines_file", *lines, "--buggy_line_filepath", lines[2],
            "--only_adds", "--epochs", str(args.epochs), "--max_seq_length", "512", "--max_msg_length", "64",
            "--train_batch_size", str(args.batch_size), "--eval_batch_size", str(args.batch_size),
            "--learning_rate", str(args.learning_rate), "--max_grad_norm", "1.0", "--feature_size", "14",
            "--seed", str(args.seed), "--patience", str(args.patience), "--max_codeline_length", "256",
            "--max_codeline_token_length", "64", "--dp_loss_weight", "0.3", "--dl_loss_weight", "0.7"]


def results_of(log):
    """The authors' test results, read from the lines their code logs."""
    commit, line = COMMIT_RESULT.findall(log), LINE_RESULT.findall(log)
    names = ["f1", "auc", "recall_at_20_effort", "effort_at_20_recall", "popt"]
    line_names = ["top_10", "top_5", "recall_at_20_effort", "effort_at_20_recall", "ifa"]

    def numbers(keys, found):
        values = [float(v) for v in found[-1]] if found else []
        return {k: None if math.isnan(v) else v for k, v in zip(keys, values, strict=False)}

    return {"commit": numbers(names, commit), "line": numbers(line_names, line)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--data", type=Path, default=STUDY / "data" / "jit-defects4j" / "commits.jsonl")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--encoder", default=CODEBERT, help="CodeBERT's name or folder")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10, help="epochs without a better validation F1")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4, help="data loader processes. 0 on Windows")
    parser.add_argument("--limit", type=int, default=0, help="commits per split, for a smoke run")
    args = parser.parse_args()
    args.out = (args.out or STUDY / "runs" / "models" / "jit-smart" / f"{args.mode}-seed{args.seed}").resolve()
    if (args.out / "model.pt").exists():
        raise SystemExit(f"{args.out} holds a trained model already. Choose another --out.")
    args.out.mkdir(parents=True, exist_ok=True)

    splits = {split: balanced(list(read_commits(args.data, split)), args.limit) for split in FILE_OF}
    inputs = args.out / "inputs"
    for split, name in FILE_OF.items():
        write_inputs(inputs, splits[split], name, args.mode)

    add_upstream()
    import JITSmart.concat.run as authors

    loader = authors.DataLoader
    authors.DataLoader = lambda *a, **kw: loader(*a, **{**kw, "num_workers": args.workers})
    authors.RobertaTokenizer = Tokenizer
    log = args.out / "train.log"
    handler = logging.FileHandler(log, mode="w", encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[handler, logging.StreamHandler()])

    started = time.time()
    sys.argv = authors_arguments(args, inputs)
    options = authors.parse_args()
    authors.set_seed(options)
    best = args.out / "checkpoint-best-f1" / "model.bin"
    try:
        authors.main(options)
    except FileNotFoundError:
        if best.exists():
            raise
        raise SystemExit("validation F1 stayed at 0, so the authors' code saved no weights. "
                         "Train on more commits or for longer.") from None
    handler.flush()

    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    torch.save(checkpoint["model_state_dict"], args.out / "model.pt")
    RobertaTokenizer.from_pretrained(args.encoder).save_pretrained(args.out / "encoder")
    RobertaConfig.from_pretrained(args.encoder).save_pretrained(args.out / "encoder")
    settings = {"mode": args.mode, "seed": args.seed, "epochs": args.epochs, "patience": args.patience,
                "batch_size": args.batch_size, "learning_rate": args.learning_rate,
                "limit": args.limit, "best_epoch": checkpoint["epoch"],
                "threshold": 0.5, "hours": round((time.time() - started) / 3600, 2),
                "scaler": {split: scaler_of(rows) for split, rows in splits.items()},
                "commits": {split: len(rows) for split, rows in splits.items()},
                "torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    (args.out / "run.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    metrics = results_of(log.read_text(encoding="utf-8"))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # The checkpoint also holds the optimizer, three times the size of the weights kept in model.pt.
    best.unlink()
    best.parent.rmdir()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
