"""Reproduce ISSTA'21 DeepJIT RQ1 Table 2 using its published splits."""
import argparse
import csv
import json
import math
import pickle
import random
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
UPSTREAM_COMMIT = "5fbf45bb8391e551d879a55fe80a5047c54351c5"
sys.path.insert(0, str(HERE / "vendor"))


def load_pickle(path):
    with path.open("rb") as f:
        return pickle.load(f)


def input_paths(data_dir, project, fold, variant):
    folder = data_dir / project / f"cv{fold}" / "deepjit"
    suffix = "_raw" if variant == "raw" else ""
    return tuple(folder / f"{project}_{name}.pkl" for name in (f"train{suffix}", f"test{suffix}", "dict"))


def plan(args):
    variants = ("processed", "raw") if args.variant == "both" else (args.variant,)
    return [(project, fold, variant) for variant in variants
            for fold in (args.fold or range(5)) for project in (args.project or ("qt", "openstack"))]


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_case(args, project, fold, variant):
    import numpy as np
    import torch
    from model import DeepJIT
    from padding import padding_data
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    train_path, test_path, dict_path = input_paths(args.data_dir, project, fold, variant)
    train_ids, train_y, train_msg, train_code = load_pickle(train_path)
    test_ids, test_y, test_msg, test_code = load_pickle(test_path)
    msg_dict, code_dict = load_pickle(dict_path)
    train_y, test_y = np.asarray(train_y), np.asarray(test_y)
    for ids, labels, messages, code in (
        (train_ids, train_y, train_msg, train_code),
        (test_ids, test_y, test_msg, test_code),
    ):
        if (
            labels.ndim != 1
            or not set(labels.tolist()) <= {0, 1}
            or not len(ids) == len(labels) == len(messages) == len(code)
        ):
            raise ValueError("Unexpected official pickle layout or non-binary labels")
    if set(map(str, train_ids)) & set(map(str, test_ids)):
        raise ValueError("Train/test commit IDs overlap; refusing to train on this split")
    if len(set(test_y.tolist())) < 2:
        raise ValueError("Test split must contain both classes for ROC AUC")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; verify the GPU environment or use --device cpu explicitly")
    device = torch.device(args.device)
    # Match main.py and train.py from the ISSTA artifact. Upstream Adam actually
    # uses l2_reg_lambda (1e-5) as lr, not its unused learning_rate (1e-4).
    params = SimpleNamespace(vocab_msg=len(msg_dict), vocab_code=len(code_dict), class_num=1,
        embedding_dim=64, filter_sizes=[1, 2, 3], num_filters=64, hidden_units=512,
        dropout_keep_prob=0.5, cam=False, msg_length=256, code_line=10, code_length=512)
    model = DeepJIT(params).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    criterion = torch.nn.BCELoss()
    pos, neg = np.flatnonzero(train_y == 1).tolist(), np.flatnonzero(train_y == 0).tolist()
    half = args.batch_size // 2
    if min(len(pos), len(neg)) < half:
        raise ValueError("Not enough examples of both labels for upstream balanced batches; reduce --batch-size")

    out = args.output_root / args.run_name / project / f"cv{fold}" / variant
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", {"upstream_commit": UPSTREAM_COMMIT, "project": project, "fold": fold,
        "variant": variant, "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.learning_rate, "device": str(device), "torch": torch.__version__,
        "numpy": np.__version__, "train": str(train_path), "test": str(test_path), "dictionary": str(dict_path),
        "train_count": len(train_y), "test_count": len(test_y), "train_defective": int(train_y.sum()),
        "test_defective": int(test_y.sum()), "model_params": vars(params)})

    def batch(messages, code, indices):
        # Same upstream padding/mapping, only performed per batch to avoid
        # constructing every padded commit and every epoch's batches in RAM.
        m = padding_data([messages[i] for i in indices], msg_dict, params, "msg")
        c = padding_data([code[i] for i in indices], code_dict, params, "code")
        return torch.as_tensor(m, dtype=torch.long, device=device), torch.as_tensor(c, dtype=torch.long, device=device)

    history = []
    steps = math.floor(len(train_y) / args.batch_size) + 1
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for _ in range(steps):
            indices = sorted(random.sample(pos, half) + random.sample(neg, half))
            m, c = batch(train_msg, train_code, indices)
            labels = torch.as_tensor(train_y[indices], dtype=torch.float32, device=device)
            optimizer.zero_grad()
            loss = criterion(model(m, c), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        record = {"epoch": epoch, "mean_loss": loss_sum / steps, "total_loss": loss_sum}
        history.append(record)
        write_json(out / "history.json", history)
        if args.keep_all_checkpoints or epoch == args.epochs:
            torch.save(model.state_dict(), out / f"epoch_{epoch}.pt")
        print(f"{project} cv{fold} {variant}: epoch {epoch}/{args.epochs}, loss={record['mean_loss']:.6f}", flush=True)

    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(test_y), args.batch_size):
            indices = range(start, min(start + args.batch_size, len(test_y)))
            m, c = batch(test_msg, test_code, indices)
            scores.extend(model(m, c).cpu().tolist())
    predicted = np.asarray(scores) >= 0.5
    metrics = {"project": project, "fold": fold, "variant": variant, "seed": args.seed,
        "epoch": args.epochs, "test_count": len(test_y), "roc_auc": roc_auc_score(test_y, scores),
        "pr_auc_average_precision": average_precision_score(test_y, scores), "threshold": 0.5,
        "accuracy": accuracy_score(test_y, predicted), "precision": precision_score(test_y, predicted, zero_division=0),
        "recall": recall_score(test_y, predicted, zero_division=0), "f1": f1_score(test_y, predicted, zero_division=0)}
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["commit_id", "label", "probability", "prediction"])
        writer.writerows((key, int(y), p, int(p >= 0.5)) for key, y, p in zip(test_ids, test_y, scores, strict=False))
    write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=STUDY / "datasets/issta21-jit-dp/data")
    parser.add_argument("--output-root", type=Path, default=Path.home() / "HDD_G2/cf-study/DeepJIT")
    parser.add_argument("--run-name", default="rq1-table2-seed42")
    parser.add_argument("--project", action="append", choices=("qt", "openstack"))
    parser.add_argument("--fold", action="append", type=int, choices=range(5))
    parser.add_argument("--variant", choices=("both", "processed", "raw"), default="both")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--keep-all-checkpoints", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.data_dir = args.data_dir.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    if args.epochs < 1 or args.batch_size < 2 or args.batch_size % 2 or args.learning_rate <= 0:
        parser.error("epochs and learning rate must be positive; batch size must be positive and even")
    if Path(args.run_name).name != args.run_name or args.run_name in ("", ".", ".."):
        parser.error("run-name must be a single directory name")
    cases = plan(args)
    if len(set(cases)) != len(cases):
        parser.error("Duplicate project/fold arguments")
    missing = sorted({path for case in cases for path in input_paths(args.data_dir, *case) if not path.is_file()})
    if args.dry_run:
        print(f"{len(cases)} runs; outputs: {args.output_root / args.run_name}")
        print(f"Missing input files: {len(missing)}")
        for case in cases:
            print(*case)
        return
    if missing:
        parser.error(
            f"Missing {len(missing)} input files; run datasets/issta21-jit-dp/download.py first. Example: {missing[0]}"
        )
    if (
        args.output_root == (Path.home() / "HDD_G2/cf-study/DeepJIT").resolve()
        and not (Path.home() / "HDD_G2").is_dir()
    ):
        parser.error("~/HDD_G2 does not exist; check the department server mount or specify --output-root")
    for project, fold, variant in cases:
        out = args.output_root / args.run_name / project / f"cv{fold}" / variant
        if (out / "metrics.json").is_file():
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            expected = {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
                "learning_rate": args.learning_rate, "device": args.device, "upstream_commit": UPSTREAM_COMMIT}
            if any(config.get(k) != v for k, v in expected.items()):
                parser.error(f"Existing results have different settings: {out}; choose a new --run-name")
            print(f"Already completed: {out}; skipping", flush=True)
            continue
        if out.exists():
            parser.error(f"Incomplete run exists: {out}; use a new --run-name or move it aside")
        run_case(args, project, fold, variant)
    results = [
        json.loads((args.output_root / args.run_name / p / f"cv{f}" / v / "metrics.json").read_text(encoding="utf-8"))
        for p, f, v in cases
    ]
    groups = []
    for p, v in sorted({(r["project"], r["variant"]) for r in results}):
        rows = [r for r in results if (r["project"], r["variant"]) == (p, v)]
        groups.append({
            "project": p, "variant": v, "folds": len(rows),
            **{
                f"mean_{k}": sum(r[k] for r in rows) / len(rows)
                for k in ("roc_auc", "f1", "precision", "recall", "pr_auc_average_precision", "accuracy")
            },
        })
    write_json(args.output_root / args.run_name / "summary.json", {"fold_metrics": results, "mean_metrics": groups})


if __name__ == "__main__":
    main()
