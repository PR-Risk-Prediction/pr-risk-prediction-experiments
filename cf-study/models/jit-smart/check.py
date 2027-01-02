"""Check a trained run and measure it with fixed scores.

    python -m cfstudy exec models/jit-smart -- python check.py --run ../../runs/models/jit-smart/paper-seed42

1. our inputs equal the ones the authors' TextDataset builds
2. the adapter gives an unedited commit the same score every time, and through every view
3. the split's results with fixed scores, next to the authors' test, whose scores are random
--mode scores the run on the other input mode. A drop from paper to label-blind is what the label gave away.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from api import VIEWS, JITSmart
from inputs import MODES, model_lines
from jitsmart import add_upstream, encode, scaled, score
from train import FILE_OF, balanced, write_inputs

STUDY = Path(__file__).resolve().parents[2]


def report(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    return ok


def same_inputs(adapter, rows, split, folder):
    add_upstream()
    from JITSmart.my_util import TextDataset

    name = FILE_OF[split]
    write_inputs(folder, rows, name, adapter.mode)
    options = SimpleNamespace(max_codeline_length=256, max_codeline_token_length=64, max_msg_length=64,
                              no_abstraction=None, do_seed=0, seed=0)
    files = [str(folder / f"{part}_{name}.pkl") for part in ("changes", "features")]
    lines = [str(folder / f"{name}_buggy_commit_lines_df.pkl")] * 3
    theirs = TextDataset(adapter.tokenizer, options, files, FILE_OF[split] if split != "train" else "valid", lines)
    different = 0
    for row, example in zip(rows, theirs.examples, strict=True):
        ours = encode(adapter.tokenizer, row["message"], model_lines(row, adapter.mode))
        different += ours != (example.input_ids, example.input_mask, example.line_ids)
    return different


def measure(rows, probabilities):
    from JITSmart.my_util import eval_metrics

    table = pd.DataFrame({"label": [r["label"] for r in rows], "defective_commit_prob": probabilities,
                          "LOC": [r["features"]["la"] + r["features"]["ld"] for r in rows]})
    table["defective_commit_pred"] = table["defective_commit_prob"] > 0.5
    names = ["f1", "auc", "recall_at_20_effort", "effort_at_20_recall", "popt"]
    return {k: round(float(v), 4) for k, v in zip(names, eval_metrics(table), strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--instances", type=Path, default=STUDY / "data" / "jit-defects4j" / "instances.jsonl")
    parser.add_argument("--split", choices=list(FILE_OF), default="test")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--limit", type=int, default=0, help="commits to score, half of them bug-inducing")
    parser.add_argument("--compare", type=int, default=200, help="commits whose inputs are compared")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device")
    args = parser.parse_args()
    options = {"batch_size": args.batch_size, "device": args.device, **({"mode": args.mode} if args.mode else {})}
    adapter = JITSmart(args.run, args.instances, options)
    everything = [r for r in adapter.commits.values() if r["split"] == args.split]
    rows, sample = balanced(everything, args.limit), balanced(everything, args.compare)

    wrong = same_inputs(adapter, sample, args.split, args.run / "check-inputs")
    ok = report("inputs equal the authors'", not wrong, f"{len(sample) - wrong} of {len(sample)} commits")
    key = sample[0]["key"]
    scores = [adapter.predict(key, view, [[], []]) for view in VIEWS]
    ok &= report("an unedited commit keeps its score", np.ptp(scores) < 1e-5, f"spread {np.ptp(scores):.1e}")

    probabilities = []
    for start in range(0, len(rows), 64):
        part = rows[start:start + 64]
        encoded = [encode(adapter.tokenizer, r["message"], model_lines(r, adapter.mode)) for r in part]
        metrics = [scaled(r["features"], adapter.settings["scaler"][args.split]) for r in part]
        probabilities += score(adapter.model, encoded, metrics, args.batch_size)[0]
    result = {"split": args.split, "mode": adapter.mode, "commits": len(rows),
              "fixed": measure(rows, probabilities)}
    saved = args.run / "predictions.csv"
    if args.split == "test" and adapter.mode == adapter.settings["mode"] and saved.is_file():
        theirs = pd.read_csv(saved, sep="\t").set_axis(["commit", "score", "flagged", "label"], axis=1)
        theirs = theirs.set_index("commit")["score"]
        both = [(p, theirs[r["commit"]]) for r, p in zip(rows, probabilities, strict=True) if r["commit"] in theirs]
        gaps = np.abs(np.subtract(*np.array(both).T))
        flips = np.mean([(a > 0.5) != (b > 0.5) for a, b in both])
        result["against_authors_random_scores"] = {"commits": len(both), "median_gap": round(float(np.median(gaps)), 5),
                                                   "largest_gap": round(float(gaps.max()), 4),
                                                   "decisions_changed": round(float(flips), 4)}
    name = f"check-{args.split}-{adapter.mode}{'-limit' if args.limit else ''}.json"
    (args.run / name).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
