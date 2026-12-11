"""Check the adapter against a trained run before any method uses it.

    python -m cfstudy exec models/pr-hetero-gnn -- python check.py --run <run folder> --limit 50

1. Rescores the run's first test PRs through the adapter and compares them with the run's
   predictions.csv. They must agree to within --tolerance.
2. On the first of those PRs, drops one edge of each relation and prints the score each time, and
   where each edge lands in the code.

The adapter is loaded in this process, the way an in-process method loads it.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY))

from cfstudy.protocol import LocalModel  # noqa: E402


def stored_test_scores(run: Path) -> dict[int, float]:
    with open(run / "predictions.csv", newline="", encoding="utf-8") as f:
        return {int(r["pr_number"]): float(r["prob_buggy"]) for r in csv.DictReader(f) if r["split"] == "test"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="a trained run folder (run.json, best_model.pt)")
    parser.add_argument("--instances", default=str(STUDY / "data" / "prism-kafka" / "instances.jsonl"))
    parser.add_argument("--graph-dir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    options = {"device": args.device, **({"graph_dir": args.graph_dir} if args.graph_dir else {})}
    model = LocalModel(str(HERE / "api.py"), str(args.run), args.instances, options)
    info = model.info()
    print(f"run {info['run']}, threshold {info['threshold']:.4f}, graphs {info['graph_dir']}")
    available = set(model.keys())
    stored = stored_test_scores(args.run)
    keys = [k for k in (f"apache/kafka#{pr}" for pr in stored) if k in available][: args.limit]
    if not keys:
        print("none of the run's test PRs has a graph in the graph folder")
        return 1

    worst = 0.0
    for key in keys:
        score = model.predict(key, "graph", [[]])[0]
        worst = max(worst, abs(score - stored[int(key.split("#")[1])]))
    passed = worst <= args.tolerance
    print(f"{len(keys)} test PRs rescored, largest difference from predictions.csv {worst:.2e}: "
          f"{'PASS' if passed else 'FAIL'}")

    key = keys[0]
    shown = model.instance(key, "graph")
    base = model.predict(key, "graph", [[]])[0]
    relations = [r for r, n in shown["edges"].items() if n > 0]
    edits = [[{"op": "drop_edge", "relation": r.split(","), "index": 0}] for r in relations]
    scores = model.predict(key, "graph", edits)
    print(f"\n{key}: {shown['nodes']}, score {base:.6f}. Dropping edge 0 of each relation:")
    for relation, edit, score in zip(relations, edits, scores, strict=True):
        where = model.locate(key, "graph", edit)
        print(f"  {relation:<28} {score:.6f} ({score - base:+.6f})  {where[:2]}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
