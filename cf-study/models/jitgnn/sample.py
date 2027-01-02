"""Draw flagged validation commits, as the keys of an experiment file's [select] table. CF2's lambda is chosen on them
(experiments/jitgnn-cf2-tune.toml).

    python sample.py ../../runs/models/jitgnn/seed42 --number 70

The training chose its best epoch on the validation commits, but the model did not learn from them. Their order is
shuffled once and the first ones are taken, so a larger number keeps the commits of a smaller one.
"""
import argparse
import csv
import json
import random
from pathlib import Path

INSTANCES = Path(__file__).resolve().parents[2] / "data" / "apachejit" / "instances.jsonl"


def flagged(run, instances=INSTANCES):
    """The keys of the validation commits that the model flags, scored without dropout as the adapter does."""
    with open(instances, encoding="utf-8") as f:
        keys = {row["commit"]: row["key"] for row in map(json.loads, f)}
    with open(Path(run) / "predictions.csv", encoding="utf-8", newline="") as f:
        return sorted(keys[row["commit"]] for row in csv.DictReader(f)
                      if row["set"] == "validation" and float(row["score"]) >= 0.5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--number", type=int, default=70)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    found = flagged(args.run)
    random.Random(args.seed).shuffle(found)
    print(f"    # {len(found[:args.number])} of {len(found)}")
    for key in found[:args.number]:
        print(f'    "{key}",')
