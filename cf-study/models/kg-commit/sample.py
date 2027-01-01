"""Draw flagged commits for the slow methods, as the keys of an experiment file's [select] table.

    python sample.py ../../runs/experiments/kg-commit-real-fix --per-project 50

reads the records of an experiment that asked about every commit (one folder per project) and keeps the flagged ones.
Each project's commits are put in one shuffled order and the first ones are taken. So a larger number keeps the commits
of a smaller one, and a run that grows does not repeat anything.
"""
import argparse
import json
import random
from pathlib import Path


def flagged(folder):
    """The keys that the model flags, per project, from the records in <folder>/<project>/explanations.jsonl."""
    found = {}
    for path in sorted(Path(folder).glob("*/explanations.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        found[path.parent.name] = sorted({row["key"] for row in rows if row.get("original_score") is not None
                                          and row["original_score"] >= row["threshold"]})
    return found


def draw(keys, number, seed):
    order = sorted(keys)
    random.Random(seed).shuffle(order)
    return order[:number]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records")
    parser.add_argument("--per-project", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for project, keys in flagged(args.records).items():
        taken = draw(keys, args.per_project, args.seed)
        print(f"    # {project}: {len(taken)} of {len(keys)}")
        for key in taken:
            print(f'    "{key}",')
