"""Write data/prism-kafka/instances.jsonl from PR_Risk_Main's frozen split.

    python -m cfstudy exec datasets/prism-kafka -- python prepare.py

Reads study/splits/apache_kafka/{train,val,test}.csv (pr_number, created_at, label) in the PR_Risk_Main
checkout that local.toml names, and writes one instance per PR:

    {"key": "apache/kafka#4455", "repo": "apache/kafka", "pr": 4455, "label": 1, "split": "test",
     "created_at": "..."}

The split is the one every Stage 1 and Stage 2 run used, so scores can be compared with those runs.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(os.path.dirname(HERE))
REPO = "apache/kafka"
SPLITS = ("train", "val", "test")


def read_split(folder):
    rows = []
    for split in SPLITS:
        with open(os.path.join(folder, split + ".csv"), newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pr = int(row["pr_number"])
                rows.append({"key": f"{REPO}#{pr}", "repo": REPO, "pr": pr, "label": int(row["label"]),
                             "split": split, "created_at": row["created_at"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main-repo", default=os.environ.get("PRRISK_MAIN"),
                        help="the PR_Risk_Main checkout (default: PRRISK_MAIN, set from local.toml)")
    parser.add_argument("--out", default=os.path.join(STUDY, "data", "prism-kafka", "instances.jsonl"))
    args = parser.parse_args()
    if not args.main_repo:
        sys.exit("PRRISK_MAIN is not set. Set [paths] pr_risk_main in local.toml, or pass --main-repo.")
    rows = read_split(os.path.join(args.main_repo, "study", "splits", "apache_kafka"))
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        sys.exit("a PR appears in more than one split file")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    counts = {s: sum(1 for r in rows if r["split"] == s) for s in SPLITS}
    positives = {s: sum(r["label"] for r in rows if r["split"] == s) for s in SPLITS}
    print(f"wrote {len(rows)} instances to {args.out}")
    for s in SPLITS:
        print(f"  {s:<5} {counts[s]:5d} PRs, {positives[s]:4d} bug-inducing")


if __name__ == "__main__":
    main()
