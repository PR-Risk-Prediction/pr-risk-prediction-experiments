"""Write data/prrisk/instances.jsonl from PR_Risk_Main's per-repository splits of the prrisk_* corpus.

    python -m cfstudy exec datasets/prrisk -- python prepare.py

Reads study/splits_prrisk/<owner>_<repo>/{train,val,test}.csv (pr_number, created_at, label), which
study/s0_freeze_split.py writes for each repository, in the PR_Risk_Main checkout that local.toml names,
and writes one instance per PR:

    {"key": "apache/camel#1234", "repo": "apache/camel", "pr": 1234, "label": 1, "split": "test",
     "created_at": "..."}

The splits are the ones config E trains on, so scores can be compared with that run's predictions.
"""
import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.dirname(os.path.dirname(HERE))
SPLITS = ("train", "val", "test")


def repo_of(folder_name):
    """'apache_camel' -> 'apache/camel'. The owner is the part before the first underscore."""
    owner, _, name = folder_name.partition("_")
    if not owner or not name:
        raise ValueError(f"{folder_name} is not <owner>_<repo>")
    return f"{owner}/{name}"


def read_splits(root):
    rows = []
    for folder in sorted(os.listdir(root)):
        path = os.path.join(root, folder)
        if not os.path.isdir(path):
            continue
        repo = repo_of(folder)
        for split in SPLITS:
            with open(os.path.join(path, split + ".csv"), newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    pr = int(row["pr_number"])
                    rows.append({"key": f"{repo}#{pr}", "repo": repo, "pr": pr, "label": int(row["label"]),
                                 "split": split, "created_at": row["created_at"]})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main-repo", default=os.environ.get("PRRISK_MAIN"),
                        help="the PR_Risk_Main checkout (default: PRRISK_MAIN, set from local.toml)")
    parser.add_argument("--splits", default=None, help="the split folder (default: <main-repo>/study/splits_prrisk)")
    parser.add_argument("--out", default=os.path.join(STUDY, "data", "prrisk", "instances.jsonl"))
    args = parser.parse_args(argv)
    root = args.splits or (os.path.join(args.main_repo, "study", "splits_prrisk") if args.main_repo else None)
    if not root:
        sys.exit("PRRISK_MAIN is not set. Set [paths] pr_risk_main in local.toml, or pass --main-repo or --splits.")
    if not os.path.isdir(root):
        sys.exit(f"{root} does not exist. Make the splits first "
                 "(study/s0_freeze_split.py --split-root study/splits_prrisk).")
    rows = read_splits(root)
    keys = [row["key"] for row in rows]
    if len(keys) != len(set(keys)):
        sys.exit("a PR appears in more than one split file of its repository")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} instances to {args.out}")
    for repo in sorted({row["repo"] for row in rows}):
        mine = [row for row in rows if row["repo"] == repo]
        counts = " ".join(f"{s} {sum(1 for r in mine if r['split'] == s)}" for s in SPLITS)
        print(f"  {repo:<16} {counts}, {sum(r['label'] for r in mine)} bug-inducing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
