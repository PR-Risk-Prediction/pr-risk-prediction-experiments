"""Download JIT-Defects4J and write data/jit-defects4j/instances.jsonl and commits.jsonl.

    python -m cfstudy exec models/jit-smart -- python ../../datasets/jit-defects4j/prepare.py

The commits and metrics come from the JIT-Fine repository, and the line labels in the form JIT-Smart
reads from the JIT-Smart mirror. Each pickle is checked against a pinned SHA-256 before it is loaded,
because loading a pickle can run code. A file that is there already is not downloaded again.
"""
import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]
JITFINE = "https://raw.githubusercontent.com/jacknichao/JIT-Fine/master/data.zip"
JITSMART = ("https://gitee.com/ecust-dp/jit-smart-backup/raw/9c7d6caca1314b818ffaffb174a85745ed7aa4c1/"
            "data/jitsmart/")
ZIP_SHA = "9e5ca1a393b70ee7e87c410b162005958775f3f3732f9f83da9dd24a7dfe2b47"
PICKLES = {
    "changes_train.pkl": "088898f4c87a59dfeaaabdbc48488b7e224ea7109ee453d0e8d244146b715f85",
    "changes_valid.pkl": "dc9bb8f3390b74b5329a2186332466c22d78e71047521c56f1d8b598147c723b",
    "changes_test.pkl": "23107219e63648b6516d74ff73b1e696c5e8eb368f6766c10e88d61dadb0809d",
    "features_train.pkl": "0b9992d77cd07f45a71bd327a3d408ed3f0ab7a907ffdc10f9916a8f226dc42a",
    "features_valid.pkl": "e2ee48d5cd9e7f59bea726d4f6a71ef58712ae58d3388d8195a798369cf0d2cf",
    "features_test.pkl": "136eebbb1c1719bffbfed8f0d686e3c015c5756a7b3c43d6f700a07687ab58fa",
    "train_buggy_commit_lines_df.pkl": "24b75e1c6f2f574fa8049504c8fa5252777223f2ffd70ee035ef6e7dffafcd48",
    "valid_buggy_commit_lines_df.pkl": "180765af27896d2dbecb40c0d011fc11c7fb727912bd6e24ee0b89e685916e5a",
    "test_buggy_commit_lines_df.pkl": "5439f526c1d632442815d6a022e8f148f84ffaec1c96b073f0caa136d4ea1ddc",
}
SPLITS = {"train": "train", "valid": "val", "test": "test"}
METRICS = ["la", "ld", "nf", "ns", "nd", "entropy", "ndev", "lt", "nuc", "age", "exp", "rexp", "sexp", "fix"]
KINDS = {"added": "added", "deleted": "removed"}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, path, expected):
    if not (path.is_file() and sha256(path) == expected):
        print("downloading", url, flush=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as out:
            shutil.copyfileobj(source, out)
        part.replace(path)
    check(path, expected)


def check(path, expected):
    if sha256(path) != expected:
        raise SystemExit(f"{path} is not the file this script was written for (its SHA-256 differs). Not loaded.")


def fetch(raw):
    raw.mkdir(parents=True, exist_ok=True)
    from_zip = [name for name in PICKLES if name.startswith(("changes", "features"))]
    if any(not (raw / name).is_file() for name in from_zip):
        download(JITFINE, raw / "data.zip", ZIP_SHA)
        with zipfile.ZipFile(raw / "data.zip") as archive:
            for name in from_zip:
                with archive.open("data/jitfine/" + name) as source, open(raw / name, "wb") as out:
                    shutil.copyfileobj(source, out)
        (raw / "data.zip").unlink()
    for name, expected in PICKLES.items():
        if name in from_zip:
            check(raw / name, expected)
        else:
            download(JITSMART + name, raw / name, expected)


def commits_of(raw, split):
    import pandas as pd

    ids, labels, messages, codes = pd.read_pickle(raw / f"changes_{split}.pkl")
    table = pd.read_pickle(raw / f"features_{split}.pkl").set_index("commit_hash")
    lines = {}
    for row in pd.read_pickle(raw / f"{split}_buggy_commit_lines_df.pkl").to_dict("records"):
        lines.setdefault(row["commit hash"], []).append(
            {"kind": KINDS[row["change type"]], "file": row["file"], "idx": int(row["idx"]),
             "text": row["code line"], "label": int(row["label"])})
    metrics = table[METRICS].to_dict("index")
    for commit, label, message, code in zip(ids, labels, messages, codes, strict=True):
        values = {k: float(v == "True") if k == "fix" else float(v) for k, v in metrics[commit].items()}
        # The dataset holds the lines as sets, which have no order. Sorting makes the file reproducible.
        yield {"key": f"{table.at[commit, 'project']}@{commit}", "label": int(label), "split": SPLITS[split],
               "project": table.at[commit, "project"], "commit": commit, "features": values, "message": message,
               "added": sorted(code["added_code"]), "removed": sorted(code["removed_code"]),
               "lines": lines.get(commit, [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=STUDY / "data" / "jit-defects4j")
    args = parser.parse_args()
    fetch(args.out / "raw")
    with open(args.out / "instances.jsonl", "w", encoding="utf-8", newline="\n") as instances, \
            open(args.out / "commits.jsonl", "w", encoding="utf-8", newline="\n") as commits:
        for split in SPLITS:
            rows = list(commits_of(args.out / "raw", split))
            for row in rows:
                commits.write(json.dumps(row) + "\n")
                light = {k: row[k] for k in ("key", "label", "split", "project", "commit")}
                instances.write(json.dumps(light) + "\n")
            print(f"{SPLITS[split]}: {len(rows)} commits, {sum(r['label'] for r in rows)} bug-inducing")


if __name__ == "__main__":
    main()
