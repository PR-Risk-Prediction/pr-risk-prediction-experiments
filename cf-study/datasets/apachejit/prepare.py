"""Prepare ApacheJIT: the labels, which commit fixed which bug, and each commit's text.

    python -m cfstudy exec datasets/apachejit -- python prepare.py
    python -m cfstudy exec datasets/apachejit -- python prepare.py --clones <folder> --projects kafka zookeeper

Downloads the authors' package from Zenodo (95 MB, checked) unless --package names a copy, and writes to
data/apachejit/ (or --out):

    instances.jsonl                 one line per commit (docs/contract.md, Instances)
    sets/<name>.txt                 the authors' smaller sets, balanced_train and small_test, as keys in their order
    projects/apache_<p>.csv         one project's labels and 12 change metrics, as ApacheJIT has them
    projects/apache_<p>_diff.csv    the same rows and diff_text, the output of `git show`. Only with --clones

An instance:

    {"key": "apache/kafka@642da2f2...", "project": "kafka", "commit": "642da2f2...", "label": 1, "split": "train",
     "author_date": 1312242084, "fixed_by": ["f7046c24...", ...]}

split is ApacheJIT's own: commits of 2017 to 2019 are test, earlier ones train. Models that learn along the way, such
as KG-Commit, do not use it. fixed_by lists the later commits that ApacheJIT traced back to a bug-inducing commit,
oldest first.
"""
import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
import threading
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

STUDY = Path(__file__).resolve().parents[2]
PACKAGE = ("https://zenodo.org/api/records/5907002/files/apachejit_dataset_replication.zip/content",
           "0f77514835a5145c0e6fe41537bbb2fc")
# The authors' smaller sets, for models that were trained on them (JITGNN).
SETS = {"balanced_train": "apachejit_train.csv", "small_test": "apachejit_test_small.csv"}
# The names the fix links use, where they differ from the project's name in the labels.
LINK_NAMES = {"activemq": "AMQ", "hadoop-hdfs": "HDFS", "hadoop-mapreduce": "MAPREDUCE"}


def get_package(path):
    """The authors' package, downloaded when it is not there, and always checked."""
    url, md5 = PACKAGE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as f:
            while block := source.read(1 << 20):
                f.write(block)
        part.replace(path)
    with open(path, "rb") as f:
        found = hashlib.file_digest(f, "md5").hexdigest()
    if found != md5:
        sys.exit(f"{path} is not the published package (md5 {found}, expected {md5}). Delete it and try again.")
    return zipfile.ZipFile(path)


def table(package, name):
    return csv.DictReader(io.TextIOWrapper(package.open(f"apachejit/{name}"), encoding="utf-8", newline=""))


def read_labels(package):
    """The labels by project, oldest commit first. Commits of the same second keep the file's order."""
    rows = defaultdict(list)
    for row in table(package, "dataset/apachejit_total.csv"):
        rows[row["project"].split("/")[-1]].append(row)
    return {p: sorted(rs, key=lambda r: int(r["author_date"])) for p, rs in sorted(rows.items())}


def write_sets(package, folder):
    """The keys of the authors' smaller sets, one per line."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, source in SETS.items():
        keys = [f"{row['project']}@{row['commit_id']}" for row in table(package, f"dataset/{source}")]
        (folder / f"{name}.txt").write_text("".join(f"{key}\n" for key in keys), encoding="utf-8", newline="\n")
        print(f"{name}: {len(keys):,} commits")


def read_fixes(package, project):
    """{bug-inducing commit: the commits that fixed it, oldest first}, or nothing for a project without links."""
    name = f"data/commit_links_{LINK_NAMES.get(project, project.upper())}.csv"
    if f"apachejit/{name}" not in package.namelist():
        return {}
    fixes = defaultdict(dict)
    for row in table(package, name):
        fixes[row["bug_hash"]][row["fix_hash"]] = int(row["fix_date"])
    return {bug: sorted(found, key=found.get) for bug, found in fixes.items()}


def instance(project, row, fixes):
    commit, buggy = row["commit_id"], row["buggy"] == "True"
    found = {"key": f"apache/{project}@{commit}", "project": project, "commit": commit, "label": int(buggy),
             "split": "test" if int(row["year"]) >= 2017 else "train", "author_date": int(row["author_date"])}
    if buggy:
        found["fixed_by"] = fixes.get(commit, [])
    return found


# --------------------------------------------------------------------------- the commits' text
def find_clone(folders, project):
    for folder in folders:
        for name in (project, f"{project}.git", f"{project}_repo"):
            if (folder / name).is_dir():
                return folder / name
    return None


def commit_texts(clone, commits):
    """Yield (commit, text) for the commits the clone has, in the order given. The text is what `git show` prints."""
    git = ["git", "--no-optional-locks", "-C", str(clone)]
    listed = "\n".join(commits) + "\n"
    kinds = subprocess.run([*git, "cat-file", "--batch-check=%(objecttype)"], input=listed, capture_output=True,
                           text=True, check=True).stdout.split("\n")
    there = [c for c, kind in zip(commits, kinds, strict=False) if kind == "commit"]
    show = subprocess.Popen([*git, "show", "--stdin", "--no-color"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    asked = ("\n".join(there) + "\n").encode()
    threading.Thread(target=lambda: (show.stdin.write(asked), show.stdin.close())).start()
    waiting, now, lines = iter(there), None, []
    following = next(waiting, None)
    for line in show.stdout:
        if following and line.startswith(b"commit " + following.encode()):
            if now:
                yield now, b"".join(lines).decode("utf-8", "replace")
            now, lines, following = following, [], next(waiting, None)
        lines.append(line)
    if now:
        yield now, b"".join(lines).decode("utf-8", "replace")
    if show.wait() or following:
        raise RuntimeError(f"git show stopped before {following} in {clone}")


def write_csv(path, names, rows):
    part, n = path.with_suffix(".part"), 0
    with open(part, "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, names, lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow(row)
            n += 1
    part.replace(path)
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, help="apachejit_dataset_replication.zip, if you have it already")
    parser.add_argument("--out", type=Path, default=STUDY / "data" / "apachejit")
    parser.add_argument("--clones", type=Path, nargs="+", help="folders with the projects' git clones, for diff text")
    parser.add_argument("--projects", nargs="+", help="write the diff text of these projects only")
    args = parser.parse_args(argv)
    package = get_package(args.package or args.out / "apachejit_dataset_replication.zip")
    labels, folder = read_labels(package), args.out / "projects"
    folder.mkdir(parents=True, exist_ok=True)
    unknown = set(args.projects or ()) - set(labels)
    if unknown:
        parser.error(f"unknown projects {sorted(unknown)}. ApacheJIT has {', '.join(labels)}")

    with open(args.out / "instances.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for project, rows in labels.items():
            fixes = read_fixes(package, project)
            found = [instance(project, row, fixes) for row in rows]
            f.writelines(json.dumps(i) + "\n" for i in found)
            write_csv(folder / f"apache_{project}.csv", list(rows[0]), rows)
            buggy = [i for i in found if i["label"]]
            print(f"{project:<17} {len(rows):6,} commits, {len(buggy):5,} bug-inducing, "
                  f"{sum(bool(i['fixed_by']) for i in buggy):5,} of those with a known fix")

    write_sets(package, args.out / "sets")

    for project in (args.projects or labels) if args.clones else ():
        clone, rows = find_clone(args.clones, project), labels[project]
        if clone is None:
            print(f"{project}: no clone found, no diff text")
            continue
        by_commit = {row["commit_id"]: row for row in rows}
        n = write_csv(folder / f"apache_{project}_diff.csv", [*rows[0], "diff_text"],
                      ({**by_commit[c], "diff_text": text} for c, text in commit_texts(clone, list(by_commit))))
        print(f"{project}: text of {n:,} of {len(rows):,} commits", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
