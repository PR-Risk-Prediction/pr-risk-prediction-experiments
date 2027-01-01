"""ApacheJIT's prepare.py on a made-up package and a made-up git history."""
import csv
import hashlib
import importlib.util
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

PREPARE = Path(__file__).resolve().parents[1] / "datasets" / "apachejit" / "prepare.py"
COLUMNS = ("commit_id,project,buggy,fix,year,author_date,la,ld,nf,nd,ns,ent,ndev,age,nuc,aexp,arexp,asexp").split(",")


@pytest.fixture
def prepare():
    spec = importlib.util.spec_from_file_location("apachejit_prepare", PREPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def git(folder, *args):
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false"]
    command = ["git", "-C", str(folder), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def make_history(folder, texts):
    folder.mkdir(parents=True)
    git(folder, "init", "-q")
    commits = []
    for i, text in enumerate(texts):
        (folder / "A.java").write_text(text, encoding="utf-8")
        git(folder, "add", ".")
        # A message that looks like the first line of another commit must not split this one.
        git(folder, "commit", "-q", "-m", f"change {i}\n\ncommit {'0' * 40}")
        commits.append(git(folder, "rev-parse", "HEAD").strip())
    return commits


def make_package(path, rows, links):
    def text(columns, lines):
        return "\n".join([",".join(columns), *(",".join(str(v) for v in line) for line in lines)]) + "\n"

    with zipfile.ZipFile(path, "w") as z:
        full = [[*row, *["1"] * (len(COLUMNS) - len(row))] for row in rows]
        z.writestr("apachejit/dataset/apachejit_total.csv", text(COLUMNS, full))
        z.writestr("apachejit/dataset/apachejit_train.csv", text(COLUMNS, [r for r in full if r[4] < 2017]))
        z.writestr("apachejit/dataset/apachejit_test_small.csv", text(COLUMNS, full[2:3]))
        z.writestr("apachejit/data/commit_links_KAFKA.csv",
                   text(["fix_hash", "fix_date", "bug_hash", "bug_date", "project"], links))


def test_prepare_writes_instances_labels_and_text(prepare, tmp_path, monkeypatch, capsys):
    versions = ["class A {}\n", "class A { int x; }\n", "class A { }\n"]
    commits = make_history(tmp_path / "clones" / "kafka_repo", versions)
    absent = "f" * 40
    package = tmp_path / "package.zip"
    make_package(package, [
        [commits[1], "apache/kafka", "True", "False", 2016, 200],
        [commits[0], "apache/kafka", "False", "False", 2016, 100],
        [commits[2], "apache/kafka", "False", "True", 2017, 300],
        [absent, "apache/kafka", "False", "False", 2018, 400],
        ["a" * 40, "apache/groovy", "True", "False", 2010, 50],
    ], [["late", 900, commits[1], 200, "KAFKA"], [commits[2], 300, commits[1], 200, "KAFKA"]])
    monkeypatch.setattr(prepare, "PACKAGE", ("unused", hashlib.md5(package.read_bytes()).hexdigest()))
    out = tmp_path / "out"
    assert prepare.main(["--package", str(package), "--out", str(out), "--clones", str(tmp_path / "clones")]) == 0

    found = {i["key"]: i for i in map(json.loads, (out / "instances.jsonl").read_text(encoding="utf-8").splitlines())}
    assert [i["commit"] for i in found.values() if i["project"] == "kafka"] == [*commits, absent]      # by time
    buggy = found[f"apache/kafka@{commits[1]}"]
    assert (buggy["label"], buggy["split"], buggy["fixed_by"]) == (1, "train", [commits[2], "late"])   # oldest first
    assert found[f"apache/kafka@{commits[2]}"]["split"] == "test"
    assert "fixed_by" not in found[f"apache/kafka@{commits[0]}"]
    assert found["apache/groovy@" + "a" * 40]["fixed_by"] == []                                        # no links file

    sets = {name: (out / "sets" / f"{name}.txt").read_text(encoding="utf-8").split() for name in prepare.SETS}
    assert sets["small_test"] == [f"apache/kafka@{commits[2]}"]
    assert sets["balanced_train"] == [f"apache/kafka@{commits[1]}", f"apache/kafka@{commits[0]}",      # their order
                                      "apache/groovy@" + "a" * 40]

    with open(out / "projects" / "apache_kafka_diff.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["commit_id"] for r in rows] == commits                       # the absent commit has no text
    assert all(r["diff_text"].startswith(f"commit {r['commit_id']}") for r in rows)
    assert "+class A { int x; }" in rows[1]["diff_text"] and "change 1" in rows[1]["diff_text"]
    assert rows[1]["la"] == "1"
    said = capsys.readouterr().out
    assert "kafka: text of 3 of 4 commits" in said and "groovy: no clone found" in said


def test_a_changed_package_is_refused(prepare, tmp_path):
    package = tmp_path / "package.zip"
    package.write_bytes(b"not the package")
    with pytest.raises(SystemExit, match="not the published package"):
        prepare.main(["--package", str(package), "--out", str(tmp_path / "out")])
