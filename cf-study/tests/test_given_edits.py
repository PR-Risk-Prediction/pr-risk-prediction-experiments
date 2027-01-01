"""The shared edits (datasets/apachejit-fixes), the component that scores them and the rule (explainers/given-edits)."""
import csv
import importlib.util
import json
import lzma
import os
import random
import subprocess
import sys
from types import SimpleNamespace

import pytest

from cfstudy.config import STUDY

GIVEN, FIXES = STUDY / "explainers" / "given-edits", STUDY / "datasets" / "apachejit-fixes"


def load(path):
    spec = importlib.util.spec_from_file_location(f"given_edits_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


explain, report = load(GIVEN / "explain.py"), load(GIVEN / "report.py")


# --------------------------------------------------------------------------- the rule
def test_the_statistics_equal_scipys():
    ties = [0.3, -0.1, 0.2, 0.5, 0.0, 0.1, -0.2, 0.4, 0.6, 0.2]
    assert report.signed_rank(ties) == pytest.approx(0.043085727389296, rel=1e-9)
    sixty = [((i * 37) % 101 - 40) / 100 for i in range(60)]
    assert report.signed_rank(sixty) == pytest.approx(0.022633208936008, rel=1e-9)
    assert report.signed_rank([0.0, 0.0]) == 1.0
    assert report.a12([2, 3], [1, 2]) == 0.875 and report.a12([1, 1], [1, 1]) == 0.5
    low, high = report.interval([0.1, 0.2, 0.3] * 20, 2000)
    assert 0.17 < low < 0.2 < high < 0.23


def records(path, real, other, commits=40):
    """Made-up records: how far the score falls with the real fix, and with every other edit."""
    rng = random.Random(3)
    with open(path, "w", encoding="utf-8") as f:
        for n in range(commits):
            before = 0.7 if n % 4 else 0.3
            kinds = ["real", *["random"] * 5, *["ordinary"] * 2, "undo"]
            versions = [{"kind": kind, "n": i, "source": "", "size": [1, 1, 0], "reads": True,
                         "score": before - (real if kind == "real" else other) + rng.uniform(-0.01, 0.01)}
                        for i, kind in enumerate(kinds)]
            f.write(json.dumps({"key": f"apache/kafka@{n:040d}", "original_score": before, "threshold": 0.5,
                                "found": False, "versions": versions}) + "\n")
        f.write(json.dumps({"key": "apache/kafka@x", "found": False, "skipped": "not served by the model"}) + "\n")
        unread = [{"kind": "real", "n": 0, "source": "", "size": [1, 0, 0], "reads": False, "score": 0.1}]
        f.write(json.dumps({"key": "apache/kafka@y", "original_score": 0.9, "threshold": 0.5, "found": False,
                            "versions": unread}) + "\n")


@pytest.mark.parametrize("real, other, reacts", [(0.25, 0.02, True), (0.25, 0.25, False), (0.0, -0.05, False)])
def test_the_rule_needs_a_fall_that_only_real_fixes_give(tmp_path, real, other, reacts):
    records(tmp_path / "explanations.jsonl", real, other)
    found = report.summarise(*report.read([tmp_path]))
    assert found["reacts"] is reacts
    assert found["commits"] == 40 and found["flagged"] == 30 and found["projects"]["kafka"]["flagged"] == 30
    assert found["left_out"] == {"not served by the model": 1, "the model's parser cannot read the fixed file": 1}
    assert found["kinds"]["real"]["cleared"] == (1.0 if real else 0.0)
    sizes = found["sizes"]["random"]                            # every made-up edit puts in what it takes out
    assert sizes["as many in as out"] == (150, pytest.approx(other, abs=0.01)) and sizes["1 to 5 more in"] == (0, None)
    written = report.text("a model", found)
    assert ("reacts" if reacts else "does not react") + " to real fixes" in written and "| kafka | 30 |" in written


# --------------------------------------------------------------------------- asking a model
class Fake:
    """A model whose score is the number of lines with x."""

    capabilities = ("parses",)
    text = "a x\nb\nc x\n"

    def instance(self, key, view, detail):
        return {"files": [{"file": 0, "path": "Other.java", "after": ""},
                          {"file": 1, "path": "A.java", "after": self.text}]}

    def parses(self, key, view, edit_sets):
        return [True] * len(edit_sets)

    def predict(self, key, view, edit_sets):
        self.asked = edit_sets
        return [sum("x" in line for line in edits[0]["text"].split("\n")) / 3 for edits in edit_sets]


def test_a_given_edit_reaches_the_model_as_a_whole_file(tmp_path):
    versions = [{"kind": "random", "n": 0, "source": "", "size": [1, 0, 0], "files": {"A.java": [[1, 1, ["new x"]]]}},
                {"kind": "real", "n": 0, "source": "f", "size": [1, 1, 0], "files": {"A.java": [[0, 1, ["a", "a"]]]}}]
    with lzma.open(tmp_path / "edits.jsonl.xz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"key": "k", "fix": "f", "files": {"A.java": Fake.text}, "versions": versions}) + "\n")
    ctx = SimpleNamespace(params={"edits": str(tmp_path / "edits.jsonl.xz")}, view="code", threshold=0.5,
                          original_score=2 / 3)
    model = Fake()
    got = explain.explain_one(model, "k", ctx)
    assert [e[0]["text"] for e in model.asked] == ["a x\nnew x\nb\nc x\n", "a\na\nb\nc x\n"]
    assert {e[0]["file"] for e in model.asked} == {1}
    assert got["found"] and got["final_score"] == pytest.approx(1 / 3) and [v["kind"] for v in got["versions"]] == \
        ["random", "real"]
    assert got["locations"] == [{"file": "A.java", "start_line": 1, "end_line": 1, "side": "after", "node": "line"}]
    ctx.original_score = 0.4                                    # not flagged, so there is no flag to lose
    assert not explain.explain_one(model, "k", ctx)["found"]
    model.text = "something else\n"
    with pytest.raises(ValueError, match="another version"):
        explain.explain_one(model, "k", ctx)


# --------------------------------------------------------------------------- making the edits
BASE = """package org.x;

import java.util.List;
import java.util.Map;

public class Cache {
    private final int size;
    private int hits;

    Cache(int size) {
        this.size = size;
    }

    int get(Map<String, Integer> map, String key) {
        hits++;
        return map.get(key);
    }

    int count(List<String> names) {
        int found = 0;
        for (String name : names) {
            found += name.length();
        }
        return found;
    }
}
"""
ADDED = "        int limit = size * 2;\n        int start = limit - 1;\n"
BUGGY = BASE.replace("        hits++;\n", "        hits++;\n" + ADDED)
LATER = BUGGY.replace("        int found = 0;\n", "        int found = size;\n")
FIXED = LATER.replace("int start = limit - 1;", "int start = limit;")


def git(folder, *args, when=None):
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "core.autocrlf=false"]
    env = dict(os.environ, **dict.fromkeys(("GIT_COMMITTER_DATE", "GIT_AUTHOR_DATE"), f"{when} +0000") if when else {})
    return subprocess.run(["git", "-C", str(folder), *identity, *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


def test_fixes_go_onto_the_commits_that_needed_them(tmp_path):
    pytest.importorskip("tree_sitter_java")
    clone, source = tmp_path / "clones" / "kafka", tmp_path / "apachejit"
    (source / "projects").mkdir(parents=True)
    path = clone / "src" / "main" / "java" / "org" / "x" / "Cache.java"
    path.parent.mkdir(parents=True)
    git(clone, "init", "-q", "-b", "main")
    commits = []
    # The second bug sits in a line that a later commit rewrites before the fix, so the fix cannot go back onto it.
    steps = [("Start", BASE), ("Cache twice as much", BUGGY), ("X-7: start from the size", LATER),
             ("X-8: fix the first slot", FIXED), ("Use names", FIXED.replace("found += name.length();", "found++;")),
             ("Count twice", FIXED.replace("found += name.length();", "found += 2;")),
             ("Fix counting", FIXED.replace("found += name.length();", "found += 2 * name.length();"))]
    for n, (message, text) in enumerate(steps):
        path.write_bytes(text.encode())
        git(clone, "add", "-A")
        git(clone, "commit", "-q", "-m", message, when=1_400_000_000 + n * 1000)
        commits.append(git(clone, "rev-parse", "HEAD"))
    fixed_by = {1: [commits[3]], 4: [commits[6]], 5: [commits[6], commits[3]]}
    rows = [{"key": f"apache/kafka@{c}", "project": "kafka", "commit": c, "label": int(n in fixed_by), "split": "train",
             "author_date": n, **({"fixed_by": fixed_by[n]} if n in fixed_by else {})} for n, c in enumerate(commits)]
    (source / "instances.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with open(source / "projects" / "apache_kafka.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerows([["commit_id", "fix"], *[[c, n in (3, 6)] for n, c in enumerate(commits)]])

    out = tmp_path / "out"
    done = subprocess.run([sys.executable, str(FIXES / "prepare.py"), "--workers", "1", "--out", str(out),
                           "--apachejit", str(source), "--clones", str(tmp_path / "clones")],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    with open(out / "cohort.csv", encoding="utf-8", newline="") as f:
        cohort = {row["key"].split("@")[1]: row for row in csv.DictReader(f)}
    assert {k: v["status"] for k, v in cohort.items()} == {commits[1]: "replayed", commits[4]: "conflict"}
    assert [json.loads(line)["commit"] for line in open(out / "instances.jsonl", encoding="utf-8")] == [commits[1]]

    with lzma.open(out / "edits" / "kafka.jsonl.xz", "rt", encoding="utf-8") as f:
        [line] = map(json.loads, f)
    name = "src/main/java/org/x/Cache.java"
    assert line["files"] == {name: BUGGY} and line["fix"] == commits[3]
    texts = {kind: [explain.patched(BUGGY, v["files"][name]) for v in line["versions"] if v["kind"] == kind]
             for kind in ("real", "random", "ordinary", "undo")}
    assert texts["real"] == [BUGGY.replace("limit - 1", "limit")]        # the fix alone, without the commit in between
    assert LATER in texts["ordinary"] and FIXED not in texts["ordinary"]
    sizes = {v["kind"]: v["size"] for v in line["versions"]}
    assert sizes["real"] == [1, 1, 0] and sizes["ordinary"] == [1, 0, 1]
    assert len(texts["random"]) == len(set(texts["random"])) >= 3 and BUGGY not in texts["random"]
    for text in texts["random"]:
        assert abs(len(text.splitlines()) - len(BUGGY.splitlines())) <= 2
    assert texts["undo"] == [] or texts["undo"][0] != BASE               # all of the commit undone is no control
