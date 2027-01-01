"""Our own part of models/kg-commit: links from git, on a made-up history. Needs the model's packages, so it is skipped
where they are not installed (the model's environment has them)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

for package in ("javalang", "networkx", "scipy", "sklearn", "yaml", "pandas"):
    pytest.importorskip(package)

MODEL = Path(__file__).resolve().parents[1] / "models" / "kg-commit"

# The authors' modules choose their project and folders on import, so everything runs in one process of its own.
CHECK = '''
import json, sys
from pathlib import Path
model, work = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(model))
import changes, imports, train, words
commits, clone = json.loads(sys.argv[3]), work / "repos" / "apache" / "kafka"
if __name__ == "__main__":
    code = train.set_up(work)
    found = {"changes": {c: dict(n) for c, n in changes.project_changes(code, clone, commits, None, 1).items()},
             "imports": imports.project_imports(clone, commits, None),
             "earlier imports": imports.project_imports(clone, commits[:2], None),
             "snapshot": [changes.starting_snapshot(clone, commits, n) for n in (2, 99)]}
    texts = words.commit_texts(clone, commits)
    found["texts"] = [t.split(chr(10), 1)[0] for t in texts]
    train.authors(work)
    linked, spoken = words.read_words(code, texts * 60, 1)
    found["words"] = sorted(w for w, _ in linked[0])
    import numpy as np
    import cstg_online_features as authors
    labels = np.array([0, 1, 0, 1] * 60)
    authors._parse_all = lambda: {str(i): s for i, s in enumerate(spoken)}
    theirs = authors.build_online_streams([str(i) for i in range(len(spoken))], labels)
    hashed, prior, typed = words.text_features(spoken, labels)
    found["same text"] = [bool(abs(hashed - theirs["Xtext"]).max() == 0),
                          bool(np.allclose(prior, theirs["prior"], atol=1e-12)),
                          bool(np.allclose(typed, theirs["typed"], atol=1e-12))]
    print("RESULT " + json.dumps(found))
'''


def git(folder, *args):
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.org", "-c", "commit.gpgsign=false"]
    command = ["git", "-C", str(folder), *identity, *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


@pytest.fixture(scope="module")
def found(tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    clone = work / "repos" / "apache" / "kafka"
    source = clone / "src" / "main" / "java" / "org" / "x"
    source.mkdir(parents=True)
    git(clone, "init", "-q")
    helper = "package org.x;\nclass Helper { int one() { return 1; } }\n"
    first = "package org.x;\nimport org.x.Helper;\nimport java.util.List;\nclass A { int f(String s) { return 1; } }\n"
    second = first.replace("return 1;", "if (s == null) { return 0; } return 1;")
    commits = []
    steps = {"A.java": first, "Helper.java": helper}, {"A.java": second}, {"A.java": "class A {{{"}, {"A.java": None}
    messages = "Fix the null check in fileHandler", "Guard empty names", "Half an edit", "Drop the old code"
    for step, message in zip(steps, messages, strict=True):
        for name, text in step.items():
            (source / name).unlink() if text is None else (source / name).write_text(text, encoding="utf-8")
        git(clone, "add", "-A")
        git(clone, "commit", "-q", "-m", message)
        commits.append(git(clone, "rev-parse", "HEAD").strip())
    script = work / "check.py"
    script.write_text(CHECK, encoding="utf-8")
    env = dict(os.environ, KGC_PROJECT="kafka", PYTHONHASHSEED="0", PYTHONUTF8="1")
    done = subprocess.run([sys.executable, str(script), str(MODEL), str(work), json.dumps(commits)], env=env, text=True,
                          capture_output=True, timeout=300)
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, done.stderr[-3000:]
    shutil.rmtree(work / "kg-commit", ignore_errors=True)
    return commits, json.loads(lines[0][7:])


def test_changes_follow_each_file_through_time(found):
    (added, edited, broken, deleted), result = found
    kinds = result["changes"]
    assert kinds[added]["ADDS:ClassDeclaration"] == 2 and {k.split(":")[0] for k in kinds[added]} == {"ADDS"}
    assert kinds[edited]["ADDS:IfStatement"] == 1 and "ADDS:ClassDeclaration" not in kinds[edited]
    assert broken not in kinds                                           # a version that does not parse is skipped
    assert kinds[deleted]["REMOVES:IfStatement"] == 1                    # and the last good version is what goes away
    assert {k.split(":")[0] for k in kinds[deleted]} == {"REMOVES"}


def test_imports_link_a_file_to_the_one_project_class_of_that_name(found):
    _, result = found
    folder = "src/main/java/org/x/"
    assert result["imports"] == []                                       # the last version of A.java is the broken one
    assert result["earlier imports"] == [[folder + "A.java", folder + "Helper.java"]]


def test_snapshot_texts_and_words(found):
    commits, result = found
    assert result["snapshot"] == [commits[0], None]
    assert result["texts"] == [f"commit {c}" for c in commits]
    assert "bug:null" in result["words"] and "bug:fix" in result["words"]


def test_our_text_features_equal_the_authors(found):
    assert found[1]["same text"] == [True, True, True]


def test_the_papers_numbers_are_complete():
    paper = json.loads((MODEL / "paper.json").read_text(encoding="utf-8"))["projects"]
    assert len(paper) == 11 and sum(p["commits"] for p in paper.values()) == 78206
    means = [sum(p["full_model"][k] for p in paper.values()) / 11 for k in range(3)]
    assert [round(m, 3) for m in means] == [0.704, 0.706, 0.809]          # the paper's own averages
