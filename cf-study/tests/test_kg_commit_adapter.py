"""The adapter of models/kg-commit, on a made-up project of 560 commits.

The strongest check is done on two histories. In the second one, two commits were written differently from the start
and the whole model runs again from git. The adapter, which knows only the first history, must give these two commits
the same scores when it is asked for that edit. Needs the model's packages, as test_kg_commit.py does.
"""
import csv
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import pytest

for package in ("javalang", "networkx", "scipy", "sklearn", "yaml", "pandas"):
    pytest.importorskip(package)

TESTS = Path(__file__).resolve().parent
MODEL = TESTS.parent / "models" / "kg-commit"
COMMITS = 560                       # enough for every part of the model to be fitted again at least once
REWRITTEN, SMALLER = 529, 547       # two risky commits of several files. The second one leaves its first file alone
METRICS = ("la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp")


# ------------------------------------------------------------------------------------------ the made-up project
def java(number, methods):
    """(path, text) of a Java file. methods: for each one a number and what it contains: check, loop, guard, call."""
    folder, other = ("core", "net", "util")[number % 3], (number * 7 + 1) % 24
    lines = [f"package org.x.{folder};", "", f"import org.x.{('core', 'net', 'util')[other % 3]}.Part{other};", "",
             f"public class Part{number} {{"]
    for m, (n, shapes) in enumerate(methods):
        lines += [f"    int step{m}(int count) {{", f"        int total = count + {n};"]
        if "check" in shapes:
            lines += [f"        if (count == {n + 1}) {{", "            return 0;", "        }"]
        if "loop" in shapes:
            lines += ["        for (int cursor = 0; cursor < count; cursor++) {", "            total += cursor;",
                      "        }"]
        if "guard" in shapes:
            lines += ["        try {", "            total = Integer.parseInt(\"1\" + total);",
                      "        } catch (NumberFormatException broken) {", "            total = -1;", "        }"]
        if "call" in shapes:
            lines += [f"        total = Part{other}.adjust(total);"]
        lines += ["        return total;", "    }", ""]
    return f"src/main/java/org/x/{folder}/Part{number}.java", "\n".join([*lines, "}", ""])


class Step(NamedTuple):
    """One commit. plain is its first file without the risky part."""

    when: int
    who: str
    message: str
    files: dict
    buggy: bool
    plain: str = ""


def made_up_history():
    """Each commit adds a method to one to three files. With a loop or a guard in the first file it is mostly buggy."""
    rng = random.Random(7)
    parts = {n: [(rng.randrange(90), ()) for _ in range(3)] for n in range(24)}
    found = [Step(1_400_000_000, "ann", "Start the project", dict(java(n, m) for n, m in parts.items()), False)]
    for c in range(1, COMMITS):
        touched, risky, files = rng.sample(sorted(parts), rng.choice((1, 2, 3))), rng.random() < 0.4, {}
        for n in touched:
            if len(parts[n]) > 6:
                del parts[n][rng.randrange(6)]
            parts[n].append((rng.randrange(90), rng.choice(((), ("check",), ("call",), ("check", "call")))))
        first, (number, shapes) = touched[0], parts[touched[0]][-1]
        plain = java(first, parts[first])[1] if risky else ""
        if risky:
            parts[first][-1] = number, (*shapes, rng.choice(("loop", "guard")))
        files = dict(java(n, parts[n]) for n in touched)
        words = rng.choice(("Fix the null check in", "Add a retry to", "Clean up names in", "Speed up", "Update"))
        buggy = rng.random() < (0.97 if risky else 0.03)
        found.append(Step(1_400_000_000 + c * 40_000, rng.choice(("ann", "bob", "eve")), f"{words} Part{first}", files,
                          buggy, plain))
    return found


def write_project(work, history):
    """A work folder for train.py with this history as the project kafka. Returns the commits' names in order."""
    clone = work / "repos" / "apache" / "kafka"
    clone.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "--bare", str(clone)], check=True)
    stream = []
    for when, who, message, files, *_ in history:
        stream += ["commit refs/heads/main", f"author {who} <{who}@example.org> {when} +0000",
                   f"committer {who} <{who}@example.org> {when} +0000", f"data {len(message)}", message]
        for path, text in files.items():
            stream += [f"M 100644 inline {path}", f"data {len(text)}", text]
    subprocess.run(["git", "-C", str(clone), "fast-import", "--quiet"], input="\n".join(stream).encode() + b"\n",
                   check=True)
    subprocess.run(["git", "-C", str(clone), "symbolic-ref", "HEAD", "refs/heads/main"], check=True)
    log = subprocess.run(["git", "-C", str(clone), "log", "--reverse", "--numstat", "--format=commit %H"], check=True,
                         capture_output=True, text=True).stdout
    names, lines = [], []
    for line in log.splitlines():
        if line.startswith("commit "):
            names.append(line[7:])
            lines.append([0, 0])
        elif line:
            added, deleted, _ = line.split("\t")
            lines[-1] = [lines[-1][0] + int(added), lines[-1][1] + int(deleted)]
    table = work / "data" / "apachejit" / "projects" / "apache_kafka.csv"
    table.parent.mkdir(parents=True)
    with open(table, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["commit_id", "project", "buggy", "fix", "year", "author_date", *METRICS])
        for name, (added, deleted), step in zip(names, lines, history, strict=True):
            out.writerow([name, "apache/kafka", step.buggy, False, 2014, step.when, added, deleted, len(step.files),
                          *[1.0] * 9])
    return names


def run(script, *args, **more):
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONUTF8="1", PYTHONWARNINGS="ignore", MPLBACKEND="Agg",
               OMP_NUM_THREADS="1", PYTHONPATH=os.pathsep.join([str(TESTS.parent), str(TESTS),
                                                                os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, str(script), *map(str, args)], env=env, text=True, capture_output=True,
                          timeout=600, **more)


def scored(work):
    """Run the whole model on a work folder: {commit: (score, flagged)}"""
    for step in ("links", "score"):
        done = run(MODEL / "train.py", step, "--work", work, "--projects", "kafka", "--jobs", "1", "--threads", "1")
        log = work / "outputs" / "kafka" / f"{step}.log"
        assert done.returncode == 0, done.stdout + done.stderr + (log.read_text(encoding="utf-8")[-3000:]
                                                                  if log.exists() else "")
    with open(work / "outputs" / "kafka" / "scores.csv", encoding="utf-8", newline="") as f:
        return {row["commit"]: (float(row["full_model"]), row["flagged"] == "1") for row in csv.DictReader(f)}


# What the adapter answers, asked in a process of its own because the authors' modules pick their project on import.
ASK = '''
import json, sys
from pathlib import Path
model, work, rewritten, path, text, smaller, gone = sys.argv[1:]
sys.path.insert(0, model)
import api
from test_codeview import WordTokenizer

class Tokenizer(WordTokenizer):
    def __call__(self, text, add_special_tokens=True, **more):
        ids = super().__call__(text, **more)
        return ids if add_special_tokens else {"input_ids": ids["input_ids"][1:-1]}

if __name__ == "__main__":
    found, everything = {}, api.load(work, None, {"edit": "all"})
    keys = everything.keys()
    found["keys"], found["info"] = keys, everything.info()
    found["as it is"] = {k: everything.predict(k, "graph", [[]])[0] for k in keys}
    found["saved"] = {k: [everything.instance(k, "graph")[w] for w in ("score", "threshold")] for k in keys}

    full = everything.instance(rewritten, "graph", detail="full")
    sizes = {relation: len(pairs) for relation, pairs in full["edge_lists"].items()}
    drop = lambda relation: [{"op": "drop_edge", "relation": relation, "index": i} for i in range(sizes[relation])]
    kinds = full["node_ids"]["change"]
    new = {"op": "add_edge", "relation": ["commit", "makes", "change"], "endpoints": [0, kinds[-1]]}
    left_out = [{"op": "mask_feature", "node_type": "commit", "node": 0, "unit": u["unit"]}
                for u in full["feature_units"]["commit"]]
    sets = [[], *[drop(r) for r in sizes], [new], *[[u] for u in left_out]]
    found["full"] = {"sizes": sizes, "ids": full["node_ids"], "pairs": full["edge_lists"]}
    found["links"] = everything.predict(rewritten, "graph", sets)
    found["one by one"] = [everything.predict(rewritten, "graph", [s])[0] for s in sets]
    found["refused"] = []
    for view, edit in (("graph", {"op": "drop_edge", "relation": ["commit", "likes", "file"], "index": 0}),
                       ("graph", {"op": "add_edge", "relation": ["commit", "touches", "file"], "endpoints": [0, "x"]}),
                       ("graph", {"op": "mask_feature", "node_type": "commit", "node": 0, "unit": "mood"}),
                       ("code", {"op": "rewrite", "file": 99, "text": ""}), ("text", {"op": "replace"})):
        try:
            everything.predict(rewritten, view, [[edit]])
        except ValueError as error:
            found["refused"].append(str(error))
    everything.close()

    code = api.load(work, None, {"projects": ["kafka"]})
    code.tokenizer_name, code._tokenizer = "a small one", Tokenizer()
    found["code only"] = {k: code.instance(rewritten, "graph", detail="full")[k] for k in ("edges", "edge_lists")}
    shown = code.instance(rewritten, "code", detail="full")
    files = {f["path"]: f for f in shown["files"]}
    n, after = files[path]["file"], files[path]["after"]
    lines, wanted = after.split(chr(10)), text.split(chr(10))
    rewrite = [{"op": "rewrite", "file": n, "text": text}]
    at = next(i for i, line in enumerate(lines) if "int total = count +" in line)
    swap = {"op": "replace", "file": n, "line": at + 1, "start": 8, "end": 11, "text": "long"}
    same = lines.copy()
    same[at] = "        long" + lines[at][11:]
    broken = [{"op": "rewrite", "file": n, "text": "class {"}]
    sets = [[], [{"op": "rewrite", "file": n, "text": after}], rewrite, [swap],
            [{"op": "rewrite", "file": n, "text": chr(10).join(same)}]]
    found["code"] = code.predict(rewritten, "code", sets)
    found["parses"] = code.parses(rewritten, "code", [rewrite, broken, []])
    found["edited lines"] = code.locate(rewritten, "code", rewrite)
    found["diff"], found["after"] = files[path]["diff"], after
    found["changed"] = {side: sorted({(w["path"], t[line]) for w in shown["windows"] for t in w["tokens"]
                                      if t["kind"] == kind})
                        for side, kind, line in (("after", "added", "head_line"), ("before", "removed", "base_line"))}
    links = found["code only"]["edge_lists"]
    found["places"] = {r: [code.locate(rewritten, "graph", [{"op": "drop_edge", "relation": r, "index": i}])
                           for i in range(len(pairs))] for r, pairs in links.items()}
    found["text"] = code.instance(rewritten, "text")
    found["title"] = code.predict(rewritten, "text", [[], [{"op": "replace", "field": "title", "start": 0, "end": 0,
                                                            "text": "Revert "}]])

    files = {f["path"]: f for f in code.instance(smaller, "code", detail="full")["files"]}
    alone = [{"op": "rewrite", "file": files[gone]["file"], "text": files[gone]["before"]}]
    found["smaller"] = code.predict(smaller, "code", [[], alone])
    code.close()
    if sys.platform == "linux":
        several = api.load(work, None, {"projects": ["kafka"], "workers": 2})
        found["in parallel"] = several.predict(rewritten, "code", sets)
        several.close()
    print("RESULT " + json.dumps(found))
'''


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    first, second = tmp_path_factory.mktemp("first"), tmp_path_factory.mktemp("second")
    history = made_up_history()
    names = write_project(first, history)
    # The same history, but one commit ends with a plainer file and a later one leaves its first file alone.
    assert all(history[c].plain and len(history[c].files) > 1 for c in (REWRITTEN, SMALLER))
    path, gone = (next(iter(history[c].files)) for c in (REWRITTEN, SMALLER))
    text, other = history[REWRITTEN].plain, list(history)
    other[REWRITTEN] = other[REWRITTEN]._replace(files={**other[REWRITTEN].files, path: text})
    other[SMALLER] = other[SMALLER]._replace(files={p: t for p, t in other[SMALLER].files.items() if p != gone})
    others = write_project(second, other)

    script = first / "ask.py"
    script.write_text(ASK, encoding="utf-8")
    with ThreadPoolExecutor(2) as pool:
        ours, theirs = pool.map(scored, (first, second))
        key = "apache/kafka@"
        asked = pool.submit(run, script, MODEL, first, key + names[REWRITTEN], path, text, key + names[SMALLER], gone)
        checked = pool.submit(run, MODEL / "check.py", "--work", first, "--projects", "kafka", "--limit", 60)
        asked, checked = asked.result(), checked.result()
    lines = [line for line in asked.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, asked.stdout[-1000:] + asked.stderr[-3000:]
    return {"ours": ours, "check": checked, "commit": history[REWRITTEN], "edited": [names[REWRITTEN], names[SMALLER]],
            "truth": [theirs[others[c]][0] for c in (REWRITTEN, SMALLER)], **json.loads(lines[0][7:])}


def raw(shifted, threshold):
    """The model's own score behind a shifted one (api.shifted, backwards)."""
    odds = shifted / (1 - shifted) * threshold / (1 - threshold)
    return odds / (1 + odds)


# ------------------------------------------------------------------------------------------ the tests
def test_an_unedited_commit_keeps_its_score_and_decision(project):
    keys, ours = project["keys"], project["ours"]
    assert [k.split("@")[1] for k in keys] == list(ours) and len(keys) > 300
    for key in keys:
        score, flagged = ours[key.split("@")[1]]
        saved, threshold = project["saved"][key]
        now = project["as it is"][key]
        assert abs(saved - score) < 1e-6 and (now >= 0.5) == flagged
        assert abs(raw(now, threshold) - score) < 1e-5
    assert len({flagged for _, flagged in ours.values()}) == 2
    checked = project["check"].stdout
    assert project["check"].returncode == 0, checked + project["check"].stderr[-2000:]
    assert "words differ in 0, kinds of change in 0, changed lines in 0, project context in 0" in checked


def test_an_edit_scores_as_if_the_commit_had_been_written_that_way(project):
    for commit, truth, scores in zip(project["edited"], project["truth"], (project["code"][::2], project["smaller"]),
                                     strict=True):
        before, edited = (raw(s, project["saved"]["apache/kafka@" + commit][1]) for s in scores[:2])
        assert abs(edited - truth) < 0.01, (before, edited, truth)
        assert before - edited > 0.1, ("the edit should matter for this test", before, edited)


def test_links_and_parts_can_be_left_out(project):
    full, scores = project["full"], project["links"]
    assert set(full["sizes"]) == {"commit,makes,change", "commit,mentions,word", "commit,touches,file",
                                  "commit,made_by,author"}
    assert sorted(full["ids"]["file"]) == sorted(project["commit"].files)
    assert full["sizes"]["commit,made_by,author"] == 1
    assert full["ids"]["change"][:2] == [pair[1] for pair in full["pairs"]["commit,makes,change"][:2]]
    assert len(full["ids"]["change"]) > full["sizes"]["commit,makes,change"]     # kinds that could be added
    assert all(math.isclose(a, b, abs_tol=1e-9) for a, b in zip(scores, project["one by one"], strict=True))
    assert sum(abs(s - scores[0]) > 1e-6 for s in scores[1:]) >= 7               # nearly everything has a say
    assert len(project["refused"]) == 5 and "no score" not in " ".join(project["refused"])


def test_the_code_view_offers_only_what_code_can_change(project):
    only = project["code only"]
    assert set(only["edges"]) == {"commit,makes,change", "commit,mentions,word"}
    title = project["commit"].message.lower()
    words = [pair[1].split(":", 1)[1] for pair in only["edge_lists"]["commit,mentions,word"]]
    assert words and not [w for w in words if w in title.split()]
    assert len(words) < project["full"]["sizes"]["commit,mentions,word"]


def test_edited_files_are_read_again(project):
    same, rewritten, swapped, swapped_whole = project["code"][1:]
    assert same == project["code"][0] and swapped == swapped_whole
    assert rewritten != same and project["parses"] == [True, False, None]
    edited = {n for place in project["edited lines"] for n in range(place["start_line"], place["end_line"] + 1)}
    assert edited and max(edited) <= len(project["after"].splitlines())
    if "in parallel" in project:
        assert project["in parallel"] == pytest.approx(project["code"], abs=1e-12)


def test_links_point_at_changed_lines(project):
    changed = {side: {tuple(place) for place in places} for side, places in project["changed"].items()}
    assert changed["after"] and changed["before"]
    for relation, places in project["places"].items():
        assert len(places) == len(project["code only"]["edge_lists"][relation])
        assert all(places), "every link that code makes stands somewhere"
        assert {place["file"] for found in places for place in found} <= set(project["commit"].files)
    for place in sum(project["places"]["commit,mentions,word"], []):
        lines = range(place["start_line"], place["end_line"] + 1)
        assert {(place["file"], line) for line in lines} <= changed[place["side"]]


def test_the_message_can_be_edited_too(project):
    assert project["text"]["title"] == project["commit"].message and project["text"]["tokens"]
    before, after = project["title"]
    assert before == project["code"][0] and after != before
