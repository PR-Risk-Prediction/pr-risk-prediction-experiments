"""Compare what we rebuilt with the authors' own code and results.

    python -m cfstudy exec models/jitgnn -- python check.py graphs --project kafka
    python -m cfstudy exec models/jitgnn -- python check.py stored
    python -m cfstudy exec models/jitgnn -- python check.py inputs --project kafka
    python -m cfstudy exec models/jitgnn -- python check.py scores --run ../../runs/models/jitgnn/seed42
    python -m cfstudy exec models/jitgnn -- python check.py adapter --run ../../runs/models/jitgnn/seed42
    python -m cfstudy exec models/jitgnn -- python check.py links --run ../../runs/models/jitgnn/seed42

graphs   AstDiff.java against GumTree's own command line and the authors' reading of its output
stored   the graphs that graphs.py wrote, against new ones: the first commits of every project and a few of every part.
         A few files have two equally good graphs, so a project only fails when more than 2% of its files differ
inputs   the tables of inputs.py against the authors' dense ones, and their model's answer to both
scores   a trained run against the authors' own scores, which their notebook shows for about 1,000 test commits
adapter  api.py against the run's predictions.csv, for unedited commits
links    soft_forward against real edits: a weight of 0 has to give the score of a dropped link
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fetch_upstream import GUMTREE, UPSTREAM
from graphs import PART, SETS, STUDY, AstDiff, Project, clone_folders, find_clones, java, read_sets

DATA = STUDY / "data" / "apachejit"


def every(found, n):
    """n of them, evenly spread."""
    return found[::max(1, len(found) // n)][:n]


def authors(module):
    """One of the authors' files as a module. Their miner needs PyDriller, which these checks do not use."""
    sys.modules.setdefault("pydriller", SimpleNamespace(GitRepository=None))
    sys.path.insert(0, str(UPSTREAM / "src"))
    return __import__(module)


# --------------------------------------------------------------------------- graphs
def shape(labels, parent, changed):
    """A graph without its node numbers: how often each node and each pair of linked nodes occurs."""
    name = [(label.strip(), bool(red)) for label, red in zip(labels, changed, strict=True)]
    return Counter(name), Counter((name[p], name[i]) for i, p in enumerate(parent) if p >= 0)


def their_graphs(theirs, before, after):
    """The same file their way, or None for a syntax error."""
    with tempfile.TemporaryDirectory() as folder:
        files = [Path(folder) / "A_b.java", Path(folder) / "A_a.java"]
        for path, text in zip(files, (before, after), strict=True):
            path.write_text(text, encoding="utf-8", newline="")
        command = [java(), "-Dfile.encoding=UTF-8", "-Dstdout.encoding=UTF-8", "-jar", str(GUMTREE), "dotdiff"]
        ran = subprocess.run([*command, *map(str, files)], capture_output=True)
    if ran.stderr:
        return None
    reader = theirs.GumTreeDiff.__new__(theirs.GumTreeDiff)
    reader.get_diff = lambda *_: ran.stdout.decode("utf-8")
    found = []
    for dot in reader.get_dotfiles(("A.java", "", "")):
        features, (sources, targets), colors = theirs.SubTreeExtractor(dot).extract_subtree()
        parent = [-1] * len(features)
        for s, t in zip(sources, targets, strict=True):
            parent[t] = s
        found.append(shape([f[0] for f in features], parent, [c == "red" for c in colors]))
    return found


def check_graphs(args):
    project = Project(find_clones(clone_folders(args.clones), args.project))
    commits = every(read_sets(args.data / "sets", SETS)[args.project], args.commits)
    pairs = [(path, project.text(old), project.text(new)) for files in project.changes(commits).values()
             for path, old, new in files]
    pairs = every(pairs, args.files)
    project.close()
    theirs, mine = authors("gumtree"), AstDiff(2)
    ours = mine.many([p[1:] for p in pairs])
    mine.close()
    with ThreadPoolExecutor(2) as pool:
        others = list(pool.map(lambda p: their_graphs(theirs, *p[1:]), pairs))
    same = 0
    for (path, *_), a, b in zip(pairs, ours, others, strict=True):
        ok = a is b is None or a and b and [shape(s.labels, s.parent, s.changed) for s in a] == b
        same += bool(ok)
        if not ok:
            print("DIFFERENT", path)
    print(f"{same} of {len(pairs)} files of {len(commits)} {args.project} commits give the same graphs")
    return same == len(pairs)


# --------------------------------------------------------------------------- stored
def stored_files(path):
    """{place of a commit: [(labels, marks for changed) of its files, both versions in a row]} of one part."""
    found = defaultdict(list)
    with np.load(path) as part:
        names, label, changed = np.array(json.loads(part["labels"].tobytes())), part["label"], part["changed"]
        ends = [0, *part["side_ends"].tolist()]
        for i, commit in enumerate(part["commit"].tolist()):
            rows = slice(ends[2 * i], ends[2 * i + 2])
            found[commit].append((names[label[rows]].tolist(), changed[rows].tolist()))
    return found


def check_stored(args):
    """Very large files and the later files of large commits are left out, to save time."""
    failed = []
    for project, commits in sorted(read_sets(args.data / "sets", SETS).items()):
        clones, pairs, stored = Project(find_clones(clone_folders(args.clones), project)), [], []
        for path in sorted((args.graphs / project).glob("[0-9][0-9][0-9][0-9].npz")):
            first = int(path.stem) * PART
            places = [*range(0 if first else 10), *range(20, min(PART, len(commits) - first), 40)]
            kept, changes = stored_files(path), clones.changes([commits[first + i] for i in places])
            for i in places:
                for (_, old, new), files in list(zip(changes[commits[first + i]], kept[i], strict=True))[:12]:
                    texts = clones.text(old), clones.text(new)
                    if max(map(len, texts)) < 150_000:
                        pairs.append(texts)
                        stored.append(files)
        clones.close()
        diff = AstDiff(8)
        rebuilt = diff.many(pairs)
        diff.close()
        other = sum(sides is not None and files != ([*sides[0].labels, *sides[1].labels],
                                                    [*sides[0].changed.tolist(), *sides[1].changed.tolist()])
                    for sides, files in zip(rebuilt, stored, strict=True))
        print(f"{project}: {other} of {len(pairs)} files differ from a new graph", flush=True)
        if other > len(pairs) / 50:
            failed.append(project)
    print("build these again: " + ", ".join(failed) if failed else "the stored graphs are fine")
    return not failed


# --------------------------------------------------------------------------- inputs
def check_inputs(args):
    import torch
    from inputs import NOTHING, Graphs
    from jitgnn import authors_model, commit_tensors
    from sklearn.feature_extraction.text import CountVectorizer
    graphs = Graphs().load(args.graphs / args.project)
    parts = [json.loads(np.load(p)["labels"].tobytes()) for p in
             sorted((args.graphs / args.project).glob("[0-9][0-9][0-9][0-9].npz"))]
    names = every([c for c in graphs.where if graphs.commit(c)], args.commits)

    def text_of(name, graph):
        labels = [*parts[graphs.where[name][0]], NOTHING]
        return [labels[i] for i in graph.label]

    words = graphs.learn_words(names, 3000)
    corpus = [t for c in names for g in graphs.commit(c)[:2] for t in text_of(c, g)]
    learned = CountVectorizer(lowercase=False, max_features=3000, binary=True).fit(corpus).vocabulary_
    graphs.use(words)
    theirs = authors("datasets").ASTDataset.__new__(authors("datasets").ASTDataset)
    theirs.special_token = False
    theirs.vectorizer_model = CountVectorizer(lowercase=False, binary=True, vocabulary=words)
    model, dropout = authors_model(len(words))
    dropout.on, worst = False, Counter()
    for name in names:
        before, after, table = graphs.commit(name)
        ours = commit_tensors(before, after, table, np.arange(12.0), len(words))
        dense = []
        for graph in (before, after):
            tokens = text_of(name, graph)
            nothing = [t == NOTHING and not red for t, red in zip(tokens, graph.changed, strict=True)]
            colors = ["red" if red else "blue" for red, none in zip(graph.changed, nothing, strict=True) if not none]
            child = [i for i, p in enumerate(graph.parent) if p >= 0]
            spelled = ["N o n e" if none else t for t, none in zip(tokens, nothing, strict=True)]
            dense += [theirs.get_embedding(spelled, colors),
                      theirs.get_adjacency_matrix(len(tokens), [int(graph.parent[i]) for i in child], child)]
        for what, a, b in zip(("words", "links") * 2, ours, dense, strict=False):
            worst[what] = max(worst[what], float((a.to_dense() - b.to_dense()).abs().max()))
        with torch.no_grad():
            a, b = (float(model(*x, ours[4])[0]) for x in (ours[:4], dense))
        worst["answer"] = max(worst["answer"], abs(a - b) / max(1, abs(b)))
    print(f"{len(names)} commits of {args.project}. The {len(words):,} most frequent words: "
          f"{len(set(words) & set(learned)):,} the same")
    print("largest difference: " + ", ".join(f"{k} {worst[k]:.1e}" for k in ("words", "links", "answer")))
    return worst["words"] < 1e-6 and worst["links"] < 1e-6 and worst["answer"] < 1e-4


# --------------------------------------------------------------------------- scores and adapter
def read_predictions(run):
    with open(run / "predictions.csv", encoding="utf-8", newline="") as f:
        return {r["commit"]: r for r in csv.DictReader(f) if r["set"] == "test"}


def check_scores(args):
    """Their notebook prints tables that start with: row number, commit, actual, jitgnn_prob."""
    from sklearn.metrics import roc_auc_score
    notebook = json.loads((UPSTREAM / "notebooks" / "results.ipynb").read_text(encoding="utf-8"))
    shown = "\n".join("".join(o.get("data", {}).get("text/plain", o.get("text", ""))) for cell in notebook["cells"]
                      for o in cell.get("outputs", []))
    theirs = {c: float(p) for c, p in re.findall(r"\b([0-9a-f]{40})\s+[01]\s+([01]\.\d+)", shown)}
    ours = read_predictions(args.run)
    both = sorted(set(theirs) & set(ours))
    labels = [int(ours[c]["label"]) for c in both]
    a, b = ([float(ours[c]["score"]) for c in both], [theirs[c] for c in both])
    ranks = [np.argsort(np.argsort(x)) for x in (a, b)]
    print(f"{len(both):,} test commits with a score of theirs. AUC on them: ours {roc_auc_score(labels, a):.3f}, "
          f"theirs {roc_auc_score(labels, b):.3f}")
    print(f"rank correlation of the scores: {np.corrcoef(*ranks)[0, 1]:.3f}, same decision for "
          f"{np.mean((np.array(a) >= 0.5) == (np.array(b) >= 0.5)):.1%}")
    return True


def open_adapter(args, **options):
    import api
    adapter = api.load(args.run, args.data / "instances.jsonl", {"clones": args.clones, "threads": 2, **options})
    ours = read_predictions(args.run)
    return adapter, ours, every([k for k in adapter.keys() if k.startswith(f"apache/{args.project}@")
                                 and k.split("@")[1] in ours], args.commits)


def check_adapter(args):
    adapter, ours, keys = open_adapter(args)
    worst = 0.0
    for key in keys:
        for view in ("code", "graph"):
            worst = max(worst, abs(adapter.predict(key, view, [[]])[0] - float(ours[key.split("@")[1]]["score"])))
    adapter.close()
    print(f"{len(keys)} unedited commits of {args.project}: largest difference to predictions.csv {worst:.1e}")
    return bool(keys) and worst < 1e-4


def check_links(args):
    """Random sets of links dropped for real and by weight, and the gradient against a small step."""
    import torch
    adapter, _, keys = open_adapter(args, edit="all")
    rng, worst, slopes = np.random.default_rng(0), 0.0, []
    for key in keys:
        data = adapter.graph_data(key)
        sizes = {r: data[r].edge_index.shape[1] for r in data.edge_types}
        for share in (0, 0.1, 0.5, 1):
            gone = {r: rng.random(n) < share for r, n in sizes.items()}
            edits = [{"op": "drop_edge", "relation": list(r), "index": int(i)} for r, drop in gone.items()
                     for i in np.flatnonzero(drop)]
            weights = {r: torch.from_numpy((~drop).astype(np.float32)) for r, drop in gone.items()}
            worst = max(worst, abs(adapter.predict(key, "graph", [edits])[0]
                                   - float(adapter.soft_forward(data, weights)[0])))
        weights = {r: torch.full((n,), 0.5, requires_grad=True) for r, n in sizes.items()}
        slope = torch.autograd.grad(adapter.soft_forward(data, weights)[0], list(weights.values()))
        step = [0.01 * g / (torch.cat(slope).norm() + 1e-12) for g in slope]
        moved = [float(adapter.soft_forward(data, {r: w.detach() + sign * s for (r, w), s in
                                                   zip(weights.items(), step, strict=True)})[0]) for sign in (1, -1)]
        slopes.append((float(torch.cat(slope).norm()), (moved[0] - moved[1]) / 0.02))
    adapter.close()
    a, b = map(np.array, zip(*slopes, strict=True))
    print(f"{len(keys)} commits of {args.project}, 4 sets of dropped links each: largest difference {worst:.1e}")
    print(f"gradients: {(a > 0).mean():.0%} of the commits have one, largest difference to a small step "
          f"{np.abs(a - b).max():.1e} (the largest gradient is {a.max():.1e})")
    return bool(keys) and worst < 1e-5


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["graphs", "stored", "inputs", "scores", "adapter", "links"])
    parser.add_argument("--project", default="kafka")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--clones", type=Path, nargs="+")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--graphs", type=Path, default=STUDY / "data" / "jitgnn")
    parser.add_argument("--commits", type=int, default=30)
    parser.add_argument("--files", type=int, default=50, help="for graphs. The authors' way takes a second per file")
    args = parser.parse_args(argv)
    if args.what in ("scores", "adapter", "links") and not args.run:
        parser.error("give the run folder with --run")
    return 0 if globals()[f"check_{args.what}"](args) else 1


if __name__ == "__main__":
    sys.exit(main())
