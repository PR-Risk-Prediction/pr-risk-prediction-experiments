"""Check the adapter against a trained run before any method uses it.

    python -m cfstudy exec models/pr-hetero-gnn -- python check.py --run <run folder> --limit 50

The adapter is loaded in this process, the way an in-process method loads it. Every check prints PASS
or FAIL, and the script fails if any does.

1. Reproduction: rescores the run's first test PRs and compares them with its predictions.csv.
2. Graph view: on the first of those PRs, drops one edge of each relation and adds one edge, and prints
   each score and where the edges land.
3. Mask hook (in-process methods): a mask of ones on every relation gives the unedited score, and a mask of
   zeros on one relation and its reverse gives the score of dropping all its edges.
   Soft forward (mask methods such as CF2):
   a. edge weights of 1 give the unedited score
   b. random 0/1 edge weights, an edge and its reverse alike, give the score of dropping the 0 edges. PyG's
      own mask, which still divides by every edge, is shown beside it for comparison
   c. gradients reach the edge weights
   d. feature weights of 1 give the unedited score, and a 0 on one input of one node gives the score of
      the mask_feature edit, alone and together with dropped edges
4. Code view, for runs with text embeddings:
   a. every file of the checked PRs, re-embedded from the clone, gives back its stored embedding
   b. every editable token is the text at its line and columns of the head file
   c. replacing a token by itself leaves the score as it was
   d. editing a context line makes the file's new diff remove that line and add the edited one
5. Text view, for the same runs:
   a. every checked PR's title and description, read from MongoDB, embed to its stored PR text embedding
   b. every editable token is the text at its characters of its field
   c. replacing a token by itself leaves the score as it was, and a real edit is scored
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY))

from cfstudy.protocol import LocalModel  # noqa: E402

FAILED = []


def verdict(name: str, passed: bool, detail: str) -> None:
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")
    if not passed:
        FAILED.append(name)


def stored_test_scores(run: Path, default_repo: str) -> dict[str, float]:
    """The run's stored test probabilities, by instance key (the repo column names it when there is one)."""
    with open(run / "predictions.csv", newline="", encoding="utf-8") as f:
        return {f"{r.get('repo') or default_repo}#{int(r['pr_number'])}": float(r["prob_buggy"])
                for r in csv.DictReader(f) if r["split"] == "test"}


def check_graph_view(model, key, tolerance):
    shown = model.instance(key, "graph")
    base = model.predict(key, "graph", [[]])[0]
    relations = [r for r, n in shown["edges"].items() if n > 0]
    edits = [[{"op": "drop_edge", "relation": r.split(","), "index": 0}] for r in relations]
    scores = model.predict(key, "graph", edits)
    print(f"\n{key}: {shown['nodes']}, score {base:.6f}. Dropping edge 0 of each relation:")
    for relation, edit, score in zip(relations, edits, scores, strict=True):
        where = model.locate(key, "graph", edit)
        print(f"  {relation:<32} {score:.6f} ({score - base:+.6f})  {where[:2]}")
    full = model.instance(key, "graph", detail="full")
    added = None
    for relation in ("file,modified_by,commit", "author,authored,commit", "file,relates_to,file"):
        src, rel, dst = relation.split(",")
        present = {tuple(e) for e in full["edge_lists"].get(relation, [])}
        pairs = [(i, j) for i in range(shown["nodes"].get(src, 0)) for j in range(shown["nodes"].get(dst, 0))
                 if (i, j) not in present and (src != dst or i != j)]
        if pairs:
            added = {"op": "add_edge", "relation": [src, rel, dst], "endpoints": list(pairs[0])}
            break
    if added:
        score = model.predict(key, "graph", [[added]])[0]
        dropped_back = model.predict(key, "graph", [[]])[0]
        u, v = added["endpoints"]
        print(f"  add_edge {added['relation']} {u}->{v}: {score:.6f} ({score - base:+.6f})")
        verdict("graph view unchanged after an addition", abs(dropped_back - base) <= tolerance,
                f"unedited score again {dropped_back:.6f}")


def check_mask_hook(model, key, tolerance):
    handler = model.handler
    import torch
    from torch_geometric.explain.algorithm.utils import clear_masks, set_hetero_masks
    data = handler.graph_data(key)
    base = model.predict(key, "graph", [[]])[0]
    relations = [r for r in data.edge_types if data[r].edge_index.size(1) > 0]
    big = 50.0                                       # sigmoid(50) is 1 in float32
    ones = {r: torch.full((data[r].edge_index.size(1),), big) for r in relations}
    set_hetero_masks(handler.torch_model, ones, data.edge_index_dict)
    with torch.no_grad():
        masked = float(handler.forward(data)[0])
    clear_masks(handler.torch_model)
    verdict("mask hook: a mask of ones", abs(masked - base) <= tolerance, f"{masked:.6f} against {base:.6f}")

    target = max(relations, key=lambda r: data[r].edge_index.size(1))
    src, rel, dst = target
    reverse = (dst, rel[4:], src) if rel.startswith("rev_") else (dst, "rev_" + rel, src)
    zeros = dict(ones)
    for relation in (target, reverse):
        if relation in zeros:
            zeros[relation] = torch.full((data[relation].edge_index.size(1),), -big)
    set_hetero_masks(handler.torch_model, zeros, data.edge_index_dict)
    with torch.no_grad():
        masked = float(handler.forward(data)[0])
    clear_masks(handler.torch_model)
    n = data[target].edge_index.size(1)
    dropped = model.predict(key, "graph", [[{"op": "drop_edge", "relation": list(target), "index": i}
                                            for i in range(n)]])[0]
    verdict(f"mask hook: zeros on {','.join(target)} and its reverse", abs(masked - dropped) <= tolerance,
            f"{masked:.6f} against dropping its {n} edges {dropped:.6f}")


def check_soft_forward(model, keys, tolerance, trials=5, share=0.3, seed=0):
    handler = model.handler
    import random

    import torch
    from torch_geometric.explain.algorithm.utils import clear_masks, set_hetero_masks
    rng = random.Random(seed)
    families = model.info()["relations"]
    worst_ones = worst = worst_plain = 0.0
    compared = differs = 0
    for key in keys:
        data = handler.graph_data(key)
        base = model.predict(key, "graph", [[]])[0]
        stores = [tuple(f[side]) for f in families for side in ("relation", "reverse")
                  if side in f and tuple(f[side]) in data.edge_types]
        mains = [tuple(f["relation"]) for f in families if tuple(f["relation"]) in data.edge_types]
        ones = {r: torch.ones(data[r].edge_index.size(1)) for r in stores}
        with torch.no_grad():
            worst_ones = max(worst_ones, abs(float(handler.soft_forward(data, ones)[0]) - base))
        for _ in range(trials):
            edits = [{"op": "drop_edge", "relation": list(r), "index": i}
                     for r in mains for i in range(data[r].edge_index.size(1)) if rng.random() < share]
            if not edits:
                continue
            weights = {r: torch.ones(data[r].edge_index.size(1)) for r in stores}
            for relation, positions in handler._drop_sets(data, edits).items():
                weights[relation][sorted(positions)] = 0.0
            device = handler.run.device
            with torch.no_grad():
                soft = float(handler.soft_forward(data, weights)[0])
                set_hetero_masks(handler.torch_model, {r: w.to(device) for r, w in weights.items()},
                                 {r: e.to(device) for r, e in data.edge_index_dict.items()}, apply_sigmoid=False)
                plain = float(handler.forward(data)[0])
                clear_masks(handler.torch_model)
            hard = model.predict(key, "graph", [edits])[0]
            worst, worst_plain = max(worst, abs(soft - hard)), max(worst_plain, abs(plain - hard))
            compared += 1
            differs += abs(plain - hard) > tolerance
    verdict("soft forward: edge weights of 1", worst_ones <= tolerance,
            f"{len(keys)} PRs, largest difference from the unedited score {worst_ones:.2e}")
    verdict("soft forward: 0/1 edge weights equal dropping the 0 edges", compared > 0 and worst <= tolerance,
            f"{compared} random edge sets on {len(keys)} PRs, largest difference {worst:.2e}. PyG's own mask "
            f"differs on {differs} of them, by up to {worst_plain:.2e}")

    key = max(keys, key=lambda k: sum(model.instance(k, "graph")["nodes"].values()))
    data = handler.graph_data(key)
    weights = {r: torch.full((data[r].edge_index.size(1),), 0.7, requires_grad=True)
               for f in families for side in ("relation", "reverse")
               if side in f and (r := tuple(f[side])) in data.edge_types and data[r].edge_index.size(1) > 0}
    handler.soft_forward(data, weights)[0].backward()
    moved = [",".join(r) for r, w in weights.items() if w.grad is not None and bool((w.grad != 0).any())]
    verdict("soft forward: gradients reach the edge weights", ("commit", "belongs_to", "pr") in weights
            and "commit,belongs_to,pr" in moved, f"{key}: non-zero gradients on {moved}")

    units = handler.feature_units(data)
    base = model.predict(key, "graph", [[]])[0]
    ones = {t: torch.ones(int(data[t].num_nodes), len(u)) for t, u in units.items()}
    with torch.no_grad():
        same = float(handler.soft_forward(data, None, ones)[0])
    verdict("soft forward: feature weights of 1", abs(same - base) <= tolerance, f"{same:.6f} against {base:.6f}")
    picks = [(t, u["unit"]) for t, u in ((t, u) for t in ("author", "pr", "file", "commit") for u in units.get(t, []))
             if u["unit"] in ("prior_bug_rate", "text_embedding", "code_embedding", "message_embedding",
                              "total_churn")]
    first_edge = {"op": "drop_edge", "relation": ["commit", "belongs_to", "pr"], "index": 0}
    worst_feature, scores = 0.0, []
    for node_type, unit in picks:
        position = [u["unit"] for u in units[node_type]].index(unit)
        edit = {"op": "mask_feature", "node_type": node_type, "node": 0, "unit": unit}
        for edits, edge_zero in (([edit], False), ([edit, first_edge], True)):
            fw = {t: w.clone() for t, w in ones.items()}
            fw[node_type][0, position] = 0.0
            ew = None
            if edge_zero:
                ew = {r: torch.ones(data[r].edge_index.size(1)) for r in data.edge_types
                      if ",".join(r) in ("commit,belongs_to,pr", "pr,rev_belongs_to,commit")}
                for relation, positions in handler._drop_sets(data, [first_edge]).items():
                    ew[relation][sorted(positions)] = 0.0
            with torch.no_grad():
                soft = float(handler.soft_forward(data, ew, fw)[0])
            hard = model.predict(key, "graph", [edits])[0]
            worst_feature = max(worst_feature, abs(soft - hard))
            scores.append(f"{node_type}.{unit}{' + an edge' if edge_zero else ''} {hard:.4f}")
    verdict("soft forward: a 0 feature weight equals mask_feature", bool(picks) and worst_feature <= tolerance,
            f"{key}, largest difference {worst_feature:.2e}: {', '.join(scores)} (unedited {base:.4f})")


def check_code_view(model, keys, tolerance):
    handler = model.handler
    import numpy as np
    seniors = handler._seniors()
    worst, files, empty = 0.0, 0, 0
    for key in keys:
        graph, _ = handler._prepared(key)
        store = graph["file"]
        for index, text in enumerate(store["patch"]):
            stored = np.asarray(store["x"][index][handler.file_numeric:], dtype=np.float64)
            if store["status"][index] != "removed":
                try:
                    handler._sides(key, graph, index)            # rebuilds the diff from the clone, checks it
                except ValueError as exc:
                    if "binary" not in str(exc):
                        raise
            fresh = seniors["encoders"].get_code_embedding(text) if text else np.zeros_like(stored)
            worst = max(worst, float(np.abs(np.asarray(fresh, dtype=np.float64) - stored).max()))
            files += 1
            empty += not text
    verdict("code view: re-embedding every file", worst <= tolerance,
            f"{files} files of {len(keys)} PRs ({empty} without text), largest difference {worst:.2e}")

    key = next((k for k in keys if any(t["editable"] for f in model.instance(k, "code")["files"]
                                       for t in f["tokens"])), None)
    if key is None:
        verdict("code view: an editable token", False, "none of the checked PRs has one")
        return
    shown = model.instance(key, "code")
    graph, _ = handler._prepared(key)
    mismatched, editable = 0, 0
    for f in shown["files"]:
        if not f["tokens"] or f["status"] == "removed":
            continue
        head = handler._sides(key, graph, f["file"])[1].splitlines()
        for t in f["tokens"]:
            if t["editable"]:
                editable += 1
                mismatched += head[t["head_line"] - 1][t["start"]:t["end"]] != t["text"]
    verdict("code view: tokens sit on their head lines", mismatched == 0,
            f"{editable} editable tokens in {key}, {mismatched} misplaced")

    base = model.predict(key, "code", [[]])[0]
    tokens = [(f["file"], t) for f in shown["files"] for t in f["tokens"] if t["editable"]]
    file_index, token = tokens[0]
    same = {"op": "replace", "file": file_index, "line": token["head_line"], "start": token["start"],
            "end": token["end"], "text": token["text"]}
    score = model.predict(key, "code", [[same]])[0]
    verdict("code view: replacing a token by itself", abs(score - base) <= tolerance,
            f"{score:.6f} against {base:.6f}")
    print(f"  edit lands at {model.locate(key, 'code', [same])}")

    context = next(((i, t) for i, t in tokens if t["kind"] == "context"), None)
    added = next(((i, t) for i, t in tokens if t["kind"] == "added"), None)
    for label, choice in (("context", context), ("added", added)):
        if choice is None:
            print(f"  no {label} token to edit in {key}")
            continue
        i, t = choice
        edit = {"op": "replace", "file": i, "line": t["head_line"], "start": t["start"], "end": t["end"],
                "text": "zz"}
        score = model.predict(key, "code", [[edit]])[0]
        print(f"  {label} line {t['head_line']}: {t['text']!r} -> 'zz' scores {score:.6f} ({score - base:+.6f})")
        if label == "context":
            from codeview import apply_edits, window_lines
            b, h = handler._sides(key, graph, i)
            diff = seniors["diff"].file_diff(b, apply_edits(h, [edit]))
            lines = window_lines(seniors["diff"].embeddable(diff), seniors["clean"])
            edited_line = apply_edits(h, [edit]).splitlines()[t["head_line"] - 1].rstrip()
            original = h.splitlines()[t["head_line"] - 1].rstrip()
            kinds = {(line.kind, line.text) for line in lines}
            verdict("code view: an edited context line is removed and added",
                    ("removed", original) in kinds and ("added", edited_line) in kinds,
                    f"line {t['head_line']} of file {i}")


def check_text_view(model, keys, tolerance):
    handler = model.handler
    import numpy as np
    encoders = handler._seniors()["encoders"]
    worst = 0.0
    for key in keys:
        graph, _ = handler._prepared(key)
        handler._text_sources(key, graph)                    # reads MongoDB and refuses another PR's text
        doc_title, doc_description = handler._texts[key]
        fresh = np.asarray(encoders.get_pr_text_embedding(doc_title, doc_description), dtype=np.float64)
        stored = np.asarray(graph["pr"]["x"][0][handler.pr_numeric:], dtype=np.float64)
        worst = max(worst, float(np.abs(fresh - stored).max()))
    verdict("text view: re-embedding every PR's text", worst <= tolerance,
            f"{len(keys)} PRs, largest difference {worst:.2e}")

    key = keys[0]
    shown = model.instance(key, "text")
    fields = {"title": shown["title"], "description": shown["description"]}
    editable = [t for t in shown["tokens"] if t["editable"]]
    misplaced = sum(fields[t["field"]][t["start"]:t["end"]] != t["text"] for t in editable)
    verdict("text view: tokens sit in their fields", misplaced == 0 and bool(editable),
            f"{len(editable)} editable tokens in {key}, {misplaced} misplaced")
    base = model.predict(key, "text", [[]])[0]
    token = editable[0]
    same = {"op": "replace", "field": token["field"], "start": token["start"], "end": token["end"],
            "text": token["text"]}
    score = model.predict(key, "text", [[same]])[0]
    verdict("text view: replacing a token by itself", abs(score - base) <= tolerance, f"{score:.6f} against {base:.6f}")
    words = [t for t in editable if t["text"].isalpha()][:3]
    edits = [[{"op": "replace", "field": t["field"], "start": t["start"], "end": t["end"], "text": "zz"}]
             for t in words]
    for t, score in zip(words, model.predict(key, "text", edits), strict=True):
        print(f"  {t['field']} {t['text']!r} -> 'zz' scores {score:.6f} ({score - base:+.6f})")
    print(f"  title: {shown['title'][:100]!r}, cut: {shown['cut']}, located: {model.locate(key, 'text', [same])}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, type=Path, help="a trained run folder (run.json, best_model.pt)")
    parser.add_argument("--instances", default=str(STUDY / "data" / "prism-kafka" / "instances.jsonl"))
    parser.add_argument("--graph-dir", default=None)
    parser.add_argument("--repos-dir", default=None)
    parser.add_argument("--db-name", default=None,
                        help='the MongoDB of the PRs\' ML_Features, for the text view, e.g. "prrisk_{name}"')
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()

    options = {"device": args.device, **({"graph_dir": args.graph_dir} if args.graph_dir else {}),
               **({"repos_dir": args.repos_dir} if args.repos_dir else {}),
               **({"db_name": args.db_name} if args.db_name else {})}
    model = LocalModel(str(HERE / "api.py"), str(args.run), args.instances, options)
    info = model.info()
    print(f"run {info['run']}, threshold {info['threshold']:.4f}, views {info['views']}, graphs {info['graph_dir']}")
    available = set(model.keys())
    stored = stored_test_scores(args.run, default_repo="apache/kafka")
    keys = [k for k in stored if k in available][: args.limit]
    if not keys:
        print("none of the run's test PRs has a graph in the graph folder")
        return 1

    worst = max(abs(model.predict(k, "graph", [[]])[0] - stored[k]) for k in keys)
    verdict("reproduction", worst <= args.tolerance,
            f"{len(keys)} test PRs rescored, largest difference from predictions.csv {worst:.2e}")
    # The graph checks need room to add an edge: the PR with the most nodes among the first 20.
    roomy = max(keys[:20], key=lambda k: sum(model.instance(k, "graph")["nodes"].values()))
    check_graph_view(model, roomy, args.tolerance)
    check_mask_hook(model, roomy, args.tolerance)
    check_soft_forward(model, keys[:20], args.tolerance)
    if "code" in info["views"]:
        check_code_view(model, keys, args.tolerance)
    if "text" in info["views"]:
        check_text_view(model, keys, args.tolerance)
    print(f"\n{'all checks passed' if not FAILED else 'failed: ' + ', '.join(FAILED)}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
