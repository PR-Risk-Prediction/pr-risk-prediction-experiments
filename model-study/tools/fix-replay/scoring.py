"""
The score of every edited PR, from every trained model of a cell.

Worker processes rebuild the graphs (rebuild.py), then this process embeds the new diffs together and scores all the
graphs with each model. Each PR is also rebuilt without an edit. That rebuild must give the PR's stored graph, its
stored embeddings and the scores the run wrote when it was trained. A PR where it does not is left out, with the reason.

A model's output is a sum, so a change of score splits exactly into parts (the score before the softmax):

    size       numbers that count changed lines, files or statements
    code       numbers that count what the changed methods contain: ifs, loops, calls, parameters
    other      the other numbers: flags and test counts
    gnn        the message passing, which reads the code's text along the graph
    text       the added layer that reads the code's text of the whole PR, in a model that has one: PR_Risk_Main's
               --comparison_stage after_labels

This step needs a GPU, the graphs and the trained models. It needs no clone.
"""

from __future__ import annotations

import csv
import json
import multiprocessing
import os
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cases as making
import numpy as np
import rebuild

SAME = "same"
SIZE, CODE, OTHER, GNN, TEXT = "size", "code", "other", "gnn", "text"
PARTS = (SIZE, CODE, OTHER, GNN, TEXT)
SIZE_COLUMNS = {
    "pr": {"total_churn", "test_churn", "src_churn", "src_files_count"},
    "commit": {"additions", "deletions", "total", "files", "files_added", "files_deleted", "files_modified",
               "files_renamed"},
    "file": {"additions", "deletions"},
    "method": {"n_inserted", "n_deleted", "n_updated", "n_moved", "n_unchanged"},
}
FLAGS = {"parse_ok", "is_file_scope", "is_test", "is_config", "is_source"}
EMBEDDING_TOLERANCE = 1e-3      # largest difference in one embedding number between a rebuild and the stored graph
SCORE_TOLERANCE = 1e-3          # and in the score
BATCH = 64
FIELDS = ["key", "fix", "kind", "n", "seed", "threshold", "score", *PARTS, "constant"]


def part_of(node_type: str, column: str) -> str:
    """Which part of the score a number belongs to."""
    if column in SIZE_COLUMNS.get(node_type, ()):
        return SIZE
    if node_type == "method" and column not in FLAGS and not column.startswith("change_"):
        return CODE
    return OTHER


def path_columns(model, names: Dict[str, Sequence[str]]) -> List[Tuple[str, str, str]]:
    """(node type, column, how it is pooled) of every input of a model's direct path, in its order."""
    found = []
    for node_type in model.readout_types:
        width = (model.number_path or {}).get(node_type)
        if width is None:
            continue
        columns = list(names[node_type])[:width]
        for pooled in ("",) if node_type == "pr" else ("mean", "max"):
            found += [(node_type, column, pooled) for column in columns]
    return found


# --------------------------------------------------------------------------- the graphs, in worker processes
_worker: Optional["Worker"] = None


class Worker:
    def __init__(self, export: str, pr_risk_main: str):
        from mskit.corpus import Export
        self.export = Export(export)
        self.rebuilder = rebuild.Rebuilder(pr_risk_main)

    def pr(self, graph_path: str, record: dict, group: List[dict]) -> List[dict]:
        """One PR's cases with their graphs, or why there is none."""
        from mskit.embed import DIM
        from mskit.graphs import load_graph
        graph = load_graph(graph_path)
        if (graph["build"].get("extras") or {}).get("node_types"):
            raise RuntimeError("these graphs hold line nodes, which need Joern: only method graphs can be edited")
        rows = {row["path"]: row for row in record["change"]["files"]}
        base, made = {}, []
        for case in group:
            out = {name: case[name] for name in ("key", "fix", "kind", "n")}
            made.append(out)
            versions = {}
            for item in case["files"]:
                path = item["path"]
                if path not in base:
                    row = rows[path]
                    base[path] = self.export.blob(row["base_blob"]) if row["status"] != "added" else b""
                versions[path] = (item["text"].encode("utf-8", "surrogateescape"), item["additions"], item["deletions"])
            try:
                edited = self.rebuilder.edited(graph, record, base, versions)
            except rebuild.NotRebuilt as reason:
                out["problem"] = str(reason)
                continue
            out.update(graph=edited.graph, texts=edited.texts, problem="")
            if case["kind"] == SAME:
                wrong = rebuild.differences(graph, edited.graph, DIM)
                out["problem"] = "; ".join(wrong)
        return made


def _start(export: str, pr_risk_main: str) -> None:
    global _worker
    _worker = Worker(export, pr_risk_main)


def _one(task: tuple) -> List[dict]:
    return _worker.pr(*task)


def rebuilt_prs(export_folder: str, pr_risk_main: str, groups: Dict[str, List[dict]], files: Dict[str, str],
                workers: int):
    """PR by PR, its cases with their graphs. `files` names each PR's stored graph. The texts are not embedded yet."""
    from mskit.corpus import Export
    with Export(export_folder) as export:
        records = {record["key"]: {name: record[name] for name in ("key", "pr", "commits", "change")}
                   for record in export.records(groups)}
    tasks = [(files[key], records[key], group) for key, group in groups.items()]
    started = time.time()
    with multiprocessing.get_context("spawn").Pool(workers, _start, (export_folder, pr_risk_main)) as pool:
        for done, made in enumerate(pool.imap(_one, tasks), 1):
            yield made
            if done % 25 == 0 or done == len(tasks):
                print(f"rebuilt {done} of {len(tasks)} PRs, {time.time() - started:.0f} s", flush=True)


def rebuilt(spec: dict, folder: str, workers: int) -> List[dict]:
    """Every case with its graph, in the order of cases.jsonl.xz. The texts are still to be embedded."""
    groups = dict(making.read(folder))
    with open(os.path.join(spec["graphs"], "index.csv"), encoding="utf-8", newline="") as f:
        files = {row["key"]: row["file"] for row in csv.DictReader(f)}
    missing = [key for key in groups if not files.get(key)]
    if missing:
        raise SystemExit(f"{len(missing)} PRs have no graph in {spec['graphs']}, for example {missing[0]}")
    return [item for made in rebuilt_prs(spec["export"], spec["pr_risk_main"], groups, files, workers) for item in made]


# --------------------------------------------------------------------------- the embeddings
def embed(items: Sequence[dict], bert=None) -> Tuple[int, str]:
    """Put the new diffs' embeddings into the graphs. Equal texts are embedded once."""
    from mskit.embed import DIM, CodeBert
    bert = bert or CodeBert()
    wanted: Dict[Tuple[int, str], int] = {}
    for item in items:
        texts = item["graph"]["build"]["text_embeddings"]
        item["windows"] = {"file": int(texts["code_max_length"]), "method": int(texts["method_max_length"])}
        for node_type, _, text in item["texts"]:
            wanted.setdefault((item["windows"][node_type], text), len(wanted))
    vectors = np.zeros((len(wanted), DIM), dtype=np.float32)
    for window in sorted({window for window, _ in wanted}):
        at = [i for (w, _), i in wanted.items() if w == window]
        vectors[at] = bert.embed(bert.tokens([text for (w, text) in wanted if w == window], window))
    for item in items:
        for node_type, row, text in item["texts"]:
            item["graph"][node_type]["x"][row, -DIM:] = vectors[wanted[(item["windows"][node_type], text)]]
    return len(wanted), str(bert.device)


def embedding_difference(item: dict, graph_path: str) -> float:
    """The largest difference between the embeddings of an unedited rebuild and the stored graph's."""
    from mskit.embed import DIM
    from mskit.graphs import load_graph
    stored = load_graph(graph_path)
    return max((float(np.abs(stored[name]["x"][:, -DIM:] - item["graph"][name]["x"][:, -DIM:]).max())
                for name in ("file", "method") if stored[name]["num_nodes"]), default=0.0)


# --------------------------------------------------------------------------- the scores
def outputs(run, graphs: List, columns: Sequence[Tuple[str, str, str]]) -> Dict[str, np.ndarray]:
    """
    What a model gives for prepared graphs: its GNN part, its text layer's part, the direct path's inputs, and that
    path's weights and constant. Each is "risky minus not risky" before the softmax, so
    score = 1 / (1 + exp(-(gnn + text + inputs @ weights + constant))).
    """
    import torch
    from torch_geometric.loader import DataLoader
    model, seen, total, inputs, text = run.model, [], [], [], []
    hook = model.classifier.register_forward_hook(lambda module, given, out: seen.append(out.detach().clone()))
    try:
        with torch.no_grad():
            for batch in DataLoader(graphs, batch_size=BATCH, shuffle=False):
                batch = batch.to(run.device)
                total.append(model(batch))
                if columns:
                    inputs.append(model.number_row(batch, batch.num_graphs))
                if getattr(model, "text_layer", None) is not None:
                    text.append(model.text_layer(model.text_row(batch, batch.num_graphs))[:, 0])
    finally:
        hook.remove()

    def margin(parts):
        both = torch.cat(parts).double().cpu().numpy()
        return both[:, 1] - both[:, 0]
    weights, constant = np.zeros(len(columns)), 0.0
    if columns:
        layer = model.number_layer
        weights = (layer.weight[1] - layer.weight[0]).detach().double().cpu().numpy()
        constant = float((layer.bias[1] - layer.bias[0]).item())
    return {"gnn": margin(seen), "total": margin(total), "weights": weights, "constant": constant,
            "text": torch.cat(text).double().cpu().numpy() if text else np.zeros(len(graphs)),
            "inputs": torch.cat(inputs).double().cpu().numpy() if columns else np.zeros((len(graphs), 0))}


def alike(runs: Sequence) -> bool:
    """Whether the runs prepare a graph the same way, so that it is prepared once."""
    first = runs[0]
    return all(run.stats == first.stats and run.dropped == first.dropped and
               run.removed_columns == first.removed_columns and run.vocabulary is None for run in runs)


def stored_scores(folder: Path) -> Dict[str, float]:
    """A run's own scores by PR, from the run folder's predictions.csv."""
    with open(folder / "predictions.csv", encoding="utf-8", newline="") as f:
        return {row["key"]: float(row["score"]) for row in csv.DictReader(f)}


def run(spec: dict, folder: str, workers: int) -> dict:
    """Write scores.csv, contributions.npz and scores.json into the work folder."""
    started = time.time()
    items = rebuilt(spec, os.path.join(folder, "cases"), workers)
    rebuild.use_pr_risk_main(spec["pr_risk_main"])
    from code_graph_data import code_graph_to_hetero_data
    from graph_schema import numeric_columns
    from trained_run import TrainedRun, device_for

    left_out: Dict[str, str] = {item["key"]: item["problem"] for item in items
                                if item["kind"] == SAME and item["problem"]}
    dropped = [item for item in items if item["problem"] and item["key"] not in left_out]
    items = [item for item in items if not item["problem"] and item["key"] not in left_out]
    if not items:
        raise SystemExit(f"no PR could be rebuilt: {Counter(left_out.values()).most_common(3)}")
    texts, device = embed(items)
    print(f"embedded {texts} different diffs on {device}, {time.time() - started:.0f} s", flush=True)

    with open(os.path.join(spec["graphs"], "index.csv"), encoding="utf-8", newline="") as f:
        files = {row["key"]: row["file"] for row in csv.DictReader(f)}
    embedding = {item["key"]: embedding_difference(item, files[item["key"]]) for item in items if item["kind"] == SAME}
    left_out.update({key: f"embeddings differ by {value:.4f}" for key, value in embedding.items()
                     if value > EMBEDDING_TOLERANCE})

    names = numeric_columns(items[0]["graph"]["build"])
    raw = [code_graph_to_hetero_data(item.pop("graph")) for item in items]
    runs = [(entry["seed"], Path(entry["folder"]), TrainedRun(Path(entry["folder"]) / "gnn", device_for()))
            for entry in spec["runs"]]
    once = alike([run for _, _, run in runs])
    same = [i for i, item in enumerate(items) if item["kind"] == SAME]
    columns = path_columns(runs[0][2].model, names)
    group = np.array([part_of(node_type, column) for node_type, column, _ in columns])
    contributions = np.zeros((len(items), len(columns)))
    rows, worst = [], {}
    graphs = None
    for seed, where, trained in runs:
        if graphs is None or not once:
            graphs = [graph.clone() for graph in raw]
            trained.prepare(graphs)
        got = outputs(trained, graphs, columns)
        each = got["inputs"] * got["weights"]
        margin = got["gnn"] + got["text"] + each.sum(axis=1) + got["constant"]
        if np.abs(margin - got["total"]).max() > 1e-3:
            raise SystemExit("the parts do not add up to the model's output")
        contributions += each / len(runs)
        score = 1.0 / (1.0 + np.exp(-margin))
        before = stored_scores(where)
        for i in same:
            worst[items[i]["key"]] = max(worst.get(items[i]["key"], 0.0), abs(score[i] - before[items[i]["key"]]))
        for i, item in enumerate(items):
            rows.append({**{name: item[name] for name in ("key", "fix", "kind", "n")}, "seed": seed,
                         "threshold": trained.threshold, "score": score[i], "gnn": got["gnn"][i],
                         "text": got["text"][i],
                         **{part: float(each[i, group == part].sum()) for part in (SIZE, CODE, OTHER)},
                         "constant": got["constant"]})
    left_out.update({key: f"the score differs by {value:.4f}" for key, value in worst.items()
                     if value > SCORE_TOLERANCE and key not in left_out})

    keep = [item["key"] not in left_out for item in items]
    with open(os.path.join(folder, "scores.csv"), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows({**row, **{name: f"{row[name]:.8f}" for name in ("threshold", "score", *PARTS, "constant")}}
                         for row in rows if row["key"] not in left_out)
    np.savez_compressed(os.path.join(folder, "contributions.npz"), values=contributions[keep].astype(np.float32),
                        columns=np.array(["|".join(column) for column in columns]),
                        cases=np.array(["|".join(map(str, (item["key"], item["fix"], item["kind"], item["n"])))
                                        for item, kept in zip(items, keep) if kept]))
    info = {"runs": len(runs), "seeds": [seed for seed, _, _ in runs], "cases": sum(keep),
            "prs": len({item["key"] for item, kept in zip(items, keep) if kept}), "prs_left_out": left_out,
            "cases_not_rebuilt": dict(Counter(f"{item['kind']}: {item['problem']}" for item in dropped)),
            "largest_embedding_difference": max((v for k, v in embedding.items() if k not in left_out), default=0.0),
            "largest_score_difference": max((v for k, v in worst.items() if k not in left_out), default=0.0),
            "diffs_embedded": texts, "device": device, "seconds": round(time.time() - started, 1)}
    with open(os.path.join(folder, "scores.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return info
