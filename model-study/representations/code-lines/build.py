"""One node per source line of the changed Java methods, from Joern: the extraction step of Phase 6.

    params:
      source        a graph build with method nodes, as "@<representation>" (graphs-methods)
      hops          how many steps around a changed line the graph keeps (2)
      granularity   "line": one node per source line, the only one built (docs/decisions.md, number 8)
      max_length    how many tokens of a line's own text CodeBERT reads (64)

For every PR it gives Joern the head version of each changed Java file, reads the methods that hold a changed line, and
keeps the changed lines and every line within `hops` steps of them over the control-flow, control-dependence and
data-dependence edges (lines.py). Each kept line gets numbers (changed, added or modified, its distance from the change,
what kind of statement it is) and a CodeBERT embedding of its own text. Its method is the method node of the source
graph whose head span holds it.

It writes lines/<owner>_<repo>/PR_<n>.pkl per PR: the lines, their numbers, embeddings and methods, and the line edges
of all three kinds. The code-graph builder turns them into graphs with the edges of one variant (PDG, DFG or CFG), so
Joern and CodeBERT run once for all three.

Joern runs in parallel batches (MS_JOERN_WORKERS, default 2), and its output is cached beside the corpus export
(joern.py), so a stopped build does not run Joern again. JOERN_HOME names the joern-cli folder.
"""

import csv
import os
import pickle
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import joern
import lines as L
import numpy as np

from mskit.corpus import Export
from mskit.embed import DIM, CodeBert
from mskit.graphs import build_record, load_graph, source_graphs
from mskit.outputs import write_build, write_index
from mskit.spec import load

FILES_PER_BATCH = 300       # Java files given to Joern at once
TEXTS_PER_EMBEDDING = 50000
OTHER_LINES_KEPT = 5000     # changed lines without a statement node that look like code, listed for checking by hand


def joern_files(graph, record):
    """The PR's Java files Joern reads: [(file index, path, head blob, changed head lines)], in file node order."""
    rows = {row["path"]: row for row in ((record.get("change") or {}).get("files") or [])}
    found = []
    for index, name in enumerate(graph["file"]["filenames"]):
        row = rows.get(name)
        if not row or row.get("language") != "java" or row["status"] == "removed" or not row.get("head_stored"):
            continue
        changed = L.lines_of(row.get("changed_head") or [])
        if changed:
            found.append((index, name, row["head_blob"], changed))
    return found


def store_path(out, key):
    repo, _, pr = key.partition("#")
    return os.path.join(out, "lines", repo.replace("/", "_"), f"PR_{pr}.pkl")


def main():
    started = time.time()
    spec = load()
    source, hops = spec.param("source"), int(spec.param("hops", 2))
    granularity, window = spec.param("granularity", "line"), int(spec.param("max_length", 64))
    if granularity != "line":
        raise SystemExit(f"granularity = {granularity!r}: only one node per source line is built. Joern's own "
                         "expression-level nodes are kept in the cache for a later change (docs/decisions.md, 8).")
    if not source:
        raise SystemExit('params.source must name a graph build with method nodes, for example "@graphs-methods"')
    home = os.environ.get("JOERN_HOME")
    if not home:
        raise SystemExit("JOERN_HOME is not set. Name the joern-cli folder in local.toml: [env_vars] JOERN_HOME = ...")
    workers = int(os.environ.get("MS_JOERN_WORKERS", "2"))
    files, missing = source_graphs(source)
    record = build_record(source)
    keys = sorted(files)
    cache = joern.cache_folder(spec["export"], home)
    print(f"Joern {joern.joern_version(home)}, cache {cache}", flush=True)

    # ------------------------------------------------------------------ 1. what Joern reads, and what is cached
    plan, todo = {}, []
    with Export(spec["export"]) as export:
        for export_record in export.records(keys):
            key = export_record["key"]
            wanted = joern_files(load_graph(files[key]), export_record)
            digest = joern.input_digest(wanted)
            plan[key] = (wanted, digest)
            if wanted and joern.cached(cache, key, digest) is None:
                todo.append((key, wanted))
        n_files = sum(len(w) for w, _ in plan.values())
        print(f"{len(plan)} PRs, {n_files} Java files with changed lines; Joern still to read {len(todo)} PRs",
              flush=True)

        # -------------------------------------------------------------- 2. Joern, in parallel batches
        joern_started, done_prs, warned = time.time(), 0, set()
        work = os.path.join(spec.out, "joern-work")
        os.makedirs(work, exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            running = {}
            for batch in joern.batches(todo, FILES_PER_BATCH):
                payload = [(key, [(i, path, export.blob(blob), changed) for i, path, blob, changed in wanted])
                           for key, wanted in batch]
                running[pool.submit(joern.run_batch, payload, home, os.environ.get("JAVA_HOME"), work)] = batch
                while len(running) >= workers:
                    finished, _ = wait(running, return_when=FIRST_COMPLETED)
                    for future in finished:
                        rows_by_key, methods = future.result()
                        warned |= methods
                        for key, rows in rows_by_key.items():
                            joern.keep(cache, key, plan[key][1], rows)
                        done_prs += len(running.pop(future))
                    print(f"Joern: {done_prs} of {len(todo)} PRs, {joern.elapsed(joern_started)}", flush=True)
            for future in list(running):
                rows_by_key, methods = future.result()
                warned |= methods
                for key, rows in rows_by_key.items():
                    joern.keep(cache, key, plan[key][1], rows)
                done_prs += len(running.pop(future))
        print(f"Joern done: {done_prs} PRs in {joern.elapsed(joern_started)}", flush=True)
        os.rmdir(work)

        # -------------------------------------------------------------- 3. the kept lines, embedded
        bert = CodeBert()
        counts = {"prs": 0, "java_files": n_files, "joern_files": 0, "joern_read_prs": len(todo),
                  "joern_invalid_cfg_methods": len(warned), "changed_lines": 0, "changed_lines_with_node": 0,
                  "changed_lines_without_node": {}, "lines": 0, "lines_without_method": 0, "largest_pr": 0,
                  "edges": {kind: 0 for kind in L.EDGE_KINDS}, "texts_blank": 0, "texts_fill_the_window": 0}
        others, index_rows, pending = [], [], []

        def flush():
            ids = bert.tokens([text for _, _, texts in pending for text in texts], window)
            vectors = bert.embed(ids)
            counts["texts_blank"] += sum(1 for row in ids if not row)
            counts["texts_fill_the_window"] += sum(1 for row in ids if len(row) == window)
            at = 0
            for key, store, texts in pending:
                store["embedding"] = vectors[at:at + len(texts)]
                at += len(texts)
                path = store_path(spec.out, key)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    pickle.dump(store, f, protocol=pickle.HIGHEST_PROTOCOL)
                index_rows.append({"key": key, "status": "ok",
                                   "file": os.path.relpath(path, spec.out).replace(os.sep, "/")})
            pending.clear()
            print(f"lines: {len(index_rows)} of {len(keys)} PRs, {counts['lines']} lines, {joern.elapsed(started)}",
                  flush=True)

        for export_record in export.records(keys):
            key = export_record["key"]
            graph = load_graph(files[key])
            wanted, digest = plan[key]
            rows = (joern.cached(cache, key, digest) or []) if wanted else []
            by_name = L.read_export(rows)
            names = {joern.joern_name(key, i, path): i for i, path, _, _ in wanted}
            exported = {names[name]: data for name, data in by_name.items() if name in names}
            marks = L.change_kinds(export.patch(key) or "")
            sources = {}
            for i, path, blob, changed in wanted:
                text = (export.blob(blob) or b"").decode("utf-8", "replace").split("\n")
                sources[i] = {"text": text, "changed": changed, "marks": marks.get(path, {})}
            found = L.pr_lines(exported, sources, L.owner_table(graph["method"]), hops)
            n = len(found["keys"])
            counts["prs"] += 1
            counts["joern_files"] += len(exported)
            counts["changed_lines"] += sum(len(s["changed"]) for s in sources.values())
            counts["changed_lines_with_node"] += sum(1 for row in found["numbers"] if row[0] == 1.0)
            for i, line, kind in found["unmatched"]:
                counts["changed_lines_without_node"][kind] = counts["changed_lines_without_node"].get(kind, 0) + 1
                if kind == "other" and len(others) < OTHER_LINES_KEPT:
                    others.append({"key": key, "path": graph["file"]["filenames"][i], "line": line,
                                   "text": sources[i]["text"][line - 1].strip()[:200]})
            counts["lines"] += n
            counts["lines_without_method"] += sum(1 for m in found["method_index"] if m < 0)
            counts["largest_pr"] = max(counts["largest_pr"], n)
            store = {"keys": np.asarray(found["keys"], dtype=np.int64).reshape(n, 2),
                     "numbers": np.asarray(found["numbers"], dtype=np.float32).reshape(n, len(L.COLUMNS)),
                     "method_index": np.asarray(found["method_index"], dtype=np.int64),
                     "edges": {}}
            for kind in L.EDGE_KINDS:
                pairs = found["edges"][kind]
                store["edges"][kind] = np.asarray(pairs, dtype=np.int64).reshape(len(pairs), 2).T.copy()
                counts["edges"][kind] += len(pairs)
            pending.append((key, store, found["texts"]))
            if sum(len(texts) for _, _, texts in pending) >= TEXTS_PER_EMBEDDING:
                flush()
        if pending:
            flush()

    with open(os.path.join(spec.out, "other_lines.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "path", "line", "text"])
        writer.writeheader()
        writer.writerows(others)
    counts["mean_lines_per_pr"] = round(counts["lines"] / max(1, counts["prs"]), 1)
    write_build(spec.out, write_index(spec.out, [*index_rows, *missing]), started, source_graphs=record["graphs"],
                hops=hops, granularity=granularity, max_length=window, columns=list(L.COLUMNS),
                edge_kinds=list(L.EDGE_KINDS), embedding=DIM, joern=joern.joern_version(home),
                joern_cache=cache, stmt=counts, device=str(bert.device))


if __name__ == "__main__":
    main()
