"""Statement nodes, one per source line, joined by Joern's control flow, control dependence and data flow edges.

    params:
      source       a graph build that already has method nodes, as "@<representation>" (graphs-methods in code-graphs)
      edges        "pdg" (control and data dependence), "dfg" (data dependence) or "cfg" (control flow), or a list of
                   cdg, ddg and cfg. The nodes are the same for every choice, only the edges differ
      granularity  "line" (the only value: docs/decisions.md number 8)
      hops         how many steps around the changed lines are kept, over all three edge kinds (2)
      max_length   tokens of a line's text that CodeBERT reads (64)
      batch_prs    PRs whose files go to Joern together (50)
      cache        where Joern's records are kept, one file per head version. Default: joern-cache/ in the dataset's
                   data folder, so the three edge choices and any later regrouping share one Joern run
      memory       Joern's heap, for example "12G". Left out: Joern's own default
      timeout      seconds one Joern call may take (3600)
      trial        build only this many evenly spaced PRs, to look at the result by hand. Left out: all of them

For each PR the builder takes the source graph (PR, commit, file, author and method nodes) and, for each changed Java
file whose head version is stored, Joern's record of that version (cpg.py). A line is a node when Joern has an
expression node on it that takes part in control flow, control dependence or data flow. The kept lines are the
changed lines that have a node, and every line within `hops` steps of them over the union of the three edge kinds, so
all edge choices share one set of nodes (linegraph.py). Each kept line joins the method node of the source graph that
owns it: the innermost method whose head span holds it, or the file's "<file-scope>" node.

A line node holds nine numbers (linegraph.COLUMNS: changed, added, modified, distance 0 to 2 and the kind of the line)
and the CodeBERT embedding of the line's own text, `max_length` tokens. `graph["stmt"]["lines"]` and `["method_index"]`
give each line's number in the head file and its method node; the trainer never reads them, the counterfactual step
does.

A PR whose Java file Joern cannot read is left out with the reason in index.csv. files.csv lists every file the builder
looked at and what became of it. Nothing is dropped silently.
"""

import csv
import gzip
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cpg  # noqa: E402
import linegraph as line_tools  # noqa: E402
import numpy as np  # noqa: E402

from mskit.code import changed_files  # noqa: E402
from mskit.corpus import Export  # noqa: E402
from mskit.embed import DIM, CodeBert  # noqa: E402
from mskit.graphs import GraphWriter, build_record, index_rows, load_graph, record_texts, source_graphs  # noqa: E402
from mskit.outputs import write_build, write_index  # noqa: E402
from mskit.spec import load  # noqa: E402

SCOPE_FLAG = 21         # column of S9's method numbers that is 1 for a "<file-scope>" node
EDGE_SETS = {"pdg": ["cdg", "ddg"], "dfg": ["ddg"], "cfg": ["cfg"]}
RELATIONS = ("cdg", "ddg", "cfg")


def run_joern(files, home, memory, timeout):
    """One Joern run for a batch of files. Replaced by a stand-in in the tests."""
    return cpg.run_batch(home, files, memory=memory, timeout=timeout)


def joern_home():
    home = os.environ.get("JOERN_HOME")
    if not home:
        raise SystemExit("JOERN_HOME is not set: name the joern-cli folder in local.toml, [tools] joern = <folder>.")
    return home


def relations(value):
    """The edge relations a build keeps, in a fixed order."""
    chosen = EDGE_SETS.get(value) if isinstance(value, str) else value
    if not chosen or not set(chosen) <= set(RELATIONS):
        raise SystemExit(f'params.edges must be "pdg", "dfg", "cfg" or a list of {list(RELATIONS)}, not {value!r}')
    return [name for name in RELATIONS if name in chosen]


class Cache:
    """Joern's records on disk, one gzip JSON file per head version of a file, named by the content's SHA-1."""

    def __init__(self, folder):
        self.folder = folder

    def path(self, sha):
        return os.path.join(self.folder, sha[:2], sha + ".json.gz")

    def get(self, sha):
        path = self.path(sha)
        if not os.path.isfile(path):
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                record = json.load(f)
        except (OSError, ValueError):
            return None
        return record if record.get("schema") == cpg.SCHEMA else None

    def put(self, sha, record):
        if record["status"] not in ("ok", "no methods"):
            return                                   # a failure may be a full disk or a timeout: try it again later
        path = self.path(sha)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with gzip.open(path + ".tmp", "wt", encoding="utf-8") as f:
            json.dump(record, f, separators=(",", ":"))
        os.replace(path + ".tmp", path)


def text_lines(content):
    """A file's lines as S9 counts them: no empty line after the last newline."""
    lines = content.decode("utf-8", "replace").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def owners_of(method, file_index):
    """([(first, last, method node)], file scope node or None) of the method nodes of one file."""
    spans, scope = [], None
    for i in range(method["num_nodes"]):
        if int(method["file_index"][i]) != file_index:
            continue
        if method["x"][i, SCOPE_FLAG] == 1:
            scope = i
        elif int(method["span"][i][0]) > 0:
            spans.append((int(method["span"][i][0]), int(method["span"][i][1]), i))
    return spans, scope


def owner_of(line, spans, scope):
    inside = [(last - first, i) for first, last, i in spans if first <= line <= last]
    return min(inside)[1] if inside else scope


def edge_index(pairs):
    return {"edge_index": np.array(pairs, dtype=np.int64).reshape(-1, 2).T.copy() if pairs
            else np.zeros((2, 0), dtype=np.int64)}


def main():
    started = time.time()
    spec = load()
    source = spec.param("source")
    if not source:
        raise SystemExit('params.source must name a graph build with method nodes, '
                         'for example source = "@graphs-methods"')
    if spec.param("granularity", "line") != "line":
        raise SystemExit("granularity must be \"line\": a statement node is one source line (docs/decisions.md, "
                         "number 8). The Joern cache keeps the expression-level nodes, so another choice is a change "
                         "to linegraph.py and the build, not to Joern.")
    kept = relations(spec.param("edges"))
    hops = int(spec.param("hops", 2))
    window = int(spec.param("max_length", 64))
    batch_prs = int(spec.param("batch_prs", 50))
    memory, timeout = spec.param("memory"), int(spec.param("timeout", 3600))
    cache = Cache(spec.param("cache") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(spec.out))),
                                                      "joern-cache"))

    files, missing = source_graphs(source)
    record = build_record(source)
    bert = CodeBert()
    print(f"Embedding on {bert.device}. Joern records in {cache.folder}", flush=True)

    columns = line_tools.COLUMNS
    edge_types = [["stmt", name, "stmt"] for relation in kept for name in (relation, "rev_" + relation)]
    edge_types += [["stmt", "in_method", "method"], ["method", "rev_in_method", "stmt"]]
    writer = GraphWriter(spec.out, "code-graph", {"node_types": {"stmt": {"columns": columns, "embedding": DIM}},
                                                  "edge_types": edge_types},
                         note={"edges": kept, "hops": hops, "granularity": "line", "max_length": window})

    counts = {"prs": 0, "files": 0, "files_ok": 0, "files_no_methods": 0, "files_head_not_stored": 0,
              "files_without_changed_head_lines": 0, "joern_files": 0, "from_cache": 0, "lines": 0,
              "changed_lines": 0, "changed_lines_without_node": 0, "lines_without_method": 0, "blank": 0,
              "edges": {name: 0 for name in kept}}
    done, left_out, file_rows, keys = [], [], [], sorted(files)
    trial = spec.param("trial")
    if trial:
        keys = keys[::max(1, len(keys) // int(trial))][:int(trial)]
        print(f"Trial: {len(keys)} PRs, evenly spaced. This is not a build to train on.", flush=True)

    with Export(spec["export"]) as export:
        for first in range(0, len(keys), batch_prs):
            jobs, need = [], {}
            for export_record in export.records(keys[first:first + batch_prs]):
                key = export_record["key"]
                graph = load_graph(files[key])
                names = list(graph["file"]["filenames"])
                found, skipped = changed_files(export, export_record)
                chosen = []
                for f in found:
                    if f.path in names and f.head is not None:
                        sha = hashlib.sha1(f.head).hexdigest()
                        chosen.append((names.index(f.path), f, sha))
                        if sha not in need and cache.get(sha) is None:
                            need[sha] = (f.path, f.head)
                for path, reason in skipped:
                    if path in names and reason.startswith("content not stored"):
                        file_rows.append({"key": key, "file": path, "status": "head version not stored", "lines": 0})
                        counts["files_head_not_stored"] += 1
                jobs.append((key, graph, chosen))

            records = {}
            if need:
                order = list(need)
                batch = {i: need[sha] for i, sha in enumerate(order)}
                got = cpg.extract(batch, lambda part: run_joern(part, joern_home(), memory, timeout))
                for i, sha in enumerate(order):
                    records[sha] = got[i]
                    cache.put(sha, got[i])
                counts["joern_files"] += len(order)

            pending = []
            for key, graph, chosen in jobs:
                method = graph["method"]
                rows, texts, numbers, owner, relation_pairs = [], [], [], [], {name: [] for name in kept}
                local, failure = {}, None
                for file_index, f, sha in chosen:
                    counts["files"] += 1
                    cached = records.get(sha)
                    if cached is None:
                        cached = cache.get(sha)
                        counts["from_cache"] += 1
                    if cached["status"].startswith("failed"):
                        failure = f"{f.path}: {cached['status']}"
                        file_rows.append({"key": key, "file": f.path, "status": cached["status"], "lines": 0})
                        break
                    head = text_lines(f.head)
                    base = text_lines(f.base) if f.base is not None else None
                    found = line_tools.file_lines(cached, f.changed_head,
                                                  line_tools.added_lines(base, head, f.changed_head), hops)
                    spans, scope = owners_of(method, file_index)
                    n_before = len(rows)
                    for line in found["lines"]:
                        mine = owner_of(line, spans, scope)
                        if mine is None:
                            counts["lines_without_method"] += 1
                            continue
                        distance = found["distance"][line]
                        kind = found["kind"][line]
                        new = line in found["added"]
                        number = [float(distance == 0), float(new), float(distance == 0 and not new), float(distance)]
                        number += [float(kind == k) for k in range(len(line_tools.KINDS))]
                        local[(file_index, line)] = len(rows)
                        rows.append((file_index, line))
                        numbers.append(number)
                        owner.append(mine)
                        texts.append(head[line - 1].strip() if 0 < line <= len(head) else "")
                    for relation in kept:
                        for a, b in found["edges"][relation]:
                            if (file_index, a) in local and (file_index, b) in local:
                                relation_pairs[relation].append((local[(file_index, a)], local[(file_index, b)]))
                    counts["changed_lines"] += len(f.changed_head)
                    counts["changed_lines_without_node"] += len(found["no_node"])
                    status = "ok" if cached["status"] == "ok" else cached["status"]
                    counts["files_ok" if status == "ok" else "files_no_methods"] += 1
                    if not f.changed_head:
                        counts["files_without_changed_head_lines"] += 1
                    file_rows.append({"key": key, "file": f.path, "status": status, "lines": len(rows) - n_before})
                if failure:
                    left_out.append({"key": key, "status": f"joern failed: {failure}"})
                    continue
                pending.append((key, graph, rows, texts, numbers, owner, relation_pairs))

            if pending:
                ids = bert.tokens([text for _, _, _, texts, _, _, _ in pending for text in texts], window)
                vectors = bert.embed(ids)
                counts["blank"] += sum(1 for row in ids if not row)
                at = 0
                for key, graph, rows, _texts, numbers, owner, relation_pairs in pending:
                    n = len(rows)
                    x = np.concatenate([np.array(numbers, dtype=np.float32).reshape(n, len(columns)),
                                        vectors[at:at + n]], axis=1).astype(np.float32)
                    at += n
                    graph["stmt"] = {"x": x, "num_nodes": n,
                                     "lines": np.array([line for _, line in rows], dtype=np.int64),
                                     "method_index": np.array(owner, dtype=np.int64)}
                    for relation in kept:
                        pairs = relation_pairs[relation]
                        graph[("stmt", relation, "stmt")] = edge_index(pairs)
                        graph[("stmt", "rev_" + relation, "stmt")] = edge_index([(b, a) for a, b in pairs])
                        counts["edges"][relation] += len(pairs)
                    belongs = [(i, m) for i, m in enumerate(owner)]
                    graph[("stmt", "in_method", "method")] = edge_index(belongs)
                    graph[("method", "rev_in_method", "stmt")] = edge_index([(m, i) for i, m in belongs])
                    graph["build"] = record_texts(graph["build"], stmt_max_length=window)
                    done.append(writer.write(key, graph))
                    counts["prs"] += 1
                    counts["lines"] += n
            print(f"{len(done)} of {len(keys)} PRs, {counts['lines']} lines, {counts['joern_files']} files through "
                  f"Joern, {time.time() - started:.0f} s", flush=True)

    os.makedirs(writer.folder, exist_ok=True)              # there may be no graph at all
    writer.record(record)
    with open(os.path.join(spec.out, "files.csv"), "w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=["key", "file", "status", "lines"])
        table.writeheader()
        table.writerows(file_rows)
    write_build(spec.out, write_index(spec.out, index_rows(done, [*missing, *left_out])), started,
                graphs=os.path.abspath(writer.folder), graph_builds=record.get("graph_builds"), max_length=window,
                stmt=counts, edges=kept, left_out=len(left_out), device=str(bert.device))


if __name__ == "__main__":
    main()
