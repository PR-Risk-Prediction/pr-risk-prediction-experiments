"""Method nodes that carry the embedding of their own diff, and no AST.

    params:
      source       a graph build with file diffs embedded, as "@<representation>" (graphs-512 in code-512)
      methods      the folder of Stage 2's graphs (kafka_S9): their method nodes, names, 39 numbers and line spans
      max_length   how many tokens of each method's diff CodeBERT reads, up to 512

For each PR the builder takes the source graph (PR, commit, file and author nodes, empty method and AST stores) and
the same PR's S9 graph. It copies S9's method nodes into the source graph, makes each method's own diff from the two
versions of its file, embeds that text, and appends the 768 numbers to the method's 39. Nothing else changes: the AST
store stays empty, and every method gets an empty token bag.

A method's diff is the difflib diff of its lines in the base version against its lines in the head version, cut by the
spans S9 stored. An added method diffs from "", and so does a removed one. A "<file-scope>" node stands for the changed
lines outside every method (fields, imports), so its text is the file's lines that no method owns, base against head.

A PR is left out, with its reason in index.csv, when its S9 graph is missing, when its file list differs from the
source's, or when the export's commits are not S9's. Nothing is written for it.
"""

import os
import time

import numpy as np

from mskit.code import MethodFinder, line_owners
from mskit.corpus import Export
from mskit.embed import DIM, CodeBert, clean_code_patch
from mskit.graphs import GraphWriter, build_record, index_rows, load_graph, record_texts, source_graphs
from mskit.outputs import write_build, write_index
from mskit.spec import load

METHODS_PER_BATCH = 4000    # method texts embedded together, so that texts of similar length share a batch
CHECKED = 20            # PRs whose changed lines are looked for in the diff texts
SCOPE_FLAG = 21         # column of S9's method numbers that is 1 for a "<file-scope>" node
NO_LINE = -1


def diff_tools(prrisk_main):
    """PR_Risk_Main's file_diff, decode and embeddable, which the files' diffs were made with."""
    clean_code_patch(prrisk_main)                         # puts graph_building on the import path
    import pr_diff
    return pr_diff


def s9_graph(folder, key):
    """The S9 graph of a PR, or None."""
    repo, _, pr = key.partition("#")
    for path in (os.path.join(folder, f"PR_{pr}.pkl"), os.path.join(folder, repo.replace("/", "_"), f"PR_{pr}.pkl")):
        if os.path.isfile(path):
            return load_graph(path)
    return None


def text_lines(text):
    """A file's lines the way S9 counts them: split at newlines, with no empty line after the last one."""
    lines = text.split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def span_text(lines, span):
    """The lines of a span [start_line, end_line, ...], both ends included, from 1. "" when the side is absent."""
    first, last = int(span[0]), int(span[1])
    if first == NO_LINE or last == NO_LINE:
        return None
    return "\n".join(lines[max(first, 1) - 1:last])


def scope_text(finder, source, path, lines):
    """The lines of a file that belong to no method, in order."""
    if source is None:
        return ""
    methods = finder.methods(source, path)
    owners = line_owners(methods, len(lines)) if methods else None
    return "\n".join(line for number, line in enumerate(lines, 1)
                     if owners is None or owners[number].is_file_scope)


def change_files(export, record, names):
    """The record's changed files by the names of the graph's file nodes: path, base and head contents."""
    rows = {row["path"]: row for row in (record.get("change") or {}).get("files") or []}
    found = {}
    for name in names:
        row = rows.get(name)
        if row is None:
            continue
        need_base, need_head = row["status"] != "added", row["status"] != "removed"
        if (need_base and not row.get("base_stored")) or (need_head and not row.get("head_stored")):
            continue
        found[name] = {"row": row,
                       "base": export.blob(row.get("base_blob")) if need_base else None,
                       "head": export.blob(row.get("head_blob")) if need_head else None}
    return found


def method_texts(graph, files, finder, tools, counts):
    """The diff text of each method node of an S9 graph, in node order, and the raw diffs by file."""
    method = graph["method"]
    texts = []
    sides = {}
    for i in range(method["num_nodes"]):
        file_index = int(method["file_index"][i])
        name = graph["file"]["filenames"][file_index]
        if name not in files:
            counts["no_content"] += 1
            texts.append("")
            continue
        if name not in sides:
            data = files[name]
            base, head = tools.decode(data["base"]), tools.decode(data["head"])     # "" for a side that is absent
            sides[name] = None if base is None or head is None else (text_lines(base), text_lines(head), data)
        if sides[name] is None:
            counts["binary"] += 1
            texts.append("")
            continue
        base_lines, head_lines, data = sides[name]
        if method["x"][i, SCOPE_FLAG] == 1:
            base_text = scope_text(finder, data["base"], data["row"].get("old_path") or name, base_lines)
            head_text = scope_text(finder, data["head"], name, head_lines)
            counts["file_scope"] += 1
        else:
            base_text = span_text(base_lines, method["before_span"][i]) or ""
            head_text = span_text(head_lines, method["span"][i]) or ""
        texts.append(tools.embeddable(tools.file_diff(base_text, head_text)))
    return texts


def check_lines(graph, files, texts):
    """Changed lines of a PR's Java files that no method diff or file scope diff of that file mentions."""
    method = graph["method"]
    by_file = {}
    for i, text in enumerate(texts):
        by_file.setdefault(int(method["file_index"][i]), []).append(text)
    total = lost = 0
    for index, name in enumerate(graph["file"]["filenames"]):
        data = files.get(name)
        if data is None or index not in by_file:
            continue
        diff = "\n".join(by_file[index])
        for side in ("head", "base"):
            ranges = data["row"].get(f"changed_{side}") or []
            content = data[side]
            if content is None:
                continue
            lines = text_lines(content.decode("utf-8", "replace"))
            for first, last in ranges:
                for number in range(first, last + 1):
                    if 0 < number <= len(lines) and lines[number - 1].strip():
                        total += 1
                        lost += lines[number - 1].strip() not in diff
    return total, lost


def main():
    started = time.time()
    spec = load()
    source, methods_folder = spec.param("source"), spec.param("methods")
    window = int(spec.param("max_length", 512))
    if not source or not methods_folder:
        raise SystemExit('params.source and params.methods must be set, for example source = "@graphs-512", '
                         'methods = "{pr_risk_main}/study/graphs/kafka_S9"')
    files, missing = source_graphs(source)
    record = build_record(source)
    prrisk_main = os.environ["PRRISK_MAIN"]
    clean = clean_code_patch(prrisk_main)
    tools = diff_tools(prrisk_main)
    finder = MethodFinder()
    bert = CodeBert()
    print(f"Embedding on {bert.device}.", flush=True)

    writer = GraphWriter(spec.out, "method-diff", {"method_embedding_dim": DIM},
                         note={"max_length": window, "methods": os.path.basename(os.path.normpath(methods_folder))})
    counts = {"prs": 0, "methods": 0, "file_scope": 0, "blank": 0, "fill_the_window": 0, "no_content": 0, "binary": 0,
              "changed_lines_checked": 0, "changed_lines_not_in_a_diff": 0, "checked_prs": 0}
    done, left_out, pending, keys = [], [], [], sorted(files)

    def flush():
        ids = bert.tokens([clean(text) for _, _, texts in pending for text in texts], window)
        vectors = bert.embed(ids)
        counts["blank"] += sum(1 for row in ids if not row)
        counts["fill_the_window"] += sum(1 for row in ids if len(row) == window)
        at = 0
        for key, graph, texts in pending:
            n = len(texts)
            graph["method"]["x"] = np.concatenate([graph["method"]["x"], vectors[at:at + n]], axis=1).astype(np.float32)
            at += n
            graph["build"] = record_texts(graph["build"], method_max_length=window)
            done.append(writer.write(key, graph))
        pending.clear()
        print(f"{len(done)} of {len(keys)} PRs, {counts['methods']} methods, {time.time() - started:.0f} s", flush=True)

    with Export(spec["export"]) as export:
        for export_record in export.records(keys):
            key = export_record["key"]
            graph, extra = load_graph(files[key]), s9_graph(methods_folder, key)
            reason = None
            if extra is None:
                reason = "no S9 graph"
            elif list(extra["file"]["filenames"]) != list(graph["file"]["filenames"]):
                reason = "file list differs from S9's"
            elif (export_record.get("change") or {}).get("base") != extra["build"].get("base") or \
                    (export_record.get("change") or {}).get("head") != extra["build"].get("head"):
                reason = "commits differ from S9's"
            if reason:
                left_out.append({"key": key, "status": reason})
                continue
            names = list(graph["file"]["filenames"])
            pr_files = change_files(export, export_record, names)
            texts = method_texts(extra, pr_files, finder, tools, counts)
            if counts["checked_prs"] < CHECKED and texts:
                total, lost = check_lines(extra, pr_files, texts)
                counts["changed_lines_checked"] += total
                counts["changed_lines_not_in_a_diff"] += lost
                counts["checked_prs"] += 1

            n = extra["method"]["num_nodes"]
            method = {name: extra["method"][name] for name in ("x", "num_nodes", "names", "file_index", "span",
                                                               "before_span", "degraded")}
            method["tok_ptr"] = np.zeros(n + 1, dtype=extra["method"]["tok_ptr"].dtype)
            method["tok_idx"] = np.zeros(0, dtype=extra["method"]["tok_idx"].dtype)
            graph["method"] = method
            for relation in (("method", "part_of", "file"), ("file", "rev_part_of", "method")):
                graph[relation] = extra[relation]
            counts["prs"] += 1
            counts["methods"] += n
            pending.append((key, graph, texts))
            if sum(len(texts) for _, _, texts in pending) >= METHODS_PER_BATCH:
                flush()
    if pending:
        flush()
    os.makedirs(writer.folder, exist_ok=True)              # there may be no graph at all
    writer.record(record)
    write_build(spec.out, write_index(spec.out, index_rows(done, [*missing, *left_out])), started,
                graphs=os.path.abspath(writer.folder), graph_builds=record.get("graph_builds"), max_length=window,
                methods=counts, left_out=len(left_out), device=str(bert.device))


if __name__ == "__main__":
    main()
