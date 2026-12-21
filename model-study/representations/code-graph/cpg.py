"""Joern, as far as the code-graph builder needs it: the head versions of some Java files in, a record per file out.

A record keeps Joern's own expression-level nodes and edges, so the size of a node (a line, a call) can change later
without running Joern again:

    {"schema": 1, "status": "ok",
     "methods": [[id, name, first_line, last_line], ...],
     "nodes":   [[id, line, label, name, method_id], ...],          label: CALL, RETURN, METHOD, ...
     "edges":   {"CFG": [[from, to], ...], "CDG": [...], "REACHING_DEF": [...]}}

Ids are local to the file. The status is "ok", "no methods" (Joern found none) or "failed: <reason>"; a failed record is
never cached.

Joern is run twice for a batch of files: joern-parse (frontend javasrc, which reads source and needs no build) and
joern-export --repr=all --format=neo4jcsv, whose CSV files are read here with the standard library only. Each file is
written to its own folder f<index>/ so the FILENAME Joern reports says which file a method came from.
"""

from __future__ import annotations

import csv
import glob
import os
import re
import shutil
import subprocess
import tempfile

SCHEMA = 1
EDGES = ("CFG", "CDG", "REACHING_DEF")
FILE_FOLDER = re.compile(r"(?:^|[\\/])f(\d{5})[\\/]")
IGNORED_METHODS = ("<global>",)
IGNORED_LABELS = ("METHOD_RETURN",)      # its edges would join every return to the method's first line

csv.field_size_limit(2 ** 30)


class JoernError(RuntimeError):
    """Joern failed on this batch. A batch of several files is then split, down to the one file that fails."""


class MissingPass(SystemExit):
    """The export has no data flow edges at all, so the build must not go on and silently lack them."""


def launcher(home: str, name: str) -> str:
    for suffix in ("", ".bat", ".sh"):
        path = os.path.join(home, name + suffix)
        if os.path.isfile(path):
            return path
    raise SystemExit(f"{name} is not in {home}. Name the joern-cli folder in local.toml: [tools] joern = <folder>")


def call(argv, timeout):
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise JoernError(f"{os.path.basename(argv[0])} took more than {timeout} s") from exc
    if done.returncode:
        tail = [line for line in (done.stdout + "\n" + done.stderr).splitlines() if line.strip()][-8:]
        raise JoernError(f"{os.path.basename(argv[0])} exited with {done.returncode}: " + " | ".join(tail))


def run_batch(home: str, files: dict, memory: str | None = None, timeout: int = 3600) -> dict:
    """{index: (path, content bytes)} -> {index: record}. Raises JoernError when Joern fails."""
    work = tempfile.mkdtemp(prefix="joern-")
    try:
        source = os.path.join(work, "src")
        for index, (path, content) in files.items():
            folder = os.path.join(source, f"f{index:05d}")
            os.makedirs(folder)
            with open(os.path.join(folder, os.path.basename(path) or "File.java"), "wb") as f:
                f.write(content)
        graph, export = os.path.join(work, "cpg.bin"), os.path.join(work, "export")
        heap = [f"-J-Xmx{memory}"] if memory else []
        call([launcher(home, "joern-parse"), *heap, "--language", "javasrc", "--output", graph, source], timeout)
        call([launcher(home, "joern-export"), *heap, "--repr=all", "--format=neo4jcsv", "--out", export, graph],
             timeout)
        found, info = read_export(export)
        if info["methods"] >= 5 and not info["reaching_def"]:
            raise MissingPass("Joern's export has methods but no REACHING_DEF edge: the data flow pass did not run in "
                              "joern-parse. Run it (joern-parse applies it by default in recent versions) or ask for "
                              "the pass to be added before the build goes on.")
        return {index: found.get(index) or {"schema": SCHEMA, "status": "no methods", "methods": [], "nodes": [],
                                            "edges": {name: [] for name in EDGES}}
                for index in files}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def extract(files: dict, run) -> dict:
    """run(files) for a batch. When Joern fails on it, the batch is halved until the failing file is alone and gets a
    "failed" record: one file Joern cannot read costs a few runs, and no more than itself."""
    if not files:
        return {}
    try:
        return run(files)
    except JoernError as exc:
        if len(files) == 1:
            (index,) = files
            reason = str(exc).splitlines()[0][:300]
            return {index: {"schema": SCHEMA, "status": f"failed: {reason}", "methods": [], "nodes": [], "edges": {}}}
        items = list(files.items())
        half = len(items) // 2
        return {**extract(dict(items[:half]), run), **extract(dict(items[half:]), run)}


# --------------------------------------------------------------------------- reading the export
def column(name: str) -> str:
    """A CSV header's column name without its type: 'LINE_NUMBER:int' is LINE_NUMBER, ':START_ID' is START_ID."""
    return name.lstrip(":") if name.startswith(":") else name.split(":", 1)[0]


def rows(folder: str, kind: str, name: str, wanted):
    """The rows of <kind>_<name>_header.csv and _data.csv as {column: value}, for the wanted columns only."""
    header_path = os.path.join(folder, f"{kind}_{name}_header.csv")
    data_path = os.path.join(folder, f"{kind}_{name}_data.csv")
    if not (os.path.isfile(header_path) and os.path.isfile(data_path)):
        return
    with open(header_path, newline="", encoding="utf-8-sig") as f:
        header = next(csv.reader(f), [])
    at = {column(h): i for i, h in enumerate(header)}
    use = [(c, at[c]) for c in wanted if c in at]
    with open(data_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= len(header):
                yield {c: row[i] for c, i in use}


def names_of(folder: str, kind: str) -> list:
    """The label or type names that have a data file: nodes_<NAME>_data.csv."""
    found = []
    for path in glob.glob(os.path.join(folder, f"{kind}_*_data.csv")):
        found.append(os.path.basename(path)[len(kind) + 1:-len("_data.csv")])
    return sorted(found)


def number(value: str):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def read_export(folder: str):
    """({file index: record}, info) from a joern-export --repr=all --format=neo4jcsv folder."""
    methods = {}        # export id -> [file index, local id, name, first line, last line]
    for row in rows(folder, "nodes", "METHOD", ("ID", "NAME", "FILENAME", "LINE_NUMBER", "LINE_NUMBER_END",
                                                 "IS_EXTERNAL")):
        match = FILE_FOLDER.search(row.get("FILENAME", ""))
        first = number(row.get("LINE_NUMBER"))
        if not match or first is None or row.get("IS_EXTERNAL", "false").lower() == "true" \
                or row.get("NAME") in IGNORED_METHODS:
            continue
        methods[row["ID"]] = [int(match.group(1)), row.get("NAME", ""), first,
                              number(row.get("LINE_NUMBER_END")) or first]

    contained = {}      # export id of a node -> export id of its method
    for row in rows(folder, "edges", "CONTAINS", ("START_ID", "END_ID")):
        if row["START_ID"] in methods:
            contained[row["END_ID"]] = row["START_ID"]
    for method_id in methods:
        contained[method_id] = method_id

    ends = {name: [] for name in EDGES}
    wanted_nodes = set()
    for name in EDGES:
        for row in rows(folder, "edges", name, ("START_ID", "END_ID")):
            a, b = row["START_ID"], row["END_ID"]
            if a in contained and b in contained:
                ends[name].append((a, b))
                wanted_nodes.update((a, b))
    wanted_nodes.update(methods)

    nodes = {}          # export id -> (line, label, call name)
    for label in names_of(folder, "nodes"):
        if label in IGNORED_LABELS:
            continue
        for row in rows(folder, "nodes", label, ("ID", "LINE_NUMBER", "NAME")):
            if row["ID"] in wanted_nodes and row["ID"] in contained:
                line = number(row.get("LINE_NUMBER"))
                if line is not None:
                    nodes[row["ID"]] = (line, label, row.get("NAME", "") if label == "CALL" else "")

    records, local = {}, {}
    for method_id, (index, name, first, last) in methods.items():
        record = records.setdefault(index, {"schema": SCHEMA, "status": "ok", "methods": [], "nodes": [],
                                            "edges": {n: [] for n in EDGES}})
        local[method_id] = len(record["methods"])
        record["methods"].append([local[method_id], name, first, last])
    place = {}          # export id -> (file index, local node id)
    for node_id, (line, label, call_name) in sorted(nodes.items(), key=lambda kv: (methods[contained[kv[0]]][0],
                                                                                     kv[1][0], kv[0])):
        index = methods[contained[node_id]][0]
        record = records[index]
        place[node_id] = (index, len(record["nodes"]))
        record["nodes"].append([len(record["nodes"]), line, label, call_name, local[contained[node_id]]])
    for name, pairs in ends.items():
        for a, b in pairs:
            if a in place and b in place and place[a][0] == place[b][0]:
                records[place[a][0]]["edges"][name].append([place[a][1], place[b][1]])
    info = {"methods": len(methods), "nodes": len(nodes), "reaching_def": len(ends["REACHING_DEF"]),
            "cfg": len(ends["CFG"]), "cdg": len(ends["CDG"])}
    return records, info
