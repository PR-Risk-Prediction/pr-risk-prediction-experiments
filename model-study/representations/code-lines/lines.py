"""From Joern's nodes and edges to one node per source line: the part of the code-lines builder that needs neither
Joern nor PyTorch, so the tests can check every rule. Why each rule is so: docs/decisions.md, Phase 6.

A line is a node when Joern has a statement node on it. Lines are kept when they are changed in the PR's head version
or within `hops` steps of a changed line, over the edges of all three kinds in both directions, so the control-flow,
control-dependence and data-dependence graphs share one set of nodes.
"""

import re
from collections import defaultdict

# Joern nodes that are code on a line. Left out: METHOD, METHOD_RETURN and METHOD_PARAMETER_OUT, which Joern puts on the
# method's header line and links by data edges to almost every line, so a 2-step neighbourhood would hold the whole
# method; BLOCK and MODIFIER, which are braces and keywords; and nodes without a line.
STATEMENT_LABELS = frozenset(("CALL", "IDENTIFIER", "LITERAL", "LOCAL", "RETURN", "CONTROL_STRUCTURE",
                              "FIELD_IDENTIFIER", "METHOD_PARAMETER_IN", "JUMP_TARGET", "METHOD_REF", "TYPE_REF",
                              "UNKNOWN"))
JOERN_EDGES = {"CFG": "cfg", "CDG": "cdg", "REACHING_DEF": "ddg"}
EDGE_KINDS = ("cfg", "cdg", "ddg")
KINDS = ("parameter", "local", "assignment", "call", "return", "if", "loop", "switch", "try", "throw", "jump",
         "literal", "field", "identifier", "other")
COLUMNS = ("changed", "added", "modified", "distance_0", "distance_1", "distance_2") + tuple("kind_" + k for k in KINDS)
CONTROL = {"IF": "if", "ELSE": "if", "WHILE": "loop", "FOR": "loop", "DO": "loop", "SWITCH": "switch", "TRY": "try",
           "THROW": "throw", "BREAK": "jump", "CONTINUE": "jump", "GOTO": "jump"}
SCOPE_FLAG = 21         # column of a method node's numbers that is 1 for a "<file-scope>" node (S9)
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def lines_of(ranges):
    """[[first, last], ...] as a set of line numbers, both ends included."""
    return {n for first, last in ranges for n in range(int(first), int(last) + 1)}


def kind_of(label, detail):
    """What a Joern node says about its line, or None for an operator that says little (x > y, a.b)."""
    if label == "METHOD_PARAMETER_IN":
        return "parameter"
    if label == "LOCAL":
        return "local"
    if label == "CALL":
        if detail.startswith("<operator>.assignment"):
            return "assignment"
        if detail == "<operator>.throw":
            return "throw"
        return None if detail.startswith("<operator>") else "call"
    if label == "RETURN":
        return "return"
    if label == "CONTROL_STRUCTURE":
        return CONTROL.get(detail, "other")
    if label == "JUMP_TARGET":
        return "switch"                                     # the case labels of a switch
    return {"LITERAL": "literal", "FIELD_IDENTIFIER": "field", "IDENTIFIER": "identifier"}.get(label, "other")


def read_export(rows):
    """Lines of export.sc's output as {Joern's file name: {"methods": [...], "nodes": {id: (label, line, detail)},
    "edges": [(Joern edge kind, from id, to id)]}}. Node and edge lines belong to the method line before them."""
    files, current = {}, None
    for row in rows:
        parts = row.rstrip("\n").split("\t")
        if parts[0] == "M" and len(parts) >= 6:
            current = files.setdefault(parts[2], {"methods": [], "nodes": {}, "edges": []})
            current["methods"].append((parts[3], int(parts[4]), int(parts[5])))
        elif parts[0] == "N" and current is not None:
            current["nodes"][parts[1]] = (parts[2], int(parts[3]), parts[4] if len(parts) > 4 else "")
        elif parts[0] == "E" and current is not None:
            current["edges"].append((parts[1], parts[2], parts[3]))
    return files


def file_lines(data):
    """
    One file's statement lines as {line: set of kinds}, and per edge kind the set of (from line, to line) between two
    different statement lines.

    Control flow passes through the nodes that are not statements on a line (Joern's iterator calls for a for-each
    loop, its entry and exit nodes), so a loop keeps its back edge and its exit. Control and data dependence are taken
    as they are, from one statement node to another.
    """
    nodes = data["nodes"]
    statement = {i for i, (label, line, _) in nodes.items() if label in STATEMENT_LABELS and line > 0}
    kinds = {}
    for i in sorted(statement):
        label, line, detail = nodes[i]
        found = kinds.setdefault(line, set())
        kind = kind_of(label, detail)
        if kind:
            found.add(kind)
    edges = {kind: set() for kind in EDGE_KINDS}
    flow = defaultdict(list)
    for joern_kind, a, b in data["edges"]:
        kind = JOERN_EDGES.get(joern_kind)
        if kind == "cfg":
            flow[a].append(b)
        elif kind and a in statement and b in statement and nodes[a][1] != nodes[b][1]:
            edges[kind].add((nodes[a][1], nodes[b][1]))
    for start in statement:
        stack, seen = list(flow[start]), set()
        while stack:
            node = stack.pop()
            if node in seen or node not in nodes:
                continue
            seen.add(node)
            if node in statement:
                if nodes[node][1] != nodes[start][1]:
                    edges["cfg"].add((nodes[start][1], nodes[node][1]))
            else:
                stack.extend(flow[node])
    return kinds, edges


def neighbourhood(changed, edges, hops):
    """{line: steps from the nearest changed line} for every line within `hops` steps, over all edges both ways."""
    around = defaultdict(set)
    for pairs in edges.values():
        for a, b in pairs:
            around[a].add(b)
            around[b].add(a)
    distance = {line: 0 for line in changed}
    frontier = sorted(changed)
    for step in range(1, hops + 1):
        reached = []
        for line in frontier:
            for other in sorted(around[line]):
                if other not in distance:
                    distance[other] = step
                    reached.append(other)
        frontier = reached
    return distance


def change_kinds(patch):
    """Per new path of a unified diff, its changed head lines as "added" or "modified". A block is a run of - and +
    lines with no unchanged line between them: its + lines are modified when it also removes lines, else added."""
    found = {}
    for section in re.split(r"(?m)^(?=diff --git )", patch or ""):
        if not section.startswith("diff --git "):
            continue
        new, in_hunk, head_no, plus, minus, marks = None, False, 0, [], False, {}
        for line in section.split("\n") + [" "]:          # an unchanged line at the end closes the last block
            if not in_hunk:
                if line.startswith("+++ "):
                    new = None if line[4:] == "/dev/null" else line[6:]
                elif line.startswith("rename to "):
                    new = line[10:]
            match = HUNK.match(line)
            if match or (in_hunk and line[:1] == " "):
                for n in plus:
                    marks[n] = "modified" if minus else "added"
                plus, minus = [], False
            if match:
                in_hunk, head_no = True, int(match.group(3))
                continue
            if not in_hunk or not line:
                continue
            if line[0] == "-":
                minus = True
            elif line[0] == "+":
                plus.append(head_no)
                head_no += 1
            elif line[0] == " ":
                head_no += 1
        if new:
            found[new] = marks
    return found


def owner_table(method):
    """For each file index, the method nodes' head spans from the smallest, and the file scope node."""
    spans, scopes = defaultdict(list), {}
    for i in range(int(method["num_nodes"])):
        f = int(method["file_index"][i])
        if method["x"][i][SCOPE_FLAG] == 1:
            scopes[f] = i
            continue
        start, end = int(method["span"][i][0]), int(method["span"][i][1])
        if start > 0 and end >= start:
            spans[f].append((end - start, start, end, i))
    for f in spans:
        spans[f].sort()
    return spans, scopes


def owner_of(table, file_index, line):
    """The innermost method node whose head span holds the line, else the file's scope node, else -1."""
    spans, scopes = table
    for _, start, end, i in spans.get(file_index, ()):
        if start <= line <= end:
            return i
    return scopes.get(file_index, -1)


def category(text):
    """What a changed line without a statement node is, judged by its text."""
    s = text.strip()
    if not s:
        return "blank"
    if s.startswith(("//", "/*", "*", "*/")):
        return "comment"
    if s.startswith(("import ", "package ")):
        return "import"
    if s.startswith("@"):
        return "annotation"
    if not re.search(r"[A-Za-z0-9_]", s):
        return "punctuation"
    return "other"


def pr_lines(joern_files, sources, table, hops):
    """
    The kept lines of one PR.

        joern_files   {file index: read_export's data for that file}
        sources       {file index: {"text": head lines, "changed": changed head lines, "marks": change_kinds' marks}}
        table         owner_table of the PR's method nodes

    Returns a dict: "keys" [(file index, line)] in order, "numbers" rows of COLUMNS, "texts", "method_index" (-1 for a
    line no method node holds), "edges" {kind: [(from, to)]} as positions in "keys", and "unmatched" [(file index, line,
    category)] for changed lines without a statement node.
    """
    line_kinds, line_edges = {}, {kind: set() for kind in EDGE_KINDS}
    for f, data in joern_files.items():
        kinds, edges = file_lines(data)
        for line, found in kinds.items():
            line_kinds[(f, line)] = found
        for kind in EDGE_KINDS:
            line_edges[kind].update(((f, a), (f, b)) for a, b in edges[kind])
    changed, unmatched = set(), []
    for f, source in sources.items():
        for n in sorted(source["changed"]):
            if (f, n) in line_kinds:
                changed.add((f, n))
            elif 0 < n <= len(source["text"]):
                unmatched.append((f, n, category(source["text"][n - 1])))
    distance = neighbourhood(changed, line_edges, hops)
    keys = sorted(distance)
    position = {key: i for i, key in enumerate(keys)}
    numbers, texts, owners = [], [], []
    for f, n in keys:
        mark = sources.get(f, {}).get("marks", {}).get(n)
        d = distance[(f, n)]
        row = [float((f, n) in changed), float(mark == "added"), float(mark == "modified"),
               float(d == 0), float(d == 1), float(d == 2)]
        row += [float(k in line_kinds[(f, n)]) for k in KINDS]
        numbers.append(row)
        text = sources.get(f, {}).get("text", [])
        texts.append(text[n - 1].strip() if 0 < n <= len(text) else "")
        owners.append(owner_of(table, f, n))
    edges = {kind: sorted((position[a], position[b]) for a, b in line_edges[kind] if a in position and b in position)
             for kind in EDGE_KINDS}
    return {"keys": keys, "numbers": numbers, "texts": texts, "method_index": owners, "edges": edges,
            "unmatched": unmatched}
