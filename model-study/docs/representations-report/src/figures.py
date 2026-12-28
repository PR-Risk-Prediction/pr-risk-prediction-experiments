"""Figures for the code representations report. Each function returns one SVG string.

Every figure is drawn 1000 units wide (tools/report_kit/SKILL.md). The charts read their numbers from the committed
scores (model-study/results/*/summary.json), and the line example is computed by code-lines' own rules from the real
Joern export the tests use (model-study/tests/fixtures/code-lines), so no number is typed in twice.

Colours keep one meaning in every figure: green for code (files, methods, lines and their edges), amber for process
(authors, commits), blue for the PR node and for candidate models, grey for references and inputs built elsewhere.
"""
import json
import math
import os
import sys

from svglib import (
    AMBER,
    BLUE,
    BLUE_D,
    BLUE_T,
    BS,
    DARK,
    FAINT,
    GREEN,
    GREEN_D,
    GREEN_T,
    INK,
    INK2,
    LINE,
    LS,
    MUTED,
    NS,
    TS,
    Diagram,
    hv,
    tw,
)

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.normpath(os.path.join(HERE, "..", "..", ".."))           # model-study/
RESULTS = os.path.join(STUDY, "results")
LINES_CODE = os.path.join(STUDY, "representations", "code-lines")
FIXTURE = os.path.join(STUDY, "tests", "fixtures", "code-lines")
GREY = "#9aa5b1"
GREEN_TT = "#f4faf7"
GREEN_M = "#cfe9db"


# --------------------------------------------------------------------------- the scores
CELLS = [  # (id, experiment, cell, family) in the order of the tracker
    ("R1", "code-512", "size-only", "ref"), ("R2", "code-512", "lr-41", "ref"), ("R3", "code-512", "xgb-41", "ref"),
    ("R4", "code-512", "files128-pr_only", "ref"),
    ("F1", "code-512", "files128-per_type", "raw"), ("F2", "code-512", "files512-pr_only", "raw"),
    ("F3", "code-512", "files512-per_type", "raw"),
    ("S1", "code-512", "files128-pr_only-std", "std"), ("S2", "code-512", "files128-per_type-std", "std"),
    ("S3", "code-512", "files512-pr_only-std", "std"), ("S4", "code-512", "files512-per_type-std", "std"),
    ("M1", "code-methods", "methods-pr_only-3", "method"), ("M2", "code-methods", "methods-pr_only-4", "method"),
    ("M3", "code-methods", "methods-per_type-2", "method"), ("M4", "code-methods", "methods-per_type-3", "method"),
    ("G1", "code-graphs", "pdg-per_type-2", "line"), ("G2", "code-graphs", "pdg-per_type-3", "line"),
    ("G3", "code-graphs", "dfg-per_type-2", "line"), ("G4", "code-graphs", "dfg-per_type-3", "line"),
    ("G5", "code-graphs", "cfg-per_type-2", "line"), ("G6", "code-graphs", "cfg-per_type-3", "line"),
]
NAMES = {
    "R1": "logistic regression, size", "R2": "logistic regression, 41 inputs", "R3": "XGBoost, 41 inputs",
    "R4": "GNN, files 128, PR node", "F1": "files 128, every type", "F2": "files 512, PR node",
    "F3": "files 512, every type", "S1": "files 128, PR node, std", "S2": "files 128, every type, std",
    "S3": "files 512, PR node, std", "S4": "files 512, every type, std", "M1": "methods, PR node, 3 layers",
    "M2": "methods, PR node, 4 layers", "M3": "methods, every type, 2 layers", "M4": "methods, every type, 3 layers",
    "G1": "PDG, 2 layers", "G2": "PDG, 3 layers", "G3": "DFG, 2 layers", "G4": "DFG, 3 layers",
    "G5": "CFG, 2 layers", "G6": "CFG, 3 layers",
}
_summaries = {}


def summary(experiment):
    if experiment not in _summaries:
        with open(os.path.join(RESULTS, experiment, "summary.json"), encoding="utf-8") as f:
            _summaries[experiment] = json.load(f)
    return _summaries[experiment]


def score(experiment, cell):
    """(mean validation ROC-AUC, its standard deviation over seeds, share of validation flags the code check flips)."""
    c = summary(experiment)["cells"][cell]
    flips = c.get("code_check") or {}
    share = (sum(r["flips"] for r in flips.values()) / sum(r["n"] for r in flips.values())) if flips else None
    return c["val"]["roc_auc"]["mean"], c["val"]["roc_auc"].get("sd") or 0.0, share


def bar(experiment):
    """The bar of an experiment's rule: its best reference plus the minimum gain."""
    s = summary(experiment)
    refs = s["selection"]["references"]
    return max(s["cells"][r]["val"]["roc_auc"]["mean"] for r in refs) + s["selection"]["min_gain"]


# --------------------------------------------------------------------------- 1. the build chain
def fig_chain():
    d = Diagram()
    w, gap = 172, 35
    xs = [i * (w + gap) for i in range(5)]
    main = [
        ("graphs-128", "prgraph: config E, read in place. PR, author, commit and file nodes", "trains R4, F1, S1, S2"),
        ("graphs-512", "file-diff: each file diff embedded again at 512 tokens", "trains F2, F3, S3, S4"),
        ("graphs-methods", "method-diff: S9's method nodes, each with its own diff, no AST", "trains M1 to M4"),
        ("lines", "code-lines: Joern on the head files, line nodes and all three edge kinds", "a store, not a graph"),
    ]
    variants = [("graphs-pdg", "CDG and DDG", "trains G1, G2"), ("graphs-dfg", "DDG only", "trains G3, G4"),
                ("graphs-cfg", "CFG only", "trains G5, G6")]
    h = max(d.measure(w, t, b, n) for t, b, n in main)
    hv_ = max(d.measure(w, t, f"code-graph: the method graph, its lines and {b}", n) for t, b, n in variants)
    vgap = 16
    total = 3 * hv_ + 2 * vgap
    top = max(0.0, total / 2 - h / 2)                           # the main row is centred on the variants
    boxes = []
    for i, (t, b, n) in enumerate(main):
        boxes.append(d.box(xs[i], top, w, t, b, n, kind="line" if t == "lines" else "blue", h=h,
                           dashed=t == "lines"))
    for a, b in zip(boxes, boxes[1:], strict=False):
        d.arrow([a.r(), b.l()])
    vy = top + h / 2 - total / 2
    trunk = xs[4] - gap / 2
    for j, (t, b, n) in enumerate(variants):
        v = d.box(xs[4], vy + j * (hv_ + vgap), w, t, f"code-graph: the method graph, its lines and {b}", n,
                  kind="blue", h=hv_)
        d.arrow(hv(boxes[3].r(), v.l(), xm=trunk))
    hs = d.measure(w, "kafka_S9", "Stage 2's graphs: methods and AST, no CodeBERT", "an input, built elsewhere")
    s9 = d.box(xs[1], top + h + 34, w, "kafka_S9", "Stage 2's graphs: methods and AST, no CodeBERT",
               "an input, built elsewhere", kind="grey", h=hs)
    d.arrow([s9.r(), (xs[2] - gap / 2, s9.cy), (xs[2] - gap / 2, boxes[2].bottom - 18), (xs[2], boxes[2].bottom - 18)])
    return d.svg()


# --------------------------------------------------------------------------- 2. the schema
def fig_schema():
    """The node types of a line graph, top to bottom towards the PR node, where the readout starts."""
    d = Diagram()
    w, gap = 400, 60
    rows = [("line (stmt)", "21 numbers, and CodeBERT of the line's text at 64 tokens",
             "in graphs-pdg, graphs-dfg and graphs-cfg", "green"),
            ("method", "39 numbers, and CodeBERT of the method's diff at 512 tokens",
             "in graphs-methods and the line graphs", "green"),
            ("file", "10 numbers, and CodeBERT of the file's diff at 128 or 512 tokens", "in every version", "green"),
            ("commit", "10 numbers, and CodeBERT of the commit message at 128 tokens", "in every version", "amber"),
            ("PR", "13 numbers, and CodeBERT of the title and body at 128 tokens",
             "in every version; the prediction is read here", "blue")]
    h = max(d.measure(w, t, b, n) for t, b, n, _ in rows)
    boxes, y = [], 0.0
    for t, b, n, k in rows:
        boxes.append(d.box(0, y, w, t, b, n, kind=k, h=h))
        y += h + gap
    for a, b, text in zip(boxes, boxes[1:], ["in_method", "part_of", "modified_by", "belongs_to"], strict=False):
        d.arrow([a.b(), b.t()])
        d.label(a.cx + 12, (a.bottom + b.y) / 2 + 5, text, color=INK2, anchor="start", bg=None)
    for box, text in ((boxes[0], "cfg, cdg or ddg: the variant's line edges"),
                      (boxes[2], "relates_to: files in the same folder")):
        xr, y1, y2 = box.right, box.y + box.h * 0.3, box.y + box.h * 0.7
        d.raw(f'<path d="M{xr:.1f},{y1:.1f} C{xr + 64:.1f},{y1 - 12:.1f} {xr + 64:.1f},{y2 + 12:.1f} {xr + 4:.1f},'
              f'{y2:.1f}" fill="none" stroke="{GREEN}" stroke-width="1.5" marker-end="url(#{d._marker(GREEN)})"/>',
              layer="arrow")
        d.text(xr + 76, box.cy + 5, text, size=NS, color=GREEN_D)
    commit, pr = boxes[3], boxes[4]
    ha = d.measure(300, "author", "8 numbers, no text", "in every version")
    author = d.box(600, (commit.cy + pr.cy) / 2 - ha / 2, 300, "author", "8 numbers, no text", "in every version",
                   kind="amber", h=ha)
    trunk = (commit.right + author.x) / 2
    d.arrow(hv(author.l(-14), commit.r(), xm=trunk), color=AMBER)
    d.arrow(hv(author.l(14), pr.r(), xm=trunk), color=AMBER)
    d.label(trunk + 10, commit.cy + 22, "authored", color=AMBER, anchor="start", bg=None)
    d.label(trunk + 10, pr.cy - 12, "created", color=AMBER, anchor="start", bg=None)
    return d.svg()


# --------------------------------------------------------------------------- 3. how much of the diffs CodeBERT reads
def fig_window():
    d = Diagram()
    d.caps(0, 14, "Share of the diff text CodeBERT reads, measured on Kafka")
    rows = [("File diffs, 128-token window", 11, "graphs-128", "median 449 tokens; 89% are longer than 128"),
            ("File diffs, 512-token window", 33, "graphs-512", "46% are longer than 512"),
            ("Method diffs, 512-token window", 73, "graphs-methods", "median 168 tokens; 14% are longer than 512")]
    x0, scale, y = 330, 6.2, 48
    for label, value, version, note in rows:
        d.text(x0 - 16, y + 17, label, size=BS, weight=600, color=INK, anchor="end")
        d.text(x0 - 16, y + 37, version, size=NS, color=MUTED, anchor="end")
        d.rect(x0, y, 100 * scale, 30, GREEN_TT, LINE, r=4)
        d.rect(x0, y, value * scale, 30, GREEN, r=4)
        d.text(x0 + value * scale + 10, y + 21, f"{value}%", size=BS, weight=700, color=GREEN_D)
        d.text(x0, y + 50, note, size=NS, color=MUTED)
        y += 78
    return d.svg()


# --------------------------------------------------------------------------- 4. line nodes of one method
def line_example():
    """The `sum` method of the test fixture: its line nodes, edges and distances, by code-lines' own rules."""
    if LINES_CODE not in sys.path:
        sys.path.insert(0, LINES_CODE)
    import lines as L
    rows, keep = [], False
    with open(os.path.join(FIXTURE, "export.tsv"), encoding="utf-8") as f:
        for row in f.read().splitlines():
            if row.startswith("M\t"):
                keep = row.split("\t")[2] == "p1/0/Foo.java"
            if keep:
                rows.append(row)
    kinds, edges = L.file_lines(L.read_export(rows)["p1/0/Foo.java"])
    with open(os.path.join(FIXTURE, "Foo.java"), encoding="utf-8") as f:
        source = f.read().split("\n")
    changed = {12}
    lifted = {k: {((0, a), (0, b)) for a, b in v} for k, v in edges.items()}
    distance = L.neighbourhood({(0, n) for n in changed}, lifted, 2)
    return source, kinds, edges, {n: dd for (_, n), dd in distance.items()}


def fig_lines():
    source, kinds, edges, distance = line_example()
    first, last = 5, 16
    d = Diagram()
    row, top = 30, 74
    y = {n: top + (n - first) * row + row / 2 for n in range(first, last + 1)}
    tracks = [("cfg", "CFG", ("control", "flow"), 600), ("cdg", "CDG", ("control", "dependence"), 735),
              ("ddg", "DDG", ("data", "dependence"), 870)]
    for _kind, short, words, x0 in tracks:
        d.text(x0, 18, short, size=TS, weight=700, color=GREEN_D)
        d.text(x0, 38, words[0], size=NS, color=MUTED)
        d.text(x0, 56, words[1], size=NS, color=MUTED)
    d.text(0, 18, "The sum method, if line 12 is the changed line", size=TS, weight=700, color=INK)
    d.text(0, 40, "shade: steps from the change, 0 to 2. Grey: not a line node", size=NS, color=MUTED)
    shade = {0: GREEN_M, 1: GREEN_T, 2: GREEN_TT}
    for n in range(first, last + 1):
        text = source[n - 1]
        indent = (len(text) - len(text.lstrip(" "))) // 4 - 1
        node = n in kinds
        if node:
            d.rect(0, y[n] - row / 2 + 1, 575, row - 2, shade[distance[n]], r=4)
        d.text(34, y[n] + 5.5, str(n), size=NS, color=INK2 if node else FAINT, anchor="end")
        d.text(56, y[n] + 5.5, str(distance[n]) if node else "", size=NS, weight=700, color=GREEN_D)
        d.text(84 + 24 * max(indent, 0), y[n] + 5.5, text.strip(), size=BS, color=INK if node else FAINT)
    for kind, _, _, x0 in tracks:
        for n in kinds:
            d.circle(x0, y[n], 3.2, GREEN_D)
        for a, b in sorted(edges[kind]):
            if a == b:
                continue
            bulge = 14 + 11 * math.sqrt(abs(b - a))
            d.raw(f'<path d="M{x0 + 4:.1f},{y[a]:.1f} C{x0 + bulge:.1f},{y[a]:.1f} {x0 + bulge:.1f},{y[b]:.1f} '
                  f'{x0 + 5:.1f},{y[b]:.1f}" fill="none" stroke="{GREEN_D}" stroke-width="1.4" '
                  f'marker-end="url(#{d._marker(GREEN_D)})"/>', layer="arrow")
    d._ext(y[last] + row / 2)
    return d.svg()


# --------------------------------------------------------------------------- 5. changed lines with and without a node
CHANGED_LINES = [  # code-lines build.json of the full run (23 December 2026): changed head lines of Java files
    ("has a statement node: a line node", 456424, GREEN),
    ("comment", 111905, GREY), ("blank", 87116, GREY), ("punctuation, such as braces", 69673, GREY),
    ("import or package", 51451, GREY), ("looks like code, but no node", 51014, AMBER), ("annotation", 3389, GREY),
]


def fig_changed():
    d = Diagram()
    total = sum(n for _, n, _ in CHANGED_LINES)
    d.caps(0, 14, f"The {total:,} changed head lines of Java files in Kafka's 4,395 PRs")
    x0, scale, y = 330, 1150, 40
    for label, n, colour in CHANGED_LINES:
        share = n / total
        d.text(x0 - 16, y + 18, label, size=BS, weight=600 if colour != GREY else 400, color=INK, anchor="end")
        d.rect(x0, y, max(share * scale, 2), 26, colour, r=4)
        if share * scale > 400:                         # a long bar holds its own label
            d.text(x0 + 12, y + 18, f"{share:.1%}  ({n:,})", size=NS, weight=600, color="#ffffff")
        else:
            d.text(x0 + share * scale + 10, y + 18, f"{share:.1%}  ({n:,})", size=NS, color=INK2)
        y += 36
    return d.svg()


# --------------------------------------------------------------------------- 6. validation ROC-AUC against the bars
GROUPS = [("References", None, ["R1", "R2", "R3", "R4"]),
          ("Phase 4: file diffs, raw and standardised", "code-512", ["F1", "F2", "F3", "S1", "S2", "S3", "S4"]),
          ("Phase 5: method nodes", "code-methods", ["M1", "M2", "M3", "M4"]),
          ("Phase 6: line graphs", "code-graphs", ["G1", "G2", "G3", "G4", "G5", "G6"])]
FAMILY = {"ref": (GREY, "#c7ced6"), "raw": ("#8bb8dc", BLUE_T), "std": (BLUE, BLUE_T), "method": (BLUE_D, BLUE_T),
          "line": (GREEN, GREEN_T)}


def fig_auc():
    d = Diagram()
    lo, hi, x0, x1 = 0.735, 0.805, 330, 990
    px = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    found = {i: (exp, cell, fam) for i, exp, cell, fam in CELLS}
    y, rowh = 30, 25
    ticks_top = y
    for title, experiment, ids in GROUPS:
        d.caps(0, y + 10, title, color=INK2)
        y += 24
        start = y
        for i in ids:
            exp, cell, fam = found[i]
            mean, sd, _ = score(exp, cell)
            colour = FAMILY[fam][0]
            d.text(0, y + 6, i, size=NS, weight=700, color=INK)
            d.text(36, y + 6, NAMES[i], size=NS, color=INK2)
            if sd:
                d.raw(f'<line x1="{px(mean - sd):.1f}" y1="{y:.1f}" x2="{px(mean + sd):.1f}" y2="{y:.1f}" '
                      f'stroke="{colour}" stroke-width="2"/>')
            d.circle(px(mean), y, 5.5, colour)
            d.text(px(mean + sd) + 9, y + 5, f"{mean:.3f}", size=LS, color=INK2)
            y += rowh
        if experiment:
            b = bar(experiment)
            d.raw(f'<line x1="{px(b):.1f}" y1="{start - 14:.1f}" x2="{px(b):.1f}" y2="{y - rowh + 10:.1f}" '
                  f'stroke="{DARK}" stroke-width="1.4" stroke-dasharray="5 4"/>')
            d.label(px(b), start - 18, f"bar {b:.3f}", color=DARK, weight=700)
        y += 10
    for t in (0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.80):
        d.raw(f'<line x1="{px(t):.1f}" y1="{ticks_top:.1f}" x2="{px(t):.1f}" y2="{y - 6:.1f}" stroke="{LINE}" '
              f'stroke-width="1"/>', layer="panel")
        d.text(px(t), y + 12, f"{t:.2f}", size=LS, color=MUTED, anchor="middle")
    d.text((x0 + x1) / 2, y + 34, "validation ROC-AUC: mean over 3 seeds, the line spans one standard deviation",
           size=NS, color=MUTED, anchor="middle")
    return d.svg()


# --------------------------------------------------------------------------- 7. reading the code against predicting
OFFSETS = {"R4": (10, -2, "start", "R4, F1"), "F1": None, "F2": (10, 4, "start", None), "F3": (10, -6, "start", None),
           "S1": (9, -8, "start", None), "S2": (-9, -8, "end", None), "S3": (-9, -8, "end", None),
           "S4": (-9, 14, "end", None), "M1": (-9, -6, "end", None), "M2": (9, 14, "start", None),
           "M3": (9, 15, "start", None), "M4": (-9, -6, "end", None), "G1": (9, 5, "start", None),
           "G2": (9, -6, "start", None), "G3": (9, 5, "start", None), "G4": (9, 5, "start", None),
           "G5": (-9, -8, "end", None), "G6": (-9, 5, "end", None)}


def fig_use():
    d = Diagram()
    x0, x1, y0, y1 = 90, 980, 30, 400
    xlo, xhi, ylo, yhi = 0.0, 0.30, 0.745, 0.785
    px = lambda v: x0 + (v - xlo) / (xhi - xlo) * (x1 - x0)  # noqa: E731
    py = lambda v: y1 - (v - ylo) / (yhi - ylo) * (y1 - y0)  # noqa: E731
    for t in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        d.raw(f'<line x1="{px(t):.1f}" y1="{y0:.1f}" x2="{px(t):.1f}" y2="{y1:.1f}" stroke="{LINE}"/>', layer="panel")
        d.text(px(t), y1 + 22, f"{t:.0%}", size=LS, color=MUTED, anchor="middle")
    for t in (0.75, 0.76, 0.77, 0.78):
        d.raw(f'<line x1="{x0:.1f}" y1="{py(t):.1f}" x2="{x1:.1f}" y2="{py(t):.1f}" stroke="{LINE}"/>', layer="panel")
        d.text(x0 - 10, py(t) + 5, f"{t:.2f}", size=LS, color=MUTED, anchor="end")
    lr, _, _ = score("code-512", "lr-41")
    d.raw(f'<line x1="{x0:.1f}" y1="{py(lr):.1f}" x2="{x1:.1f}" y2="{py(lr):.1f}" stroke="{INK2}" stroke-width="1.3" '
          f'stroke-dasharray="5 4"/>')
    d.label(x0 + 8, py(lr) + 20, f"R2, logistic regression on the 41 inputs: {lr:.3f}", color=INK2, anchor="start")
    for i, exp, cell, fam in CELLS:
        if fam == "ref" and i != "R4":
            continue
        mean, _, share = score(exp, cell)
        colour = FAMILY["ref" if i == "R4" else fam][0]
        d.circle(px(share), py(mean), 6, colour, "#ffffff", sw=1.5)
        spec = OFFSETS.get(i)
        if spec:
            dx, dy, anchor, text = spec
            d.text(px(share) + dx, py(mean) + dy, text or i, size=LS, weight=700, color=INK, anchor=anchor)
    d.text((x0 + x1) / 2, y1 + 46, "share of validation decisions that change when the code text is blanked out",
           size=NS, color=MUTED, anchor="middle")
    d.text(x0 - 10, y0 - 12, "validation ROC-AUC", size=NS, color=MUTED, anchor="start")
    legend = [("raw embeddings", FAMILY["raw"][0]), ("files, standardised", FAMILY["std"][0]),
              ("method nodes", FAMILY["method"][0]), ("line graphs", FAMILY["line"][0])]
    lx = x0 + 10
    for text, colour in legend:
        d.circle(lx + 6, y1 + 74, 6, colour)
        d.text(lx + 18, y1 + 79, text, size=NS, color=INK2)
        lx += 34 + tw(text, NS)
    return d.svg()


# content.html places a figure with <!--FIG:name-->, using these names
FIGURES = {
    "chain": fig_chain,
    "schema": fig_schema,
    "window": fig_window,
    "lines": fig_lines,
    "changed": fig_changed,
    "auc": fig_auc,
    "use": fig_use,
}
