"""Figures for the counterfactual results report on the Kafka development model.

Drawn with the kit's svglib, 1000 units wide. The numbers are copied from the scoring run of 14 December
2026 (python -m cfstudy score scoring/kafka-dev.toml, tables in cf-study/runs/scores/kafka-dev/), so the
report builds without the run folder. Rerun the scoring and update them together.
"""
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
    INK,
    INK2,
    LINE,
    MUTED,
    NS,
    WHITE,
    Diagram,
)


def line(d, x1, y1, x2, y2, color=INK, width=1.6, dash=None):
    dashed = f' stroke-dasharray="{dash}"' if dash else ""
    d.raw(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
          f'stroke-width="{width}"{dashed}/>')


def mix(color, t):
    """color blended with white: t = 0 gives white, t = 1 the color."""
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#{:02x}{:02x}{:02x}".format(*(round(255 + (c - 255) * t) for c in (r, g, b)))


# --------------------------------------------------------------------------- 1
def fig_graph():
    """The PR graph: four node types and the six relation families an edge method may remove."""
    d = Diagram()
    w = 250
    spec = [
        ("author", 0, "Author", "8 numbers: history in the project", "amber"),
        ("pr", 375, "PR", "13 numbers and a text embedding. The score is read here", "blue"),
        ("similar", 750, "Similar PR", "a related PR; no test PR has one", "grey"),
    ]
    h1 = max(d.measure(w, title, body) for _, _, title, body, _ in spec)
    nodes = {key: d.box(x, 0, w, title, body, kind=kind, h=h1) for key, x, title, body, kind in spec}
    h2 = d.measure(w, "Commit", "10 numbers and a message embedding")
    y2 = nodes["pr"].bottom + 90
    nodes["commit"] = d.box(375, y2, w, "Commit", "10 numbers and a message embedding", kind="grey", h=h2)
    h3 = d.measure(w, "File", "10 numbers and a code embedding")
    y3 = nodes["commit"].bottom + 90
    nodes["file_a"] = d.box(150, y3, w, "File", "10 numbers and a code embedding", kind="green", h=h3)
    nodes["file_b"] = d.box(600, y3, w, "File", "10 numbers and a code embedding", kind="green", h=h3)
    a, p, s, c, fa, fb = (nodes[k] for k in ("author", "pr", "similar", "commit", "file_a", "file_b"))
    d.arrow([a.r(), p.l()])
    d.label((a.right + p.x) / 2, p.cy - 14, "created")
    d.arrow([s.l(), p.r()])
    d.label((p.right + s.x) / 2, p.cy - 14, "similar to")
    d.arrow([c.t(), p.b()])
    d.label(p.cx, (p.bottom + c.y) / 2 + 5, "belongs to")
    d.arrow([a.b(), (a.cx, c.cy), c.l()])         # straight down, then straight into the commit's side
    d.label((a.cx + c.x) / 2, c.cy - 14, "authored")
    ym = (c.bottom + fa.y) / 2
    d.arrow([(fa.cx, fa.y), (fa.cx, ym), (c.cx - 50, ym), (c.cx - 50, c.bottom)])
    d.arrow([(fb.cx, fb.y), (fb.cx, ym), (c.cx + 50, ym), (c.cx + 50, c.bottom)])
    d.label(c.cx, ym + 5, "modified by")
    d.arrow([fa.r(), fb.l()])
    d.label((fa.right + fb.x) / 2, fa.cy - 14, "relates to")
    return d.svg()


# --------------------------------------------------------------------------- 2
VALIDITY = [  # method, flips of 313, validity, 95% Wilson interval (summary.csv)
    ("CF² + inputs", 313, 1.000, 0.988, 1.000),
    ("CF²", 101, 0.323, 0.273, 0.376),
    ("OBS/OFS", 79, 0.252, 0.207, 0.303),
    ("CFExplainer", 61, 0.195, 0.155, 0.242),
    ("MLM text", 7, 0.022, 0.011, 0.045),
    ("MLM code", 0, 0.000, 0.000, 0.012),
]


def fig_validity():
    d = Diagram()
    x0, span, row, top = 170, 580, 46, 34
    d.caps(0, 14, "Share of the 313 flagged PRs each method flips, with its 95% interval")
    bottom = top + row * len(VALIDITY)
    for t in (0, 25, 50, 75, 100):
        x = x0 + span * t / 100
        line(d, x, top - 4, x, bottom, LINE, 1, "4 4")
        d.text(x, bottom + 22, f"{t}%", size=NS, color=MUTED, anchor="middle")
    for i, (name, flips, value, low, high) in enumerate(VALIDITY):
        cy = top + i * row + row / 2
        d.text(x0 - 14, cy + 6, name, size=BS, weight=600, color=INK, anchor="end")
        if value > 0:
            d.rect(x0, cy - 13, span * value, 26, BLUE, None, r=4)
        lo, hi = x0 + span * low, x0 + span * high
        line(d, lo, cy, hi, cy)
        for x in (lo, hi):
            line(d, x, cy - 8, x, cy + 8)
        d.text(x0 + span + 26, cy + 6, f"{value * 100:.1f}%", size=BS, weight=600, color=INK)
        d.text(x0 + span + 104, cy + 6, f"{flips} of 313", size=NS, color=MUTED)
    return d.svg()


# --------------------------------------------------------------------------- 3
LABELS = [  # method, validity on true defects (229), flips, on false alarms (84), flips (by_label.csv)
    ("CF² + inputs", 1.000, 229, 1.000, 84),
    ("CF²", 0.271, 62, 0.464, 39),
    ("OBS/OFS", 0.227, 52, 0.321, 27),
    ("CFExplainer", 0.162, 37, 0.286, 24),
    ("MLM text", 0.022, 5, 0.024, 2),
]


def fig_labels():
    d = Diagram()
    d.caps(0, 14, "Share of flagged PRs flipped, by label")
    d.rect(560, 2, 16, 16, DARK, None, r=3)
    d.text(584, 16, "true defects (229 PRs)", size=NS, color=INK2)
    d.rect(780, 2, 16, 16, FAINT, None, r=3)
    d.text(804, 16, "false alarms (84 PRs)", size=NS, color=INK2)
    base, scale, slot, bw = 60 + 200, 200, 200, 62
    line(d, 0, base - scale / 2, 1000, base - scale / 2, LINE, 1, "4 4")
    d.label(998, base - scale / 2 + 5, "50%", color=MUTED, anchor="end", size=NS)
    for i, (name, td, n_td, fa, n_fa) in enumerate(LABELS):
        x = slot * i + (slot - 2 * bw - 10) / 2
        for j, (value, n, color) in enumerate(((td, n_td, DARK), (fa, n_fa, FAINT))):
            bx = x + j * (bw + 10)
            height = max(value * scale, 1.5)
            d.rect(bx, base - height, bw, height, color, None, r=3)
            d.text(bx + bw / 2, base - height - 8, f"{value * 100:.0f}%", size=NS, weight=600, color=INK,
                   anchor="middle")
            d.text(bx + bw / 2, base + 20, f"{n} flips", size=NS - 1, color=MUTED, anchor="middle")
        d.text(slot * i + slot / 2, base + 44, name, size=BS, weight=600, color=INK2, anchor="middle")
    line(d, 0, base, 1000, base, INK2, 1.2)
    return d.svg()


# --------------------------------------------------------------------------- 4
KIND_COLUMNS = [("Code", "itself", GREEN), ("Change size", "and shape", INK2), ("Author", "", AMBER),
                ("PR text", "", AMBER), ("Other", "process", AMBER), ("Links", "", BLUE),
                ("Author-PR", "link", AMBER)]
FLIP_ROWS = [  # method, flips, share of flips that change each kind (actionability.csv, all PRs)
    ("CF²", 101, [0, 0, .99, 0, 0, 1.0, .99]),
    ("CF² + inputs", 313, [0, .997, .981, 1.0, .827, .77, .974]),
    ("CFExplainer", 61, [0, 0, .902, 0, 0, .492, .77]),
    ("OBS/OFS", 79, [0, 0, .81, 0, 0, .443, .759]),
    ("MLM text", 7, [0, 0, 0, 1.0, 0, 0, 0]),
    ("MLM code", 0, None),
]
ATTRIBUTION_ROWS = [  # method, mean share of the positive attribution (actionability.csv, all PRs)
    ("LIME", [.001, .33, .183, .338, .095, .052, None]),
    ("KernelSHAP", [0, .329, .182, .343, .097, .049, None]),
]


def fig_kinds():
    d = Diagram()
    x0, cw, ch, gap = 190, 115, 38, 5
    for i, (first, second, _) in enumerate(KIND_COLUMNS):
        cx = x0 + i * cw + cw / 2
        d.text(cx, 16, first, size=NS, weight=600, color=INK2, anchor="middle")
        if second:
            d.text(cx, 34, second, size=NS, weight=600, color=INK2, anchor="middle")

    def cells(y, values):
        for i, value in enumerate(values):
            x = x0 + i * cw + gap / 2
            color = KIND_COLUMNS[i][2]
            if value is None:
                d.rect(x, y, cw - gap, ch, WHITE, LINE, sw=1, r=5)
                d.text(x + (cw - gap) / 2, y + ch / 2 + 5, "n/a", size=NS, color=FAINT, anchor="middle")
                continue
            fill = mix(color, 0.12 + 0.88 * value) if value > 0 else WHITE
            d.rect(x, y, cw - gap, ch, fill, None if value > 0 else LINE, sw=1, r=5)
            text = "0" if value == 0 else ("<1%" if value < 0.005 else f"{value * 100:.0f}%")
            d.text(x + (cw - gap) / 2, y + ch / 2 + 5, text, size=NS, weight=600,
                   color=WHITE if value > 0.55 else (INK if value > 0 else FAINT), anchor="middle")

    y = 58
    d.caps(0, y + 10, "Counterfactuals: share of the flips that change this kind of input")
    y += 22
    for name, flips, values in FLIP_ROWS:
        d.text(0, y + ch / 2 + 1, name, size=BS, weight=600, color=INK)
        d.text(0, y + ch / 2 + 18, f"{flips} flips", size=NS - 1, color=MUTED)
        if values is None:
            d.rect(x0 + gap / 2, y, cw * len(KIND_COLUMNS) - gap, ch, WHITE, LINE, sw=1, r=5, dashed=True)
            d.text(x0 + cw * len(KIND_COLUMNS) / 2, y + ch / 2 + 5, "no flips, so nothing to count", size=NS,
                   color=MUTED, anchor="middle")
        else:
            cells(y, values)
        y += ch + 8
    y += 14
    d.caps(0, y + 10, "Attributions: share of the attribution that raises the score")
    y += 22
    for name, values in ATTRIBUTION_ROWS:
        d.text(0, y + ch / 2 + 6, name, size=BS, weight=600, color=INK)
        cells(y, values)
        y += ch + 8
    return d.svg()


# --------------------------------------------------------------------------- 5
def fig_window():
    d = Diagram()
    d.caps(0, 14, "One file's diff, as the model reads it")
    lengths = [180, 150, 210, 120, 190, 160, 140, 200, 110, 170, 210, 150, 130, 190, 170, 120, 200, 140, 180,
               160, 110, 150]
    fixed = {11, 12, 17}
    top, step = 36, 13
    d.rect(-4, top - 6, 222, 7 * step + 6, BLUE_T, BLUE, sw=1.2, r=5)
    for i, length in enumerate(lengths):
        y = top + i * step
        color = BLUE if i < 7 else (GREEN if i in fixed else LINE)
        d.rect(4, y, length, 7, color, None, r=2)
    d.text(236, top + 3 * step + 6, "read by the model:", size=NS, color=BLUE_D)
    d.text(236, top + 3 * step + 24, "128 tokens, about 7 lines", size=NS, color=BLUE_D)
    d.text(236, top + 12 * step + 6, "lines a later fix", size=NS, color=GREEN_D)
    d.text(236, top + 12 * step + 24, "changed: never read", size=NS, color=GREEN_D)
    d.text(236, top + 20 * step + 6, "the rest is cut", size=NS, color=MUTED)
    bars = [  # label, part, whole, color (windows.csv and code_windows.jsonl)
        ("Lines a later fix changed that the model reads", 231, 5398, GREEN),
        ("Flagged true defects with any such line read", 93, 220, GREEN),
        ("Their files cut at the 128-token limit", 3770, 4271, BLUE),
    ]
    x0, width = 520, 480
    d.caps(x0, 14, "Across 220 flagged true defects")
    y = 44
    for label, part, whole, color in bars:
        d.text(x0, y, label, size=NS, weight=600, color=INK2)
        d.text(x0 + width, y + 22, f"{part:,} of {whole:,} ({part / whole * 100:.1f}%)", size=NS, color=INK,
               anchor="end")
        d.rect(x0, y + 32, width, 22, mix(color, 0.15), None, r=4)
        d.rect(x0, y + 32, max(width * part / whole, 3), 22, color, None, r=4)
        y += 92
    return d.svg()


FIGURES = {"graph": fig_graph, "validity": fig_validity, "labels": fig_labels, "kinds": fig_kinds,
           "window": fig_window}
