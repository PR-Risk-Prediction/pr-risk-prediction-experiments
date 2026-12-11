"""Figures for the counterfactual methods report.

Our own figures are drawn with svglib, 1000 units wide. Diagrams reproduced from the papers are images
cropped by paper_figs.py into paper_figs/, credited in their captions in content.html.
"""
from svglib import Diagram, hv, esc, INK, INK2, BLUE, BLUE_D, GREEN_D, AMBER_D, MUTED, TS, BS


def paper(name, width):
    """An image cropped from a paper. The path is relative to build/, where the report HTML lives."""
    return lambda: (f'<img src="../paper_figs/{name}.png" alt="{name}" '
                    f'style="display:block;width:{width}%;margin:0 auto">')


# ----------------------------------------------------------------------------- running example
def fig_example():
    """The statement graph of the running example: one compact row per line in code order, control
    dependence on the left, data dependence on the right, so no arrow crosses another."""
    d = Diagram()
    lines = [
        ("Line 2", "len = strlen(src)", "white"),
        ("Line 3", "if (len > n)", "green"),
        ("Line 4", "return -1", "white"),
        ("Line 5", "memcpy(dst, src, len + 1)", "white"),
        ("Line 6", "return len", "white"),
    ]
    x, w, gap, y0 = 330, 340, 16, 34
    h = d.measure(w, "Line 5")
    boxes = []
    for i, (t, code, kind) in enumerate(lines):
        b = d.box(x, y0 + i * (h + gap), w, kind=kind, h=h)
        base = b.cy + TS * 0.355
        d.text(x + 14, base, t, size=TS, weight=600, color=GREEN_D if kind == "green" else INK)
        d.raw(f'<text x="{x + 86}" y="{base:.1f}" font-size="{BS}" font-family="Consolas, \'Cascadia Mono\', '
              f'monospace" fill="{INK2}">{esc(code)}</text>')
        boxes.append(b)
    l2, l3, l4, l5, l6 = boxes
    # data dependence (len flows from line 2), dashed blue, on the right
    for target, lane in ((l3, 700), (l5, 740), (l6, 780)):
        d.arrow(hv(l2.r(), target.r(), xm=lane), color=BLUE, dashed=True)
    d.label(800, l2.cy + 5, "data dependence (len)", color=BLUE_D, anchor="start", weight=600)
    d.label(800, l3.cy + 5, "the real fix changes this line", color=GREEN_D, anchor="start")
    d.label(800, l5.cy + 5, "the overflow happens here", color=AMBER_D, anchor="start")
    # control dependence (lines 4 to 6 run only depending on line 3), solid, on the left
    for target, lane in ((l4, 300), (l5, 260), (l6, 220)):
        d.arrow(hv(l3.l(), target.l(), xm=lane), color=INK2)
    d.label(200, l3.cy + 5, "control dependence", color=INK2, anchor="end", weight=600)
    d.caps(x, 16, "Statement graph of copy_name (line 1, the signature, left out)", color=MUTED)
    return d.svg()


# ----------------------------------------------------------------------------- method families
def fig_families():
    """Where each family of methods acts on the path from source code to prediction."""
    d = Diagram()
    py, pw = 200, 170
    pipe = [("Source code", "the function", "green", 0, 170),
            ("Joern", "builds the graph", "grey", 207, 150),
            ("Code graph", "lines and edges", "blue", 394, 170),
            ("Detector", "frozen GNN", "blue", 601, 170),
            ("Prediction", "vulnerable or not", "dark", 808, 192)]
    ph = max(d.measure(w, t, b) for t, b, _, _, w in pipe)
    p = [d.box(x, py, w, t, b, kind=k, h=ph) for t, b, k, x, w in pipe]
    for a, b in zip(p, p[1:]):
        d.arrow([a.r(), b.l()])

    top = [("Code-edit methods", "random mutations, masked-model edits, LLM rewrite. The graph is rebuilt",
            "green", 0, 300),
           ("Graph-edit methods", "CFExplainer, CF², OBS and OFS, random search, then LBS shrinks the edit",
            "blue", 330, 310),
           ("Typed methods", "RACE and CF-HGExplainer act on edge types", "blue", 670, 330)]
    th = max(d.measure(w, t, b) for t, b, _, _, w in top)
    t1, t2, t3 = [d.box(x, 0, w, t, b, kind=k, h=th) for t, b, k, x, w in top]
    d.arrow([(p[0].cx, t1.bottom), p[0].t()], color=GREEN_D)
    d.arrow([(p[2].cx, t2.bottom), p[2].t()], color=BLUE_D)
    ym = (t3.bottom + py) / 2
    d.arrow([(t3.x + 40, t3.bottom), (t3.x + 40, ym), (p[2].x + 140, ym), p[2].t(55)], color=BLUE_D)

    by = py + ph + 60
    bottom = [("Real fix", "the answer key: the lines the fix changed", "green", 0, 300),
              ("DCE", "picks the nearest real graph that the detector labels differently", "grey", 330, 310)]
    bh = max(d.measure(w, t, b) for t, b, _, _, w in bottom)
    b1, b2 = [d.box(x, by, w, t, b, kind=k, h=bh, dashed=(t == "Real fix")) for t, b, k, x, w in bottom]
    d.arrow([(p[0].cx, by), p[0].b()], color=GREEN_D, dashed=True)
    d.arrow([(p[2].cx, by), p[2].b()], color=INK2)
    d.label(p[0].cx + 10, (p[0].bottom + by) / 2, "scores the explanations", color=GREEN_D, anchor="start")
    d.label(p[3].cx, p[3].bottom + 26, "every method queries", color=MUTED)
    d.label(p[3].cx, p[3].bottom + 46, "the same frozen detector", color=MUTED)
    return d.svg()


# ----------------------------------------------------------------------------- code edit vs graph edit
def fig_code_vs_graph():
    """The same counterfactual question answered by editing the code and by editing the graph."""
    d = Diagram()
    w, xs = 400, (40, 560)
    left = [("Edit the code", "line 3: > becomes >=", "green"),
            ("Rebuild with Joern", "a real graph of real code", "grey"),
            ("Detector", "now predicts: not vulnerable", "blue"),
            ("Explanation", "line 3, the line the real fix changed", "white")]
    right = [("Edit the graph", "delete the data edge from line 2 to line 5", "blue"),
             ("No rebuild", "the new graph may match no real code", "amber"),
             ("Detector", "now predicts: not vulnerable", "blue"),
             ("Explanation", "lines 2 and 5, the ends of the deleted edge", "white")]
    h = max(d.measure(w, t, b) for t, b, _ in left + right)
    gap, y0 = 30, 50
    for x, col in zip(xs, (left, right)):
        prev = None
        for i, (t, b, k) in enumerate(col):
            bx = d.box(x, y0 + i * (h + gap), w, t, b, kind=k, h=h)
            if prev:
                d.arrow([prev.b(), bx.t()])
            prev = bx
    height = 4 * h + 3 * gap + 70
    d.panel(20, 10, 440, height, kind="green", title="Code edit", title_color=GREEN_D)
    d.panel(540, 10, 440, height, kind="blue", title="Graph edit", title_color=BLUE_D)
    d.label(760, 10 + height + 22, "whether some code could produce this graph is the open question",
            color=AMBER_D)
    return d.svg()


FIGURES = {
    "example": fig_example,
    "families": fig_families,
    "code_vs_graph": fig_code_vs_graph,
    "chu_fig1": paper("chu_fig1", 100),
    "chu_fig2": paper("chu_fig2", 100),
    "cito_fig1": paper("cito_fig1", 50),
    "cito_listing2": paper("cito_listing2", 72),
    "garcia_fig1": paper("garcia_fig1", 82),
    "villia_fig1": paper("villia_fig1", 82),
    "vision_fig3": paper("vision_fig3", 86),
    "race_fig1": paper("race_fig1", 100),
    "cfhg_fig2": paper("cfhg_fig2", 100),
}
