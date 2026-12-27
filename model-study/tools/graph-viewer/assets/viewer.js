/* The graph viewer's drawing code. view.py puts one PR's data in the page, and this draws it, with no library.
   Every drawing is SVG with its colours and fonts as attributes, so "Save SVG" gives a file that looks the same. */
(function () {
"use strict";

const DATA = JSON.parse(document.getElementById("data").textContent);
const NS = "http://www.w3.org/2000/svg";
const SANS = "Arial, Helvetica, sans-serif";
const MONO = "Consolas, 'Courier New', monospace";
const INK = "#191919", INK2 = "#5c5c5c", INK3 = "#8a8a8a", RULE = "#d9dce1", PANEL = "#f7f8fa";

// Node types take the validated reference palette's slots in their fixed order.
const TYPE = {pr: "#257de0", author: "#f47230", commit: "#00b894", file: "#f2a600", method: "#ee7fac",
              ast: "#008a17", stmt: "#6a4ce2"};
const TYPE_ORDER = ["pr", "author", "commit", "file", "method", "ast", "stmt"];
const TYPE_NAME = {pr: "PR", author: "author", commit: "commit", file: "file", method: "method", ast: "ast node",
                   stmt: "line"};
const PLURAL = {pr: "PRs", author: "authors", commit: "commits", file: "files", method: "methods", ast: "ast nodes",
                stmt: "lines"};
const SHORT = {pr: "PR", author: "A", commit: "C", file: "F", method: "M", ast: "ast", stmt: "L"};
// The three line edge kinds take the first three slots, which stay apart for every pair, also for colour-blind eyes.
const KIND = {cfg: "#257de0", cdg: "#f47230", ddg: "#00b894"};
const KIND_NAME = {cfg: "control flow (CFG)", cdg: "control dependence (CDG)", ddg: "data dependence (DDG)"};
// Changes, on node borders and ast nodes: the same three slots and two greys apart in lightness. A symbol or a word
// always goes with them, so no colour carries a meaning alone.
const STATE = {added: "#00b894", removed: "#f47230", deleted: "#f47230", renamed: "#257de0", modified: "#3a3a3a",
               "file scope": "#9c9c9c", "opened the PR": "#257de0"};
const ACTION = {unchanged: "#d0d0d0", inserted: "#00b894", deleted: "#f47230", updated: "#257de0", moved: "#5a5a5a"};
const MARK = {unchanged: "", inserted: "+", deleted: "-", updated: "~", moved: ">"};
const DIST = ["#b6d5f8", "#dbeafe", "#eef5fe"];      // a line node's steps from the change: one blue, light to lighter

// --------------------------------------------------------------------------- small helpers
function h(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid instanceof Node ? kid : String(kid));
  return e;
}
function s(tag, attrs, ...kids) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null && v !== false) e.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid instanceof Node ? kid : String(kid));
  return e;
}
const fmt = n => (typeof n === "number" ? n.toLocaleString("en-US") : String(n == null ? "" : n));
const count = (n, t) => `${fmt(n)} ${n === 1 ? TYPE_NAME[t] || t : PLURAL[t] || t}`;
const relName = r => r.join(" ");
const textBody = t => (!t ? "" : t.body != null ? t.body : DATA.texts[t.ref] || "");
function wrap(text, width, lines) {
  text = String(text == null ? "" : text);
  if (text.length <= width) return [text];
  const parts = text.split(/(?<=[a-z0-9])(?=[A-Z])|(?<=[._/\- ])/).filter(Boolean);
  const out = [];
  let cur = "";
  for (let part of parts) {
    if (cur && cur.length + part.length > width) { out.push(cur); cur = ""; }
    while (part.length > width) { out.push(part.slice(0, width)); part = part.slice(width); }
    cur += part;
  }
  if (cur) out.push(cur);
  if (out.length > lines) { out.length = lines; out[lines - 1] = out[lines - 1].slice(0, Math.max(1, width - 1)) + "…"; }
  return out;
}
function multiline(lines, x, y, attrs, step) {
  const t = s("text", {x, y, ...attrs});
  lines.forEach((line, i) => t.append(s("tspan", {x, dy: i ? step : 0}, line)));
  return t;
}
function swatch(colour, kind) { return h("span", {class: `swatch ${kind || ""}`, style: `background:${colour}`}); }

// --------------------------------------------------------------------------- tooltip
const tip = document.getElementById("tooltip");
function tipShow(evt, title, lines, code) {
  tip.replaceChildren(h("div", {class: "t", text: title}), ...(lines || []).map(l => h("div", {text: l})),
                      code ? h("div", {class: "c", text: code}) : null);
  tip.style.display = "block";
  tipMove(evt);
}
function tipMove(evt) {
  const pad = 14, w = tip.offsetWidth, ht = tip.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > window.innerWidth - 4) x = evt.clientX - w - pad;
  if (y + ht > window.innerHeight - 4) y = evt.clientY - ht - pad;
  tip.style.left = `${Math.max(4, x)}px`;
  tip.style.top = `${Math.max(4, y)}px`;
}
function tipHide() { tip.style.display = "none"; }

// --------------------------------------------------------------------------- pan, zoom and saving
const MIN_SCALE = 0.75;
function panZoom(svg, content) {
  let vb = null, drag = null, moved = false;
  const point = evt => {
    const p = svg.createSVGPoint();
    p.x = evt.clientX; p.y = evt.clientY;
    return p.matrixTransform(svg.getScreenCTM().inverse());
  };
  const apply = () => svg.setAttribute("viewBox", `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);
  // fit() shows the whole drawing, unless that would make it too small to read: then it shows the top middle at the
  // smallest readable size, and the rest is a drag away. all() always shows the whole drawing.
  function show(readable) {
    const b = content.getBBox(), cw = svg.clientWidth || 800, ch = svg.clientHeight || 500;
    const w = Math.max(b.width + 60, 200), ht = Math.max(b.height + 60, 120);
    if (readable && Math.min(cw / w, ch / ht) < MIN_SCALE) {
      const vw = cw / MIN_SCALE, vh = ch / MIN_SCALE;
      vb = {x: b.x + b.width / 2 - vw / 2, y: b.y - 30, w: vw, h: vh};
    } else vb = {x: b.x - 30, y: b.y - 30, w, h: ht};
    apply();
  }
  const fit = () => show(true);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  svg.addEventListener("wheel", evt => {
    if (!vb) return;
    evt.preventDefault();
    const p = point(evt), k = evt.deltaY < 0 ? 0.85 : 1 / 0.85;
    vb = {x: p.x - (p.x - vb.x) * k, y: p.y - (p.y - vb.y) * k, w: vb.w * k, h: vb.h * k};
    apply();
  }, {passive: false});
  svg.addEventListener("pointerdown", evt => {
    if (evt.button !== 0) return;
    drag = {p: point(evt), x: evt.clientX, y: evt.clientY};
    moved = false;
  });
  window.addEventListener("pointermove", evt => {
    if (!drag || !vb) return;
    if (Math.abs(evt.clientX - drag.x) + Math.abs(evt.clientY - drag.y) > 4) { moved = true; svg.classList.add("dragging"); }
    if (!moved) return;
    const p = point(evt);
    vb.x -= p.x - drag.p.x; vb.y -= p.y - drag.p.y;
    apply();
  });
  window.addEventListener("pointerup", () => { drag = null; svg.classList.remove("dragging"); });
  svg.addEventListener("dblclick", fit);
  return {fit, all: () => show(false), dragged: () => moved};
}
function saveSvg(svg, content, name) {
  const b = content.getBBox(), pad = 16;
  const clone = svg.cloneNode(true);
  const box = [b.x - pad, b.y - pad, b.width + 2 * pad, b.height + 2 * pad];
  clone.setAttribute("xmlns", NS);
  clone.setAttribute("viewBox", box.join(" "));
  clone.setAttribute("width", Math.ceil(box[2]));
  clone.setAttribute("height", Math.ceil(box[3]));
  clone.removeAttribute("class");
  clone.removeAttribute("style");
  clone.insertBefore(s("rect", {x: box[0], y: box[1], width: box[2], height: box[3], fill: "#ffffff"}), clone.firstChild);
  const blob = new Blob(['<?xml version="1.0" encoding="UTF-8"?>\n', new XMLSerializer().serializeToString(clone)],
                        {type: "image/svg+xml"});
  const a = h("a", {href: URL.createObjectURL(blob), download: name});
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}
const fileName = part => `PR_${DATA.pr.number}_${part}.svg`.replace(/[^A-Za-z0-9_.-]+/g, "_");

// --------------------------------------------------------------------------- the page
function labelText(pr) {
  if (pr.label === 1) return "label 1: a later fix touched this PR's change";
  if (pr.label === 0) return "label 0: no later fix touched this PR's change";
  return null;
}
function init() {
  const app = document.getElementById("app");
  const pr = DATA.pr;
  const nav = h("nav", {class: "tabs"});
  const sub = [labelText(pr), pr.split ? `${pr.split} split` : null,
               pr.created_at ? `created ${String(pr.created_at).slice(0, 10)}` : null,
               DATA.experiment ? `experiment ${DATA.experiment.name}` : null, `page made ${DATA.made}`];
  app.append(h("header", {class: "page"},
               h("h1", {text: `PR #${pr.number} in ${pr.repo}` + (pr.title ? `: ${pr.title}` : "")}),
               h("div", {class: "sub", text: sub.filter(Boolean).join(" · ")}), nav));
  const main = h("main");
  app.append(main);
  const pages = [{id: "versions", label: "Versions", render: renderVersions}];
  for (const v of DATA.versions) if (v.state === "drawn") pages.push({id: v.name, label: v.name, render: el => renderVersion(el, v)});
  const made = {};
  function open(id) {
    for (const b of nav.children) b.classList.toggle("on", b.dataset.id === id);
    for (const el of Object.values(made)) el.hidden = true;
    if (!made[id]) {
      made[id] = h("section");
      main.append(made[id]);
      pages.find(p => p.id === id).render(made[id]);
    }
    made[id].hidden = false;
    history.replaceState(null, "", `#${encodeURIComponent(id)}`);
  }
  for (const p of pages) nav.append(h("button", {"data-id": p.id, onclick: () => open(p.id), text: p.label}));
  window.openVersion = open;
  // The address names a tab and a sub-tab, for example #graphs-cfg/lines, so a view can be linked.
  const [start, part] = decodeURIComponent(location.hash.slice(1)).split("/");
  open(pages.some(p => p.id === start) ? start : "versions");
  const version = DATA.versions.find(v => v.name === start && v.state === "drawn");
  if (version && part && version.open) version.open(part);
}

// --------------------------------------------------------------------------- the Versions tab
function drawnVersions() { return DATA.versions.filter(v => v.state === "drawn"); }
function renderVersions(el) {
  el.append(h("h2", {text: "How this PR's graph is built, version by version"}),
            h("p", {class: "muted", text: "Each box is one build of the experiment, in build order, or a folder of " +
              "graphs a build reads from elsewhere. An arrow goes from a build to the builds that read it, so each " +
              "version is the one before it plus what its step adds. Click a drawn version to open it."}));
  if (!DATA.export) el.append(h("div", {class: "callout", text: "This machine has no corpus export, so the page shows no code and no PR text."}));
  el.append(chainDiagram());
  const drawn = drawnVersions();
  if (drawn.length) {
    el.append(h("h3", {text: "Node types in each version"}), nodeMatrix(drawn),
              h("p", {class: "small muted", text: "Each cell: this PR's nodes of that type, then what each node carries, " +
                "as named numbers + embedding values. A dash: the version has no such nodes for this PR."}),
              h("h3", {text: "Edge types in each version"}), edgeMatrix(drawn),
              h("p", {class: "small muted", text: "Every relation marked with a reverse also has a rev_ copy pointing " +
                "the other way, which the model reads as a relation of its own."}));
  }
  el.append(h("h3", {text: "The versions"}), versionsList());
}
function stateLine(v) {
  if (v.state === "drawn") {
    const c = v.overview.counts;
    return TYPE_ORDER.filter(t => c[t]).map(t => `${SHORT[t]} ${fmt(c[t])}`).join(" · ");
  }
  if (v.state === "same") return `same graphs as ${v.same_as}`;
  if (v.state === "not built") return "not built on this machine";
  if (v.state === "missing") return "no graph for this PR";
  return v.builder === "code-lines" ? "line stores, not a graph" : "not a graph";
}
function chainDiagram() {
  const vs = DATA.versions, depth = {};
  for (const v of vs) {
    const known = (v.sources || []).filter(n => n in depth);
    depth[v.name] = known.length ? 1 + Math.max(...known.map(n => depth[n])) : 0;
  }
  const cols = {};
  for (const v of vs) (cols[depth[v.name]] = cols[depth[v.name]] || []).push(v);
  const widest = Math.max(150, ...vs.map(v => Math.max(v.name.length * 7.6, stateLine(v).length * 6.3)));
  const W = Math.ceil(widest + 22), H = 70, GX = 58, GY = 16, pos = {};
  let rows = 1;
  for (const [d, list] of Object.entries(cols)) {
    list.forEach((v, i) => { pos[v.name] = {x: Number(d) * (W + GX), y: i * (H + GY)}; });
    rows = Math.max(rows, list.length);
  }
  const width = (Math.max(...Object.keys(cols).map(Number)) + 1) * (W + GX) - GX, height = rows * (H + GY) - GY;
  const svg = s("svg", {width: width + 24, height: height + 24, viewBox: `-12 -12 ${width + 24} ${height + 24}`,
                        "font-family": SANS});
  svg.append(s("defs", {}, s("marker", {id: "chain-arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7,
                                         markerHeight: 7, orient: "auto"}, s("path", {d: "M0,0 L10,5 L0,10 z", fill: INK3}))));
  const content = s("g");
  svg.append(content);
  for (const v of vs) {
    for (const src of v.sources || []) {
      if (!pos[src]) continue;
      const a = pos[src], b = pos[v.name], x1 = a.x + W, y1 = a.y + H / 2, x2 = b.x - 2, y2 = b.y + H / 2;
      const mid = (x1 + x2) / 2;
      content.append(s("path", {d: `M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`, fill: "none", stroke: INK3,
                                "stroke-width": 1.3, "marker-end": "url(#chain-arrow)"}));
    }
  }
  for (const v of vs) {
    const p = pos[v.name], drawn = v.state === "drawn";
    const g = s("g", {class: drawn ? "box go" : "box", transform: `translate(${p.x},${p.y})`});
    g.append(s("rect", {width: W, height: H, rx: 6, fill: drawn ? "#ffffff" : PANEL,
                        stroke: drawn ? "#257de0" : RULE, "stroke-width": drawn ? 1.6 : 1.2,
                        "stroke-dasharray": v.state === "same" ? "5 3" : null}));
    g.append(s("text", {x: 10, y: 20, "font-size": 13, "font-weight": "bold", fill: drawn ? INK : INK2}, v.name));
    g.append(s("text", {x: 10, y: 38, "font-size": 11.5, fill: INK2},
               v.kind === "input" ? "built elsewhere (an input)" : `builder ${v.builder}`));
    g.append(s("text", {x: 10, y: 56, "font-size": 11.5, fill: drawn ? INK : INK3}, stateLine(v)));
    if (drawn) g.addEventListener("click", () => window.openVersion(v.name));
    g.addEventListener("mouseenter", evt => tipShow(evt, v.name, [v.about || "", v.why || ""].filter(Boolean)));
    g.addEventListener("mousemove", tipMove);
    g.addEventListener("mouseleave", tipHide);
    content.append(g);
  }
  const wrapEl = h("div", {class: "chain scroll", style: "padding:6px"}, svg);
  return h("div", {}, wrapEl, h("div", {class: "toolbar"},
           h("button", {class: "small", onclick: () => saveSvg(svg, content, fileName("versions")), text: "Save SVG"}),
           h("span", {class: "small muted", text: "L: line nodes, M: methods, F: files, C: commits, A: authors"})));
}
function nodeMatrix(drawn) {
  const types = TYPE_ORDER.filter(t => drawn.some(v => v.schema.nodes.some(n => n.type === t && n.count)));
  const table = h("table", {class: "grid"});
  table.append(h("tr", {}, h("th", {text: "node type"}), drawn.map(v => h("th", {text: v.name}))));
  for (const t of types) {
    const row = h("tr", {}, h("td", {}, swatch(TYPE[t]), PLURAL[t]));
    for (const v of drawn) {
      const n = v.schema.nodes.find(x => x.type === t);
      if (!n || !n.count) { row.append(h("td", {class: "empty", text: "–"})); continue; }
      const width = n.embedding ? `${n.numbers.length} + ${n.embedding}` : `${n.numbers.length}`;
      row.append(h("td", {class: "num"}, h("b", {text: fmt(n.count)}), h("span", {class: "faint small", text: ` · ${width}`})));
    }
    table.append(row);
  }
  return h("div", {class: "scroll", style: "border:none"}, table);
}
function edgeMatrix(drawn) {
  const rels = [], seen = new Set(), reverse = new Set();
  for (const v of drawn) {
    for (const e of v.schema.edges) {
      const key = `${e.src} ${e.rel} ${e.dst}`;
      if (e.rel.startsWith("rev_")) { reverse.add(`${e.dst} ${e.rel.slice(4)} ${e.src}`); continue; }
      if (e.count && !seen.has(key)) { seen.add(key); rels.push(e); }
    }
  }
  rels.sort((a, b) => TYPE_ORDER.indexOf(a.src) - TYPE_ORDER.indexOf(b.src) || a.rel.localeCompare(b.rel));
  const table = h("table", {class: "grid"});
  table.append(h("tr", {}, h("th", {text: "from"}), h("th", {text: "relation"}), h("th", {text: "to"}),
                 h("th", {text: "reverse"}), drawn.map(v => h("th", {text: v.name}))));
  for (const e of rels) {
    const key = `${e.src} ${e.rel} ${e.dst}`;
    const row = h("tr", {}, h("td", {}, swatch(TYPE[e.src]), e.src), h("td", {}, h("code", {text: e.rel})),
                  h("td", {}, swatch(TYPE[e.dst]), e.dst), h("td", {text: reverse.has(key) ? "yes" : "no"}));
    for (const v of drawn) {
      const found = v.schema.edges.find(x => `${x.src} ${x.rel} ${x.dst}` === key);
      row.append(found && found.count ? h("td", {class: "num", text: fmt(found.count)}) : h("td", {class: "empty", text: "–"}));
    }
    table.append(row);
  }
  return h("div", {class: "scroll", style: "border:none"}, table);
}
function versionsList() {
  const box = h("div", {class: "versions-list"});
  for (const v of DATA.versions) {
    const item = h("div", {class: "item"},
                   h("h3", {}, v.name, h("span", {class: "muted small", text:
                     `  ${v.kind === "input" ? "an input" : `builder ${v.builder}`} · ${stateLine(v)}`})));
    if (v.about) item.append(h("p", {class: "small", text: v.about}));
    if (v.state === "drawn" && v.changes && v.changes.length && v.compared_with)
      item.append(h("p", {class: "small muted", text: `Compared with ${v.compared_with}:`}),
                  h("ul", {class: "small"}, v.changes.map(c => h("li", {text: c}))));
    if (v.why) item.append(h("p", {class: "small faint", text: v.why}));
    box.append(item);
  }
  return box;
}

// --------------------------------------------------------------------------- one version
function renderVersion(el, v) {
  el.append(h("h2", {text: v.name}),
            h("p", {class: "muted small", text: [v.kind === "input" ? "graphs built elsewhere" : `builder ${v.builder}`,
              v.graph_version ? `graph version ${v.graph_version}` : null, `PR file ${v.file}`].filter(Boolean).join(" · ")}));
  if (v.about) el.append(h("p", {text: v.about}));
  if (v.changes && v.changes.length && v.compared_with)
    el.append(h("div", {class: "callout"}, h("p", {}, h("b", {text: `Compared with ${v.compared_with}, this version:`})),
                h("ul", {}, v.changes.map(c => h("li", {text: c})))));
  if (v.steps && v.steps.length)
    el.append(h("details", {}, h("summary", {class: "small", text: "How this graph file was made, from its build record"}),
                h("ol", {class: "small"}, v.steps.map(x => h("li", {text: x})))));
  for (const note of v.notes || []) el.append(h("div", {class: "callout", text: note}));
  const tabs = [{id: "graph", label: "Graph", render: x => renderOverview(x, v)}];
  if (v.lines && v.lines.count) tabs.push({id: "lines", label: `Lines (${fmt(v.lines.count)})`, render: x => renderLines(x, v)});
  else if (v.lines) tabs.push({id: "lines", label: "Lines (none)", render: x => x.append(h("p", {class: "muted",
    text: "This version has a line store, but this PR has no line nodes: its changed lines are in no Java method Joern read."}))});
  if (v.ast) tabs.push({id: "ast", label: `AST trees (${fmt(v.ast.count)})`, render: x => renderAst(x, v)});
  tabs.push({id: "schema", label: "Node and edge types", render: x => renderSchema(x, v)});
  const nav = h("nav", {class: "subtabs"}), body = h("div"), made = {};
  el.append(nav, body);
  v.open = id => {
    for (const b of nav.children) b.classList.toggle("on", b.dataset.id === id);
    for (const x of Object.values(made)) x.hidden = true;
    if (!made[id]) { made[id] = h("div"); body.append(made[id]); (tabs.find(t => t.id === id) || tabs[0]).render(made[id]); }
    made[id].hidden = false;
    history.replaceState(null, "", `#${encodeURIComponent(v.name)}/${id}`);
  };
  for (const t of tabs) nav.append(h("button", {"data-id": t.id, onclick: () => v.open(t.id), text: t.label}));
  v.open("graph");
}

function kvTable(rows, numeric) {
  return h("table", {class: "kv"}, rows.map(([k, val]) => h("tr", {class: numeric && Number(val) === 0 ? "zero" : null},
    h("td", {text: k}), h("td", {class: numeric ? "num" : null, text: fmt(val)}))));
}
function showDetails(panel, d, extra) {
  panel.replaceChildren();
  if (!d) { panel.append(h("p", {class: "muted", text: "Click a node to see what it holds."})); return; }
  panel.append(h("h3", {}, swatch(TYPE[d.type] || INK3), d.title));
  if (d.facts && d.facts.length) panel.append(kvTable(d.facts));
  if (extra) panel.append(extra);
  if (d.numbers && d.numbers.length)
    panel.append(h("h3", {text: `Stored numbers (${d.numbers.length})`}), kvTable(d.numbers, true),
                 h("p", {class: "small muted", text: "Raw values, as the graph file stores them. The trainer " +
                   "normalises each column before the model sees it. Greyed: 0."}));
  if (d.embedding) panel.append(h("p", {class: "small"}, h("b", {text: "Embedding: "}), d.embedding));
  if (d.text) panel.append(h("h3", {text: d.text.label}), h("pre", {text: textBody(d.text)}));
}

// --------------------------------------------------------------------------- the Graph sub-tab
const RADIUS = {pr: 15, author: 11, commit: 9, file: 8.5, method: 6};
const ROW_GAP = 135;
function renderOverview(el, v) {
  const ov = v.overview, nodes = ov.nodes, byId = Object.fromEntries(nodes.map(n => [n.id, n]));
  const totals = Object.fromEntries(v.schema.edges.map(e => [`${e.src} ${e.rel} ${e.dst}`, e.count]));
  const rels = [];
  for (const e of ov.edges) if (!rels.some(r => relName(r) === relName(e.rel))) rels.push(e.rel);
  const on = Object.fromEntries(rels.map(r => [relName(r), !(r[1] === "relates_to" && (totals[relName(r)] || 0) > 160)]));
  const perRow = {};
  for (const n of nodes) perRow[n.row] = (perRow[n.row] || 0) + 1;
  const label = n => (n.index >= 0 && (n.type === "file" || n.type === "method") && perRow[n.row] > 12) ||
                     (n.index >= 0 && n.type === "commit" && perRow[n.row] > 30) ? `${SHORT[n.type]}${n.index}` : n.label;
  const lines = n => (n.type === "pr" || n.type === "author" ? wrap(label(n), 22, 2) : wrap(label(n), 16, 3));
  const longest = Math.max(8, ...nodes.filter(n => n.row > 0).map(n => Math.max(...lines(n).map(l => l.length))));
  const unit = Math.max(64, 6.4 * longest + 16);
  const X = n => n.x * unit, Y = n => n.row * ROW_GAP;

  const toolbar = h("div", {class: "toolbar"});
  const group = h("div", {class: "group"}, h("b", {text: "Edges"}));
  for (const r of rels) {
    const box = h("input", {type: "checkbox"});
    box.checked = on[relName(r)];
    box.addEventListener("change", () => { on[relName(r)] = box.checked; paintEdges(); });
    group.append(h("label", {}, box, swatch(TYPE[r[0]], "line"), `${r[0]} ${r[1]} ${r[2]} · ${fmt(totals[relName(r)] || 0)}`));
  }
  const svg = s("svg", {"font-family": SANS, style: `height:${Math.min(Math.max(340, ov.rows.length * ROW_GAP + 90), 720)}px`});
  const content = s("g");
  svg.append(content);
  const zoom = panZoom(svg, content);
  toolbar.append(group, h("div", {class: "group"},
    h("button", {class: "small", onclick: () => zoom.fit(), text: "Reset view"}),
    h("button", {class: "small", onclick: () => zoom.all(), text: "Show all"}),
    h("button", {class: "small", onclick: () => saveSvg(svg, content, fileName(`${v.name}_graph`)), text: "Save SVG"})));
  const legend = h("div", {class: "legend"});
  for (const t of TYPE_ORDER) {
    if (!ov.counts[t] || ["ast", "stmt"].includes(t)) continue;
    const shown = ov.shown[t] || 0;
    legend.append(h("span", {}, swatch(TYPE[t]), shown === ov.counts[t] ? count(ov.counts[t], t) :
                    `${PLURAL[t]}: ${fmt(shown)} of ${fmt(ov.counts[t])} drawn`));
  }
  if (nodes.some(n => n.index < 0)) legend.append(h("span", {}, swatch("#e9e9e9", "square"), "+N: the rest of a layer"));
  const states = new Set(nodes.filter(n => n.index >= 0 && n.state && n.state !== "modified").map(n => n.state));
  for (const st of states) legend.append(h("span", {}, h("span", {class: "swatch", style: `background:#fff;border:2.5px solid ${STATE[st] || INK2}`}), `border: ${st}`));
  if (ov.counts.method && (ov.counts.ast || ov.counts.stmt))
    legend.append(h("span", {text: `method size: its ${ov.counts.stmt ? "line" : "ast"} nodes`}));
  legend.append(h("span", {text: "an edge takes the colour of the node it starts from"}));

  const panel = h("div", {class: "details"});
  showDetails(panel, null);
  const canvas = h("div", {class: "canvas"}, svg, h("div", {class: "hint", text: "scroll to zoom · drag to move · double-click to reset"}));
  el.append(toolbar, legend, h("div", {class: "work"}, h("div", {}, canvas,
            ov.notes.length ? h("p", {class: "small muted", text: ov.notes.join(". ") + "."}) : null), panel));

  const edgeLayer = s("g"), nodeLayer = s("g");
  content.append(edgeLayer, nodeLayer);
  const paths = [];
  for (const e of ov.edges) {
    const a = byId[e.src], b = byId[e.dst];
    if (!a || !b) continue;
    const x1 = X(a), y1 = Y(a), x2 = X(b), y2 = Y(b), rest = a.index < 0 || b.index < 0;
    const width = e.count > 1 ? 1 + (rest ? 0.3 : 0.6) * Math.log2(e.count) : 1;
    let d;
    if (y1 === y2) {
      const rise = Math.min(62, 16 + 0.22 * Math.abs(x2 - x1));
      d = `M${x1},${y1} Q${(x1 + x2) / 2},${y1 - rise} ${x2},${y2}`;
    } else d = `M${x1},${y1} L${x2},${y2}`;
    const p = s("path", {d, fill: "none", stroke: TYPE[e.rel[0]], "stroke-width": width.toFixed(2), "stroke-opacity": 0.5,
                         "stroke-dasharray": rest ? "4 3" : null});
    p.edge = e;
    paths.push(p);
    edgeLayer.append(p);
  }
  function paintEdges(focus) {
    for (const p of paths) {
      const show = on[relName(p.edge.rel)];
      p.setAttribute("display", show ? "inline" : "none");
      const near = focus && (p.edge.src === focus || p.edge.dst === focus);
      p.setAttribute("stroke-opacity", focus ? (near ? 0.95 : 0.1) : 0.5);
    }
  }
  const minX = Math.min(...nodes.map(X));
  ov.rows.forEach((name, r) => content.append(s("text", {x: minX - 46, y: r * ROW_GAP + 4, "text-anchor": "end",
    "font-size": 12, "font-style": "italic", fill: INK2}, name)));
  let selected = null;
  for (const n of nodes) {
    const g = s("g", {transform: `translate(${X(n)},${Y(n)})`, style: "cursor:pointer"});
    const r = (RADIUS[n.type] || 7) * (n.type === "method" ? n.size : 1);
    if (n.index < 0) g.append(s("rect", {x: -15, y: -9, width: 30, height: 18, rx: 3, fill: "#e9e9e9", stroke: "#888888", "stroke-width": 1.2}));
    // A border is at most half the radius, so a small node still shows its own colour.
    else g.append(s("circle", {r, fill: TYPE[n.type], stroke: STATE[n.state] || "#3a3a3a",
                               "stroke-width": Math.min(n.state && n.state !== "modified" ? 2.6 : 1.4, r / 2).toFixed(2)}));
    g.append(s("circle", {r: r + 8, fill: "transparent"}));
    const top = n.row === 0;
    g.append(multiline(lines(n), 0, top ? -(r + 8) - 12 * (lines(n).length - 1) : r + 14,
                       {"text-anchor": "middle", "font-size": top ? 12 : 11, fill: INK}, 12.5));
    g.addEventListener("mouseenter", evt => {
      paintEdges(n.id);
      const info = [n.index < 0 ? `${fmt(n.hidden)} more nodes of this layer, not drawn` : TYPE_NAME[n.type]];
      if (n.state) info.push(n.state);
      if (n.children) info.push(`${fmt(n.children)} ${ov.counts.stmt ? "line" : "ast"} nodes`);
      tipShow(evt, n.label, info);
    });
    g.addEventListener("mousemove", tipMove);
    g.addEventListener("mouseleave", () => { tipHide(); paintEdges(selected); });
    g.addEventListener("click", () => {
      if (zoom.dragged()) return;
      selected = n.id;
      paintEdges(selected);
      if (n.index < 0) {
        showDetails(panel, {type: n.type, title: n.label, facts: [["not drawn", `${fmt(n.hidden)} ${PLURAL[n.type]} of this PR`]],
                            numbers: [], text: null});
        return;
      }
      let extra = null;
      if (n.type === "method" && (v.lines || v.ast)) {
        extra = h("div", {class: "actions"});
        if (v.lines && v.lines.groups.some(gr => gr.method === n.index))
          extra.append(h("button", {class: "small", text: "Show its lines", onclick: () => { v.open("lines"); v.showGroup && v.showGroup(n.index); }}));
        if (v.ast && v.ast.methods.some(t => t.method === n.index))
          extra.append(h("button", {class: "small", text: "Show its ast tree", onclick: () => { v.open("ast"); v.showTree && v.showTree(n.index); }}));
      }
      showDetails(panel, v.details[n.id], extra);
    });
    nodeLayer.append(g);
  }
  paintEdges();
  zoom.fit();
}

// --------------------------------------------------------------------------- the Lines sub-tab
const ROW = 18, GUTTER = 140;
function lineDetails(L, i, groups, groupOf) {
  const d = L.distance[i], kinds = L.kind[i].map(k => L.kinds[k]);
  const numbers = L.columns.map(c => {
    if (c === "changed") return [c, L.changed[i]];
    if (c === "added") return [c, L.added[i]];
    if (c === "modified") return [c, L.modified[i]];
    if (c.startsWith("distance_")) return [c, d === Number(c.slice(9)) ? 1 : 0];
    if (c.startsWith("kind_")) return [c, kinds.includes(c.slice(5)) ? 1 : 0];
    return [c, "?"];
  });
  const edges = L.available.map(k => {
    const out = L.edges[k].filter(e => e[0] === i).length, inn = L.edges[k].filter(e => e[1] === i).length;
    return [`${k} edges out, in`, `${out}, ${inn}${L.in_version.includes(k) ? "" : " (not in this graph)"}`];
  });
  const g = groups[groupOf[i]];
  const text = ((L.text[String(L.file[i])] || {})[String(L.line[i])]);
  return {type: "stmt", title: `line ${L.line[i]} of ${L.files[String(L.file[i])] ? L.files[String(L.file[i])].split("/").pop() : "?"}`,
          facts: [["in", g ? g.title : "?"], ["steps from the change", d], ["change", L.added[i] ? "added" : L.modified[i] ?
                  "modified" : L.changed[i] ? "changed" : "unchanged, kept as context"], ["statement kinds", kinds.join(", ") || "none"],
                  ...edges],
          numbers, embedding: L.embedding, text: text != null ? {label: "The line's text, which its embedding reads", body: text} : null};
}
function renderLines(el, v) {
  const L = v.lines, groups = L.groups, groupOf = {}, nodeAt = {};
  groups.forEach((g, gi) => g.nodes.forEach(i => { groupOf[i] = gi; }));
  for (let i = 0; i < L.count; i++) nodeAt[`${L.file[i]}:${L.line[i]}`] = i;
  const on = Object.fromEntries(L.available.map(k => [k, L.in_version.includes(k)]));
  let hops = 2, whole = true, current = 0;
  const toolbar = h("div", {class: "toolbar"});
  const kinds = h("div", {class: "group"}, h("b", {text: "Line edges"}));
  for (const k of L.available) {
    const box = h("input", {type: "checkbox"});
    box.checked = on[k];
    box.addEventListener("change", () => { on[k] = box.checked; draw(); });
    const inside = L.in_version.includes(k);
    kinds.append(h("label", {title: inside ? null : "Not in this graph. Shown from the line build, to compare the variants."},
                   box, swatch(KIND[k], "line"), `${KIND_NAME[k]} · ${fmt(L.edges[k].length)}${inside ? "" : " (not in this graph)"}`));
  }
  const steps = h("div", {class: "group"}, h("b", {text: "Keep lines within"}));
  for (const n of [0, 1, 2]) {
    const r = h("input", {type: "radio", name: `hops-${v.name}`});
    r.checked = n === hops;
    r.addEventListener("change", () => { hops = n; draw(); });
    steps.append(h("label", {}, r, `${n} ${n === 1 ? "step" : "steps"}`));
  }
  const view = h("div", {class: "group"}, h("b", {text: "List"}));
  for (const [value, text] of [[true, "the whole method"], [false, "line nodes, 3 lines around"]]) {
    const r = h("input", {type: "radio", name: `whole-${v.name}`});
    r.checked = value === whole;
    r.addEventListener("change", () => { whole = value; draw(); });
    view.append(h("label", {}, r, text));
  }
  const svgBox = h("div", {class: "scroll", style: "max-height:78vh"});
  let svg = null, content = null;
  toolbar.append(kinds, steps, view, h("button", {class: "small", text: "Save SVG",
                 onclick: () => svg && saveSvg(svg, content, fileName(`${v.name}_lines_${groups[current].title}`))}));
  const summary = h("p", {class: "small muted"});
  const legend = h("div", {class: "legend"},
    h("span", {}, swatch(DIST[0], "square"), "changed line (0 steps)"), h("span", {}, swatch(DIST[1], "square"), "1 step away"),
    h("span", {}, swatch(DIST[2], "square"), "2 steps away"), h("span", {text: "+ added, ~ modified"}),
    h("span", {class: "faint", text: "grey text: not a line node (blank, comment, brace, or cut by the steps)"}),
    h("span", {text: "an arc runs from a line to the line its edge points at"}));
  const list = h("div", {class: "list"});
  const filter = h("input", {class: "filter", placeholder: `filter ${groups.length} groups by name`});
  list.append(filter);
  const buttons = groups.map((g, gi) => {
    const b = h("button", {onclick: () => { current = gi; draw(); showGroupDetails(); }},
                g.title, h("span", {class: "meta", text: `${fmt(g.changed)} changed · ${fmt(g.nodes.length)} line nodes`}));
    list.append(b);
    return b;
  });
  filter.addEventListener("input", () => {
    const q = filter.value.toLowerCase();
    groups.forEach((g, gi) => { buttons[gi].hidden = q && !`${g.title} ${g.name}`.toLowerCase().includes(q); });
  });
  const panel = h("div", {class: "details"});
  el.append(toolbar, legend, summary, h("div", {class: "work three"}, list, svgBox, panel));
  function showGroupDetails() {
    const g = groups[current];
    const d = g.method >= 0 ? v.details[`method:${g.method}`] : null;
    showDetails(panel, d || {type: "stmt", title: g.title, facts: [["lines", fmt(g.nodes.length)]], numbers: [], text: null});
  }
  v.showGroup = m => { const gi = groups.findIndex(g => g.method === m); if (gi >= 0) { current = gi; draw(); showGroupDetails(); } };

  function draw() {
    buttons.forEach((b, gi) => b.classList.toggle("on", gi === current));
    const g = groups[current], f = g.file, kept = i => L.distance[i] <= hops;
    const ranges = whole && g.span ? [g.span] : (whole ? g.show : around(g.nodes.map(i => L.line[i])));
    const rows = [];
    ranges.forEach(([a, b], k) => {
      if (k) rows.push({gap: true});
      for (let n = a; n <= b; n++) rows.push({n, i: nodeAt[`${f}:${n}`]});
    });
    const rowOf = {};
    rows.forEach((r, k) => { if (r.i != null) rowOf[r.i] = k; });
    const texts = L.text[String(f)] || {};
    const longest = Math.max(20, ...rows.map(r => (texts[String(r.n)] || "").length));
    const width = GUTTER + 92 + longest * 7.05 + 16, height = rows.length * ROW + 16;
    svg = s("svg", {width, height, viewBox: `0 0 ${width} ${height}`, "font-family": MONO, "font-size": 12});
    const defs = s("defs");
    for (const k of Object.keys(KIND))
      defs.append(s("marker", {id: `arrow-${v.name}-${k}`, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 6,
                               markerHeight: 6, orient: "auto"}, s("path", {d: "M0,0 L10,5 L0,10 z", fill: KIND[k]})));
    svg.append(defs);
    content = s("g");
    svg.append(content);
    const y = k => 8 + k * ROW + ROW / 2;
    const rowLayer = s("g"), arcLayer = s("g");
    content.append(rowLayer, arcLayer);
    const arcs = [];
    let outside = 0, shown = 0;
    rows.forEach((r, k) => {
      if (r.gap) { rowLayer.append(s("text", {x: GUTTER + 40, y: y(k) + 4, "text-anchor": "end", fill: INK3}, "⋯")); return; }
      const i = r.i, mine = i != null && groupOf[i] === current, node = mine && kept(i);
      const row = s("g", {style: i != null ? "cursor:pointer" : null});
      if (node) row.append(s("rect", {x: GUTTER, y: y(k) - ROW / 2, width: width - GUTTER, height: ROW, fill: DIST[L.distance[i]]}));
      row.append(s("text", {x: GUTTER + 40, y: y(k) + 4, "text-anchor": "end", fill: node ? INK2 : INK3, "font-size": 11}, String(r.n)));
      if (node && (L.added[i] || L.modified[i]))
        row.append(s("text", {x: GUTTER + 50, y: y(k) + 4, fill: INK, "font-weight": "bold"}, L.added[i] ? "+" : "~"));
      if (node) row.append(s("text", {x: GUTTER + 64, y: y(k) + 4, fill: INK2, "font-size": 10.5}, String(L.distance[i])));
      const t = texts[String(r.n)];
      row.append(s("text", {x: GUTTER + 80, y: y(k) + 4, fill: node ? INK : INK3, "xml:space": "preserve",
                            "font-style": i != null && !mine ? "italic" : null}, t == null ? "" : t));
      if (node) {
        shown++;
        row.addEventListener("mouseenter", evt => {
          paint(i);
          const det = lineDetails(L, i, groups, groupOf);
          tipShow(evt, det.title, [`${det.facts[2][1]} · ${det.facts[1][1]} steps · ${det.facts[3][1]}`]);
        });
        row.addEventListener("mousemove", tipMove);
        row.addEventListener("mouseleave", () => { tipHide(); paint(selected); });
        row.addEventListener("click", () => { selected = i; paint(i); showDetails(panel, lineDetails(L, i, groups, groupOf)); });
      } else if (i != null && !mine) {
        row.addEventListener("mouseenter", evt => tipShow(evt, `line ${r.n}`, [`a line node of ${groups[groupOf[i]].title}`]));
        row.addEventListener("mousemove", tipMove);
        row.addEventListener("mouseleave", tipHide);
      }
      rowLayer.append(row);
    });
    const kindsOn = L.available.filter(k => on[k]);
    kindsOn.forEach((k, ki) => {
      for (const [a, b] of L.edges[k]) {
        if (a === b || !kept(a) || !kept(b) || groupOf[a] !== current && groupOf[b] !== current) continue;
        const ra = rowOf[a], rb = rowOf[b];
        if (ra == null || rb == null || groupOf[a] !== current || groupOf[b] !== current) {
          const end = ra != null && groupOf[a] === current ? ra : rb != null && groupOf[b] === current ? rb : null;
          if (end == null) continue;
          outside++;
          const p = s("path", {d: `M${GUTTER - 2},${y(end)} l-14,-5`, stroke: KIND[k], "stroke-width": 1.3, fill: "none"});
          p.ends = [a, b];
          arcs.push(p);
          arcLayer.append(p);
          continue;
        }
        const span = Math.abs(ra - rb), dx = Math.min(GUTTER - 20, 8 + 7 * Math.sqrt(span)) + ki * 3;
        const x0 = GUTTER - 2 - ki * 2;
        const p = s("path", {d: `M${x0},${y(ra)} C${x0 - dx},${y(ra)} ${x0 - dx},${y(rb)} ${x0},${y(rb)}`, fill: "none",
                             stroke: KIND[k], "stroke-width": 1.3, "stroke-opacity": 0.8,
                             "marker-end": `url(#arrow-${v.name}-${k})`});
        p.ends = [a, b];
        arcs.push(p);
        arcLayer.append(p);
      }
    });
    let selected = null;
    function paint(focus) {
      for (const p of arcs) {
        const near = focus != null && p.ends.includes(focus);
        p.setAttribute("stroke-opacity", focus == null ? 0.8 : near ? 1 : 0.08);
        p.setAttribute("stroke-width", near ? 2.2 : 1.3);
      }
    }
    svgBox.replaceChildren(svg);
    const keptAll = L.distance.filter(d => d <= hops).length;
    const edgeCounts = kindsOn.map(k => `${fmt(L.edges[k].filter(([a, b]) => L.distance[a] <= hops && L.distance[b] <= hops).length)} ${k}`);
    summary.textContent = `${g.title}: ${fmt(shown)} line nodes listed, ${fmt(arcs.length)} edges drawn` +
      (outside ? ` (${fmt(outside)} of them go to lines outside this listing, drawn as short stubs)` : "") +
      `. In the whole PR, keeping lines within ${hops} ${hops === 1 ? "step" : "steps"} keeps ${fmt(keptAll)} of ${fmt(L.count)} ` +
      `line nodes and ${edgeCounts.join(", ") || "no"} edges` + (hops < 2 ? ", as a build with that many hops would." : ".");
  }
  function around(lines) {
    const out = [];
    for (const n of [...new Set(lines)].sort((a, b) => a - b)) {
      const a = Math.max(1, n - 3), b = n + 3;
      if (out.length && a <= out[out.length - 1][1] + 1) out[out.length - 1][1] = Math.max(out[out.length - 1][1], b);
      else out.push([a, b]);
    }
    return out;
  }
  draw();
  showGroupDetails();
}

// --------------------------------------------------------------------------- the AST sub-tab (S9)
function renderAst(el, v) {
  const A = v.ast;
  let current = 0;
  const list = h("div", {class: "list"});
  const filter = h("input", {class: "filter", placeholder: `filter ${A.methods.length} methods by name`});
  list.append(filter);
  const buttons = A.methods.map((t, ti) => {
    const b = h("button", {onclick: () => { current = ti; draw(); }}, t.title,
                h("span", {class: "meta", text: `${fmt(t.changed)} changed of ${fmt(t.total)} ast nodes`}));
    list.append(b);
    return b;
  });
  filter.addEventListener("input", () => {
    const q = filter.value.toLowerCase();
    A.methods.forEach((t, ti) => { buttons[ti].hidden = q && !t.name.toLowerCase().includes(q); });
  });
  const svg = s("svg", {"font-family": SANS, style: "height:70vh"});
  let content = s("g");
  svg.append(content);
  const zoom = panZoom(svg, {getBBox: () => content.getBBox()});
  const legend = h("div", {class: "legend"});
  const note = h("p", {class: "small muted"});
  const panel = h("div", {class: "details"});
  el.append(h("div", {class: "toolbar"}, h("button", {class: "small", onclick: () => zoom.fit(), text: "Reset view"}),
              h("button", {class: "small", onclick: () => zoom.all(), text: "Show all"}),
              h("button", {class: "small", text: "Save SVG", onclick: () => saveSvg(svg, content, fileName(`${v.name}_ast_${A.methods[current].title}`))})),
            legend, note, h("div", {class: "work three"}, list,
            h("div", {class: "canvas"}, svg, h("div", {class: "hint", text: "scroll to zoom · drag to move · double-click to reset"})), panel));
  v.showTree = m => { const ti = A.methods.findIndex(t => t.method === m); if (ti >= 0) { current = ti; draw(); } };
  function draw() {
    buttons.forEach((b, ti) => b.classList.toggle("on", ti === current));
    const t = A.methods[current], UX = 74, UY = 80;
    const fresh = s("g");
    svg.replaceChild(fresh, content);
    content = fresh;
    const at = Object.fromEntries(t.nodes.map(n => [n.i, n]));
    for (const n of t.nodes) {
      const p = at[n.parent];
      if (p) content.append(s("line", {x1: n.x * UX, y1: n.y * UY, x2: p.x * UX, y2: p.y * UY, stroke: "#9a9a9a", "stroke-width": 1}));
    }
    for (const n of t.nodes) {
      const g = s("g", {transform: `translate(${n.x * UX},${n.y * UY})`});
      g.append(s("circle", {r: 8, fill: ACTION[n.action], stroke: "#555555", "stroke-width": 0.8}));
      if (MARK[n.action]) g.append(s("text", {y: 3.5, "text-anchor": "middle", "font-size": 10, "font-weight": "bold",
                                              fill: n.action === "unchanged" ? INK : "#ffffff"}, MARK[n.action]));
      g.append(multiline(wrap(n.kind, 13, 2), 0, 22, {"text-anchor": "middle", "font-size": 10.5, fill: INK}, 11.5));
      if (n.words) g.append(multiline(wrap(n.words, 14, 2), 0, 22 + 11.5 * wrap(n.kind, 13, 2).length,
                                      {"text-anchor": "middle", "font-size": 10, fill: INK2}, 11));
      if (n.hidden) g.append(s("text", {x: 10, y: -7, "font-size": 9.5, fill: INK3}, `+${n.hidden}`));
      g.addEventListener("mouseenter", evt => tipShow(evt, n.kind, [n.action + (n.hidden ? `, ${n.hidden} nodes folded below` : ""), n.words ? `words: ${n.words}` : ""].filter(Boolean)));
      g.addEventListener("mousemove", tipMove);
      g.addEventListener("mouseleave", tipHide);
      content.append(g);
    }
    legend.replaceChildren(...A.actions.filter(a => t.mix[a]).map(a =>
      h("span", {}, swatch(ACTION[a]), `${MARK[a] ? MARK[a] + " " : ""}${a}: ${fmt(t.mix[a])}`)));
    note.textContent = `${t.name}: ${fmt(t.total)} ast nodes` + (t.shown < t.total ? `, ${fmt(t.shown)} drawn. A large tree ` +
      "folds its unchanged parts first, and +k counts the nodes folded under a node." : ".") +
      (t.roots > 1 ? ` ${t.roots} trees: the old and new declarations were not paired.` : "") +
      (A.kinds_named ? "" : " Kinds are numbers: PR_Risk_Main's kind names were not at hand.");
    showDetails(panel, v.details[`method:${t.method}`]);
    zoom.fit();
  }
  draw();
}

// --------------------------------------------------------------------------- the schema sub-tab
function renderSchema(el, v) {
  const nodes = h("table", {class: "grid"}, h("tr", {}, h("th", {text: "node type"}), h("th", {class: "num", text: "nodes"}),
    h("th", {text: "named numbers"}), h("th", {text: "embedding"})));
  for (const n of v.schema.nodes)
    nodes.append(h("tr", {class: n.count ? null : "dim"}, h("td", {}, swatch(TYPE[n.type] || INK3), PLURAL[n.type] || n.type),
      h("td", {class: "num", text: fmt(n.count)}),
      h("td", {class: "small"}, h("b", {text: `${n.numbers.length}: `}), n.numbers.join(", ")),
      h("td", {class: "small", text: n.embedding_text || "none"})));
  const edges = h("table", {class: "grid"}, h("tr", {}, h("th", {text: "from"}), h("th", {text: "relation"}),
    h("th", {text: "to"}), h("th", {class: "num", text: "edges"}), h("th", {text: "note"})));
  for (const e of v.schema.edges)
    edges.append(h("tr", {class: e.count ? null : "dim"}, h("td", {}, swatch(TYPE[e.src] || INK3), e.src),
      h("td", {}, h("code", {text: e.rel})), h("td", {}, swatch(TYPE[e.dst] || INK3), e.dst), h("td", {class: "num", text: fmt(e.count)}),
      h("td", {class: "small muted", text: e.rel.startsWith("rev_") ? `the transpose of ${e.dst} ${e.rel.slice(4)} ${e.src}` : ""})));
  el.append(h("h3", {text: "Node types"}), nodes,
            h("p", {class: "small muted", text: "Greyed rows: the graph keeps an empty store of that type, as the trainer needs."}),
            h("h3", {text: "Edge types"}), edges,
            h("p", {class: "small muted", text: "The model reads every stored relation, rev_ copies included, each as a relation of its own."}));
}

init();
})();
