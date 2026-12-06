"""Interactive copy of the PCA biplot (scripts/make_pca_figure.py), as one self-contained HTML file.

Hover a point: the exposure, its group and definition, its PC scores, and its strongest prewhitened
correlation with each arrival stream (lag, and whether it crosses the simultaneous limit).
Hover an arrow: the stream's loadings. Click a group in the key to hide or show it; type in the
search box to highlight exposures. No external libraries; works offline.

Run from the repository root:  python scripts/make_pca_interactive.py
Writes outputs/figures_extra/Figure_PCA_biplot_interactive.html
"""
import json
from pathlib import Path

import pandas as pd

from make_pca_figure import GROUPS, LABELS, STREAMS

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "outputs/03_1_cross_correlation"
CODEBOOK = ROOT / "data/processed/daily_panel_lagged_codebook.csv"
OUT = ROOT / "outputs/figures_extra/Figure_PCA_biplot_interactive.html"
MARKERS = {"o": "circle", "s": "square", "^": "triangle-up", "D": "diamond", "v": "triangle-down", "P": "plus"}


def main():
    load = pd.read_csv(IN / "ccf_pca_loadings.csv", index_col=0)
    scores = pd.read_csv(IN / "ccf_pca_scores.csv", index_col=0)
    grid = pd.read_csv(IN / "ccf_exploratory_grid.csv")
    cb = pd.read_csv(CODEBOOK, index_col=0)

    streams = [{"id": s, "name": STREAMS[s], "pc1": round(float(load.loc["PC1", s]), 3),
                "pc2": round(float(load.loc["PC2", s]), 3)} for s in STREAMS]
    points = []
    for code, row in scores.iterrows():
        g = grid[grid["exposure"] == code].set_index("outcome")
        corr = [{"stream": STREAMS[s], "r": round(float(g.loc[s, "peak r"]), 3), "lag": int(g.loc[s, "peak lag"]),
                 "unit": "w" if g.loc[s, "unit"] == "week" else "d", "crosses": bool(g.loc[s, "crosses"])}
                for s in STREAMS if s in g.index]
        points.append({"code": code, "name": LABELS.get(code, (code,))[0], "labelled": code in LABELS,
                       "group": row["group"], "def": str(cb.loc[code, "definition"]) if code in cb.index else "",
                       "pc1": round(float(row["PC1"]), 4), "pc2": round(float(row["PC2"]), 4), "corr": corr})
    groups = [{"id": g, "name": f"{g[0].upper()}{g[1:]}", "color": c, "shape": MARKERS[m],
               "n": int((scores["group"] == g).sum())} for g, (c, m) in GROUPS.items()]
    data = {"streams": streams, "points": points, "groups": groups,
            "ve1": float(load.loc["PC1", "variance explained"]), "ve2": float(load.loc["PC2", "variance explained"])}

    html = TEMPLATE.replace("/*DATA*/", json.dumps(data, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print("wrote", OUT)


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PCA of the cross-correlation screen</title>
<style>
  :root { --bg:#ffffff; --ink:#1f1f1d; --ink2:#5f5e5a; --muted:#8a8984; --grid:#e4e3df; --axis:#8a8984;
          --tip:#ffffff; --tipline:#d6d5d0; --hl:#1f1f1d; }
  @media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
          --bg:#1b1b1a; --ink:#ecebe7; --ink2:#b4b3ae; --muted:#8f8e89; --grid:#2f2f2d; --axis:#6d6c68;
          --tip:#262624; --tipline:#3d3d3a; --hl:#ffffff; } }
  :root[data-theme="dark"] { --bg:#1b1b1a; --ink:#ecebe7; --ink2:#b4b3ae; --muted:#8f8e89; --grid:#2f2f2d;
          --axis:#6d6c68; --tip:#262624; --tipline:#3d3d3a; --hl:#ffffff; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
  main { max-width:1200px; margin:0 auto; padding:20px 16px 32px; }
  h1 { font-size:18px; margin:0 0 4px; }
  .sub { color:var(--ink2); margin:0 0 14px; font-size:13px; }
  .controls { display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; margin-bottom:10px; }
  input[type=search] { font:inherit; padding:5px 9px; border:1px solid var(--tipline); border-radius:6px;
          background:var(--bg); color:var(--ink); min-width:220px; }
  .key { display:flex; flex-wrap:wrap; gap:4px 14px; }
  .key button { font:inherit; font-size:13px; background:none; border:0; color:var(--ink); cursor:pointer;
          display:flex; align-items:center; gap:6px; padding:3px 2px; }
  .key button[aria-pressed=false] { color:var(--muted); text-decoration:line-through; }
  .key button[aria-pressed=false] svg { opacity:.3; }
  .panels { display:flex; flex-wrap:wrap; gap:16px; align-items:flex-start; }
  .panel { flex:1 1 300px; min-width:0; }
  .panel.b { flex:2.2 1 520px; }
  .panel h2 { font-size:14px; margin:0 0 4px; }
  svg.plot { width:100%; height:auto; display:block; overflow:visible; }
  .tick text, .axlab { fill:var(--ink2); font-size:11px; }
  .gridline { stroke:var(--grid); stroke-width:1; }
  .zero { stroke:var(--axis); stroke-width:1; }
  .lbl { fill:var(--ink2); font-size:11px; pointer-events:none; }
  .slbl { fill:var(--ink); font-size:12px; pointer-events:none; }
  .pt { stroke:var(--bg); stroke-width:1; cursor:pointer; }
  .pt.dim { opacity:.15; }
  .pt.hit { stroke:var(--hl); stroke-width:2; }
  .arrow { stroke:var(--ink); stroke-width:1.8; }
  .arrowhit { stroke:transparent; stroke-width:14; cursor:pointer; }
  #tip { position:fixed; pointer-events:none; background:var(--tip); border:1px solid var(--tipline);
         border-radius:8px; padding:9px 11px; font-size:12px; max-width:340px; box-shadow:0 4px 14px rgba(0,0,0,.12);
         display:none; z-index:10; }
  #tip b { font-size:13px; }
  #tip .def { color:var(--ink2); margin:2px 0 6px; }
  #tip table { border-collapse:collapse; width:100%; }
  #tip td, #tip th { padding:1px 6px 1px 0; text-align:left; font-variant-numeric:tabular-nums; }
  #tip th { color:var(--ink2); font-weight:500; }
  .note { color:var(--ink2); font-size:12px; margin-top:12px; }
</style>
</head>
<body>
<main>
  <h1>PCA of the exploratory cross-correlation screen</h1>
  <p class="sub">Strongest prewhitened cross-correlation (lags 0–21 days; 0–3 weeks for weekly series) of 77 exposures with six arrival streams. Hover for details; exploratory and descriptive.</p>
  <div class="controls">
    <input type="search" id="q" placeholder="Search exposures (e.g. pollen, pm, flu)" aria-label="Search exposures">
    <div class="key" id="key" aria-label="Exposure groups: click to hide or show"></div>
  </div>
  <div class="panels">
    <div class="panel"><h2>a&nbsp; Arrival streams (loadings)</h2><svg class="plot" id="pa"></svg></div>
    <div class="panel b"><h2>b&nbsp; Exposures (scores)</h2><svg class="plot" id="pb"></svg></div>
  </div>
  <p class="note">Streams pointing the same way respond alike; exposures far along a stream's direction correlate most with that stream relative to the others. "Crosses" = the correlation exceeds the simultaneous 95% limit from 1,000 dummy exposures.</p>
</main>
<div id="tip" role="tooltip"></div>
<script>
const D = /*DATA*/;
const NS = "http://www.w3.org/2000/svg";
const tip = document.getElementById("tip");
const hidden = new Set();
let query = "";

function el(name, attrs, parent) {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function shapePath(shape, r) {
  const s = r * 0.9;
  switch (shape) {
    case "square": return `M${-s},${-s}H${s}V${s}H${-s}Z`;
    case "triangle-up": return `M0,${-r * 1.1}L${r},${r * 0.8}H${-r}Z`;
    case "triangle-down": return `M0,${r * 1.1}L${r},${-r * 0.8}H${-r}Z`;
    case "diamond": return `M0,${-r * 1.2}L${r},0L0,${r * 1.2}L${-r},0Z`;
    case "plus": { const t = r * 0.38; return `M${-t},${-r}H${t}V${-t}H${r}V${t}H${t}V${r}H${-t}V${t}H${-r}V${-t}H${-t}Z`; }
    default: return `M${r},0A${r},${r} 0 1,1 ${-r},0A${r},${r} 0 1,1 ${r},0`;
  }
}
function axes(svg, xr, yr, W, H, m, xlab, ylab, step) {
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const sx = v => m.l + (v - xr[0]) / (xr[1] - xr[0]) * (W - m.l - m.r);
  const sy = v => H - m.b - (v - yr[0]) / (yr[1] - yr[0]) * (H - m.t - m.b);
  const g = el("g", {}, svg);
  const fmt = v => (Math.abs(v) < 1e-9 ? "0" : v.toFixed(step < 0.1 ? 2 : 1)).replace("-", "−");
  for (let v = Math.ceil(xr[0] / step) * step; v <= xr[1] + 1e-9; v += step) {
    el("line", {x1: sx(v), x2: sx(v), y1: m.t, y2: H - m.b, class: "gridline"}, g);
    const t = el("g", {class: "tick"}, g);
    el("text", {x: sx(v), y: H - m.b + 16, "text-anchor": "middle"}, t).textContent = fmt(v);
  }
  for (let v = Math.ceil(yr[0] / step) * step; v <= yr[1] + 1e-9; v += step) {
    el("line", {x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v), class: "gridline"}, g);
    const t = el("g", {class: "tick"}, g);
    el("text", {x: m.l - 6, y: sy(v) + 4, "text-anchor": "end"}, t).textContent = fmt(v);
  }
  el("line", {x1: sx(0), x2: sx(0), y1: m.t, y2: H - m.b, class: "zero"}, g);
  el("line", {x1: m.l, x2: W - m.r, y1: sy(0), y2: sy(0), class: "zero"}, g);
  el("text", {x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "axlab"}, g).textContent = xlab;
  el("text", {x: 12, y: (m.t + H - m.b) / 2, "text-anchor": "middle", class: "axlab",
              transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})`}, g).textContent = ylab;
  return [sx, sy];
}
function showTip(html, ev) {
  tip.innerHTML = html;
  tip.style.display = "block";
  moveTip(ev);
}
function moveTip(ev) {
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + w > innerWidth - 8) x = ev.clientX - w - pad;
  if (y + h > innerHeight - 8) y = ev.clientY - h - pad;
  tip.style.left = Math.max(8, x) + "px";
  tip.style.top = Math.max(8, y) + "px";
}
function hideTip() { tip.style.display = "none"; }
const pct = v => (v * 100).toFixed(1) + "%";
const num = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(3);
const xlab = `PC1 (${pct(D.ve1)} of variance)`, ylab = `PC2 (${pct(D.ve2)} of variance)`;

// Panel a: loadings
(function () {
  const svg = document.getElementById("pa");
  const [sx, sy] = axes(svg, [-0.2, 1.1], [-0.55, 0.85], 380, 440, {l: 46, r: 12, t: 8, b: 38}, xlab, ylab, 0.2);
  const defs = el("defs", {}, svg);
  const mk = el("marker", {id: "ah", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse"}, defs);
  el("path", {d: "M0,0L10,5L0,10Z", fill: "currentColor"}, mk);
  svg.style.color = getComputedStyle(document.body).color;
  for (const s of D.streams) {
    el("line", {x1: sx(0), y1: sy(0), x2: sx(s.pc1), y2: sy(s.pc2), class: "arrow", "marker-end": "url(#ah)"}, svg);
    el("text", {x: sx(s.pc1) + 7, y: sy(s.pc2) + 4, class: "slbl"}, svg).textContent = s.name;
    const hit = el("line", {x1: sx(0), y1: sy(0), x2: sx(s.pc1), y2: sy(s.pc2), class: "arrowhit"}, svg);
    const html = `<b>${s.name}</b><table><tr><th>PC1 loading</th><td>${num(s.pc1)}</td></tr><tr><th>PC2 loading</th><td>${num(s.pc2)}</td></tr></table>`;
    hit.addEventListener("mouseenter", ev => showTip(html, ev));
    hit.addEventListener("mousemove", moveTip);
    hit.addEventListener("mouseleave", hideTip);
  }
})();

// Panel b: scores
const marks = [];
(function () {
  const svg = document.getElementById("pb");
  const [sx, sy] = axes(svg, [-0.26, 0.47], [-0.46, 0.3], 760, 790, {l: 50, r: 20, t: 8, b: 38}, xlab, ylab, 0.1);
  const G = Object.fromEntries(D.groups.map(g => [g.id, g]));
  const layer = el("g", {}, svg), labels = el("g", {}, svg);
  for (const p of D.points) {
    const g = G[p.group];
    const m = el("path", {d: shapePath(g.shape, 6), transform: `translate(${sx(p.pc1)},${sy(p.pc2)})`,
                          fill: g.color, class: "pt", tabindex: 0, "aria-label": `${p.name}, ${g.name}`}, layer);
    let lbl = null;
    if (p.labelled) {
      lbl = el("text", {x: sx(p.pc1) + 9, y: sy(p.pc2) + 4, class: "lbl"}, labels);
      lbl.textContent = p.name;
    }
    const rows = p.corr.map(c => `<tr><td>${c.stream}</td><td>${num(c.r)}</td><td>${c.lag}${c.unit}</td><td>${c.crosses ? "yes" : ""}</td></tr>`).join("");
    const html = `<b>${p.name}</b>${p.name !== p.code ? ` <span style="color:var(--muted)">${p.code}</span>` : ""}
      <div class="def">${g.name}${p.def ? " · " + p.def : ""}</div>
      <div>PC1 ${num(p.pc1)} · PC2 ${num(p.pc2)}</div>
      <table><tr><th>Stream</th><th>r</th><th>lag</th><th>crosses</th></tr>${rows}</table>`;
    for (const t of ["mouseenter", "focus"]) m.addEventListener(t, ev => showTip(html, ev.clientX ? ev : {clientX: m.getBoundingClientRect().right, clientY: m.getBoundingClientRect().top}));
    m.addEventListener("mousemove", moveTip);
    for (const t of ["mouseleave", "blur"]) m.addEventListener(t, hideTip);
    marks.push({p, m, lbl});
  }
})();

function refresh() {
  const q = query.trim().toLowerCase();
  for (const {p, m, lbl} of marks) {
    const off = hidden.has(p.group);
    const match = q && (p.code.toLowerCase().includes(q) || p.name.toLowerCase().includes(q) || p.def.toLowerCase().includes(q));
    m.style.display = off ? "none" : "";
    m.classList.toggle("dim", !!q && !match);
    m.classList.toggle("hit", !!match);
    if (lbl) lbl.style.display = off ? "none" : "";
  }
}

// Key: click to hide or show a group
const key = document.getElementById("key");
for (const g of D.groups) {
  const b = document.createElement("button");
  b.setAttribute("aria-pressed", "true");
  b.innerHTML = `<svg width="14" height="14" viewBox="-7 -7 14 14"><path d="${shapePath(g.shape, 5)}" fill="${g.color}"/></svg>${g.name} (${g.n})`;
  b.addEventListener("click", () => {
    const on = b.getAttribute("aria-pressed") === "true";
    b.setAttribute("aria-pressed", on ? "false" : "true");
    on ? hidden.add(g.id) : hidden.delete(g.id);
    refresh();
  });
  key.appendChild(b);
}
document.getElementById("q").addEventListener("input", e => { query = e.target.value; refresh(); });
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
