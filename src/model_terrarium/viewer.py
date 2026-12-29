"""A self-contained HTML viewer for a link store: one static file, data embedded as JSON, no server.

Three views: components ranked across runs (table and bar chart), every run where one component mattered, and one
run's linked objects as a diagram. Built by `Store.view_html` and `model-terrarium links view`.
"""
from __future__ import annotations

import datetime as _dt
import json
import os

DEFAULT_KEEP = 20  # per run and kind, components with rank <= this are embedded (the CLI keeps the top 20 neurons)


def _causal(verdict: str | None) -> bool:
    return bool(verdict) and (verdict.startswith("causal") or ": causal" in verdict)


def view_data(store, keep: int = DEFAULT_KEEP, title: str | None = None) -> dict:
    """Everything the viewer shows, as plain JSON-able data."""
    db = store.db
    comps = {}
    for r in db.execute("""
        SELECT c.id, c.model, c.kind, c.layer, c.idx, c.label,
          COUNT(CASE WHEN l.kind='pushes_toward' THEN 1 END) AS pushed_runs,
          AVG(CASE WHEN l.kind='pushes_toward' THEN l.value END) AS mean_push,
          COUNT(CASE WHEN l.kind='confirmed_by' THEN 1 END) AS tested,
          AVG(CASE WHEN l.kind='confirmed_by' THEN l.value END) AS mean_drop,
          AVG(CASE WHEN l.kind='confirmed_by' THEN l.control_mean END) AS mean_control
        FROM components c JOIN links l ON l.component_id=c.id GROUP BY c.id"""):
        comps[r["id"]] = dict(r)
    confirmed = {}
    for r in db.execute("SELECT component_id, verdict FROM links WHERE kind='confirmed_by'"):
        confirmed[r["component_id"]] = confirmed.get(r["component_id"], 0) + _causal(r["verdict"])

    runs, used = [], set()
    for run in db.execute("SELECT * FROM runs ORDER BY id"):
        rows = db.execute("SELECT l.*, c.kind AS ckind FROM links l JOIN components c ON c.id=l.component_id"
                          " WHERE l.run_id=? ORDER BY l.id", (run["id"],)).fetchall()
        per: dict[int, dict] = {}
        for l in rows:
            e = per.setdefault(l["component_id"], {"c": l["component_id"]})
            if l["kind"] == "pushes_toward":
                e["push"], e["rank"] = l["value"], l["rank"]
            elif l["kind"] == "reads":
                e.setdefault("reads", []).append({"token": l["token"], "pos": l["token_pos"], "share": l["value"]})
            else:
                e["proof"] = {"drop": l["value"], "control_mean": l["control_mean"], "control_max": l["control_max"],
                              "controls": l["controls"], "p": l["p_value"], "verdict": l["verdict"],
                              "held": _causal(l["verdict"])}
        kept = [e for e in per.values() if (e.get("rank") or 10**9) <= keep or "proof" in e]
        for e in kept:
            e.get("reads", []).sort(key=lambda x: -x["share"])
        used.update(e["c"] for e in kept)
        runs.append({"id": run["id"], "prompt": run["prompt"], "model": run["model"], "created": run["created"],
                     "answer": run["answer"], "answer_prob": run["answer_prob"], "top_token": run["top_token"],
                     "wrong": run["wrong"], "metric": run["metric"], "metric_value": run["metric_value"],
                     "tags": run["tags"], "links": kept})

    from .links import name
    components = [{"id": c["id"], "name": name(c["kind"], c["layer"], c["idx"]), "kind": c["kind"], "layer": c["layer"],
                   "idx": c["idx"], "model": c["model"], "label": c["label"], "pushed_runs": c["pushed_runs"],
                   "mean_push": c["mean_push"], "tested": c["tested"], "confirmed": confirmed.get(c["id"], 0),
                   "mean_drop": c["mean_drop"], "mean_control": c["mean_control"]}
                  for c in comps.values() if c["id"] in used]
    created = [r["created"] for r in runs if r["created"]]
    return {"title": title or "Link store", "generated": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "models": sorted({r["model"] for r in runs}), "first": min(created, default=None),
            "last": max(created, default=None), "keep": keep, "components": components, "runs": runs}


def render(data: dict) -> str:
    blob = json.dumps(data, separators=(",", ":"), default=str).replace("<", "\\u003c").replace(">", "\\u003e") \
        .replace("&", "\\u0026")
    return _TEMPLATE.replace("__TITLE__", _esc(data["title"])).replace("__PROOF__", _esc(proof_text(data))) \
        .replace("__DATA__", blob)


def proof_text(data: dict) -> str:
    """How the stored proofs were made, read from their verdicts (older stores have no tag: zero ablation, controls
    from any layer for heads)."""
    verdicts = [l["proof"]["verdict"] or "" for r in data.get("runs", []) for l in r.get("links", []) if "proof" in l]
    mean = any("[mean ablation" in v for v in verdicts)
    zero_tagged = any("[zero ablation" in v for v in verdicts)
    if mean and zero_tagged:
        return ("the component is switched off (zero or mean ablation; each proof says which) and the drop in the "
                "metric is compared with switching off random components of the same kind in the same layer.")
    if mean:
        return ("the component is set to its mean over reference prompts (mean ablation) and the drop in the metric is "
                "compared with doing the same to random components of the same kind in the same layer.")
    if zero_tagged:
        return ("the component is switched off (zero ablation) and the drop in the metric is compared with switching "
                "off random components of the same kind in the same layer.")
    return ("the component is switched off (zero ablation) and the drop in the metric is compared with switching off "
            "random components of the same kind (from any layer for heads, an older and weaker control).")


def save(html: str, out: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    return out


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ · model-terrarium</title>
<style>
:root { color-scheme: light dark;
  --bg:#fbfbfa; --fg:#1d1d1b; --muted:#62625d; --line:#d9d8d3; --panel:#f1f0ec; --accent:#2f5fb3;
  --pos:#2f5fb3; --neg:#b4472f; --held:#2e7d4f; --bar:#c9d5ea; --focus:#d48a00; }
@media (prefers-color-scheme: dark) { :root:not([data-theme=light]) {
  --bg:#17181a; --fg:#e8e7e3; --muted:#a3a29c; --line:#3a3b3e; --panel:#212225; --accent:#8db1ef;
  --pos:#8db1ef; --neg:#ee9a85; --held:#7fcf9c; --bar:#34425c; --focus:#ffbf47; } }
:root[data-theme=dark] { --bg:#17181a; --fg:#e8e7e3; --muted:#a3a29c; --line:#3a3b3e; --panel:#212225;
  --accent:#8db1ef; --pos:#8db1ef; --neg:#ee9a85; --held:#7fcf9c; --bar:#34425c; --focus:#ffbf47; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1100px; margin:0 auto; padding:24px 20px 60px; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:28px 0 8px; } h3 { font-size:15px; margin:18px 0 6px; }
p { margin:6px 0; } .muted { color:var(--muted); } .mono, code { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13px; }
.note { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px 14px; margin:14px 0; font-size:14px; }
.note ul { margin:4px 0; padding-left:20px; }
.bar { display:flex; flex-wrap:wrap; gap:14px; align-items:center; margin:10px 0; }
fieldset { border:none; padding:0; margin:0; display:flex; gap:6px; align-items:center; }
legend { float:left; margin-right:6px; color:var(--muted); }
button, select { font:inherit; color:inherit; background:var(--panel); border:1px solid var(--line); border-radius:5px; padding:3px 10px; cursor:pointer; }
button[aria-pressed=true] { background:var(--accent); color:var(--bg); border-color:var(--accent); }
button.link { white-space:nowrap; background:none; border:none; padding:0; color:var(--accent); text-decoration:underline; text-underline-offset:2px; }
:focus-visible { outline:3px solid var(--focus); outline-offset:2px; }
table { border-collapse:collapse; width:100%; font-size:14px; }
th, td { text-align:left; padding:5px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
th { font-weight:600; white-space:nowrap; } th button { background:none; border:none; padding:0; font-weight:600; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
tr.sel td { background:var(--panel); }
.tag { font-size:12px; border:1px solid var(--line); border-radius:4px; padding:0 5px; color:var(--muted); white-space:nowrap; }
.held { color:var(--held); font-weight:600; } .not { color:var(--muted); }
.pos { color:var(--pos); } .neg { color:var(--neg); }
.scroll { overflow-x:auto; }
svg text { fill:var(--fg); font:12px system-ui,sans-serif; }
svg text.halo { paint-order:stroke; stroke:var(--bg); stroke-width:4px; stroke-linejoin:round; } svg .muted { fill:var(--muted); }
#chart { width:100%; }
.prompt { font-family:ui-monospace,Menlo,monospace; font-size:13px; background:var(--panel); padding:2px 5px; border-radius:4px; }
.hidden { display:none; }
</style>
</head>
<body>
<main>
<header>
  <div class="bar" style="justify-content:space-between">
    <h1>__TITLE__</h1>
    <button id="theme" type="button" aria-label="Switch colour theme">Theme: auto</button>
  </div>
  <p class="muted" id="summary"></p>
</header>
<div class="note" role="note">
  <strong>What these numbers are.</strong>
  <ul>
    <li><b>Push</b>: a first-order estimate (activation × gradient) of how much the component moved the metric toward
      the answer. <span id="metricnote"></span> Positive pushes toward the answer, negative pushes away.</li>
    <li><b>Proof</b>: __PROOF__ It <span class="held">held</span> when the drop beat every control and was
      more than 3× their mean. Only the top few components per run were tested.</li>
    <li><b>Reads</b>: where a head attends from the predicting token. It says where it reads, not what it copies.</li>
    <li><b>Labels</b> on SAE features are generated by Neuronpedia: hypotheses, not findings.</li>
  </ul>
</div>

<section aria-labelledby="h-rank">
  <h2 id="h-rank">Components across runs</h2>
  <div class="bar">
    <fieldset id="kinds"><legend>Kind</legend></fieldset>
    <label>Count a run when the component is in the top
      <select id="within"><option>1</option><option>3</option><option selected>5</option><option>8</option><option>20</option></select>
      pushes</label>
  </div>
  <figure style="margin:0">
    <svg id="chart" role="img" aria-labelledby="chart-title"><title id="chart-title">Bar chart</title></svg>
    <figcaption class="muted" style="font-size:13px">Light bar: runs where it was a top push. Dark bar inside: runs where the
      proof held. First 15 rows of the table below, in its current order.</figcaption>
  </figure>
  <div class="scroll"><table id="ctable" aria-describedby="h-rank"><thead></thead><tbody></tbody></table></div>
  <p class="muted" style="font-size:13px" id="pushnote"></p>
</section>

<section id="comp" class="hidden" aria-live="polite" aria-labelledby="h-comp">
  <h2 id="h-comp" tabindex="-1"></h2>
  <p id="comp-sub" class="muted"></p>
  <div class="scroll"><table id="rtable"><thead></thead><tbody></tbody></table></div>
</section>

<section id="run" class="hidden" aria-live="polite" aria-labelledby="h-run">
  <h2 id="h-run" tabindex="-1"></h2>
  <p id="run-sub"></p>
  <svg id="diagram" role="img" aria-labelledby="diagram-title" style="width:100%"><title id="diagram-title">Run diagram</title></svg>
  <p class="muted" style="font-size:13px">Lines into the answer: width shows the size of the push; blue pushes toward the
    answer, red away. A solid line means the proof held, dashed means it was tested and did not hold, dotted means it was not tested.
    Lines from the prompt show the token each head read most, with its attention share.</p>
  <div class="scroll"><table id="etable"><thead></thead><tbody></tbody></table></div>
</section>
</main>

<script type="application/json" id="data">__DATA__</script>
<script>
(function () {
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const C = new Map(D.components.map(c => [c.id, c]));
const R = new Map(D.runs.map(r => [r.id, r]));
const S = { kind: null, within: 5, sort: "top", dir: -1, comp: null, run: null };
const $ = id => document.getElementById(id);
const el = (tag, attrs, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined) e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k instanceof Node ? k : String(k));
  return e;
};
const NS = "http://www.w3.org/2000/svg";
const sv = (tag, attrs, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const f = (x, d = 3) => x === null || x === undefined ? "–" : (+x).toFixed(d);
const signed = (x, d = 3) => x === null || x === undefined ? "–" : (x > 0 ? "+" : "") + (+x).toFixed(d);
const pct = x => x === null || x === undefined ? "–" : (100 * x).toFixed(0) + "%";
const tok = t => JSON.stringify(t);
const cut = (s, n) => s.length > n ? s.slice(0, n - 1) + "…" : s;

// theme
const themes = ["auto", "light", "dark"]; let ti = 0;
try { const t = localStorage.getItem("model-terrarium-theme"); if (themes.includes(t)) ti = themes.indexOf(t); } catch (e) {}
const applyTheme = () => {
  const t = themes[ti];
  if (t === "auto") document.documentElement.removeAttribute("data-theme"); else document.documentElement.setAttribute("data-theme", t);
  $("theme").textContent = "Theme: " + t;
  try { localStorage.setItem("model-terrarium-theme", t); } catch (e) {}
};
$("theme").addEventListener("click", () => { ti = (ti + 1) % 3; applyTheme(); });
applyTheme();

// summary
const metrics = [...new Set(D.runs.map(r => r.metric))];
$("summary").textContent = `${D.runs.length} run${D.runs.length === 1 ? "" : "s"} · model ${D.models.join(", ")}` +
  (D.first ? ` · recorded ${D.first.slice(0, 10)}${D.last && D.last.slice(0, 10) !== D.first.slice(0, 10) ? " to " + D.last.slice(0, 10) : ""}` : "") +
  ` · viewer built ${D.generated.slice(0, 10)}`;
$("metricnote").textContent = "The metric is " + metrics.map(m => m === "logit_diff" ?
  "logit(answer) − logit(wrong token)" : "log p(answer)").join(" or ") + ".";

// component stats under the current "within"
function stats(c) {
  let top = 0;
  for (const r of D.runs) for (const l of r.links) if (l.c === c.id && l.rank && l.rank <= S.within) top++;
  return top;
}
const kinds = [...new Set(D.components.map(c => c.kind))].sort((a, b) => ["head", "neuron", "expert", "feature"].indexOf(a) - ["head", "neuron", "expert", "feature"].indexOf(b));
S.kind = kinds[0] || "head";
for (const k of kinds) $("kinds").append(el("button", { type: "button", "aria-pressed": String(k === S.kind), "data-kind": k,
  onclick: () => { S.kind = k; for (const b of $("kinds").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.kind === k)); drawRank(); } },
  k === "head" ? "Heads" : k === "neuron" ? "Neurons" : k === "expert" ? "Experts" : "SAE features"));
$("within").addEventListener("change", e => { S.within = +e.target.value; drawRank(); });

const COLS = [
  ["name", "Component", false], ["label", "Label (hypothesis)", false], ["top", "Top-push runs", true],
  ["mean_push", "Mean push", true], ["held", "Proof held", true], ["mean_drop", "Mean drop when off", true],
  ["mean_control", "Mean control drop", true]];
function rows() {
  const rs = D.components.filter(c => c.kind === S.kind).map(c => ({ c, top: stats(c) }))
    .filter(x => x.top > 0 || x.c.tested > 0);
  const key = x => S.sort === "top" ? x.top : S.sort === "held" ? (x.c.tested ? x.c.confirmed / x.c.tested + x.c.confirmed * 1e-6 : -1)
    : S.sort === "name" ? x.c.layer * 1e6 + x.c.idx : S.sort === "label" ? (x.c.label || "~") : (x.c[S.sort] ?? -1e9);
  rs.sort((a, b) => { const ka = key(a), kb = key(b); const d = ka < kb ? -1 : ka > kb ? 1 : 0;
    return d * S.dir || (b.top - a.top) || (a.c.layer - b.c.layer) || (a.c.idx - b.c.idx); });
  return rs;
}
function drawRank() {
  const rs = rows();
  const thead = $("ctable").tHead; thead.replaceChildren();
  const tr = el("tr");
  for (const [k, label, num] of COLS) {
    if (k === "label" && S.kind !== "feature") continue;
    const sorted = S.sort === k;
    tr.append(el("th", { class: num ? "num" : "", scope: "col", "aria-sort": sorted ? (S.dir < 0 ? "descending" : "ascending") : "none" },
      el("button", { type: "button", onclick: () => { if (S.sort === k) S.dir = -S.dir; else { S.sort = k; S.dir = num ? -1 : 1; } drawRank(); } },
        label + (sorted ? (S.dir < 0 ? " ▼" : " ▲") : ""))));
  }
  thead.append(tr);
  const tb = $("ctable").tBodies[0]; tb.replaceChildren();
  for (const { c, top } of rs) {
    const row = el("tr", { class: S.comp === c.id ? "sel" : "" });
    row.append(el("td", {}, el("button", { type: "button", class: "link", onclick: () => go("c", c.id) }, c.name)));
    if (S.kind === "feature") row.append(el("td", {}, c.label ? el("span", {}, c.label, " ", el("span", { class: "tag" }, "hypothesis")) : el("span", { class: "muted" }, "no label")));
    row.append(el("td", { class: "num" }, `${top} / ${D.runs.length}`));
    row.append(el("td", { class: "num " + (c.mean_push > 0 ? "pos" : "neg") }, signed(c.mean_push)));
    row.append(el("td", { class: "num" }, c.tested ? `${c.confirmed} / ${c.tested}` : el("span", { class: "muted" }, "not tested")));
    row.append(el("td", { class: "num" }, f(c.mean_drop)));
    row.append(el("td", { class: "num" }, f(c.mean_control)));
    tb.append(row);
  }
  if (!rs.length) tb.append(el("tr", {}, el("td", { colspan: 7, class: "muted" }, "No components of this kind in the top pushes.")));
  $("pushnote").textContent = S.kind === "head" ? "Every head's push is stored for every run, so its mean push is over all runs." :
    "Mean push is over the runs where this component was stored (only the biggest pushes of this kind are kept), so it leans high.";
  drawChart(rs.slice(0, 15));
}
function drawChart(rs) {
  const svg = $("chart"); svg.replaceChildren(sv("title", { id: "chart-title" }, `Top-push runs and proofs held, ${S.kind}s`));
  const W = 1000, rowH = 22, left = 150, right = 70, H = Math.max(1, rs.length) * rowH + 24;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const n = D.runs.length || 1, x = v => left + (W - left - right) * v / n;
  for (let t = 0; t <= n; t += Math.max(1, Math.ceil(n / 8))) {
    svg.append(sv("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 18, stroke: "var(--line)" }));
    svg.append(sv("text", { x: x(t), y: H - 4, "text-anchor": "middle", class: "muted" }, t));
  }
  rs.forEach(({ c, top }, i) => {
    const y = i * rowH + 3;
    svg.append(sv("text", { x: left - 8, y: y + 13, "text-anchor": "end" }, c.name));
    svg.append(sv("rect", { x: left, y, width: Math.max(0, x(top) - left), height: rowH - 6, fill: "var(--bar)" }));
    if (c.confirmed) svg.append(sv("rect", { x: left, y: y + 4, width: Math.max(0, x(Math.min(c.confirmed, n)) - left), height: rowH - 14, fill: "var(--held)" }));
    svg.append(sv("text", { x: x(top) + 6, y: y + 13, class: "muted" }, `${top}` + (c.tested ? ` · held ${c.confirmed}/${c.tested}` : "")));
  });
  if (!rs.length) svg.append(sv("text", { x: 10, y: 16, class: "muted" }, "Nothing to show."));
}

// component view
function drawComp(id) {
  const c = C.get(id); if (!c) return;
  $("comp").classList.remove("hidden");
  $("h-comp").textContent = c.name + (c.label ? " — " + c.label : "");
  $("comp-sub").textContent = (c.label ? "The label is a generated hypothesis. " : "") +
    `Runs where ${c.name} was among the ${D.keep} biggest pushes of its kind or was tested, by rank.`;
  const rs = [];
  for (const r of D.runs) for (const l of r.links) if (l.c === id) rs.push({ r, l });
  rs.sort((a, b) => (a.l.rank ?? 1e9) - (b.l.rank ?? 1e9) || a.r.id - b.r.id);
  const th = $("rtable").tHead; th.replaceChildren(el("tr", {}, ...["Run", "Prompt → answer", "Rank", "Push", "Reads most", "Drop when off", "Control mean (max)", "p", "Proof"]
    .map((h, i) => el("th", { scope: "col", class: [2, 3, 5, 6, 7].includes(i) ? "num" : "" }, h))));
  const tb = $("rtable").tBodies[0]; tb.replaceChildren();
  for (const { r, l } of rs) {
    const rd = l.reads && l.reads[0];
    const p = l.proof;
    tb.append(el("tr", {},
      el("td", {}, el("button", { type: "button", class: "link", onclick: () => go("r", r.id) }, "#" + r.id)),
      el("td", {}, el("span", { class: "prompt" }, r.prompt), " → ", el("b", {}, tok(r.answer))),
      el("td", { class: "num" }, l.rank ?? "–"),
      el("td", { class: "num " + ((l.push ?? 0) > 0 ? "pos" : "neg") }, signed(l.push)),
      el("td", {}, rd ? `${tok(rd.token)} @${rd.pos}, ${pct(rd.share)}` : el("span", { class: "muted" }, c.kind === "head" ? "not stored" : "n/a")),
      el("td", { class: "num" }, p ? f(p.drop) : "–"),
      el("td", { class: "num" }, p ? `${f(p.control_mean)} (${f(p.control_max)})` : "–"),
      el("td", { class: "num" }, p ? f(p.p, 2) : "–"),
      el("td", {}, p ? el("span", { class: p.held ? "held" : "not", title: p.verdict }, p.held ? "held" : "not shown") : el("span", { class: "muted" }, "not tested"))));
  }
}

// run view
function drawRun(id) {
  const r = R.get(id); if (!r) return;
  $("run").classList.remove("hidden");
  $("h-run").textContent = `Run #${r.id}`;
  const sub = $("run-sub"); sub.replaceChildren(el("span", { class: "prompt" }, r.prompt), " → ", el("b", {}, tok(r.answer)),
    ` · p = ${f(r.answer_prob)}` + (r.wrong !== null && r.wrong !== undefined ? ` · wrong token ${tok(r.wrong)}` : "") +
    ` · ${r.metric === "logit_diff" ? "logit difference" : "log p"} = ${f(r.metric_value)}` +
    (r.top_token !== r.answer ? ` · the model's top token was ${tok(r.top_token)}` : ""));
  const byKind = {};
  for (const l of r.links) { const c = C.get(l.c); if (!c || !l.rank) continue; (byKind[c.kind] = byKind[c.kind] || []).push({ l, c }); }
  for (const k in byKind) byKind[k].sort((a, b) => a.l.rank - b.l.rank);
  const shown = [].concat(...["head", "neuron", "expert", "feature"].map(k => (byKind[k] || []).slice(0, 5)));
  // diagram
  const svg = $("diagram"); svg.replaceChildren(sv("title", { id: "diagram-title" }, `Run ${r.id}: prompt, top components, answer`));
  const W = 1000, rowH = 34, H = Math.max(shown.length, 3) * rowH + 40, mid = H / 2;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
  const px = 20, pw = 250, cx = 400, cw = 260, ax = 820, aw = 160;
  const maxPush = Math.max(1e-9, ...shown.map(s => Math.abs(s.l.push)));
  svg.append(sv("rect", { x: px, y: mid - 40, width: pw, height: 80, rx: 6, fill: "var(--panel)", stroke: "var(--line)" }));
  svg.append(sv("text", { x: px + 10, y: mid - 20, class: "muted" }, "prompt"));
  const words = r.prompt.split(/(\s+)/).filter(Boolean); let line = "", lines = [];
  for (const w of words) { if ((line + w).length > 36) { lines.push(line); line = w.trimStart(); } else line += w; }
  lines.push(line); lines = lines.slice(0, 3);
  lines.forEach((t, i) => svg.append(sv("text", { x: px + 10, y: mid - 2 + i * 15, class: "mono" }, t)));
  svg.append(sv("rect", { x: ax, y: mid - 30, width: aw, height: 60, rx: 6, fill: "var(--panel)", stroke: "var(--line)" }));
  svg.append(sv("text", { x: ax + 10, y: mid - 10, class: "muted" }, "answer"));
  svg.append(sv("text", { x: ax + 10, y: mid + 12, style: "font-weight:600" }, cut(tok(r.answer), 18) + "  p " + f(r.answer_prob, 2)));
  shown.forEach(({ l, c }, i) => {
    const y = 20 + i * rowH, yc = y + rowH / 2 - 2;
    const rd = l.reads && l.reads[0];
    if (rd) {
      svg.append(sv("line", { x1: px + pw, y1: mid, x2: cx, y2: yc, stroke: "var(--muted)", "stroke-width": 1 + 3 * rd.share, opacity: .6 }));
      svg.append(sv("text", { x: cx - 8, y: yc - 4, "text-anchor": "end", class: "muted halo" }, `reads ${cut(tok(rd.token), 14)} ${pct(rd.share)}`));
    }
    const p = l.proof, dash = p ? (p.held ? "" : "6 4") : "2 4";
    svg.append(sv("line", { x1: cx + cw, y1: yc, x2: ax, y2: mid, stroke: l.push > 0 ? "var(--pos)" : "var(--neg)",
      "stroke-width": 1 + 6 * Math.abs(l.push) / maxPush, "stroke-dasharray": dash }));
    svg.append(sv("rect", { x: cx, y: y + 2, width: cw, height: rowH - 8, rx: 5, fill: "var(--bg)", stroke: p && p.held ? "var(--held)" : "var(--line)", "stroke-width": p && p.held ? 2 : 1 }));
    svg.append(sv("text", { x: cx + 8, y: yc + 4 }, cut(`${c.name}${c.label ? " · " + c.label + "?" : ""}`, 26)));
    svg.append(sv("text", { x: cx + cw - 8, y: yc + 4, "text-anchor": "end", class: "muted" },
      `${signed(l.push, 2)}${p ? (p.held ? " ✓" : " ✗") : ""}`));
  });
  // evidence table: every stored link of this run, by kind and rank
  const all = r.links.map(l => ({ l, c: C.get(l.c) })).filter(x => x.c)
    .sort((a, b) => ["head", "neuron", "expert", "feature"].indexOf(a.c.kind) - ["head", "neuron", "expert", "feature"].indexOf(b.c.kind) || (a.l.rank ?? 1e9) - (b.l.rank ?? 1e9));
  $("etable").tHead.replaceChildren(el("tr", {}, ...["Component", "Rank", "Push", "Reads (share)", "Drop when off", "Control mean (max), n", "p", "Proof"]
    .map((h, i) => el("th", { scope: "col", class: [1, 2, 4, 5, 6].includes(i) ? "num" : "" }, h))));
  const tb = $("etable").tBodies[0]; tb.replaceChildren();
  for (const { l, c } of all) {
    const p = l.proof;
    tb.append(el("tr", {},
      el("td", {}, el("button", { type: "button", class: "link", onclick: () => go("c", c.id) }, c.name),
        c.label ? el("span", {}, " ", c.label, " ", el("span", { class: "tag" }, "hypothesis")) : null),
      el("td", { class: "num" }, l.rank ?? "–"),
      el("td", { class: "num " + ((l.push ?? 0) > 0 ? "pos" : "neg") }, signed(l.push)),
      el("td", {}, l.reads ? l.reads.map(x => `${tok(x.token)}@${x.pos} ${pct(x.share)}`).join(", ") : ""),
      el("td", { class: "num" }, p ? f(p.drop) : "–"),
      el("td", { class: "num" }, p ? `${f(p.control_mean)} (${f(p.control_max)}), ${p.controls}` : "–"),
      el("td", { class: "num" }, p ? f(p.p, 2) : "–"),
      el("td", {}, p ? el("span", { class: p.held ? "held" : "not", title: p.verdict }, p.verdict) : el("span", { class: "muted" }, "not tested"))));
  }
}

// routing: #c=<component id> or #r=<run id>, so links and the back button work
function go(k, id) { location.hash = `${k}=${id}`; }
function route(focus) {
  const m = /^#([cr])=(\d+)$/.exec(location.hash);
  if (m && m[1] === "c" && C.has(+m[2])) {
    S.comp = +m[2]; const c = C.get(S.comp);
    if (c.kind !== S.kind) { S.kind = c.kind; for (const b of $("kinds").querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.kind === c.kind)); }
    drawRank(); drawComp(S.comp); $("run").classList.add("hidden");
    if (focus) $("h-comp").focus();
  } else if (m && m[1] === "r" && R.has(+m[2])) {
    drawRank(); drawRun(+m[2]); if (focus) $("h-run").focus();
  } else { drawRank(); }
}
window.addEventListener("hashchange", () => route(true));
route(false);
})();
</script>
</body>
</html>
"""
