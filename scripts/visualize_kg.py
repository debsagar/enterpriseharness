"""Generate a self-contained, offline interactive HTML visualizer for the OCEL 2.0 Temporal KG.

Usage:
    python3 scripts/visualize_kg.py --jsonl /path/to/sandbox --cutoff 2027-02-12 --out docs/kg_norvale_t3_0001.html
    python3 scripts/visualize_kg.py --sqlite /path/to/db.sqlite --out docs/kg_crmarena.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from enterpriseharness.world_model import MinimalWorldModel

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EnterpriseHarness · OCEL 2.0 Temporal KG Visualizer</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --fg:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --ok:#34d399; --warn:#fbbf24; }}
  body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); padding:20px; }}
  h1 {{ margin:0 0 6px 0; font-size:20px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:16px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }}
  .kpi .v {{ font-size:22px; font-weight:700; color:var(--accent); }}
  .kpi .l {{ font-size:12px; color:var(--muted); }}
  .split {{ display:grid; grid-template-columns:1.25fr 1fr; gap:16px; }}
  @media (max-width: 960px) {{ .split {{ grid-template-columns:1fr; }} }}
  .panel {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; margin-bottom:16px; }}
  .panel h2 {{ margin:0 0 10px 0; font-size:15px; color:var(--accent); }}
  svg {{ width:100%; height:420px; background:#0b1220; border-radius:8px; border:1px solid var(--border); }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; }}
  .pill {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; background:#0ea5e922; color:var(--accent); border:1px solid #38bdf844; }}
  .card {{ background:#0b1220; border:1px solid var(--border); border-radius:8px; padding:10px; margin-bottom:8px; font-size:12px; }}
  input {{ width:100%; box-sizing:border-box; padding:8px; margin-bottom:10px; border-radius:6px; border:1px solid var(--border); background:#0b1220; color:var(--fg); }}
</style>
</head>
<body>
  <h1>EnterpriseHarness · OCEL 2.0 Temporal Knowledge Graph</h1>
  <div class="sub">Source: <code>{source}</code> · Cutoff: <strong>{cutoff}</strong></div>

  <div class="grid">
    <div class="kpi"><div class="v">{n_objects}</div><div class="l">OCEL Objects (sampled)</div></div>
    <div class="kpi"><div class="v">{n_events}</div><div class="l">Dated Events (<= cutoff)</div></div>
    <div class="kpi"><div class="v">{n_joins}</div><div class="l">Auto-Discovered Joins</div></div>
    <div class="kpi"><div class="v">{n_ledgers}</div><div class="l">Signed Ledger Tables</div></div>
    <div class="kpi"><div class="v">{n_hidden}</div><div class="l">Role-Hidden Tables (=UNKNOWN)</div></div>
    <div class="kpi"><div class="v">{n_cards}</div><div class="l">Active Rule Cards</div></div>
  </div>

  <div class="split">
    <div class="panel">
      <h2>Auto-Discovered Cross-Table Join Graph (O2O / Value Overlap)</h2>
      <svg id="graph" viewBox="0 0 760 420"></svg>
    </div>
    <div class="panel">
      <h2>Active Versioned Rule Cards & Empirical Transitions</h2>
      <div id="cards"></div>
      <div id="transitions"></div>
    </div>
  </div>

  <div class="panel">
    <h2>OCEL 2.0 Event Timeline Explorer</h2>
    <input id="filter" placeholder="Filter events by object, table, date, or summary..." />
    <table>
      <thead><tr><th>Date</th><th>Table / Event Type</th><th>Event ID</th><th>Summary</th></tr></thead>
      <tbody id="ev-body"></tbody>
    </table>
  </div>

<script>
const KG = {kg_json};

// 1. Render table-level join graph (diverse edges across tables, or transition graph when <= 3 tables)
(function renderGraph() {{
  const svg = document.getElementById("graph");
  const ns = "http://www.w3.org/2000/svg";
  // Pick up to 24 diverse edges (max 3 per table pair) so high-volume tables don't starve bridges
  const rawJoins = KG.joins || [];
  const seenPairs = new Set();
  const joins = [];
  for (const j of rawJoins) {{
    const key = [j.left_table, j.right_table].sort().join("|");
    if (seenPairs.has(key)) continue;
    seenPairs.add(key);
    joins.push(j);
    if (joins.length >= 24) break;
  }}
  const tableSet = new Set();
  joins.forEach(j => {{ tableSet.add(j.left_table); tableSet.add(j.right_table); }});

  // If dataset has <= 3 tables (e.g., BPI 2019 cases+events), visualize the Empirical Process Transition Graph!
  const transKeys = Object.keys(KG.transitions || {{}});
  if (tableSet.size <= 3 && transKeys.length > 0) {{
    const tmap = KG.transitions[transKeys[0]];
    const states = new Set();
    const edges = [];
    Object.entries(tmap).forEach(([s1, nxts]) => {{
      states.add(s1);
      nxts.slice(0, 3).forEach(([s2, cnt, p]) => {{
        if (p >= 0.08) {{
          states.add(s2);
          edges.push({{ from: s1, to: s2, cnt, p }});
        }}
      }});
    }});
    const nodes = Array.from(states).slice(0, 14);
    const cx = 380, cy = 210, r = 155;
    const pos = {{}};
    nodes.forEach((n, i) => {{
      const a = (2 * Math.PI * i) / Math.max(1, nodes.length) - Math.PI / 2;
      pos[n] = {{ x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) }};
    }});
    edges.forEach(e => {{
      const p1 = pos[e.from], p2 = pos[e.to];
      if (!p1 || !p2) return;
      const line = document.createElementNS(ns, "line");
      line.setAttribute("x1", p1.x); line.setAttribute("y1", p1.y);
      line.setAttribute("x2", p2.x); line.setAttribute("y2", p2.y);
      line.setAttribute("stroke", "#34d39988");
      line.setAttribute("stroke-width", Math.max(1, e.p * 4));
      svg.appendChild(line);
    }});
    nodes.forEach(n => {{
      const p = pos[n];
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", p.x); c.setAttribute("cy", p.y); c.setAttribute("r", 7);
      c.setAttribute("fill", "#34d399");
      svg.appendChild(c);
      const t = document.createElementNS(ns, "text");
      t.setAttribute("x", p.x + 10); t.setAttribute("y", p.y + 4);
      t.setAttribute("fill", "#e2e8f0"); t.setAttribute("font-size", "10");
      t.textContent = n.slice(0, 26);
      svg.appendChild(t);
    }});
    return;
  }}

  const nodes = Array.from(tableSet);
  const cx = 380, cy = 210, r = 155;
  const pos = {{}};
  nodes.forEach((n, i) => {{
    const a = (2 * Math.PI * i) / Math.max(1, nodes.length) - Math.PI / 2;
    pos[n] = {{ x: cx + r * Math.cos(a), y: cy + r * Math.sin(a) }};
  }});
  joins.forEach(j => {{
    const p1 = pos[j.left_table], p2 = pos[j.right_table];
    if (!p1 || !p2) return;
    const line = document.createElementNS(ns, "line");
    line.setAttribute("x1", p1.x); line.setAttribute("y1", p1.y);
    line.setAttribute("x2", p2.x); line.setAttribute("y2", p2.y);
    line.setAttribute("stroke", "#38bdf866");
    line.setAttribute("stroke-width", Math.min(4, 1 + Math.log10(1 + j.overlap_count)));
    svg.appendChild(line);
  }});
  nodes.forEach(n => {{
    const p = pos[n];
    const c = document.createElementNS(ns, "circle");
    c.setAttribute("cx", p.x); c.setAttribute("cy", p.y); c.setAttribute("r", 8);
    c.setAttribute("fill", "#38bdf8");
    svg.appendChild(c);
    const t = document.createElementNS(ns, "text");
    t.setAttribute("x", p.x + 11); t.setAttribute("y", p.y + 4);
    t.setAttribute("fill", "#e2e8f0"); t.setAttribute("font-size", "11");
    t.textContent = n;
    svg.appendChild(t);
  }});
}})();

// 2. Render Rule Cards & Empirical Transitions
(function renderCards() {{
  const el = document.getElementById("cards");
  if (!KG.rule_cards.length) {{
    el.innerHTML = '<div class="card" style="color:#94a3b8">No active rule cards attached to this snapshot.</div>';
  }} else {{
    el.innerHTML = KG.rule_cards.map(c =>
      `<div class="card"><span class="pill">${{c.rule_id}} v${{c.version}}</span> <span style="color:#94a3b8">${{c.scope}}</span><div style="margin-top:6px">${{c.text}}</div></div>`
    ).join("");
  }}
  const tr = document.getElementById("transitions");
  const keys = Object.keys(KG.transitions || {{}});
  if (keys.length) {{
    let htmlStr = '<h2 style="margin-top:14px">Empirical State Transitions P(next | current)</h2>';
    keys.slice(0, 2).forEach(k => {{
      htmlStr += `<div class="card"><strong>${{k}}</strong>`;
      Object.entries(KG.transitions[k]).slice(0, 5).forEach(([s1, nxts]) => {{
        const row = nxts.slice(0, 3).map(([s2, cnt, p]) => `${{s2}} (${{Math.round(p*100)}}%, n=${{cnt}})`).join(", ");
        htmlStr += `<div style="margin-top:4px;color:#cbd5e1"><code>${{s1}}</code> → ${{row}}</div>`;
      }});
      htmlStr += "</div>";
    }});
    tr.innerHTML = htmlStr;
  }}
}})();

// 3. Render filterable OCEL event timeline
function renderEvents(q) {{
  const body = document.getElementById("ev-body");
  const low = (q || "").toLowerCase();
  const rows = KG.events.filter(e =>
    !low || `${{e.date}} ${{e.type}} ${{e.id}} ${{e.summary}}`.toLowerCase().includes(low)
  ).slice(0, 80);
  body.innerHTML = rows.map(e =>
    `<tr><td>${{e.date}}</td><td><span class="pill">${{e.type}}</span></td><td><code>${{e.id}}</code></td><td>${{e.summary}}</td></tr>`
  ).join("");
}}
document.getElementById("filter").addEventListener("input", e => renderEvents(e.target.value));
renderEvents("");
</script>
</body>
</html>
"""


def write_kg_html(wm: MinimalWorldModel, out_path: Path) -> Path:
    kg = wm.export_ocel_kg()
    page = _HTML_TEMPLATE.format(
        source=html.escape(str(kg["source_name"])),
        cutoff=html.escape(str(kg["cutoff_date"] or "none")),
        n_objects=len(kg["objects"]),
        n_events=len(kg["events"]),
        n_joins=len(kg["joins"]),
        n_ledgers=len(kg["signed_ledger_tables"]),
        n_hidden=len(kg["hidden_or_empty_tables"]),
        n_cards=len(kg["rule_cards"]),
        kg_json=json.dumps(kg),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", type=Path)
    p.add_argument("--sqlite", type=Path)
    p.add_argument("--cutoff", default=None)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.jsonl:
        wm = MinimalWorldModel.from_jsonl_dir(a.jsonl, cutoff_date=a.cutoff)
    elif a.sqlite:
        wm = MinimalWorldModel.from_sqlite(a.sqlite, cutoff_date=a.cutoff)
    else:
        raise SystemExit("Provide --jsonl or --sqlite")
    out = write_kg_html(wm, a.out)
    print(f"Wrote OCEL 2.0 Temporal KG visualization: {out}")


if __name__ == "__main__":
    main()
