"""Read the frozen first pass and independent completion jobs. No model calls."""

import csv
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from benchmarks.phase1.luna_haiku import HAIKU, LUNA, NAMES, SIZES

ARMS = ["Bare", "Ours", "Codex", "Claude Code", "Antigravity"]


def metrics(tasks, n):
    first = [v[0] for v in tasks.values() if 0 in v]
    full = [all(v.values()) for v in tasks.values() if set(v) == set(range(4))]
    return [round(sum(x) * 100 / n, 2) if len(x) == n else "" for x in (first, full)]


def dashboard(panel):
    groups = defaultdict(lambda: defaultdict(dict))
    costs = defaultdict(float)
    with sqlite3.connect(f"file:{panel.parent / 'budget.sqlite'}?mode=ro", uri=True) as db:
        paid = dict(db.execute("select job,sum(cost) from calls where status='ok' group by job"))
        reserved = db.execute("select sum(cost) from calls where status='reserved'").fetchone()[0] or 0
    for folder in ["trials", "more"]:
        for path in (panel / folder).glob("*/result.json"):
            r = json.loads(path.read_text())
            d, i, rep = r["benchmark"], r["index"], r["rep"]
            if i not in range(SIZES[d]) or rep not in range(4) or type(r["passed"]) is not bool:
                raise ValueError(path)
            b = "tau" if d in ("airline", "retail") else d
            a = {
                "api": {"bare": "Bare", "harness": "Ours"}[r["arm"]],
                "claude": "Claude Code",
                "codex": "Codex",
            }[r["engine"]]
            key = b, r["model"], a
            task = groups[key][d, i]
            if rep in task:
                raise ValueError(f"duplicate trial {path}")
            task[rep] = r["passed"]
            costs[key] += paid.get(path.parent.name, 0)
    tables = {name: [] for name in ["pass1", "pass4", "cost", "progress"]}
    for b, title in NAMES.items():
        n = SIZES[b] if b != "tau" else SIZES["retail"] + SIZES["airline"]
        for m, model in [(LUNA, "Luna"), (HAIKU, "Haiku")]:
            for rows in tables.values():
                rows.append([title, model])
            for a in ARMS:
                k = b, m, a
                tasks = groups[k]
                count = sum(map(len, tasks.values()))
                p1, p4 = metrics(tasks, n)
                cost = round(costs[k] / count, 6) if count and a in ARMS[:2] else ""
                for rows, v in zip(
                    tables.values(), (p1, p4, cost, f"{count}/{4 * n}" if count else ""), strict=True
                ):
                    rows[-1].append(v)
    for name, rows in tables.items():
        dest = panel / (name + ".csv")
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w") as f:
            csv.writer(f).writerows([["Benchmark", "Model", *ARMS], *rows])
        tmp.replace(dest)
    html = """<style>body{font:13px system-ui}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}th,td{padding:7px 4px;border-bottom:1px solid #8884}th:nth-child(-n+2),td:nth-child(-n+2){text-align:left}.best{background:#21a57836;font-weight:750}small{opacity:.8}</style>
    <b>Pass¹ (%)</b> · Best complete score highlighted
    <table><tr><th>Benchmark</th><th>Model</th>"""
    html += "".join(f"<th>{a}</th>" for a in ARMS) + "</tr>"
    for title, model, *values in tables["pass1"]:
        best = max((v for v in values if v != ""), default=None)
        html += f"<tr><td>{title if model == 'Luna' else ''}</td><td>{model}</td>"
        for v in values:
            css = "best" if v == best else ""
            html += f'<td class="{css}">{v:g}</td>' if v != "" else "<td></td>"
        html += "</tr>"
    html += "</table><small>Blank = no complete result. Codex and Claude Code use CLI bridges.</small>"
    (panel / "scores.html").write_text(html)
    (panel / "live-budget.json").write_text(
        json.dumps(dict(total_usd=sum(paid.values()), reserved_usd=reserved, cap_usd=70))
    )


if __name__ == "__main__":
    dashboard(Path(sys.argv[1]))
