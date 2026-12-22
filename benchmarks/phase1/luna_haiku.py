"""Live single-trial panel. Keep Codex bridge and API spend distinct."""

import csv
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

SIZES = {"norvale": 25, "crm": 44, "memory": 500, "retail": 115, "airline": 50}
NAMES = {"norvale": "Norvale", "crm": "CRMArena-Pro B2B", "memory": "LongMemEval-S", "tau": "τ-bench"}
LUNA = "openai/gpt-6-luna"
HAIKU = "anthropic/claude-haiku-5.5"
ARMS = {"bare": "Bare", "harness": "Ours", "codex": "Codex CLI bridge"}


def update(base):
    panel = base / "next"
    with sqlite3.connect(f"file:{base / 'budget.sqlite'}?mode=ro", uri=True) as db:
        costs = dict(db.execute("select job,sum(cost) from calls where status='ok' group by job"))
        reserved = db.execute("select coalesce(sum(cost),0) from calls where status='reserved'").fetchone()[0]
    cells = defaultdict(dict)
    for path in (panel / "trials").glob("*/config.json"):
        d = path.parent
        try:
            cfg = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        domain = cfg["benchmark"]
        b = "tau" if domain in ("airline", "retail") else domain
        arm = cfg["arm"] if cfg["engine"] == "api" else "codex"
        key = (domain, cfg["index"])
        group = cells[b, cfg["model"], arm]
        if key in group or key[1] not in range(SIZES[domain]) or cfg["rep"] != 0:
            raise ValueError(path)
        result = d / "result.json"
        passed = json.loads(result.read_text())["passed"] if result.exists() else None
        group[key] = (passed, costs.get(d.name, 0), passed is None and (d / "error.txt").exists())
    with (panel / "table.tmp").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Benchmark",
                "Model",
                "Harness",
                "Complete",
                "Tasks",
                "Errors",
                "Pass^1 (%)",
                "Pass^4",
                "USD/task attempt",
                "API spend so far",
            ]
        )
        for b, title in NAMES.items():
            n = SIZES[b] if b != "tau" else SIZES["retail"] + SIZES["airline"]
            for model in (LUNA, HAIKU):
                for arm, label in ARMS.items():
                    if arm == "codex" and model != LUNA:
                        continue
                    rows = cells[b, model, arm].values()
                    scores = [v for v, _, _ in rows if v is not None]
                    spend = sum(c for _, c, _ in rows)
                    complete = len(scores) == n
                    writer.writerow(
                        [
                            title,
                            model,
                            label,
                            len(scores),
                            n,
                            sum(e for _, _, e in rows),
                            round(100 * sum(scores) / n, 2) if complete else "",
                            "",
                            round(spend / n, 6) if complete and arm != "codex" else "",
                            round(spend, 5),
                        ]
                    )
    (panel / "table.tmp").replace(panel / "table.csv")
    (panel / "spend.json").write_text(
        json.dumps(dict(total_usd=sum(costs.values()), reserved_usd=reserved, cap_usd=40))
    )


if __name__ == "__main__":
    update(Path(sys.argv[1]))
