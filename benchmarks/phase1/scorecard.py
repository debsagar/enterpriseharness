"""Combine saved, complete cohorts. Blank fields mean unmeasured."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean

SOL = "openai/gpt-6.2-sol"
NOR = "Norvale prospective"
CRM = "CRMArena-Pro B2B"
ARMS = {
    "bare": "Bare",
    "harness": "EnterpriseHarness",
    "codex": "Codex CLI",
    "agy": "Antigravity",
    "claude": "Claude Code",
}


def live_rows(root):
    from collections import defaultdict

    groups = defaultdict(dict)
    sizes = {"norvale": 25, "crm": 44, "memory": 500, "retail": 115, "airline": 50}
    names = {"norvale": NOR, "crm": CRM, "memory": "LongMemEval-S", "retail": "τ-bench", "airline": "τ-bench"}
    for file in sorted((root / "phase1/trials").glob("*/result.json")):
        r = json.loads(file.read_text())
        b = r["benchmark"]
        key = (names[b], r["engine"], r["arm"], r["model"], r["aux"])
        slot = b, r["index"], r["rep"]
        if slot in groups[key] or not isinstance(r["passed"], bool):
            raise ValueError(file)
        groups[key][slot] = r
    for (bench, engine, arm, model, aux), cases in groups.items():
        label = ARMS[arm] if engine == "api" else ARMS[engine] + " bridge"
        slots = {(b, i) for b, n in sizes.items() if names[b] == bench for i in range(n)}
        k = 4 if any(rep != 0 for _, _, rep in cases) else 1
        expected = {(b, i, j) for b, i in slots for j in range(k)}
        if set(cases) != expected:
            yield [
                bench,
                label,
                model,
                None,
                None,
                None,
                None,
                None,
                f"incomplete {len(cases)}/{len(expected)}",
            ]
            continue
        p1 = mean(r["passed"] for r in cases.values())
        p4 = mean(all(cases[b, i, j]["passed"] for j in range(k)) for b, i in slots) if k == 4 else None
        usd = mean(r["agent_usd"] + r["aux_usd"] for r in cases.values()) if engine == "api" else None
        yield [bench, label, model, len(slots), k, p1, p4, usd, f"new run, auxiliary model {aux}"]


def build(root):
    rows = []

    def add(bench, arm, model, n, k, p1, p4, cost, status):
        rows.append([bench, ARMS[arm], model, n, k, p1, p4, cost, status])

    base = Path(__file__).parents[1] / "type3_prospective/results"
    for model in (SOL, "qwen/qwen3.6-35b-a3b"):
        ids = None
        for arm in ("bare", "harness", "codex"):
            if arm == "codex" and model != SOL:
                continue
            prefix = "stock-codex" if arm == "codex" else "openrouter-" + arm
            d = json.loads((base / f"{prefix}-{model.split('/')[-1]}.json").read_text())
            s = d["overall"]
            cost = None
            status = "historical CLI, 25 graded of 30 selected"
            if arm != "codex":
                g = d["grades"]
                current = {r["task_id"] for r in g}
                if (
                    len(current) != len(g)
                    or (ids is not None and current != ids)
                    or len(current) != s["tasks_total"]
                    or sum(r["passed"] for r in g) != s["tasks_passed"]
                ):
                    raise ValueError(prefix)
                ids = current
                cost = mean(r["cost_usd"] for r in g)
                status = "single trial"
            add(NOR, arm, model, s["tasks_total"], 1, s["overall_pass_rate"], None, cost, status)
    with (root / "crmarena_pro/phase1/results.csv").open() as f:
        for r in csv.DictReader(f):
            add(
                CRM,
                r["Harness"],
                r["Model"],
                44,
                4,
                float(r["pass^1"]),
                float(r["pass^4"]),
                float(r["USD/attempt"]),
                "pilot before tool output fix",
            )
    rows.extend(live_rows(root))
    for bench in (NOR, CRM, "LongMemEval-S", "τ-bench"):
        for arm, name in ARMS.items():
            if not any(r[:2] == [bench, name] for r in rows):
                add(
                    bench,
                    arm,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    "CLI unavailable" if arm == "agy" else "unrun",
                )
    return rows


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = build(root)
    with (root / "phase1/scorecard.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "Benchmark",
                "Harness",
                "Model",
                "Tasks",
                "Trials/task",
                "pass^1",
                "pass^4",
                "USD/task attempt",
                "Status",
            ]
        )
        w.writerows(rows)
    with (root / "phase1/table.tex").open("w") as f:
        print(
            r"\begin{tabular}{lllrrr}\hline",
            r"Benchmark & Model & Harness & Pass$^1$ & Pass$^4$ & USD/task \\ \hline",
            sep="\n",
            file=f,
        )
        for b, h, m, _n, _k, p, q, c, _s in rows:
            if p is None:
                continue
            print(
                b.replace("τ", r"$\tau$"),
                "&",
                m.split("/")[-1],
                "&",
                h,
                "&",
                f"{p * 100:.1f}",
                "&",
                "--" if q is None else f"{q * 100:.1f}",
                "&",
                "--" if c is None else f"{c:.5f}",
                r"\\",
                file=f,
            )
        print(r"\hline\end{tabular}", file=f)
