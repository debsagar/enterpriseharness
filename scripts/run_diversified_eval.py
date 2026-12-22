"""Diversified Enterprise Benchmark: Full 84-task Cross-Category Ontology-Bench (Norvale dev30 57 + BPI 2019 27).

Evaluates ONE unmodified MinimalWorldModel v2 vs Bare on `openai/gpt-6-luna` across ALL categories
(C1 single-system, C2 cross-system joins, C3 aggregations, C4 process conformance, C5 temporal,
C6 policy/exceptions, C7 unobservable/refusal).
"""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path("/data/enterprise/.worktrees/enterpriseharness-crmarena")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from benchmarks.crmarena_pro import eval_crmarena as crm  # noqa: E402
from enterpriseharness.runners.openrouter import (  # noqa: E402
    _default_openrouter_call,
    prompt_cache_options,
    resolve_openrouter_api_key,
)
from enterpriseharness.world_model import MinimalWorldModel  # noqa: E402

MODEL = "openai/gpt-6-luna"
MAX_USD = 2.00
WORKERS = 8

GOLD_QS = Path("/data/enterprise/ontology-bench/gold/questions.jsonl")
DEV30_DB = Path("/data/enterprise/ontology-bench/data/norvale_dev30.db")
BPI_DB = Path("/data/enterprise/ontology-bench/data/bpi2019_typed.db")
OUT_ROOT = Path("/data/enterprise/enterpriseharness/external_benchmarks/diversified_84")

_lock = threading.Lock()
_spend = 0.0


def _add(c: float) -> None:
    global _spend
    with _lock:
        _spend += c
        if _spend >= MAX_USD:
            raise RuntimeError(f"Spend cap reached: ${_spend:.4f}")


def _norm(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".")
    s = str(v).strip()
    try:
        f = float(s)
        if not any(ch.isalpha() for ch in s):
            return f"{f:.3f}".rstrip("0").rstrip(".")
    except ValueError:
        pass
    return s.lower()


def _exec_rows(db: Path, sql: str) -> list[tuple[str, ...]]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()
    return sorted(tuple(_norm(x) for x in r) for r in rows)


def run_one(
    q: dict[str, Any],
    *,
    db_path: Path,
    env: crm.CRMSQLiteEnv,
    wm: MinimalWorldModel | None,
    api_key: str,
    out_dir: Path,
) -> dict[str, Any]:
    qid = q["id"]
    out_file = out_dir / f"{qid}.json"
    if out_file.exists():
        return json.loads(out_file.read_text(encoding="utf-8"))

    is_unobs = q.get("answer_type") == "refusal" or not q.get("gold_sql")
    gold_rows = [] if is_unobs else _exec_rows(db_path, q["gold_sql"])

    base = (
        f"Question ({qid}, category={q.get('category')}):\n{q['question']}\n\n"
        f"Expected output columns (if answerable): {q.get('output_columns') or []}\n"
        "Inspect the SQLite database with `list_tables` and `query_sql`. "
        "If the requested data does not exist in the database (unobservable), call `submit_result` with `refused=true` and `sql=''`. "
        "Otherwise call `submit_result` with `refused=false` and the single read-only SELECT query."
    )
    if wm is not None:
        brief = wm.build_brief(q["question"], max_chars=2800)
        user_prompt = f"{brief}\n\nVerify with `query_sql`, then call `submit_result`.\n\n---\n\n{base}"
    else:
        user_prompt = base

    tools = [
        {
            "type": "function",
            "function": {
                "name": "list_tables",
                "description": "List tables, row counts, columns.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_sql",
                "description": "Read-only SELECT (max 100 rows).",
                "parameters": {
                    "type": "object",
                    "properties": {"sql": {"type": "string"}},
                    "required": ["sql"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_result",
                "description": "Submit final SQL or refusal.",
                "parameters": {
                    "type": "object",
                    "required": ["refused", "sql"],
                    "additionalProperties": False,
                    "properties": {"refused": {"type": "boolean"}, "sql": {"type": "string"}},
                },
            },
        },
    ]
    msgs = [
        {
            "role": "system",
            "content": "You are an enterprise SQL analyst. Test your SELECT with `query_sql`, or refuse cleanly if the data is genuinely absent from the schema, then call `submit_result`.",
        },
        {"role": "user", "content": user_prompt},
    ]
    cache = prompt_cache_options(MODEL)
    refused = False
    pred_sql = ""
    cost = 0.0
    t0 = time.monotonic()

    for turn in range(1, 13):
        resp = _default_openrouter_call(
            {**cache, "model": MODEL, "messages": msgs, "tools": tools, "tool_choice": "auto"}, api_key, 120
        )
        c = float((resp.get("usage") or {}).get("cost") or 0.0)
        cost += c
        _add(c)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        msgs.append(msg)
        tcalls = msg.get("tool_calls") or []
        if not tcalls:
            msgs.append({"role": "user", "content": "Call `submit_result` now."})
            continue
        done = False
        for tc in tcalls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "submit_result":
                refused = bool(args.get("refused"))
                pred_sql = str(args.get("sql") or "").strip()
                done = True
                msgs.append(
                    {"role": "tool", "tool_call_id": tc.get("id", f"tc_{turn}"), "content": "Submitted."}
                )
                break
            res = env.list_tables() if name == "list_tables" else env.query_sql(str(args.get("sql") or ""))
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"tc_{turn}"), "content": res})
        if done:
            break

    passed = False
    if is_unobs:
        passed = refused
    elif not refused and pred_sql:
        try:
            passed = _exec_rows(db_path, pred_sql) == gold_rows
        except Exception:
            passed = False

    out = {
        "id": qid,
        "db": q.get("db"),
        "category": q.get("category"),
        "passed": passed,
        "cost_usd": round(cost, 6),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    api_key = resolve_openrouter_api_key()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(line) for line in GOLD_QS.read_text().splitlines() if line.strip()]

    dev30_env = crm.CRMSQLiteEnv(DEV30_DB)
    dev30_wm = MinimalWorldModel.from_sqlite(DEV30_DB)
    bpi_env = crm.CRMSQLiteEnv(BPI_DB)
    bpi_wm = MinimalWorldModel.from_sqlite(BPI_DB, max_rows_per_table=15000)

    summary: dict[str, Any] = {}
    # Run MinimalWM FIRST, Bare LAST
    for arm in ("wm_v2", "bare"):
        d = OUT_ROOT / arm
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = []
            for q in qs:
                is_dev30 = "norvale" in str(q.get("db", "")).lower()
                db = DEV30_DB if is_dev30 else BPI_DB
                env = dev30_env if is_dev30 else bpi_env
                wm = (dev30_wm if is_dev30 else bpi_wm) if arm == "wm_v2" else None
                futs.append(ex.submit(run_one, q, db_path=db, env=env, wm=wm, api_key=api_key, out_dir=d))
            for f in as_completed(futs):
                rows.append(f.result())
        p = sum(1 for r in rows if r["passed"])
        c = sum(r["cost_usd"] for r in rows)
        by_db = {}
        for db_name in sorted({str(r["db"]) for r in rows}):
            sub = [r for r in rows if str(r["db"]) == db_name]
            by_db[db_name] = {"passed": sum(1 for r in sub if r["passed"]), "total": len(sub)}
        summary[arm] = {
            "passed": p,
            "total": len(rows),
            "pct": round(100 * p / len(rows), 2),
            "usd": round(c, 5),
            "by_db": by_db,
        }
        print(
            f"Diversified 84 ({arm}): {p}/{len(rows)} ({summary[arm]['pct']}%) | ${c:.4f} | {by_db}",
            flush=True,
        )

    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("DIVERSIFIED_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
