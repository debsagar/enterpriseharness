"""Multi-benchmark evaluation of MinimalWorldModel v2 + Universal LLM Rule Miner (`rule_miner.py`).

Zero hardcoded domain rules, zero hand-written cards, zero benchmark adapters.
Tests the exact same `MinimalWorldModel` + `mine_rules_cached()` on `openai/gpt-6-luna` across:
  1. Norvale Type-3 Prospective (25 tasks)
  2. CRMArena-Pro B2B (44 tasks, fair temp=0.6, neutral system prompt)
"""

from __future__ import annotations

import json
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
from enterpriseharness.grader import grade_task  # noqa: E402
from enterpriseharness.rule_miner import mine_rules_cached  # noqa: E402
from enterpriseharness.runners.codex_cli import build_base_prompt, load_jsonl, resolve_schema_path  # noqa: E402
from enterpriseharness.runners.openrouter import (  # noqa: E402
    _build_tools_spec,
    _default_openrouter_call,
    _exec_tool,
    prompt_cache_options,
    resolve_openrouter_api_key,
)
from enterpriseharness.world_model import MinimalWorldModel  # noqa: E402

MODEL = "openai/gpt-6-luna"
MAX_USD = 2.00
WORKERS = 8

NORVALE_TASKS = REPO / "benchmarks/type3_prospective/tasks/tasks.jsonl"
NORVALE_KEYS = REPO / "benchmarks/type3_prospective/tasks/answer_key.jsonl"
NORVALE_SCHEMAS = REPO / "benchmarks/type3_prospective/schemas"
NORVALE_SANDBOXES = Path("/data/enterprise/enterpriseharness/benchmarks/type3_prospective/sandboxes")
CRM_DB = Path(
    "/data/enterprise/enterpriseharness/external_benchmarks/crmarena_pro/snapshot/crmarena_b2b.sqlite"
)
CRM_TASKS = REPO / "benchmarks/crmarena_pro/tasks_b2b_stratified_44.json"
OUT_ROOT = Path("/data/enterprise/enterpriseharness/external_benchmarks/mined_rules_eval")

_lock = threading.Lock()
_spend = 0.0


def _add(c: float) -> None:
    global _spend
    with _lock:
        _spend += c
        if _spend >= MAX_USD:
            raise RuntimeError(f"Spend cap reached: ${_spend:.4f}")


def run_norvale_one(
    task: dict[str, Any], key: dict[str, Any], api_key: str, out_dir: Path, cache_path: Path
) -> dict[str, Any]:
    tid = str(task["task_id"])
    f = out_dir / f"{tid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))

    sb = NORVALE_SANDBOXES / tid
    cutoff = str(task["cutoff_date"])
    role = str(task["role"])
    wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date=cutoff)
    cards = mine_rules_cached(wm, cache_path, scope_hint=role)
    for c in cards:
        wm.add_expert_rule(
            c.rule_id,
            c.scope,
            c.text,
            valid_from=c.valid_from,
            learned_at=c.learned_at,
            support_count=c.support_count,
            evidence_ids=c.evidence_ids,
        )

    brief = wm.build_brief(task["prompt"], max_chars=4000)
    base = build_base_prompt(task)
    user_prompt = (
        f"{brief}\n\nNote: Brief and mined rules were auto-generated strictly from workspace records <= cutoff_date. "
        f"Verify details with workspace tools and cite exact record IDs.\n\n---\n\n{base}"
    )

    schema = json.loads(resolve_schema_path(task, NORVALE_SCHEMAS).read_text(encoding="utf-8"))
    tools = _build_tools_spec(schema)
    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an enterprise analyst operating inside a role-scoped, cutoff-enforced workspace. "
                "Inspect the files with list_files, read_file, or run_python, then call submit_answer with "
                "a strict JSON object matching the required schema and citing exact workspace record IDs. "
                "You have at most 16 turns total; always call submit_answer before turns run out."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    cache = prompt_cache_options(MODEL)
    pred = None
    cost = 0.0
    repairs = 0
    t0 = time.monotonic()

    for turn in range(1, 17):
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
            try:
                parsed = json.loads(str(msg.get("content") or "").strip())
                if isinstance(parsed, dict):
                    pred = parsed
                    break
            except json.JSONDecodeError:
                msgs.append({"role": "user", "content": "Call submit_answer with your final JSON."})
                continue
        done = False
        for tc in tcalls:
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if fn_name == "submit_answer":
                if repairs < 1:
                    cits = args.get("citations") if isinstance(args, dict) else []
                    ok_c = (
                        wm.verify_citations([str(x) for x in cits])
                        if isinstance(cits, list)
                        else {"ok": False, "invalid": []}
                    )
                    if not ok_c["ok"]:
                        repairs += 1
                        msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.get("id", f"tc_{turn}"),
                                "content": f"Citation check failed: invalid/missing={ok_c['invalid'][:5]}. Fix and resubmit.",
                            }
                        )
                        continue
                pred = args
                done = True
                msgs.append(
                    {"role": "tool", "tool_call_id": tc.get("id", f"tc_{turn}"), "content": "Accepted."}
                )
                break
            res_txt = _exec_tool(fn_name, args, sb)
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"tc_{turn}"), "content": res_txt})
        if done:
            break
        if turn == 15:
            msgs.append({"role": "user", "content": "FINAL TURN: call submit_answer now."})

    grade = grade_task(pred, key, sb)
    out = {
        "task_id": tid,
        "mined_cards_count": len(cards),
        "passed": bool(grade.get("passed")),
        "score": grade.get("score"),
        "cost_usd": round(cost, 6),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    f.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_crm_one(
    task: dict[str, Any], env: crm.CRMSQLiteEnv, wm: MinimalWorldModel, api_key: str, out_dir: Path
) -> dict[str, Any]:
    tid = f"CRM-{int(task.get('idx', 0)):04d}"
    f = out_dir / f"{tid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))

    base = crm._build_base_prompt(task)
    brief = wm.build_brief(base, max_chars=3000)
    user_prompt = (
        f"{brief}\n\nNote: Verify all figures, joins, and policy rules with `query_sql` / `search_knowledge` "
        f"before calling `submit_answer`.\n\n---\n\n{base}"
    )
    tools = crm._build_crm_tools()
    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a careful enterprise CRM analyst. Use the SQLite and knowledge search tools to answer "
                "the user's question accurately, then call `submit_answer` with exact answer values."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]
    cache = prompt_cache_options(MODEL)
    sub = None
    cost = 0.0
    t0 = time.monotonic()

    for turn in range(1, 13):
        resp = _default_openrouter_call(
            {
                **cache,
                "model": MODEL,
                "messages": msgs,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.6,
            },
            api_key,
            120,
        )
        c = float((resp.get("usage") or {}).get("cost") or 0.0)
        cost += c
        _add(c)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        msgs.append(msg)
        tcalls = msg.get("tool_calls") or []
        if not tcalls:
            msgs.append({"role": "user", "content": "Call `submit_answer` now."})
            continue
        done = False
        for tc in tcalls:
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if fn_name == "submit_answer":
                sub = args
                done = True
                msgs.append(
                    {"role": "tool", "tool_call_id": tc.get("id", f"tc_{turn}"), "content": "Submitted."}
                )
                break
            if fn_name == "list_tables":
                res = env.list_tables()
            elif fn_name == "query_sql":
                res = env.query_sql(str(args.get("sql") or ""))
            else:
                res = env.search_knowledge(str(args.get("query") or ""))
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"tc_{turn}"), "content": res})
        if done:
            break

    grade = crm.grade_crmarena_prediction(sub, task)
    out = {
        "task_id": tid,
        "passed": bool(grade.get("passed")),
        "score": grade.get("score"),
        "cost_usd": round(cost, 6),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    f.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    api_key = resolve_openrouter_api_key()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT_ROOT / "mined_rules_cache.json"

    # 1. Norvale 25 with universal LLM-mined rules
    n_tasks = load_jsonl(NORVALE_TASKS)
    n_keys = {r["task_id"]: r for r in load_jsonl(NORVALE_KEYS)}
    n_dir = OUT_ROOT / "norvale_mined"
    n_dir.mkdir(parents=True, exist_ok=True)
    n_rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [
            ex.submit(run_norvale_one, t, n_keys[t["task_id"]], api_key, n_dir, cache_path) for t in n_tasks
        ]
        for f in as_completed(futs):
            n_rows.append(f.result())
    n_p = sum(1 for r in n_rows if r["passed"])
    n_c = sum(r["cost_usd"] for r in n_rows)
    print(
        f"Norvale  (WM v2 + Universal Mined Rules): {n_p}/25 ({100 * n_p / 25:.1f}%) | ${n_c:.4f}", flush=True
    )

    # 2. CRMArena-Pro 44 with universal LLM-mined rules (exact same code!)
    crm_env = crm.CRMSQLiteEnv(CRM_DB)
    crm_wm = MinimalWorldModel.from_sqlite(CRM_DB)
    crm_cards = mine_rules_cached(crm_wm, cache_path, scope_hint="crm_operations_and_confidentiality")
    for c in crm_cards:
        crm_wm.add_expert_rule(
            c.rule_id,
            c.scope,
            c.text,
            valid_from=c.valid_from,
            learned_at=c.learned_at,
            support_count=c.support_count,
            evidence_ids=c.evidence_ids,
        )
    print(f"CRMArena mined {len(crm_cards)} verified rules: {[c.rule_id for c in crm_cards]}", flush=True)

    c_tasks = json.loads(CRM_TASKS.read_text(encoding="utf-8"))
    c_dir = OUT_ROOT / "crm_mined"
    c_dir.mkdir(parents=True, exist_ok=True)
    c_rows = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(run_crm_one, t, crm_env, crm_wm, api_key, c_dir) for t in c_tasks]
        for f in as_completed(futs):
            c_rows.append(f.result())
    c_p = sum(1 for r in c_rows if r["passed"])
    c_c = sum(r["cost_usd"] for r in c_rows)
    print(
        f"CRMArena (WM v2 + Universal Mined Rules): {c_p}/44 ({100 * c_p / 44:.2f}%) | ${c_c:.4f}", flush=True
    )

    summary = {
        "model": MODEL,
        "norvale_mined": {"passed": n_p, "total": 25, "pct": round(100 * n_p / 25, 2), "usd": round(n_c, 4)},
        "crm_mined": {
            "passed": c_p,
            "total": 44,
            "pct": round(100 * c_p / 44, 2),
            "usd": round(c_c, 4),
            "mined_rules": [c.rule_id for c in crm_cards],
        },
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("MINED_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
