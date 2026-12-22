"""Symmetric 4-Model Enterprise Matrix (Luna, Terra, Haiku, Hydrogen).

Runs the EXACT SAME unmodified `MinimalWorldModel v2` + pure v0.3 `evolve_from_snapshots`
(zero hand-written cards, zero domain hardcoding) across 4 distinct model families:
  - openai/gpt-6-luna
  - openai/gpt-6.1-terra
  - anthropic/claude-haiku-5.5
  - google/gemini-4-hydrogen

Benchmarks & symmetric arms (Bare ALWAYS run LAST per model):
  1. Norvale Type-3 Prospective (25 tasks): wm_evolved -> wm_0cards -> bare
  2. CRMArena-Pro B2B (44 tasks, temp=0.6): wm_0cards -> bare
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
from enterpriseharness.evolution import evolve_from_snapshots  # noqa: E402
from enterpriseharness.grader import grade_task  # noqa: E402
from enterpriseharness.runners.codex_cli import build_base_prompt, load_jsonl, resolve_schema_path  # noqa: E402
from enterpriseharness.runners.openrouter import (  # noqa: E402
    _build_tools_spec,
    _default_openrouter_call,
    _exec_tool,
    prompt_cache_options,
    resolve_openrouter_api_key,
)
from enterpriseharness.sandbox import DEFAULT_RUN_DIR, ObservableLakeView  # noqa: E402
from enterpriseharness.world_model import MinimalWorldModel  # noqa: E402

MODELS = [
    ("luna", "openai/gpt-6-luna"),
    ("haiku", "anthropic/claude-haiku-5.5"),
    ("terra", "openai/gpt-6.1-terra"),
    ("hydrogen", "google/gemini-4-hydrogen"),
]
MAX_TOTAL_USD = 15.00
WORKERS = 8

NORVALE_TASKS = REPO / "benchmarks/type3_prospective/tasks/tasks.jsonl"
NORVALE_KEYS = REPO / "benchmarks/type3_prospective/tasks/answer_key.jsonl"
NORVALE_SCHEMAS = REPO / "benchmarks/type3_prospective/schemas"
NORVALE_SANDBOXES = Path("/data/enterprise/enterpriseharness/benchmarks/type3_prospective/sandboxes")
CRM_DB = Path(
    "/data/enterprise/enterpriseharness/external_benchmarks/crmarena_pro/snapshot/crmarena_b2b.sqlite"
)
CRM_TASKS = REPO / "benchmarks/crmarena_pro/tasks_b2b_stratified_44.json"
OUT_ROOT = Path("/data/enterprise/enterpriseharness/external_benchmarks/matrix_4model")

_lock = threading.Lock()
_spend = 0.0


def _add(c: float) -> None:
    global _spend
    with _lock:
        _spend += c
        if _spend >= MAX_TOTAL_USD:
            raise RuntimeError(f"Hard spend cap reached: ${_spend:.4f}")


def build_evolved_cache(tasks: list[dict[str, Any]]) -> dict[tuple[str, str], list]:
    cache: dict[tuple[str, str], list] = {}
    if not DEFAULT_RUN_DIR.exists():
        return cache
    lake = ObservableLakeView(DEFAULT_RUN_DIR)
    all_days = lake.available_dates()
    for role, cutoff in sorted({(str(t["role"]), str(t["cutoff_date"])) for t in tasks}):
        snaps: dict[str, list[dict[str, Any]]] = {}
        for d in [x for x in all_days if x <= cutoff]:
            recs = lake.load_snapshot(d, role)
            snaps[d] = [
                {
                    "canonical_id": r.canonical_id,
                    "native_id": r.native_id,
                    "business_date": r.business_date,
                    "payload": r.payload,
                }
                for r in recs
                if r.business_date == d and r.entity in ("Mail Message", "ToDo")
            ]
        cache[(role, cutoff)] = evolve_from_snapshots(snaps, role=role, cutoff_date=cutoff).promoted_cards
    return cache


def run_norvale_one(
    model: str,
    arm: str,
    task: dict[str, Any],
    key: dict[str, Any],
    evolved_cache: dict[tuple[str, str], list],
    api_key: str,
    out_dir: Path,
) -> dict[str, Any]:
    tid = str(task["task_id"])
    f = out_dir / f"{tid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))

    sb = NORVALE_SANDBOXES / tid
    cutoff = str(task["cutoff_date"])
    role = str(task["role"])
    base = build_base_prompt(task)
    wm: MinimalWorldModel | None = None

    if arm in ("wm_evolved", "wm_0cards"):
        wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date=cutoff)
        if arm == "wm_evolved":
            for card in evolved_cache.get((role, cutoff), []):
                wm.add_expert_rule(
                    card.rule_id,
                    card.scope,
                    card.text,
                    valid_from=card.valid_from,
                    learned_at=card.learned_at,
                    support_count=card.support_count,
                    evidence_ids=card.evidence_ids,
                )
        brief = wm.build_brief(task["prompt"], max_chars=3800)
        user_prompt = (
            f"{brief}\n\nNote: Brief auto-generated strictly from workspace records <= cutoff_date. "
            f"Verify details with workspace tools and cite exact record IDs.\n\n---\n\n{base}"
        )
    else:
        user_prompt = base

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
    cache = prompt_cache_options(model)
    pred = None
    cost = 0.0
    repairs = 0
    err = None
    t0 = time.monotonic()

    try:
        for turn in range(1, 17):
            resp = _default_openrouter_call(
                {**cache, "model": model, "messages": msgs, "tools": tools, "tool_choice": "auto"},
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
                    if wm is not None and repairs < 1:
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
    except Exception as exc:
        err = str(exc)

    grade = grade_task(pred, key, sb)
    out = {
        "task_id": tid,
        "passed": bool(grade.get("passed")),
        "score": grade.get("score"),
        "cost_usd": round(cost, 6),
        "error": err,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    f.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def run_crm_one(
    model: str,
    arm: str,
    task: dict[str, Any],
    env: crm.CRMSQLiteEnv,
    wm: MinimalWorldModel | None,
    api_key: str,
    out_dir: Path,
) -> dict[str, Any]:
    tid = f"CRM-{int(task.get('idx', 0)):04d}"
    f = out_dir / f"{tid}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))

    base = crm._build_base_prompt(task)
    user_prompt = (
        f"{wm.build_brief(base, max_chars=2600)}\n\nNote: Verify all figures and joins with `query_sql` / `search_knowledge` before calling `submit_answer`.\n\n---\n\n{base}"
        if (arm == "wm_0cards" and wm is not None)
        else base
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
    cache = prompt_cache_options(model)
    sub = None
    cost = 0.0
    err = None
    t0 = time.monotonic()

    try:
        for turn in range(1, 13):
            resp = _default_openrouter_call(
                {
                    **cache,
                    "model": model,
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
    except Exception as exc:
        err = str(exc)

    grade = crm.grade_crmarena_prediction(sub, task)
    out = {
        "task_id": tid,
        "passed": bool(grade.get("passed")),
        "score": grade.get("score"),
        "cost_usd": round(cost, 6),
        "error": err,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    f.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def _pool(fn, items):
    res = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fn, x) for x in items]
        for f in as_completed(futs):
            res.append(f.result())
    return res


def _stat(rows):
    p = sum(1 for r in rows if r["passed"])
    c = sum(r["cost_usd"] for r in rows)
    e = sum(1 for r in rows if r.get("error"))
    return {
        "passed": p,
        "total": len(rows),
        "pct": round(100 * p / len(rows), 2),
        "usd": round(c, 4),
        "errors": e,
    }


def main() -> None:
    api_key = resolve_openrouter_api_key()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    n_tasks = load_jsonl(NORVALE_TASKS)
    n_keys = {r["task_id"]: r for r in load_jsonl(NORVALE_KEYS)}
    c_tasks = json.loads(CRM_TASKS.read_text(encoding="utf-8"))

    evolved_cache = build_evolved_cache(n_tasks)
    crm_env = crm.CRMSQLiteEnv(CRM_DB)
    crm_wm = MinimalWorldModel.from_sqlite(CRM_DB)

    summary: dict[str, Any] = {"norvale": {}, "crmarena_b2b": {}}

    for alias, model in MODELS:
        summary["norvale"][alias] = {}
        for arm in ("wm_evolved", "wm_0cards", "bare"):
            d = OUT_ROOT / "norvale" / alias / arm
            d.mkdir(parents=True, exist_ok=True)
            rows = _pool(
                lambda t, m=model, a=arm, od=d: run_norvale_one(
                    m, a, t, n_keys[t["task_id"]], evolved_cache, api_key, od
                ),
                n_tasks,
            )
            st = _stat(rows)
            summary["norvale"][alias][arm] = st
            print(
                f"Norvale  | {alias:8s} | {arm:10s}: {st['passed']}/{st['total']} ({st['pct']}%) | ${st['usd']:.4f} | err={st['errors']}",
                flush=True,
            )
            (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        summary["crmarena_b2b"][alias] = {}
        for arm in ("wm_0cards", "bare"):
            d = OUT_ROOT / "crm" / alias / arm
            d.mkdir(parents=True, exist_ok=True)
            rows = _pool(
                lambda t, m=model, a=arm, od=d: run_crm_one(
                    m, a, t, crm_env, crm_wm if a == "wm_0cards" else None, api_key, od
                ),
                c_tasks,
            )
            st = _stat(rows)
            summary["crmarena_b2b"][alias][arm] = st
            print(
                f"CRMArena | {alias:8s} | {arm:10s}: {st['passed']}/{st['total']} ({st['pct']}%) | ${st['usd']:.4f} | err={st['errors']}",
                flush=True,
            )
            (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    summary["total_spend_usd"] = round(_spend, 4)
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nMATRIX_4MODEL_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
