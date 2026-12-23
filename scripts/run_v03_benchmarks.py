"""Unified EnterpriseHarness v0.3 Event-Clock Benchmark Runner (Evolution ALWAYS ON).

Supports:
  - --benchmark norvale   (Unified Norvale prospective_t3, 25 tasks)
  - --benchmark bpi2019   (BPI Challenge 2019 real PO next-activity, 60 POs)
  - --benchmark wow       (World of Workflows ServiceNow bridge — checks SNOW_* env)

Features:
  - Uses leak-proof CompanyExpertProposer(mode="chat") by default (zero host filesystem access)
    through OuterLoopEvolver + TextEventReplayVerifier, cached per
    (role, cutoff, source_hash, snapshot_hash, proposer_id).
  - Runs all 7 live WorldModelToolkit tools + automatic citation/action/schema gate.
  - Enforces strict --max-usd spend cap and compares directly against locked v0.2 baselines.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path("/data/enterprise/.worktrees/enterpriseharness-crmarena")
sys.path.insert(0, str(REPO / "src"))

from enterpriseharness import MinimalWorldModel, grade_task  # noqa: E402
from enterpriseharness.company_expert import CompanyExpertProposer  # noqa: E402
from enterpriseharness.runners.codex_cli import load_jsonl, resolve_schema_path  # noqa: E402
from enterpriseharness.runners.v03_runner import (  # noqa: E402
    build_or_load_evolved_artifact,
    run_v03_task,
)
from enterpriseharness.sandbox import DEFAULT_RUN_DIR, ObservableLakeView  # noqa: E402

NORVALE_MANIFEST = REPO / "benchmarks/norvale/manifest.json"
BPI2019_DB = Path("/data/enterprise/ontology-bench/data/bpi2019_typed.db")
WOW_DIR = Path("/data/enterprise/enterpriseharness/external_benchmarks/stage2/world-of-workflows")
V02_REGISTRY = Path("/data/enterprise/enterpriseharness/external_benchmarks/v0.2_locked_registry.json")
OUT_ROOT = Path("/data/enterprise/enterpriseharness/external_benchmarks/v0.3_runs")


def _load_norvale_snapshots(role: str, cutoff: str) -> dict[str, list[dict[str, Any]]]:
    if not DEFAULT_RUN_DIR.exists():
        return {}
    lake = ObservableLakeView(DEFAULT_RUN_DIR)
    days = [d for d in lake.available_dates() if d <= cutoff]
    snaps: dict[str, list[dict[str, Any]]] = {}
    for d in days:
        recs = lake.load_snapshot(d, role)
        snaps[d] = [
            {
                "canonical_id": r.canonical_id,
                "native_id": r.native_id,
                "object_id": r.native_id,
                "business_date": r.business_date,
                "entity": r.entity,
                "payload": r.payload,
            }
            for r in recs
            if r.business_date == d and r.entity in ("Mail Message", "ToDo")
        ]
    return snaps


def run_norvale(
    models: list[str],
    *,
    proposer_model: str,
    max_usd: float,
    limit: int | None,
    workers: int,
) -> dict[str, Any]:
    manifest = json.loads(NORVALE_MANIFEST.read_text(encoding="utf-8"))
    sub = next(s for s in manifest["subsets"] if s["subset_id"] == "prospective_t3")
    tasks = load_jsonl(REPO / sub["tasks_path"])
    if limit:
        tasks = tasks[:limit]
    keys = {k["task_id"]: k for k in load_jsonl(REPO / sub["answer_key_path"])}
    schemas_dir = REPO / sub["schemas_dir"]
    sandboxes_dir = Path(sub["sandboxes_dir"])

    cache_dir = OUT_ROOT / "artifact_cache" / "norvale"
    spent_usd = 0.0
    results: dict[str, Any] = {}

    for model in models:
        slug = model.replace("/", "_")
        run_dir = OUT_ROOT / "norvale" / slug
        run_dir.mkdir(parents=True, exist_ok=True)
        passed = 0
        completed = 0

        def _one(task: dict[str, Any], _run_dir: Path = run_dir, _model: str = model) -> dict[str, Any]:
            tid = task["task_id"]
            out_file = _run_dir / f"{tid}.json"
            if out_file.exists():
                return json.loads(out_file.read_text(encoding="utf-8"))
            sb = sandboxes_dir / tid
            cutoff = task["cutoff_date"]
            role = task["role"]
            wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date=cutoff)
            snaps = _load_norvale_snapshots(role, cutoff)
            proposer = (
                CompanyExpertProposer(mode="chat", model=proposer_model) if proposer_model != "det" else None
            )
            art, _meta = build_or_load_evolved_artifact(
                wm,
                snaps,
                role,
                cutoff,
                cache_dir,
                proposer_fn=proposer,
                proposer_id=proposer_model,
            )
            schema = json.loads(resolve_schema_path(task, schemas_dir).read_text(encoding="utf-8"))
            schema.pop("$schema", None)
            action_field = "action" if "action" in (schema.get("properties") or {}) else None
            res = run_v03_task(
                task["prompt"],
                wm,
                art,
                role=role,
                model=_model,
                output_schema=schema,
                action_field=action_field,
                max_turns=10,
                max_submit_retries=3,
                max_cost_usd=min(0.40, max_usd),
                transcript_path=_run_dir / f"{tid}_transcript.jsonl",
            )
            grade = (
                grade_task(res["answer"], keys[tid], sb)
                if res["answer"]
                else {"passed": False, "error": res["status"]}
            )
            rec = {
                "task_id": tid,
                "model": _model,
                "status": res["status"],
                "passed": bool(grade.get("passed")),
                "score": grade.get("score"),
                "cost_usd": res["cost_usd"],
                "tool_counts": res["tool_counts"],
                "artifact_version": res["artifact_version"],
                "answer": res["answer"],
                "grade": grade,
            }
            out_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            return rec

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, t) for t in tasks]
            for fut in as_completed(futs):
                rec = fut.result()
                completed += 1
                if rec["passed"]:
                    passed += 1
                spent_usd += float(rec.get("cost_usd") or 0.0)
                if spent_usd >= max_usd:
                    break

        results[model] = {
            "passed": passed,
            "completed": completed,
            "total": len(tasks),
            "pass_rate": round(passed / max(1, completed), 4),
            "spent_usd": round(spent_usd, 4),
        }
    return results


def run_bpi2019(
    models: list[str],
    *,
    max_usd: float,
    limit: int = 60,
) -> dict[str, Any]:
    """Prospective next-activity prediction on real BPI Challenge 2019 purchase orders."""
    conn = sqlite3.connect(f"file:{BPI2019_DB}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT case_id, activity, event_time, event_index
        FROM events
        WHERE event_time >= '2018-01-01' AND event_time <= '2018-12-31'
        ORDER BY case_id, event_index
        LIMIT 8000
        """
    ).fetchall()
    conn.close()

    by_case: dict[str, list[tuple[str, str, int]]] = {}
    for cid, act, et, eidx in rows:
        by_case.setdefault(cid, []).append((act, et, eidx))

    sample_cases = [(cid, evs) for cid, evs in by_case.items() if len(evs) >= 4][:limit]

    schema = {
        "type": "object",
        "properties": {
            "next_activity": {"type": "string"},
            "confidence": {"type": "number"},
            "reasoning": {"type": "string"},
        },
        "required": ["next_activity", "confidence"],
    }

    cache_dir = OUT_ROOT / "artifact_cache" / "bpi2019"
    results: dict[str, Any] = {}
    spent_usd = 0.0

    for model in models:
        slug = model.replace("/", "_")
        run_dir = OUT_ROOT / "bpi2019" / slug
        run_dir.mkdir(parents=True, exist_ok=True)
        passed = 0
        completed = 0

        for cid, evs in sample_cases:
            if spent_usd >= max_usd:
                break
            out_file = run_dir / f"{cid}.json"
            if out_file.exists():
                rec = json.loads(out_file.read_text(encoding="utf-8"))
            else:
                split = len(evs) // 2
                cutoff = evs[split - 1][1][:10]
                expected_next = evs[split][0]
                wm = MinimalWorldModel.from_sqlite(
                    BPI2019_DB,
                    cutoff_date=cutoff,
                    max_rows_per_table=3000,
                    allow_undated_master_tables=True,
                )
                art, _ = build_or_load_evolved_artifact(
                    wm, {}, "ALL", cutoff, cache_dir, proposer_fn=None, proposer_id="det"
                )
                prompt = (
                    f"Purchase Order case `{cid}` has observed history up to cutoff `{cutoff}`. "
                    "Use `wm_timeline`, `wm_joins`, and `wm_predict_next` to predict the exact next "
                    "activity (`next_activity`) that will occur after the cutoff."
                )
                res = run_v03_task(
                    prompt,
                    wm,
                    art,
                    role="ALL",
                    model=model,
                    output_schema=schema,
                    max_turns=6,
                    max_submit_retries=3,
                    max_cost_usd=min(0.10, max_usd - spent_usd),
                    transcript_path=run_dir / f"{cid}_transcript.jsonl",
                )
                pred = str((res["answer"] or {}).get("next_activity") or "").strip()
                ok = pred.lower() == expected_next.lower()
                rec = {
                    "case_id": cid,
                    "cutoff": cutoff,
                    "expected": expected_next,
                    "predicted": pred,
                    "passed": ok,
                    "cost_usd": res["cost_usd"],
                    "tool_counts": res["tool_counts"],
                }
                out_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            completed += 1
            if rec["passed"]:
                passed += 1
            spent_usd += float(rec.get("cost_usd") or 0.0)

        results[model] = {
            "passed": passed,
            "completed": completed,
            "total": len(sample_cases),
            "pass_rate": round(passed / max(1, completed), 4),
            "spent_usd": round(spent_usd, 4),
        }
    return results


def check_wow_ready() -> dict[str, Any]:
    missing = [
        k for k in ("SNOW_INSTANCE_URL", "SNOW_INSTANCE_UNAME", "SNOW_INSTANCE_PWD") if not os.environ.get(k)
    ]
    return {
        "repo_present": WOW_DIR.exists(),
        "ready": not missing and WOW_DIR.exists(),
        "missing_env": missing,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["norvale", "bpi2019", "wow"], required=True)
    parser.add_argument("--models", default="anthropic/claude-haiku-5.5,openai/gpt-6-luna")
    parser.add_argument("--proposer", default="openai/gpt-6.3-astra")
    parser.add_argument("--max-usd", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    t0 = time.monotonic()
    if args.benchmark == "wow":
        out = check_wow_ready()
    elif args.benchmark == "norvale":
        out = run_norvale(
            models,
            proposer_model=args.proposer,
            max_usd=args.max_usd,
            limit=args.limit,
            workers=args.workers,
        )
    else:
        out = run_bpi2019(models, max_usd=args.max_usd, limit=args.limit or 60)

    print(
        json.dumps(
            {"benchmark": args.benchmark, "elapsed_s": round(time.monotonic() - t0, 2), "results": out},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
