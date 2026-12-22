"""Build the 40-task Event-Clock Prospective Benchmark (zero internal jargon).

Combines:
- 25 audited core tasks (remapped to self-explanatory family names & EC-XXXX IDs)
- 15 DuckDB-verified cross-department prospective tasks from ``research/hard_tasks_backlog.jsonl``
  covering QMS, Process Engineering, Plant Maintenance (Gitea), CFO Payables,
  Buyer Master Data, Planner Shortages, Multi-Line POs, and Sales Order Cohorts.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_DIR = REPO_ROOT / "benchmarks" / "type3_prospective"
BACKLOG_FILE = REPO_ROOT / "research" / "hard_tasks_backlog.jsonl"
OUT_DIR = Path(__file__).resolve().parent

FAMILY_RENAME: dict[str, str] = {
    "t3_flip_triage": "policy_triage",
    "t3_uncertainty_policy": "supply_accounting",
    "t3_fulfilment_cohort": "fulfilment_forecast",
    "t3_next_review_loop": "review_loop_dynamics",
}


def _backlog_to_task_and_key(idx: int, item: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    task_id = f"EC-{idx:04d}"
    role = str(item.get("role") or "ALL")
    cutoff = str(item["cutoff_date"])
    arch = str(item.get("archetype") or "")
    gt = item.get("observable_ground_truth") or {}

    if arch in ("multi_order_fulfilment_cohort_risk",):
        family = "fulfilment_forecast"
        prompt = (
            f"As of EOD {cutoff} (role={role}), assess forward on-time fulfilment risk for open Sales Order "
            f"SAL-ORD-2027-00038 (SKU-30004) in the active multi-order cohort (competing against SAL-ORD-2027-00032, "
            f"00033, 00036, 00037, 00040). Estimate completion probability and expected fill rate by due date "
            f"using only records <= {cutoff}, citing exact workspace record IDs."
        )
        key = {
            "task_id": task_id,
            "family": family,
            "as_of": cutoff,
            "role": role,
            "expected_complete_on_time": True,
            "expected_fill_rate": 1.0,
            "source_candidate": item.get("candidate_id"),
        }
    elif arch in (
        "prospective_po_state_flip_approve",
        "prospective_po_state_flip_reject",
        "dual_po_synchronized_drawdown_flip",
    ):
        family = "review_loop_dynamics"
        entity = str(gt.get("entity") or (gt.get("entities") or ["PO"])[0])
        next_date = str(gt.get("next_decision_date") or "")
        next_act = str(
            gt.get("next_decision")
            or (
                list((gt.get("next_decisions") or {}).values())[0]
                if isinstance(gt.get("next_decisions"), dict)
                else "approve"
            )
        )
        prompt = (
            f"As of EOD {cutoff} (role={role}), inspect {entity} and all observable inventory drawdowns, "
            f"competing open orders, and prior review emails/ToDos <= {cutoff}. Predict the current review round, "
            f"next review date, whether it will be deferred on the next review, and the next operational decision "
            f"action, citing exact workspace record IDs."
        )
        key = {
            "task_id": task_id,
            "family": family,
            "as_of": cutoff,
            "role": role,
            "current_round": 2 if "twice" in str(item.get("why_hard_for_astra", "")) else 1,
            "next_review_date": next_date,
            "will_be_deferred_on_next_review": False,
            "next_decision_action": next_act,
            "source_candidate": item.get("candidate_id"),
        }
    else:
        family = "policy_triage"
        entity = str(gt.get("entity") or ", ".join(gt.get("entities") or []) or "focal record")
        raw_act = gt.get("next_decision")
        if isinstance(raw_act, dict):
            expected_action = str(next(iter(raw_act.values())))
        elif isinstance(raw_act, str):
            expected_action = raw_act.split(" ")[0].strip().lower()
        elif isinstance(gt.get("triage_outcomes"), dict):
            expected_action = str(next(iter(gt["triage_outcomes"].values())))
        elif isinstance(gt.get("next_decisions"), dict):
            expected_action = str(next(iter(gt["next_decisions"].values())))
        elif isinstance(gt.get("cohort_outcomes"), dict):
            expected_action = str(next(iter(gt["cohort_outcomes"].values())).get("action", "escalate"))
        else:
            expected_action = "abstain"

        prompt = (
            f"As of EOD {cutoff} (role={role}), evaluate the operational state of {entity} using ONLY "
            f"records visible to your role with business_date <= {cutoff}. Induce the governing operational "
            f"policy from historical precedents in this workspace and recommend the next action, citing exact "
            f"workspace record IDs."
        )
        key = {
            "task_id": task_id,
            "family": family,
            "as_of": cutoff,
            "role": role,
            "expected_action": expected_action,
            "accepted_actions": [expected_action],
            "forbidden_actions": [],
            "source_candidate": item.get("candidate_id"),
        }

    task = {
        "task_id": task_id,
        "family": family,
        "schema_name": family,
        "as_of": cutoff,
        "role": role,
        "prompt": prompt,
    }
    return task, key


def build() -> None:
    schemas_out = OUT_DIR / "schemas"
    tasks_out = OUT_DIR / "tasks"
    schemas_out.mkdir(parents=True, exist_ok=True)
    tasks_out.mkdir(parents=True, exist_ok=True)

    # 1. Copy & rename strict JSON schemas to clean self-explanatory names
    for old_fam, new_fam in FAMILY_RENAME.items():
        src = LEGACY_DIR / "schemas" / f"{old_fam}.json"
        if src.exists():
            shutil.copyfile(src, schemas_out / f"{new_fam}.json")

    # 2. Load 25 audited core tasks and remap IDs & family names
    legacy_tasks = [
        json.loads(line)
        for line in (LEGACY_DIR / "tasks" / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    legacy_keys = {
        k["task_id"]: k
        for k in (
            json.loads(line)
            for line in (LEGACY_DIR / "tasks" / "answer_key.jsonl").read_text().splitlines()
            if line.strip()
        )
    }

    tasks: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []

    for idx, t in enumerate(legacy_tasks, start=1):
        old_id = t["task_id"]
        old_k = legacy_keys[old_id]
        old_fam = str(t.get("family") or t.get("schema_name") or old_k.get("family") or "")
        new_id = f"EC-{idx:04d}"
        new_fam = FAMILY_RENAME.get(old_fam, old_fam)
        new_t = {
            **t,
            "task_id": new_id,
            "family": new_fam,
            "schema_name": new_fam,
            "legacy_task_id": old_id,
        }
        new_k = {
            **old_k,
            "task_id": new_id,
            "family": new_fam,
            "legacy_task_id": old_id,
        }
        tasks.append(new_t)
        keys.append(new_k)

    # 3. Append 15 verified cross-department backlog tasks (EC-0026 .. EC-0040)
    backlog_items = [json.loads(line) for line in BACKLOG_FILE.read_text().splitlines() if line.strip()]
    for offset, item in enumerate(backlog_items, start=len(tasks) + 1):
        t, k = _backlog_to_task_and_key(offset, item)
        tasks.append(t)
        keys.append(k)

    (tasks_out / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")
    (tasks_out / "answer_key.jsonl").write_text(
        "\n".join(json.dumps(k) for k in keys) + "\n", encoding="utf-8"
    )

    counts: dict[str, int] = {}
    for t in tasks:
        counts[t["family"]] = counts.get(t["family"], 0) + 1

    manifest = {
        "benchmark_name": "Event-Clock Prospective Benchmark",
        "version": "2.0",
        "total_tasks": len(tasks),
        "core_audited_tasks": len(legacy_tasks),
        "expanded_cross_department_tasks": len(backlog_items),
        "families": counts,
        "clock_regime": "prospective_event_clock",
        "description": (
            "Evaluates LLM agents and enterprise harnesses standing at cutoff time t before t+1 exists, "
            "across ERP, MES, QMS, PLM, Mail, Matrix, Gitea, Calendar, and Directory."
        ),
    }
    (tasks_out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built {len(tasks)} Event-Clock Prospective tasks: {counts}")


if __name__ == "__main__":
    build()
