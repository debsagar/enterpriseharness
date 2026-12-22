"""High-effort subscription ablations on Norvale Type-3 (25 tasks):
  1. Codex Luna (`gpt-6-luna`, reasoning_effort='high', service_tier='priority')
  2. Claude Code (`sonnet`, --effort high)

Ablation order (Bare LAST as requested):
  Arm 1: MinimalWM v2 + Automatically Evolved Rule Cards (pure `evolve_from_snapshots(role, cutoff)`)
  Arm 2: MinimalWM v2 (0 cards)
  Arm 3: Bare (LAST)
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path("/data/enterprise/.worktrees/enterpriseharness-crmarena")
sys.path.insert(0, str(REPO / "src"))

from enterpriseharness.evolution import evolve_from_snapshots  # noqa: E402
from enterpriseharness.grader import grade_task  # noqa: E402
from enterpriseharness.runners.codex_cli import build_base_prompt, load_jsonl, resolve_schema_path  # noqa: E402
from enterpriseharness.sandbox import DEFAULT_RUN_DIR, ObservableLakeView  # noqa: E402
from enterpriseharness.world_model import MinimalWorldModel  # noqa: E402

TASKS_PATH = REPO / "benchmarks/type3_prospective/tasks/tasks.jsonl"
KEYS_PATH = REPO / "benchmarks/type3_prospective/tasks/answer_key.jsonl"
SCHEMAS_DIR = REPO / "benchmarks/type3_prospective/schemas"
SANDBOXES_DIR = Path("/data/enterprise/enterpriseharness/benchmarks/type3_prospective/sandboxes")
OUT_ROOT = Path("/data/enterprise/enterpriseharness/external_benchmarks/high_effort_ablations")


def build_evolved_cards_cache(tasks: list[dict[str, Any]]) -> dict[tuple[str, str], list]:
    """Pure function cache per (role, cutoff_date) using TRUE daily snapshots from ObservableLakeView."""
    cache: dict[tuple[str, str], list] = {}
    if not DEFAULT_RUN_DIR.exists():
        return cache
    lake = ObservableLakeView(DEFAULT_RUN_DIR)
    all_days = lake.available_dates()
    pairs = sorted({(str(t["role"]), str(t["cutoff_date"])) for t in tasks})
    for role, cutoff in pairs:
        days = [d for d in all_days if d <= cutoff]
        snaps: dict[str, list[dict[str, Any]]] = {}
        for d in days:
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
        rep = evolve_from_snapshots(snaps, role=role, cutoff_date=cutoff)
        cache[(role, cutoff)] = rep.promoted_cards
    return cache


def make_prompt(
    task: dict[str, Any],
    *,
    arm: str,
    evolved_cache: dict[tuple[str, str], list],
) -> str:
    base_prompt = build_base_prompt(task)
    if arm == "bare":
        return base_prompt
    tid = str(task["task_id"])
    sandbox_dir = SANDBOXES_DIR / tid
    cutoff = str(task["cutoff_date"])
    role = str(task["role"])
    wm = MinimalWorldModel.from_jsonl_dir(sandbox_dir, cutoff_date=cutoff)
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
    return (
        f"{brief}\n\n"
        "Note: Brief auto-generated strictly from workspace records <= cutoff_date. "
        "Verify details against workspace JSONL files and cite exact workspace record IDs.\n\n---\n\n"
        f"{base_prompt}"
    )


def run_one(
    engine: str,
    arm: str,
    task: dict[str, Any],
    key: dict[str, Any],
    evolved_cache: dict[tuple[str, str], list],
    out_dir: Path,
) -> dict[str, Any]:
    tid = str(task["task_id"])
    grade_file = out_dir / f"{tid}.json"
    if grade_file.exists():
        return json.loads(grade_file.read_text(encoding="utf-8"))

    sandbox_dir = SANDBOXES_DIR / tid
    schema_path = resolve_schema_path(task, SCHEMAS_DIR)
    prompt = make_prompt(task, arm=arm, evolved_cache=evolved_cache)
    pred_file = out_dir / f"{tid}_pred.json"
    t0 = time.monotonic()
    pred = None
    err = None

    if engine == "codex_luna_high":
        cmd = [
            "codex",
            "exec",
            "-c",
            'service_tier="priority"',
            "-c",
            'model_reasoning_effort="high"',
            "--ephemeral",
            "--skip-git-repo-check",
            "-s",
            "danger-full-access",
            "-m",
            "gpt-6-luna",
            "--output-schema",
            str(schema_path),
            "-o",
            str(pred_file),
            "-",
        ]
        try:
            proc = subprocess.run(
                cmd, cwd=sandbox_dir, input=prompt, text=True, capture_output=True, timeout=180, check=False
            )
            if pred_file.exists():
                pred = json.loads(pred_file.read_text(encoding="utf-8"))
            else:
                err = f"rc={proc.returncode}"
        except Exception as exc:
            err = str(exc)

    elif engine == "claude_code_high":
        schema_obj = json.loads(schema_path.read_text(encoding="utf-8"))
        schema_obj.pop("$schema", None)
        schema_txt = json.dumps(schema_obj)
        cmd = [
            "claude",
            "-p",
            "--model",
            "sonnet",
            "--effort",
            "high",
            "--permission-mode",
            "bypassPermissions",
            "--no-session-persistence",
            "--output-format",
            "json",
            "--json-schema",
            schema_txt,
        ]
        try:
            proc = subprocess.run(
                cmd, cwd=sandbox_dir, input=prompt, text=True, capture_output=True, timeout=240, check=False
            )
            if proc.stdout.strip():
                env = json.loads(proc.stdout)
                pred = env.get("structured_output")
                if pred is None and isinstance(env.get("result"), str):
                    try:
                        pred = json.loads(env["result"])
                    except json.JSONDecodeError:
                        pred = None
                if pred is not None:
                    pred_file.write_text(json.dumps(pred, indent=2) + "\n", encoding="utf-8")
            else:
                err = f"rc={proc.returncode}"
        except Exception as exc:
            err = str(exc)
    else:
        raise ValueError(engine)

    grade = grade_task(pred, key, sandbox_dir)
    out = {
        "task_id": tid,
        "engine": engine,
        "arm": arm,
        "family": key.get("family"),
        "passed": bool(grade.get("passed")),
        "score": grade.get("score"),
        "error": err,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    grade_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    tasks = load_jsonl(TASKS_PATH)
    keys = {r["task_id"]: r for r in load_jsonl(KEYS_PATH)}

    print("Precomputing pure evolved cards from true daily snapshots...", flush=True)
    evolved_cache = build_evolved_cards_cache(tasks)
    non_empty = sum(1 for v in evolved_cache.values() if v)
    print(
        f"Evolved card cache ready: {len(evolved_cache)} (role, cutoff) pairs ({non_empty} with promoted cards)",
        flush=True,
    )

    summary: dict[str, Any] = {}
    # Order: WM + Evolved -> WM (0 cards) -> Bare LAST
    for engine in ("codex_luna_high", "claude_code_high"):
        summary[engine] = {}
        workers = 6 if engine == "codex_luna_high" else 4
        for arm in ("wm_evolved", "wm_0cards", "bare"):
            d = OUT_ROOT / engine / arm
            d.mkdir(parents=True, exist_ok=True)
            rows = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(run_one, engine, arm, t, keys[t["task_id"]], evolved_cache, d) for t in tasks
                ]
                for f in as_completed(futs):
                    rows.append(f.result())
            p = sum(1 for r in rows if r["passed"])
            summary[engine][arm] = {
                "passed": p,
                "total": len(rows),
                "pct": round(100 * p / len(rows), 2),
                "errors": sum(1 for r in rows if r.get("error")),
            }
            print(f"{engine} | {arm:10s}: {p}/{len(rows)} ({summary[engine][arm]['pct']}%)", flush=True)
            (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\nHIGH_EFFORT_SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
