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
  - Checks reported spend between calls and compares directly against locked v0.2 baselines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from enterpriseharness import (  # noqa: E402
    CandidateProposal,
    MinimalWorldModel,
    OuterLoopEvolver,
    WorldModelArtifact,
    build_artifact,
    grade_task,
)
from enterpriseharness.company_expert import CompanyExpertProposer  # noqa: E402
from enterpriseharness.replay_verifier import TextEventReplayVerifier  # noqa: E402
from enterpriseharness.runners.codex_cli import build_base_prompt, load_jsonl, resolve_schema_path  # noqa: E402
from enterpriseharness.runners.openrouter import _default_openrouter_call, resolve_openrouter_api_key  # noqa: E402
from enterpriseharness.runners.v03_runner import (  # noqa: E402
    _snapshot_hash,
    build_or_load_evolved_artifact,
    run_v03_task,
)
from enterpriseharness.sandbox import DEFAULT_RUN_DIR, ObservableLakeView  # noqa: E402

NORVALE_MANIFEST = REPO / "benchmarks/norvale/manifest.json"
BPI2019_DB = Path("/data/enterprise/ontology-bench/data/bpi2019_typed.db")
WOW_DIR = Path("/data/enterprise/enterpriseharness/external_benchmarks/stage2/world-of-workflows")
V02_REGISTRY = Path("/data/enterprise/enterpriseharness/external_benchmarks/v0.2_locked_registry.json")
OUT_ROOT = Path("/data/enterprise/enterpriseharness/external_benchmarks/v0.3_runs")


def _load_norvale_snapshots(role: str, cutoff: str, after: str = "") -> dict[str, list[dict[str, Any]]]:
    if not DEFAULT_RUN_DIR.exists():
        raise FileNotFoundError(DEFAULT_RUN_DIR)
    lake = ObservableLakeView(DEFAULT_RUN_DIR)
    days = [d for d in lake.available_dates() if after < d <= cutoff]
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


ERP_DIR = WOW_DIR.parent / "erp-bench"
FAILED = {"error", "timeout", "budget_exceeded"}
RUNNER_REV = "v0.3-parity-r2"


def _inputs():
    manifest = json.loads(NORVALE_MANIFEST.read_text())
    sub = next(s for s in manifest["subsets"] if s["subset_id"] == "prospective_t3")
    tasks = load_jsonl(REPO / sub["tasks_path"])
    keys = {k["task_id"]: k for k in load_jsonl(REPO / sub["answer_key_path"])}
    if not tasks or len(tasks) != sub["task_count"] or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Invalid Norvale task count or duplicate task IDs")
    return tasks, keys, REPO / sub["schemas_dir"], REPO / sub["sandboxes_dir"]


def preflight(benchmark):
    errors = []
    for path, directory in [
        (NORVALE_MANIFEST, False),
        (DEFAULT_RUN_DIR, True),
        *([(BPI2019_DB, False)] if benchmark == "bpi2019" else []),
        (V02_REGISTRY, False),
    ]:
        if not (path.is_dir() if directory else path.is_file()):
            errors.append(f"Missing {path}")
    count = 0
    try:
        tasks, keys, schemas, sandboxes = _inputs()
        dates = set(ObservableLakeView(DEFAULT_RUN_DIR).available_dates())
        for task in tasks:
            tid = task["task_id"]
            if not keys[tid]["family"] or task["cutoff_date"] not in dates:
                errors.append(f"Missing family or snapshot for {tid}")
            json.loads(resolve_schema_path(task, schemas).read_text())
            if not any((sandboxes / tid).rglob("*.jsonl")):
                errors.append(f"Missing sandbox {sandboxes / tid}")
            count += 1
        _matrix_root()
        if benchmark == "norvale":
            from enterpriseharness.runners.openrouter import _exec_tool

            probe = _exec_tool(
                "run_python",
                {
                    "code": (
                        "import os, pathlib; "
                        "assert 'OPENROUTER_API_KEY' not in os.environ; "
                        "assert os.statvfs('.').f_flag & os.ST_RDONLY; "
                        "print(pathlib.Path('README.md').read_text().splitlines()[0])"
                    )
                },
                sandboxes / tasks[0]["task_id"],
            )
            if probe != "Task ID: " + tasks[0]["task_id"]:
                errors.append(f"Isolated workspace check failed: {probe}")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    try:
        ready = bool(resolve_openrouter_api_key().strip())
    except Exception:
        ready = False
    if not ready:
        errors.append("OpenRouter credential unavailable")
    legacy = sorted(
        name for name in sys.modules if name.split(".")[-1] in {"replay", "verifier", "rule_miner", "mock"}
    )
    if legacy:
        errors.append("Legacy/mock modules loaded")
    if benchmark == "wow" and not check_wow_ready()["ready"]:
        errors.append("WoW repository or credentials missing")
    return dict(
        ok=not errors,
        benchmark=benchmark,
        tasks_checked=count,
        legacy_modules=legacy,
        credential_present=ready,
        errors=errors,
    )


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        stage = Path(f.name)
        try:
            json.dump(data, f, indent=2)
            f.flush()
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def _recent(previous, snaps, cutoff, verifier):
    if previous is None:
        return []
    window = {day: rows for day, rows in snaps.items() if previous.cutoff_date < day <= cutoff}
    safe = OuterLoopEvolver._build_safe_snapshots(window, cutoff)
    outcomes = []
    for rule in previous.rules:
        if rule.get("retired") or not rule.get("action"):
            continue
        proposal = CandidateProposal(rule["rule_id"], "rule", rule, rule.get("evidence_ids", []))
        for day, rows in safe.items():
            for row in rows:
                if not previous.cutoff_date < row["business_date"] <= cutoff:
                    continue
                verdict = verifier(proposal, [row])
                if verdict["support"]:
                    outcomes.append(
                        dict(
                            rule_id=rule["rule_id"],
                            date=day,
                            object_id=row["object_id"],
                            matched=verdict["verified"],
                        )
                    )
    return outcomes


def _propose(messages, model, spend, remaining):
    from enterpriseharness.company_expert import parse_proposals
    from enterpriseharness.runners.openrouter import prompt_cache_options

    start = spend["proposer"]
    for attempt in range(2):
        if spend["proposer"] - start >= remaining:
            raise BudgetExceeded()
        response = _default_openrouter_call(
            dict(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                max_tokens=4096,
                **prompt_cache_options(model),
            ),
            resolve_openrouter_api_key(),
            180,
        )
        spend["proposer"] += float((response.get("usage") or {}).get("cost") or 0)
        if response.get("error"):
            raise RuntimeError(str(response["error"]))
        try:
            raw = response["choices"][0]["message"]["content"]
            data = json.loads(raw)
            if not isinstance(data, dict) or not isinstance(data.get("proposals"), list):
                raise ValueError("expected a proposals array")
            _, parsed = parse_proposals(raw, proposer=f"company_expert:{model}")
            if data["proposals"] and not parsed:
                raise ValueError("no usable proposals")
            return raw
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            if attempt:
                raise ValueError(f"Malformed proposer response after retry: {exc}") from exc
            messages = [
                *messages,
                {
                    "role": "user",
                    "content": "Return only a valid JSON object with a proposals array. Keep it short enough to fit.",
                },
            ]


def _cycle(wm, previous, snaps, role, cutoff, model, spend, remaining):
    base = build_artifact(wm, role=role)
    if previous:
        base = replace(
            base,
            version=previous.version,
            parent_version=previous.parent_version,
            rules=previous.rules,
            actions=previous.actions,
            invariants=previous.invariants,
        )
    scope = dict(
        role=role,
        cutoff=cutoff,
        source_hash=base.source_hash,
        snapshot_hash=_snapshot_hash(snaps, cutoff),
        proposer_id="chat:" + model,
        parent=_digest(previous.to_dict()) if previous else None,
    )
    token = _digest(scope)
    path = OUT_ROOT / "artifact_cache" / "norvale" / f"{token}.json"
    if not path.exists():

        def chat(messages):
            return _propose(messages, model, spend, remaining)

        proposer = CompanyExpertProposer(mode="chat", model=model, chat_fn=chat)
        verifier = TextEventReplayVerifier()
        evolver = OuterLoopEvolver(
            proposer_fn=proposer,
            evaluator=verifier,
            evidence_matcher=verifier.match_evidence,
            min_window_support=1,
        )
        artifact, report = evolver.run_cycle(
            base,
            snaps,
            role=role,
            cutoff_date=cutoff,
            recent_outcomes=_recent(previous, snaps, cutoff, verifier),
        )
        _write(path, dict(scope=scope, artifact=artifact.to_dict(), report=asdict(report)))
    cached = json.loads(path.read_text())
    artifact = WorldModelArtifact.from_dict(cached["artifact"])
    if cached["scope"] != scope or (artifact.role, artifact.cutoff_date, artifact.source_hash) != (
        role,
        cutoff,
        base.source_hash,
    ):
        raise ValueError("Invalid cached evolution scope")
    return artifact, cached["report"], token


def _matrix_root():
    registry = json.loads(V02_REGISTRY.read_text())
    root = Path(registry["run_sets"]["matrix_4model"]["path"]).parent / "norvale"
    if not root.is_dir():
        raise FileNotFoundError(root)
    return root


def _paired(model, records):
    slug = {
        "openai/gpt-6-luna": "luna",
        "anthropic/claude-haiku-5.5": "haiku",
        "openai/gpt-6.1-terra": "terra",
        "google/gemini-4-hydrogen": "hydrogen",
    }.get(model)
    pairs = []
    if slug:
        root = _matrix_root() / slug / "wm_evolved"
        for rec in records:
            if rec.get("status") in FAILED:
                continue
            path = root / f"{rec['task_id']}.json"
            if path.is_file():
                old = json.loads(path.read_text())
                if old["task_id"] == rec["task_id"]:
                    pairs.append((old["passed"], rec["passed"]))
    return dict(
        registry=str(V02_REGISTRY),
        arm="matrix_4model/wm_evolved",
        paired=len(pairs),
        wins=sum(new and not old for old, new in pairs),
        losses=sum(old and not new for old, new in pairs),
        v02_passed=sum(old for old, _ in pairs),
        v03_passed=sum(new for _, new in pairs),
    )


def _rates(records):
    passed = sum(r["passed"] for r in records)
    return dict(completed=len(records), passed=passed, pass_rate=round(passed / max(1, len(records)), 4))


def _monitor(run_dir, rec, fail_fast):
    tid = rec["task_id"]
    event = dict(
        time=time.time(),
        task_id=tid,
        status=rec["status"],
        passed=rec["passed"],
        cached=rec.get("cached", False),
        cost_usd=0 if rec.get("cached") else rec.get("cost_usd", 0),
        error=rec.get("error") or (rec["status"] if rec["status"] in FAILED else None),
        log_path=str(run_dir / f"{tid}_transcript.jsonl"),
    )
    with (run_dir / "live_status.jsonl").open("a") as f:
        print(json.dumps(event), file=f)
    if rec["status"] in FAILED:
        with Path(event["log_path"]).open("a") as f:
            print(json.dumps(event), file=f)
        if fail_fast:
            _write(run_dir / "FAIL_FAST_STOP.json", event)
            return True
    return False


def _task(task, wm, art, model, schemas, sb, key, run_dir, remaining, token, spend, reasoning_effort=None):
    tid = task["task_id"]
    path = run_dir / f"{tid}.json"
    schema = json.loads(resolve_schema_path(task, schemas).read_text())
    schema.pop("$schema", None)
    base_prompt = build_base_prompt(task)
    identity = _digest([RUNNER_REV, token, task, schema, model, key, 16, True, reasoning_effort])
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("identity") == identity and old["status"] not in FAILED:
            return {**old, "cached": True}
    focal = wm.find_mentioned_entities(task["prompt"], max_entities=1)
    target_entity = focal[0] if focal else None
    has_action = "action" in schema.get("properties", {})
    res = run_v03_task(
        base_prompt,
        wm,
        art,
        role=task["role"],
        model=model,
        output_schema=schema,
        max_turns=16,
        reasoning_effort=reasoning_effort,
        action_field="action" if (has_action and target_entity) else None,
        target_entity_id=target_entity,
        brief_query=task["prompt"],
        include_brief=True,
        max_submit_retries=3,
        max_cost_usd=min(1.0, remaining),
        max_wall_s=900.0,
        transcript_path=run_dir / f"{tid}_transcript.jsonl",
        workspace_dir=sb,
        require_workspace=True,
    )
    spend["executor"] += res["cost_usd"]
    res.pop("transcript", None)
    grade = (
        grade_task(res["answer"], key, sb)
        if res["answer"] and res["status"] not in FAILED
        else {"passed": False}
    )
    rec = dict(
        **res,
        task_id=tid,
        identity=identity,
        family=key["family"],
        passed=bool(grade.get("passed")),
        score=grade.get("score"),
        grade=grade,
    )
    _write(path, rec)
    return rec


def run_norvale(
    models,
    *,
    proposer_model,
    max_usd,
    limit,
    workers,
    fail_fast=True,
    out_subdir="norvale_parity_r2",
    reasoning_effort=None,
):
    # Sequential execution keeps the shared budget and stop decision synchronous.
    tasks, keys, schemas, sandboxes = _inputs()
    groups = {}
    for task in tasks[:limit]:
        groups.setdefault(task["role"], {}).setdefault(task["cutoff_date"], []).append(task)
    results = {}
    remaining = max_usd
    for model in models:
        run_dir = OUT_ROOT / out_subdir / model.replace("/", "_")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "FAIL_FAST_STOP.json").unlink(missing_ok=True)
        records = []
        cycles = []
        spend = {"executor": 0.0, "proposer": 0.0}
        stopped = False
        for role, timeline in sorted(groups.items()):
            previous = None
            snaps = {}
            failed_cutoff = None
            for cutoff, batch in sorted(timeline.items()):
                for index, task in enumerate(batch):
                    tid = task["task_id"]
                    before = sum(spend.values())
                    try:
                        if remaining <= 0:
                            raise BudgetExceeded()
                        if failed_cutoff:
                            raise RuntimeError(f"Missing parent cycle for {role} at {failed_cutoff}")
                        sb = sandboxes / tid
                        wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date=cutoff)
                        if index == 0:
                            snaps.update(
                                _load_norvale_snapshots(
                                    role, cutoff, previous.cutoff_date if previous else ""
                                )
                            )
                            previous, report, token = _cycle(
                                wm, previous, snaps, role, cutoff, proposer_model, spend, remaining
                            )
                            cycles.append(report)
                        available = remaining - (sum(spend.values()) - before)
                        if available <= 0:
                            raise BudgetExceeded()
                        rec = _task(
                            task,
                            wm,
                            previous,
                            model,
                            schemas,
                            sb,
                            keys[tid],
                            run_dir,
                            available,
                            token,
                            spend,
                            reasoning_effort,
                        )
                    except Exception as exc:
                        rec = dict(
                            task_id=tid,
                            family=keys[tid]["family"],
                            status="budget_exceeded" if isinstance(exc, BudgetExceeded) else "error",
                            error=f"{type(exc).__name__}: {exc}",
                            passed=False,
                        )
                        rec["cost_usd"] = sum(spend.values()) - before
                        # A failed cycle leaves no valid parent for this timeline.
                        if index == 0 and (previous is None or previous.cutoff_date != cutoff):
                            failed_cutoff = failed_cutoff or cutoff
                    remaining -= sum(spend.values()) - before
                    records.append(rec)
                    stopped = _monitor(run_dir, rec, fail_fast)
                    if stopped:
                        break
                if stopped:
                    break
            if stopped:
                break
        summary = dict(
            **_rates(records),
            total=len(tasks[:limit]),
            stopped=stopped,
            spent_usd=sum(spend.values()),
            spend=spend,
            per_family={
                f: _rates([r for r in records if r["family"] == f])
                for f in sorted({r["family"] for r in records})
            },
            artifact_versions=[(c["role"], c["cutoff_date"], c["to_version"]) for c in cycles],
            drift_alerts=[a for c in cycles for a in c["drift_alerts"]],
            paired_v02=_paired(model, records),
        )
        _write(run_dir / "summary.json", summary)
        results[model] = summary
        if stopped:
            break
    return results


class BudgetExceeded(Exception):
    pass


def run_bpi2019(
    models: list[str],
    *,
    max_usd: float,
    limit: int = 60,
    fail_fast: bool = True,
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
        records = []
        stopped = False
        initial = spent_usd
        (run_dir / "FAIL_FAST_STOP.json").unlink(missing_ok=True)
        for cid, evs in sample_cases:
            try:
                if spent_usd >= max_usd:
                    raise BudgetExceeded()
                out_file = run_dir / f"{cid}.json"
                if out_file.exists() and json.loads(out_file.read_text()).get("status") not in FAILED | {
                    None
                }:
                    rec = json.loads(out_file.read_text(encoding="utf-8"))
                    rec["cached"] = True
                else:
                    # Choose a strict date-boundary split so the target next event is NEVER on <= cutoff.
                    boundaries = [
                        idx for idx in range(1, len(evs)) if evs[idx - 1][1][:10] < evs[idx][1][:10]
                    ]
                    if not boundaries:
                        continue
                    split = min(boundaries, key=lambda idx: abs(idx - (len(evs) // 2)))
                    cutoff = evs[split - 1][1][:10]
                    expected_next = evs[split][0]
                    wm = MinimalWorldModel.from_sqlite(
                        BPI2019_DB,
                        cutoff_date=cutoff,
                        max_rows_per_table=15000,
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
                        "task_id": cid,
                        "status": res["status"],
                        "error": res["error"],
                        "artifact_version": res["artifact_version"],
                        "cutoff": cutoff,
                        "expected": expected_next,
                        "predicted": pred,
                        "passed": ok,
                        "cost_usd": res["cost_usd"],
                        "tool_counts": res["tool_counts"],
                    }
                    _write(out_file, rec)
                    spent_usd += rec["cost_usd"]
            except Exception as exc:
                rec = dict(
                    task_id=cid,
                    status="budget_exceeded" if isinstance(exc, BudgetExceeded) else "error",
                    error=f"{type(exc).__name__}: {exc}",
                    passed=False,
                )
            records.append(rec)
            stopped = _monitor(run_dir, rec, fail_fast)
            if stopped:
                break
        results[model] = dict(
            **_rates(records),
            total=len(sample_cases),
            spent_usd=spent_usd - initial,
            stopped=stopped,
            per_family={"next_activity": _rates(records)},
            artifact_versions=sorted({r["artifact_version"] for r in records if "artifact_version" in r}),
            drift_alerts=[],
            paired_v02={"paired": 0, "reason": "No matching BPI task IDs in matrix_4model"},
        )
        _write(run_dir / "summary.json", results[model])
        if stopped:
            break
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
    parser.add_argument("--reasoning-effort", choices=["high"])
    parser.add_argument("--proposer", default="openai/gpt-6.3-astra")
    parser.add_argument("--out-subdir", default="norvale_parity_r2")
    parser.add_argument("--max-usd", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--workers", type=int, default=2, help="Concurrency ceiling (tasks currently run sequentially)"
    )
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--fail-fast", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if (
        not models
        or args.workers < 1
        or (args.limit is not None and args.limit < 1)
        or not 0 < args.max_usd < float("inf")
        or args.proposer in ("", "det")
    ):
        parser.error("Expected live models and positive workers, limit and budget")
    report = preflight(args.benchmark)
    print(json.dumps(report), flush=True)
    if not report["ok"]:
        raise SystemExit(1)
    if args.preflight_only:
        return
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
            fail_fast=args.fail_fast,
            out_subdir=args.out_subdir,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        out = run_bpi2019(models, max_usd=args.max_usd, limit=args.limit or 60, fail_fast=args.fail_fast)

    print(
        json.dumps(
            {"benchmark": args.benchmark, "elapsed_s": round(time.monotonic() - t0, 2), "results": out},
            indent=2,
        )
    )

    if any(isinstance(r, dict) and r.get("stopped") for r in out.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
