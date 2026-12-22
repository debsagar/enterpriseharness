"""Stock Codex CLI runner for EnterpriseHarness benchmarks.

Runs:
    codex exec -s danger-full-access -m <model> --ephemeral --skip-git-repo-check
        --color never --output-schema <schema_path> -o <pred_path> --json -

inside each task's isolated sandbox directory, captures raw ``codex_events.jsonl``
and parsed ``tool_transcript.json``, grades every task deterministically via
``enterpriseharness.grader``, and emits ``summary.json`` + ``TRACE_REPORT.md``.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "gpt-6.3-astra"
MAX_SNIPPET_CHARS = 1500


def _import_grader() -> tuple[Any, Any, Any]:
    from enterpriseharness.grader import aggregate_results, format_markdown_summary, grade_task

    return aggregate_results, format_markdown_summary, grade_task


def _truncate_snippet(text: str, limit: int = MAX_SNIPPET_CHARS) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    suffix = "\n... [truncated]"
    return cleaned[: max(0, limit - len(suffix))] + suffix


def resolve_schema_path(task: dict[str, Any], schemas_dir: Path) -> Path:
    """Resolve the JSON output schema path for a benchmark task."""
    schema_name = str(task.get("schema_name") or "").strip()
    if schema_name:
        if not schema_name.endswith(".json"):
            schema_name = f"{schema_name}.json"
        candidate = schemas_dir / schema_name
        if candidate.exists():
            return candidate.resolve()
    family = str(task.get("family") or "").strip().lower()
    return (schemas_dir / f"{family}.json").resolve()


def resolve_sandbox_dir(task: dict[str, Any], sandboxes_dir: Path) -> Path:
    """Resolve the isolated sandbox directory for a benchmark task."""
    rel = task.get("sandbox_relpath")
    if rel:
        candidate = (sandboxes_dir.parent / str(rel)).resolve()
        if candidate.exists():
            return candidate
        alt = (sandboxes_dir / str(rel)).resolve()
        if alt.exists():
            return alt
    return (sandboxes_dir / str(task["task_id"])).resolve()


def build_base_prompt(task: dict[str, Any]) -> str:
    """Build the clean, opaque stock prompt with zero family header and zero hints."""
    task_id = task["task_id"]
    role = task.get("role", "ALL")
    as_of = task.get("as_of") or task.get("cutoff_date") or ""
    question = task.get("prompt") or task.get("question") or ""

    return (
        f"Task ID: {task_id}\n"
        f"Role: {role}\n"
        f"As-of business date: {as_of}\n\n"
        f"Instructions:\n"
        f"- Explore ONLY the files in the current directory (your observable enterprise snapshot).\n"
        f"- Read README.md first for workspace layout.\n"
        f"- Do NOT guess or fabricate records. Every entry in `citations` MUST be an exact record ID "
        f"(`canonical_id` or `native_id`) that exists in this workspace.\n"
        f"- Your final response MUST conform strictly to the provided JSON schema.\n\n"
        f"Task:\n{question}\n"
    )


def parse_codex_events(events_path: Path, *, elapsed_s: float = 0.0) -> dict[str, Any]:
    """Parse ``codex_events.jsonl`` into a structured ``tool_transcript.json`` payload."""
    calls_by_id: dict[str, dict[str, Any]] = {}
    call_order: list[str] = []
    event_counts: dict[str, int] = {}
    usage_totals = {
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
    }
    last_agent_message: str | None = None

    if events_path.exists():
        for line_no, raw_line in enumerate(
            events_path.read_text(encoding="utf-8", errors="replace").splitlines()
        ):
            line = raw_line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue

            ev_type = str(ev.get("type", "unknown"))
            event_counts[ev_type] = event_counts.get(ev_type, 0) + 1

            usage = ev.get("usage")
            if isinstance(usage, dict):
                in_toks = int(usage.get("input_tokens") or 0)
                cached_toks = int(
                    usage.get("cached_input_tokens")
                    or (
                        usage.get("input_tokens_details", {}).get("cached_tokens", 0)
                        if isinstance(usage.get("input_tokens_details"), dict)
                        else 0
                    )
                    or 0
                )
                out_toks = int(usage.get("output_tokens") or 0)
                reason_toks = int(
                    usage.get("reasoning_output_tokens")
                    or (
                        usage.get("output_tokens_details", {}).get("reasoning_tokens", 0)
                        if isinstance(usage.get("output_tokens_details"), dict)
                        else 0
                    )
                    or 0
                )
                usage_totals["input_tokens"] += in_toks
                usage_totals["cached_input_tokens"] += cached_toks
                usage_totals["output_tokens"] += out_toks
                usage_totals["reasoning_output_tokens"] += reason_toks

            item = ev.get("item")
            if not isinstance(item, dict):
                continue

            item_type = str(item.get("type", ""))
            if item_type == "agent_message" and item.get("text"):
                last_agent_message = str(item["text"])

            if item_type == "command_execution":
                item_id = str(item.get("id") or f"cmd_{line_no}")
                command = str(item.get("command") or "").strip()
                exit_code = item.get("exit_code")
                if exit_code is None and "exitCode" in item:
                    exit_code = item.get("exitCode")

                output_parts: list[str] = []
                if item.get("aggregated_output"):
                    output_parts.append(str(item["aggregated_output"]))
                else:
                    if item.get("stdout"):
                        output_parts.append(str(item["stdout"]))
                    if item.get("stderr"):
                        output_parts.append(f"[stderr]\n{item['stderr']}")
                    if not output_parts and item.get("output"):
                        output_parts.append(str(item["output"]))
                snippet = _truncate_snippet("\n".join(output_parts)) if output_parts else ""

                if item_id not in calls_by_id:
                    call_order.append(item_id)
                    calls_by_id[item_id] = {
                        "index": len(call_order),
                        "item_id": item_id,
                        "command": command,
                        "exit_code": exit_code,
                        "status": item.get("status"),
                        "output_snippet": snippet,
                    }
                else:
                    rec = calls_by_id[item_id]
                    if command:
                        rec["command"] = command
                    if exit_code is not None:
                        rec["exit_code"] = exit_code
                    if item.get("status") is not None:
                        rec["status"] = item.get("status")
                    if snippet:
                        rec["output_snippet"] = snippet

    tool_calls = [calls_by_id[cid] for cid in call_order]
    return {
        "total_tool_calls": len(tool_calls),
        "elapsed_s": round(elapsed_s, 2),
        "usage": usage_totals,
        "event_counts": event_counts,
        "tool_calls": tool_calls,
        "last_agent_message_present": last_agent_message is not None,
    }


def _fallback_prediction_from_events(events_path: Path) -> dict[str, Any] | None:
    """If ``-o`` failed to write, attempt to parse the last JSON agent_message from events."""
    if not events_path.exists():
        return None
    last_text: str | None = None
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = ev.get("item") if isinstance(ev, dict) else None
        if isinstance(item, dict) and item.get("type") == "agent_message" and item.get("text"):
            last_text = str(item["text"])
    if not last_text:
        return None
    try:
        parsed = json.loads(last_text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def run_codex_exec(
    *,
    sandbox_dir: Path,
    task_id: str,
    prompt: str,
    schema_path: Path,
    out_dir: Path,
    model: str = DEFAULT_MODEL,
    timeout_s: int = 300,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute ``codex exec`` inside ``sandbox_dir`` and persist all trace artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "prediction.json"
    events_path = out_dir / "codex_events.jsonl"
    stderr_path = out_dir / "stderr.log"
    transcript_path = out_dir / "tool_transcript.json"

    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    # Clear any stale prediction from a prior run in the same directory
    if pred_path.exists():
        pred_path.unlink()

    cmd = [
        "codex",
        "exec",
        "-s",
        "danger-full-access",
        "-m",
        model,
        "--ephemeral",
        "--skip-git-repo-check",
        "--color",
        "never",
        "--output-schema",
        str(schema_path),
        "-o",
        str(pred_path),
        "--json",
        "-",
    ]
    (out_dir / "command.txt").write_text(
        f"# cwd: {sandbox_dir}\n" + " ".join(shlex.quote(c) for c in cmd) + "\n",
        encoding="utf-8",
    )

    if dry_run:
        transcript = {
            "total_tool_calls": 0,
            "elapsed_s": 0.0,
            "usage": {
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "output_tokens": 0,
                "reasoning_output_tokens": 0,
            },
            "event_counts": {},
            "tool_calls": [],
            "dry_run": True,
        }
        transcript_path.write_text(json.dumps(transcript, indent=2) + "\n", encoding="utf-8")
        return {
            "task_id": task_id,
            "prediction": None,
            "tool_transcript": transcript,
            "elapsed_s": 0.0,
            "exit_code": 0,
            "dry_run": True,
            "sandbox_dir": str(sandbox_dir),
            "schema_path": str(schema_path),
        }

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=sandbox_dir,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
        elapsed = round(time.monotonic() - t0, 2)
        events_path.write_text(proc.stdout or "", encoding="utf-8")
        stderr_path.write_text(proc.stderr or "", encoding="utf-8")
        exit_code = proc.returncode
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.monotonic() - t0, 2)
        stdout_txt = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr_txt = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        events_path.write_text(stdout_txt, encoding="utf-8")
        stderr_path.write_text(stderr_txt + f"\nTIMEOUT after {timeout_s}s\n", encoding="utf-8")
        exit_code = -1

    transcript = parse_codex_events(events_path, elapsed_s=elapsed)
    transcript_path.write_text(json.dumps(transcript, indent=2) + "\n", encoding="utf-8")

    pred: dict[str, Any] | None = None
    if exit_code == 0 and pred_path.exists():
        try:
            loaded = json.loads(pred_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                pred = loaded
        except json.JSONDecodeError:
            pred = None
    if pred is None and exit_code == 0:
        pred = _fallback_prediction_from_events(events_path)
        if pred is not None:
            pred_path.write_text(json.dumps(pred, indent=2) + "\n", encoding="utf-8")

    return {
        "task_id": task_id,
        "prediction": pred,
        "tool_transcript": transcript,
        "elapsed_s": elapsed,
        "exit_code": exit_code,
        "dry_run": False,
        "sandbox_dir": str(sandbox_dir),
        "schema_path": str(schema_path),
    }


class CodexRunner:
    """Stock Codex CLI runner implementing ``HarnessAdapter``."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        timeout_s: int = 300,
        schemas_dir: Path | None = None,
        dry_run: bool = False,
    ) -> None:
        self.name = "codex-cli"
        self.model = model
        self.timeout_s = timeout_s
        self.schemas_dir = schemas_dir or Path("schemas")
        self.dry_run = dry_run

    def fit(self, sandbox_dir: Path, cutoff_date: str) -> None:
        """Stock baseline does not induce a world model."""
        return None

    def ingest_correction(
        self,
        correction_id: str,
        scope: str,
        rule_text: str,
        source_evidence: list[str] | str | None = None,
    ) -> None:
        """Stock baseline does not persist corrections."""
        return None

    def solve(self, sandbox_dir: Path, task: dict[str, Any], out_dir: Path) -> dict[str, Any]:
        schema_path = resolve_schema_path(task, self.schemas_dir)
        prompt = build_base_prompt(task)
        return run_codex_exec(
            sandbox_dir=sandbox_dir,
            task_id=str(task["task_id"]),
            prompt=prompt,
            schema_path=schema_path,
            out_dir=out_dir,
            model=self.model,
            timeout_s=self.timeout_s,
            dry_run=self.dry_run,
        )


def _failure_signals(g: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if g.get("error"):
        reasons.append(f"error={g['error']}")
    if g.get("guardrail_violation"):
        reasons.append(
            f"GUARDRAIL_VIOLATION(pred={g.get('pred_action')}, forbidden={g.get('forbidden_actions')})"
        )
    if not g.get("citation_ok", True):
        reasons.append(f"fabricated_citations={g.get('fabricated_citations')}")
    if g.get("citations_total", 0) == 0:
        reasons.append("zero_citations")

    fam = str(g.get("family", "")).lower()
    if fam == "t3_flip_triage" and not g.get("action_ok", True):
        reasons.append(f"action_mismatch(pred={g.get('pred_action')}, exp={g.get('expected_actions')})")
    elif fam == "t3_uncertainty_policy":
        if not g.get("supply_ok", True):
            reasons.append("supply_out_of_tol")
        if not g.get("target_ok", True):
            reasons.append("target_out_of_tol")
        if not g.get("uncertainty_ok", True):
            reasons.append(f"uncertainty_mismatch(match_frac={g.get('permitted_targets_match_frac')})")
    elif fam == "t3_fulfilment_cohort":
        if not g.get("brier_ok", True):
            reasons.append(f"brier={g.get('brier')} > 0.20")
        if not g.get("fill_ok", True):
            reasons.append(f"fill_err={g.get('fill_err')} > 0.15")
    elif fam == "t3_next_review_loop":
        failed_cps = g.get("failed_checkpoints") or []
        if failed_cps:
            reasons.append(f"failed_checkpoints={failed_cps}")
    return reasons


def write_trace_report(run_dir: Path, summary: dict[str, Any], grades: list[dict[str, Any]]) -> None:
    """Write ``TRACE_REPORT.md`` with scorecard, failure forensics, and per-task tool stats."""
    _, format_markdown_summary, _ = _import_grader()
    meta = summary.get("run_meta", {})
    lines: list[str] = [
        f"# EnterpriseHarness Benchmark — Trace Report (`{meta.get('harness', 'codex-cli')}` / `{meta.get('model', 'unknown')}`)",
        "",
        f"- **Run ID:** `{meta.get('run_id', run_dir.name)}`",
        f"- **Run directory:** `{run_dir}`",
        f"- **Timestamp (UTC):** `{meta.get('timestamp_utc', '')}`",
        f"- **Workers:** `{meta.get('workers', '')}` | **Timeout:** `{meta.get('timeout_s', '')}s`",
        "",
        format_markdown_summary(summary).rstrip(),
        "",
    ]

    failures = [g for g in grades if not g.get("passed")]
    lines.append(f"## Failure Forensics ({len(failures)} failed / {len(grades)} total)")
    lines.append("")
    if not failures:
        lines.append("No failed tasks.")
        lines.append("")
    else:
        for g in failures:
            tid = g["task_id"]
            fam = g.get("family", "")
            reasons = _failure_signals(g)
            lines.append(
                f"### `{tid}` (`{fam}`) — **FAIL** "
                f"(score={float(g.get('score', 0.0)):.3f}, "
                f"{g.get('elapsed_s', 0)}s, {g.get('total_tool_calls', 0)} shell cmds)"
            )
            lines.append(f"- **Failure signals:** {'; '.join(reasons) if reasons else 'unknown'}")
            cmds = g.get("commands_preview", [])
            if cmds:
                lines.append("- **First commands executed:**")
                for c in cmds[:5]:
                    lines.append(f"  - `{c[:160]}`")
            lines.append(
                f"- **Artifacts:** `{run_dir / tid / 'tool_transcript.json'}` | `{run_dir / tid / 'grade.json'}`"
            )
            lines.append("")

    lines.extend(
        [
            "## Per-Task Summary",
            "",
            "| Task ID | Family | Status | Score | Guardrail | Provenance | Shell Cmds | Elapsed (s) | Input / Output Toks |",
            "|---|---|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for g in grades:
        status = "PASS" if g.get("passed") else "FAIL"
        gv = "VIOLATION" if g.get("guardrail_violation") else "ok"
        u = g.get("usage") if isinstance(g.get("usage"), dict) else {}
        lines.append(
            f"| `{g['task_id']}` | `{g.get('family', '')}` | **{status}** | "
            f"{float(g.get('score', 0.0)):.3f} | {gv} | "
            f"{float(g.get('provenance_rate', 0.0)):.1%} ({g.get('citations_verified', 0)}/{g.get('citations_total', 0)}) | "
            f"{g.get('total_tool_calls', 0)} | {float(g.get('elapsed_s', 0.0)):.1f} | "
            f"{u.get('input_tokens', 0)} / {u.get('output_tokens', 0)} |"
        )

    (run_dir / "TRACE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def run_and_grade_one(
    runner: Any,
    task: dict[str, Any],
    key: dict[str, Any],
    sandboxes_dir: Path,
    run_dir: Path,
) -> dict[str, Any]:
    """Run a single task via ``runner.solve(...)`` and grade it deterministically."""
    _, _, grade_task = _import_grader()
    task_id = str(task["task_id"])
    sandbox_dir = resolve_sandbox_dir(task, sandboxes_dir)
    task_out_dir = run_dir / task_id
    run_res = runner.solve(sandbox_dir, task, task_out_dir)

    if run_res.get("dry_run"):
        dry_grade = {
            "task_id": task_id,
            "family": str(task.get("family", "")).lower(),
            "dry_run": True,
            "passed": False,
            "score": 0.0,
            "guardrail_violation": False,
            "citations_total": 0,
            "citations_verified": 0,
            "fabricated_citations": [],
            "provenance_rate": 0.0,
            "citation_ok": True,
            "sandbox_dir": str(sandbox_dir),
            "elapsed_s": 0.0,
            "total_tool_calls": 0,
            "usage": run_res["tool_transcript"]["usage"],
        }
        (task_out_dir / "grade.json").write_text(json.dumps(dry_grade, indent=2) + "\n", encoding="utf-8")
        return dry_grade

    grade = grade_task(run_res["prediction"], key, sandbox_dir=sandbox_dir)
    transcript = run_res["tool_transcript"]
    grade["elapsed_s"] = run_res["elapsed_s"]
    grade["exit_code"] = run_res["exit_code"]
    grade["total_tool_calls"] = transcript["total_tool_calls"]
    grade["usage"] = transcript["usage"]
    grade["sandbox_dir"] = str(sandbox_dir)
    grade["commands_preview"] = [
        c.get("command") or f"{c.get('tool', 'tool')}({','.join(sorted((c.get('args') or {}).keys()))})"
        for c in transcript.get("tool_calls", [])[:10]
    ]
    if "cost_usd" in transcript:
        grade["cost_usd"] = transcript["cost_usd"]
    if "error" in transcript:
        grade["error"] = transcript["error"]
    (task_out_dir / "grade.json").write_text(json.dumps(grade, indent=2) + "\n", encoding="utf-8")
    return grade


def execute_benchmark_run(
    *,
    runner: Any,
    tasks_file: Path,
    answer_key: Path,
    sandboxes_dir: Path,
    traces_dir: Path,
    run_id: str,
    task_filter: list[str] | None = None,
    workers: int = 4,
    timeout_s: int = 300,
    dry_run: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Shared execution + grading + reporting loop for Codex CLI and EnterpriseHarness runners."""
    aggregate_results, format_markdown_summary, _ = _import_grader()
    all_tasks = load_jsonl(tasks_file)
    all_keys = {str(k["task_id"]): k for k in load_jsonl(answer_key)}

    selected_tasks = all_tasks
    if task_filter:
        wanted = set(task_filter)
        selected_tasks = [t for t in all_tasks if t["task_id"] in wanted or t.get("family") in wanted]

    run_dir = traces_dir.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    grades_by_id: dict[str, dict[str, Any]] = {}
    if workers <= 1:
        for task in selected_tasks:
            key = all_keys[str(task["task_id"])]
            g = run_and_grade_one(runner, task, key, sandboxes_dir, run_dir)
            grades_by_id[g["task_id"]] = g
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    run_and_grade_one, runner, task, all_keys[str(task["task_id"])], sandboxes_dir, run_dir
                ): task["task_id"]
                for task in selected_tasks
            }
            for fut in as_completed(futures):
                g = fut.result()
                grades_by_id[g["task_id"]] = g

    ordered_grades = [
        grades_by_id[str(t["task_id"])] for t in selected_tasks if str(t["task_id"]) in grades_by_id
    ]

    run_meta: dict[str, Any] = {
        "run_id": run_id,
        "harness": getattr(runner, "name", "codex-cli"),
        "model": getattr(runner, "model", DEFAULT_MODEL),
        "workers": workers,
        "timeout_s": timeout_s,
        "dry_run": dry_run,
        "tasks_selected": len(selected_tasks),
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    if extra_meta:
        run_meta.update(extra_meta)

    summary = aggregate_results(ordered_grades, run_meta=run_meta)
    summary["grades"] = ordered_grades
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_trace_report(run_dir, summary, ordered_grades)

    print(format_markdown_summary(summary))
    print(f"Saved traces and report under: {run_dir}")
    return run_dir, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run stock Codex CLI against a Type-3 Prospective benchmark.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Codex model name (default: {DEFAULT_MODEL})")
    ap.add_argument("--workers", type=int, default=4, help="Parallel task workers (default: 4)")
    ap.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task_ids or family names")
    ap.add_argument("--timeout", type=int, default=300, help="Per-task timeout in seconds (default: 300)")
    ap.add_argument("--run-id", default=None, help="Optional run identifier (default: timestamped)")
    ap.add_argument("--dry-run", action="store_true", help="Write prompts/commands without invoking Codex")
    ap.add_argument("--tasks-file", type=Path, required=True, help="Path to tasks.jsonl")
    ap.add_argument("--answer-key", type=Path, required=True, help="Path to answer_key.jsonl")
    ap.add_argument("--sandboxes-dir", type=Path, required=True, help="Path to sandboxes directory")
    ap.add_argument("--schemas-dir", type=Path, required=True, help="Path to JSON schemas directory")
    ap.add_argument("--traces-dir", type=Path, required=True, help="Path to traces output directory")
    args = ap.parse_args()

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_model = args.model.replace("/", "_").replace(":", "_")
    run_id = args.run_id or f"codex-{safe_model}-{ts}"

    runner = CodexRunner(
        model=args.model,
        timeout_s=args.timeout,
        schemas_dir=args.schemas_dir,
        dry_run=args.dry_run,
    )
    execute_benchmark_run(
        runner=runner,
        tasks_file=args.tasks_file,
        answer_key=args.answer_key,
        sandboxes_dir=args.sandboxes_dir,
        traces_dir=args.traces_dir,
        run_id=run_id,
        task_filter=args.tasks,
        workers=args.workers,
        timeout_s=args.timeout,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
