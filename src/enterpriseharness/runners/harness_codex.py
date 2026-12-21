"""EnterpriseHarness Codex CLI runner.

Runs ``EnterpriseHarness`` wrapping the exact same Codex CLI model
(``gpt-6.3-astra``) on the exact same frozen ``tasks.jsonl`` and ``sandboxes/``,
saving full transcripts (``event_clock_brief.txt``, ``world_model.json``,
``prompt.txt``, ``codex_events.jsonl``, ``tool_transcript.json``,
``prediction.json``, ``grade.json``, ``summary.json``, ``TRACE_REPORT.md``).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enterpriseharness.harness import EnterpriseHarness
from enterpriseharness.knowledge_store import KnowledgeStore
from enterpriseharness.runners.codex_cli import DEFAULT_MODEL, execute_benchmark_run


class HarnessCodexRunner(EnterpriseHarness):
    """Named runner alias for ``EnterpriseHarness`` wrapping stock Codex CLI."""


def _load_corrections_into_store(store: KnowledgeStore, corrections_path: Path) -> int:
    """Load JSON or JSONL correction entries into ``store``."""
    raw_text = corrections_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return 0
    items: list[dict[str, Any]]
    if raw_text.startswith("["):
        loaded = json.loads(raw_text)
        items = [x for x in loaded if isinstance(x, dict)]
    else:
        items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
    count = 0
    for item in items:
        store.ingest_correction(
            correction_id=str(item["correction_id"]),
            scope=str(item.get("scope", "general")),
            rule_text=str(item["rule_text"]),
            source_evidence=item.get("source_evidence"),
        )
        count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="Run EnterpriseHarness (Event-Clock World Model + Codex CLI).")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Codex model name (default: {DEFAULT_MODEL})")
    ap.add_argument("--workers", type=int, default=4, help="Parallel task workers (default: 4)")
    ap.add_argument("--tasks", nargs="*", default=None, help="Optional subset of task_ids or family names")
    ap.add_argument("--timeout", type=int, default=300, help="Per-task timeout in seconds (default: 300)")
    ap.add_argument("--run-id", default=None, help="Optional run identifier (default: timestamped)")
    ap.add_argument(
        "--dry-run", action="store_true", help="Write briefs/prompts/commands without invoking Codex"
    )
    ap.add_argument(
        "--brief-max-chars", type=int, default=4000, help="Max chars for Event-Clock brief (default: 4000)"
    )
    ap.add_argument(
        "--knowledge-store", type=Path, default=None, help="Optional pre-existing KnowledgeStore JSON"
    )
    ap.add_argument(
        "--corrections", type=Path, default=None, help="Optional JSON/JSONL expert corrections to ingest"
    )
    ap.add_argument("--tasks-file", type=Path, required=True, help="Path to tasks.jsonl")
    ap.add_argument("--answer-key", type=Path, required=True, help="Path to answer_key.jsonl")
    ap.add_argument("--sandboxes-dir", type=Path, required=True, help="Path to sandboxes directory")
    ap.add_argument("--schemas-dir", type=Path, required=True, help="Path to JSON schemas directory")
    ap.add_argument("--traces-dir", type=Path, required=True, help="Path to traces output directory")
    args = ap.parse_args()

    store = KnowledgeStore.load(args.knowledge_store) if args.knowledge_store else KnowledgeStore()
    ingested_count = 0
    if args.corrections:
        ingested_count = _load_corrections_into_store(store, args.corrections)

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_model = args.model.replace("/", "_").replace(":", "_")
    run_id = args.run_id or f"enterpriseharness-{safe_model}-{ts}"

    runner = HarnessCodexRunner(
        model=args.model,
        timeout_s=args.timeout,
        schemas_dir=args.schemas_dir,
        dry_run=args.dry_run,
        knowledge_store=store,
        brief_max_chars=args.brief_max_chars,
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
        extra_meta={
            "knowledge_store_version": store.version,
            "corrections_ingested": ingested_count,
            "brief_max_chars": args.brief_max_chars,
        },
    )


if __name__ == "__main__":
    main()
