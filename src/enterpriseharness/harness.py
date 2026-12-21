"""EnterpriseHarness: Event-Clock World Model wrapper around stock Codex CLI.

Reads ONLY each task's role-scoped observable sandbox (records <= cutoff_date),
induces a compact, evidence-cited Event-Clock World Model into a KnowledgeStore,
and prepends a targeted ~2-4 KB operational brief to the exact same opaque task
prompt before invoking the exact same underlying LLM (``gpt-6.3-astra``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from enterpriseharness.knowledge_store import CorrectionEntry, KnowledgeStore, LearnedRule
from enterpriseharness.replay import analyze_sandbox
from enterpriseharness.runners.codex_cli import (
    DEFAULT_MODEL,
    build_base_prompt,
    resolve_schema_path,
    run_codex_exec,
)

_DOC_ID_RE = re.compile(r"\b([A-Z]{2,5}-(?:ORD|WO|SQTN|PINV|SINV|PREC|DN)-\d{4}-\d+)\b")
_UPPER_TOKEN_RE = re.compile(r"\b([A-Z][A-Z0-9_-]{2,24})\b")


class EnterpriseHarness:
    """Event-Clock World Model harness implementing ``HarnessAdapter``."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        timeout_s: int = 300,
        schemas_dir: Path | None = None,
        dry_run: bool = False,
        knowledge_store: KnowledgeStore | None = None,
        brief_max_chars: int = 4000,
    ) -> None:
        self.name = "enterpriseharness"
        self.model = model
        self.timeout_s = timeout_s
        self.schemas_dir = schemas_dir or Path("schemas")
        self.dry_run = dry_run
        self.brief_max_chars = brief_max_chars
        self.knowledge_store = knowledge_store if knowledge_store is not None else KnowledgeStore()

    def ingest_correction(
        self,
        correction_id: str,
        scope: str,
        rule_text: str,
        source_evidence: list[str] | str | None = None,
    ) -> CorrectionEntry:
        """Append a versioned expert correction without code edits."""
        return self.knowledge_store.ingest_correction(
            correction_id=correction_id,
            scope=scope,
            rule_text=rule_text,
            source_evidence=source_evidence,
        )

    def fit(self, sandbox_dir: Path, cutoff_date: str) -> KnowledgeStore:
        """Induce an Event-Clock World Model purely from observable records <= cutoff_date."""
        world_model = analyze_sandbox(sandbox_dir, cutoff_date)

        # Preserve any pre-ingested expert corrections while refreshing induced rules for this sandbox
        store = KnowledgeStore(
            version=self.knowledge_store.version,
            cutoff_date=cutoff_date,
            corrections=list(self.knowledge_store.corrections),
            world_model=world_model,
        )

        norms = world_model.get("decision_norms", {})
        cadence = norms.get("review_cadence_days")
        deferral_cap = norms.get("deferral_cap")
        if cadence is not None or deferral_cap is not None:
            parts: list[str] = []
            if cadence is not None:
                parts.append(
                    f"observed review cadence is {cadence} day(s) "
                    f"(median over {norms.get('review_cadence_samples', 0)} intervals)"
                )
            if deferral_cap is not None:
                parts.append(f"unanswered orders are deferred after {deferral_cap} review(s)")
            store.add_rule(
                LearnedRule(
                    rule_id="decision_cadence_and_deferral_cap",
                    scope="decision_norms",
                    rule_text="; ".join(parts).capitalize() + ".",
                    confidence=0.95,
                    evidence_ids=list(norms.get("deferral_cap_citations", []))[:4],
                )
            )

        for flag, stats in sorted((norms.get("action_frequencies_by_flag") or {}).items()):
            total = int(stats.get("total", 0))
            actions = stats.get("actions") or {}
            if total <= 0 or not actions:
                continue
            summary_parts: list[str] = []
            sample_cits: list[str] = []
            for act, info in actions.items():
                cnt = int(info.get("count", 0))
                share = float(info.get("share", 0.0))
                summary_parts.append(f"{act}={cnt}/{total} ({share:.0%})")
                for c in info.get("sample_citations") or []:
                    if c not in sample_cits and len(sample_cits) < 4:
                        sample_cits.append(c)
            store.add_rule(
                LearnedRule(
                    rule_id=f"flag_norm_{flag}",
                    scope="decision_norms",
                    rule_text=f"For flag `{flag}`, observed precedent actions: {', '.join(summary_parts)}.",
                    confidence=min(0.99, 0.6 + 0.05 * min(total, 8)),
                    evidence_ids=sample_cits,
                )
            )

        excl_drafts = norms.get("deferred_or_rejected_draft_pos") or []
        still_draft_excl = [d for d in excl_drafts if d.get("is_still_draft_in_erp")]
        if still_draft_excl:
            cits = [str(d["citation"]) for d in still_draft_excl[:4] if d.get("citation")]
            store.add_rule(
                LearnedRule(
                    rule_id="draft_po_exclusion_accounting",
                    scope="supply_state",
                    rule_text=(
                        f"{len(still_draft_excl)} Draft PO(s) in ERP were already deferred or rejected in "
                        f"mail/ToDos; exclude them from active competing supply, while counting submitted open "
                        f"POs and non-deferred/non-rejected Draft POs."
                    ),
                    confidence=0.98,
                    evidence_ids=cits,
                )
            )

        self.knowledge_store = store
        return store

    def extract_focus_entities(self, prompt_text: str, world_model: dict[str, Any]) -> dict[str, set[str]]:
        """Identify entity IDs mentioned in the task prompt against the sandbox's own entities."""
        doc_ids = set(_DOC_ID_RE.findall(prompt_text))
        upper_tokens = set(_UPPER_TOKEN_RE.findall(prompt_text))

        supply_items = (world_model.get("supply_snapshot") or {}).get("items") or {}
        open_sos = (world_model.get("fulfilment_pressure") or {}).get("open_sales_orders") or []

        po_ids = {d for d in doc_ids if "-ORD-" in d and d.startswith("PUR-")}
        so_ids = {d for d in doc_ids if "-ORD-" in d and d.startswith("SAL-")}
        item_codes = {tok for tok in upper_tokens if tok in supply_items}

        # Expand mentioned POs -> their item codes
        for code, info in supply_items.items():
            for po in (info.get("active_competing_pos") or []) + (info.get("excluded_draft_pos") or []):
                if po.get("po_id") in po_ids:
                    item_codes.add(code)

        # Expand mentioned SOs -> their SKUs
        for so in open_sos:
            if so.get("sales_order_id") in so_ids and so.get("sku"):
                item_codes.add(str(so["sku"]))

        return {
            "po_ids": po_ids,
            "so_ids": so_ids,
            "item_codes": item_codes,
        }

    def build_world_model_brief(
        self,
        task: dict[str, Any],
        store: KnowledgeStore | None = None,
        *,
        max_chars: int | None = None,
    ) -> str:
        """Render a compact (~2-4 KB), entity-targeted Event-Clock World Model brief."""
        active_store = store or self.knowledge_store
        budget = max_chars if max_chars is not None else self.brief_max_chars
        world_model = active_store.world_model or {}
        question = str(task.get("prompt") or task.get("question") or "")
        focus = self.extract_focus_entities(question, world_model)

        sections: list[str] = []
        sections.append(
            f"=== Event-Clock World Model Brief (as_of={active_store.cutoff_date}, store=v{active_store.version}) ==="
        )

        # 1. Expert Corrections (highest precedence)
        corrections = active_store.latest_corrections()
        if corrections:
            lines = ["[Expert Corrections]"]
            for c in corrections:
                ev = f" [ref: {', '.join(c.source_evidence[:3])}]" if c.source_evidence else ""
                lines.append(f"- ({c.correction_id} v{c.version} | {c.scope}) {c.rule_text}{ev}")
            sections.append("\n".join(lines))

        # 2. Induced Decision Norms
        norms = world_model.get("decision_norms") or {}
        norm_lines = ["[Induced Decision Norms (Observable Mail + ToDos <= Cutoff)]"]
        cadence = norms.get("review_cadence_days")
        cap = norms.get("deferral_cap")
        norm_lines.append(
            f"- Review cadence: {cadence if cadence is not None else 'n/a'} day(s) "
            f"(n={norms.get('review_cadence_samples', 0)}); "
            f"deferral cap: {cap if cap is not None else 'n/a'} unanswered review(s) "
            f"(refs: {', '.join((norms.get('deferral_cap_citations') or [])[:3]) or 'none'})."
        )
        flag_map = norms.get("action_frequencies_by_flag") or {}
        for flag, stats in sorted(flag_map.items()):
            total = int(stats.get("total", 0))
            actions = stats.get("actions") or {}
            act_str = ", ".join(
                f"{a}={info['count']}/{total} ({info['share']:.0%})" for a, info in actions.items()
            )
            cits: list[str] = []
            for info in actions.values():
                for c in info.get("sample_citations") or []:
                    if c not in cits and len(cits) < 2:
                        cits.append(c)
            norm_lines.append(f"- Flag `{flag}`: {act_str} [refs: {', '.join(cits) or 'none'}]")
        sections.append("\n".join(norm_lines))

        # 3. Pending Review Timeline for mentioned POs
        pending_pos = norms.get("pending_review_pos") or []
        focused_pending = (
            [p for p in pending_pos if p.get("po_id") in focus["po_ids"]]
            if focus["po_ids"]
            else pending_pos[:5]
        )
        if focused_pending:
            p_lines = ["[Pending Review PO Timelines]"]
            for p in focused_pending[:8]:
                p_lines.append(
                    f"- {p['po_id']}: reviews_so_far={p['review_count']}, last_review={p['last_review_date']}, "
                    f"next_review={p.get('next_review_date') or 'n/a'}, flags={p.get('last_flags') or []}, "
                    f"refs={p.get('citations') or []}"
                )
            sections.append("\n".join(p_lines))

        # 4. Targeted Supply & Competing PO State
        supply = world_model.get("supply_snapshot") or {}
        items_map = supply.get("items") or {}
        target_items = sorted(focus["item_codes"])
        if not target_items and focus["po_ids"]:
            target_items = []
        if target_items:
            s_lines = [
                f"[Supply & Competing PO Snapshot (burn_window={supply.get('burn_window_days', 14)}d, "
                f"planner_forecast_as_of={supply.get('latest_planner_forecast_date') or 'n/a'})]"
            ]
            for code in target_items[:8]:
                info = items_map.get(code)
                if not info:
                    continue
                active_pos = info.get("active_competing_pos") or []
                excl_pos = info.get("excluded_draft_pos") or []
                active_desc = (
                    ", ".join(
                        f"{p['po_id']}({'Draft' if p['is_draft'] else p['status']}:rem={p['remaining_qty']})"
                        for p in active_pos[:6]
                    )
                    or "none"
                )
                excl_desc = (
                    ", ".join(
                        f"{p['po_id']}({p.get('excluded_disposition')}@{p.get('excluded_date')}, "
                        f"ref={p.get('excluded_citation')})"
                        for p in excl_pos[:4]
                    )
                    or "none"
                )
                fc = info.get("planner_forecast_daily")
                fc_str = f"{fc}/d" if fc is not None else "n/a"
                s_lines.append(
                    f"- {code} ({info.get('stock_uom', '')}): released={info['released_stock']}, "
                    f"quarantine={info['quarantine_stock']}, "
                    f"active_competing_po_qty={info['active_competing_po_qty']} "
                    f"(submitted={info['submitted_open_po_qty']}, active_draft={info['active_draft_po_qty']}); "
                    f"daily_burn={info['daily_burn_rate']}/d (planner_fc={fc_str}), "
                    f"proj_2d_released={info['projected_2d_released_stock']}, "
                    f"proj_next_rev_released={info['projected_next_review_released_stock']}"
                )
                s_lines.append(f"  * Active competing POs: {active_desc}")
                if excl_pos:
                    s_lines.append(f"  * Excluded (already deferred/rejected) Draft POs: {excl_desc}")
            sections.append("\n".join(s_lines))

        # 5. Targeted Fulfilment Queue & Bottleneck Pressure
        fulfil = world_model.get("fulfilment_pressure") or {}
        open_sos = fulfil.get("open_sales_orders") or []
        focused_sos = [
            so
            for so in open_sos
            if (so.get("sales_order_id") in focus["so_ids"]) or (so.get("sku") in focus["item_codes"])
        ]
        # If the prompt asks about open sales orders / cohort without naming individual SOs, include top open SOs
        if not focused_sos and any(
            kw in question.lower()
            for kw in ("sales order", "fulfil", "fulfill", "cohort", "deliver", "complete")
        ):
            focused_sos = open_sos[:12]

        if focused_sos:
            f_lines = [
                f"[Order-Queue & Fulfilment Pressure (total_open_SOs={fulfil.get('total_open_sales_orders', 0)}, "
                f"overdue={fulfil.get('overdue_sales_orders', 0)})]"
            ]
            for so in focused_sos[:12]:
                f_lines.append(
                    f"- {so['sales_order_id']} ({so['sku']}, due={so['delivery_date']}, "
                    f"days_to_due={so['days_to_due']}, fifo_rank={so['fifo_rank']}): "
                    f"rem={so['remaining_qty']}, competing_ahead={so['competing_ahead_qty']} "
                    f"(overdue_ahead={so['competing_overdue_ahead_qty']}), "
                    f"fg_released={so['released_fg_stock']}, fg_quar={so['quarantine_fg_stock']}, "
                    f"net_fg_surplus={so['net_fg_surplus_shortfall']}, "
                    f"open_WOs={so['open_work_orders_count']} (rem={so['open_work_orders_remaining_qty']}), "
                    f"14d_NC={so['recent_14d_nc_count']}, 14d_rej_QI={so['recent_14d_rejected_qi_count']}, "
                    f"30d_completed_on_sku={so['recent_30d_completed_orders_on_sku']}"
                )
            sections.append("\n".join(f_lines))

        brief = "\n\n".join(sections).strip()
        if len(brief) <= budget:
            return brief
        suffix = "\n... [brief truncated to budget]"
        return brief[: max(0, budget - len(suffix))].rstrip() + suffix

    def build_augmented_prompt(self, task: dict[str, Any], knowledge_brief: str) -> str:
        """Prepend the Event-Clock World Model brief to the exact opaque task prompt."""
        base_prompt = build_base_prompt(task)
        return (
            f"{knowledge_brief}\n\n"
            f"Verification Discipline:\n"
            f"- The Event-Clock World Model Brief above was computed purely from files in this workspace "
            f"(records <= cutoff_date). Verify every figure and decision norm directly against the "
            f"workspace JSONL files before finalizing your answer.\n"
            f"- Cite exact workspace record IDs (`canonical_id` or `native_id`) in `citations`.\n\n"
            f"---\n\n"
            f"{base_prompt}"
        )

    def solve(self, sandbox_dir: Path, task: dict[str, Any], out_dir: Path) -> dict[str, Any]:
        """Fit on the task's observable sandbox, build targeted brief, and run stock Codex CLI."""
        out_dir.mkdir(parents=True, exist_ok=True)
        cutoff_date = str(task.get("as_of") or task.get("cutoff_date") or "")
        store = self.fit(sandbox_dir, cutoff_date)
        brief = self.build_world_model_brief(task, store=store, max_chars=self.brief_max_chars)

        (out_dir / "event_clock_brief.txt").write_text(brief + "\n", encoding="utf-8")
        (out_dir / "world_model.json").write_text(
            json.dumps(store.world_model, indent=2) + "\n",
            encoding="utf-8",
        )

        prompt = self.build_augmented_prompt(task, brief)
        schema_path = resolve_schema_path(task, self.schemas_dir)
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
