"""EnterpriseHarness v0.2: OCEL 2.0 Temporal KG + Event-Clock World Model + AutoHarness Verifier.

Reads ONLY each task's role-scoped observable sandbox (records <= cutoff_date),
builds a schema-agnostic OCEL 2.0 Temporal KG (`ocel_kg.py`), induces Event-Clock
dynamics & state transitions (`replay.py`) into a thread-safe `KnowledgeStore`,
renders a focal-entity brief (excluding focal POs from competing supply,
separating shippable FG from Raw Materials, surfacing BOM/production recovery
and state-transition approvals), and verifies the locked LLM's JSON output with
executable AutoHarness invariants (`verifier.py`) + bounded retry.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from enterpriseharness.knowledge_store import CorrectionEntry, KnowledgeStore, LearnedRule
from enterpriseharness.ocel_kg import TemporalOCELGraph
from enterpriseharness.replay import analyze_sandbox
from enterpriseharness.runners.codex_cli import (
    DEFAULT_MODEL,
    build_base_prompt,
    resolve_schema_path,
    run_codex_exec,
)
from enterpriseharness.verifier import verify_prediction
from enterpriseharness.world_model import MinimalWorldModel

_DOC_ID_RE = re.compile(r"\b([A-Z]{2,5}-(?:ORD|WO|SQTN|PINV|SINV|PREC|DN)-\d{4}-\d+)\b")
_UPPER_TOKEN_RE = re.compile(r"\b([A-Z][A-Z0-9_-]{2,24})\b")


def _extract_reorder_level(item_info: dict[str, Any]) -> float | None:
    """Extract numeric item-master reorder level if present."""
    for entry in item_info.get("reorder_levels") or []:
        if isinstance(entry, dict):
            val = entry.get("warehouse_reorder_level") or entry.get("reorder_level")
            if isinstance(val, (int, float)) and float(val) > 0:
                return round(float(val), 4)
    return None


class EnterpriseHarness:
    """OCEL 2.0 + Event-Clock World Model + AutoHarness Verifier implementing ``HarnessAdapter``."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        timeout_s: int = 300,
        schemas_dir: Path | None = None,
        dry_run: bool = False,
        knowledge_store: KnowledgeStore | None = None,
        brief_max_chars: int = 4500,
        max_verifier_retries: int = 2,
        enable_domain_analyzers: bool = True,
    ) -> None:
        self.name = "enterpriseharness"
        self.model = model
        self.timeout_s = timeout_s
        self.schemas_dir = schemas_dir or Path("schemas")
        self.dry_run = dry_run
        self.brief_max_chars = brief_max_chars
        self.max_verifier_retries = max_verifier_retries
        self.enable_domain_analyzers = enable_domain_analyzers
        self.knowledge_store = knowledge_store if knowledge_store is not None else KnowledgeStore()

    def ingest_correction(
        self,
        correction_id: str,
        scope: str,
        rule_text: str,
        source_evidence: list[str] | str | None = None,
        valid_from: str = "",
    ) -> CorrectionEntry:
        """Append a versioned expert correction without code edits."""
        return self.knowledge_store.ingest_correction(
            correction_id=correction_id,
            scope=scope,
            rule_text=rule_text,
            source_evidence=source_evidence,
            valid_from=valid_from,
        )

    def fit(self, sandbox_dir: Path, cutoff_date: str) -> KnowledgeStore:
        """Induce a thread-safe Event-Clock World Model purely from observable records <= cutoff_date."""
        ocel_kg = TemporalOCELGraph.build_from_sandbox(sandbox_dir, cutoff_date)
        world_model: dict[str, Any] = {
            "cutoff_date": cutoff_date,
            "sandbox_dir": str(Path(sandbox_dir).resolve()),
            "ocel_kg_summary": ocel_kg.export_summary(),
            "_ocel_kg": ocel_kg,
        }
        # Optional pluggable ERP Event-Clock analyzer: runs ONLY if enabled and ERP tables exist
        has_erp_tables = any(
            ocel_kg.is_table_visible(t)
            for t in ("erp/Purchase_Order.jsonl", "erp/Sales_Order.jsonl", "erp/Stock_Ledger_Entry.jsonl")
        )
        if self.enable_domain_analyzers and has_erp_tables:
            erp_model = analyze_sandbox(sandbox_dir, cutoff_date)
            world_model.update(erp_model)
            world_model["ocel_kg_summary"] = ocel_kg.export_summary()
            world_model["_ocel_kg"] = ocel_kg
        else:
            minimal_wm = MinimalWorldModel.from_jsonl_dir(sandbox_dir, cutoff_date=cutoff_date)
            world_model["minimal_world_model_summary"] = minimal_wm.summary_dict()
            world_model["_minimal_wm"] = minimal_wm

        # Construct a fresh per-task store (thread-safe: never mutates shared self.knowledge_store)
        store = KnowledgeStore(
            version=self.knowledge_store.version,
            cutoff_date=cutoff_date,
            corrections=list(self.knowledge_store.corrections),
            world_model=world_model,
        )

        norms = world_model.get("decision_norms") or {}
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
                    evidence_ids=list(norms.get("deferral_cap_citations") or [])[:4],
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
                    rule_text=f"For active flag `{flag}`, precedent actions: {', '.join(summary_parts)}.",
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
                        f"mail/ToDos; exclude them (and the focal PO itself) from competing supply."
                    ),
                    confidence=0.98,
                    evidence_ids=cits,
                )
            )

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
        """Render a compact, focal-entity Event-Clock World Model brief with section-aware budgeting."""
        active_store = store or self.knowledge_store
        budget = max_chars if max_chars is not None else self.brief_max_chars
        world_model = active_store.world_model or {}
        question = str(task.get("prompt") or task.get("question") or "")
        focus = self.extract_focus_entities(question, world_model)
        # Record focus POs on world_model for downstream AutoHarness verification
        world_model["_focus_po_ids"] = sorted(focus["po_ids"])

        # Priority-ordered sections: focal operational evidence FIRST, global norms AFTER
        header = (
            f"=== EnterpriseHarness v0.2 Event-Clock Brief "
            f"(as_of={active_store.cutoff_date}, store=v{active_store.version}) ==="
        )
        kg_sum = world_model.get("ocel_kg_summary") or {}
        if kg_sum:
            header += (
                f"\nOCEL 2.0 KG: {kg_sum.get('objects_count', 0)} objects, "
                f"{kg_sum.get('events_count', 0)} events, "
                f"{kg_sum.get('visible_tables_count', 0)} visible tables "
                f"({kg_sum.get('hidden_or_empty_tables_count', 0)} role-hidden/empty = unknown)."
            )

        sections: list[str] = [header]

        # 1. Expert Corrections (filtered by valid_from <= cutoff_date)
        corrections = active_store.latest_corrections(as_of=active_store.cutoff_date or None)
        if corrections:
            lines = ["[Expert Corrections (Active <= Cutoff)]"]
            for c in corrections:
                ev = f" [ref: {', '.join(c.source_evidence[:3])}]" if c.source_evidence else ""
                lines.append(f"- ({c.correction_id} v{c.version} | {c.scope}) {c.rule_text}{ev}")
            sections.append("\n".join(lines))

        # 1b. Domain-Agnostic MinimalWorldModel Brief (default when enable_domain_analyzers=False):
        minimal_wm = world_model.get("_minimal_wm")
        if isinstance(minimal_wm, MinimalWorldModel) and not self.enable_domain_analyzers:
            for c in corrections:
                minimal_wm.add_expert_rule(
                    c.correction_id,
                    c.scope,
                    c.rule_text,
                    valid_from=c.valid_from,
                    evidence_ids=c.source_evidence,
                )
            return minimal_wm.build_brief(question, max_chars=budget)

        # Fallback: General Schema-Agnostic OCEL 2.0 Temporal KG Brief
        ocel_kg = world_model.get("_ocel_kg")
        has_domain_model = bool(world_model.get("decision_norms") or world_model.get("supply_snapshot"))
        if isinstance(ocel_kg, TemporalOCELGraph) and (
            not self.enable_domain_analyzers or not has_domain_model
        ):
            generic_lines = ocel_kg.render_generic_brief(question)
            if generic_lines:
                sections.append("\n".join(generic_lines))

        # 2. Targeted Supply & Competing PO State (EXPLICITLY excluding focal PO from competing supply)
        norms = world_model.get("decision_norms") or {}
        supply = world_model.get("supply_snapshot") or {}
        items_map = supply.get("items") or {}
        target_items = sorted(focus["item_codes"])
        focal_po_set = focus["po_ids"]

        if target_items and not focus["so_ids"]:
            s_lines = [
                f"[Targeted Supply & Competing PO State (focal PO excluded from competing supply; "
                f"burn={supply.get('burn_window_days', 14)}d, planner_fc_as_of={supply.get('latest_planner_forecast_date') or 'n/a'})]"
            ]
            for code in target_items[:6]:
                info = items_map.get(code)
                if not info:
                    continue
                all_active = info.get("active_competing_pos") or []
                other_active = [p for p in all_active if p.get("po_id") not in focal_po_set]
                focal_matches = [p for p in all_active if p.get("po_id") in focal_po_set]
                excl_pos = info.get("excluded_draft_pos") or []

                other_qty = round(sum(float(p.get("remaining_qty") or 0.0) for p in other_active), 4)
                rel = float(info.get("released_stock") or 0.0)
                eff_now = round(rel + other_qty, 4)
                proj_next = float(info.get("projected_next_review_released_stock") or 0.0)
                eff_next = round(proj_next + other_qty, 4)
                reorder_lvl = _extract_reorder_level(info)

                flag_status = ""
                if reorder_lvl is not None:
                    now_state = "ABOVE_TARGET" if eff_now >= reorder_lvl else "BELOW_TARGET(flag_cleared)"
                    next_state = "ABOVE_TARGET" if eff_next >= reorder_lvl else "BELOW_TARGET(flag_clears)"
                    flag_status = (
                        f" | master_reorder={reorder_lvl}: eff_now={eff_now} ({now_state}), "
                        f"eff_at_next_review={eff_next} ({next_state})"
                    )

                fc = info.get("planner_forecast_daily")
                fc_str = f"{fc}/d" if fc is not None else "n/a"
                s_lines.append(
                    f"- {code} ({info.get('stock_uom', '')}): released={rel}, quarantine={info['quarantine_stock']}, "
                    f"other_active_competing_po_qty={other_qty} (focal_po_excluded={bool(focal_matches)}), "
                    f"daily_burn={info['daily_burn_rate']}/d (planner_fc={fc_str}), "
                    f"proj_next_rev_released={proj_next}{flag_status}"
                )
                other_desc = (
                    ", ".join(
                        f"{p['po_id']}({'Draft' if p['is_draft'] else p['status']}:rem={p['remaining_qty']})"
                        for p in other_active[:6]
                    )
                    or "none"
                )
                s_lines.append(f"  * Other active competing POs: {other_desc}")
                if excl_pos:
                    excl_desc = ", ".join(
                        f"{p['po_id']}({p.get('excluded_disposition')}@{p.get('excluded_date')}, ref={p.get('excluded_citation')})"
                        for p in excl_pos[:4]
                    )
                    s_lines.append(f"  * Excluded (deferred/rejected) Draft POs: {excl_desc}")
            sections.append("\n".join(s_lines))

        # 3. Pending Review Timeline for focal POs
        pending_pos = norms.get("pending_review_pos") or []
        focused_pending = [p for p in pending_pos if p.get("po_id") in focal_po_set] if focal_po_set else []
        if focused_pending:
            p_lines = ["[Focal PO Review Timeline]"]
            for p in focused_pending[:6]:
                p_lines.append(
                    f"- {p['po_id']}: reviews_so_far={p['review_count']}, last_review={p['last_review_date']}, "
                    f"next_review={p.get('next_review_date') or 'n/a'}, prior_flags={p.get('last_flags') or []} "
                    f"(verify whether each prior flag is still active or cleared at next_review!), "
                    f"refs={p.get('citations') or []}"
                )
            sections.append("\n".join(p_lines))

        # 4. Targeted Fulfilment Queue, BOM Recovery & Historical Near-Miss Slip Rate
        fulfil = world_model.get("fulfilment_pressure") or {}
        open_sos = fulfil.get("open_sales_orders") or []
        focused_sos = [
            so
            for so in open_sos
            if (so.get("sales_order_id") in focus["so_ids"])
            or (so.get("sku") in focus["item_codes"] and focus["so_ids"])
        ]
        if focused_sos:
            h_stats = fulfil.get("historical_delivery_stats") or {}
            f_lines = [
                f"[Order-Queue, BOM Recovery & Slip Dynamics (open_SOs={fulfil.get('total_open_sales_orders', 0)}, "
                f"overdue={fulfil.get('overdue_sales_orders', 0)}; hist_deliveries={h_stats.get('orders_with_deliveries', 0)}, "
                f"1-2_unit_short_slips={h_stats.get('near_miss_1_to_2_short_count', 0)}, "
                f"completed_late={h_stats.get('completed_late_count', 0)})]"
            ]
            for so in focused_sos[:8]:
                nc_str = (
                    "unknown(role-hidden)"
                    if so["recent_14d_nc_count"] is None
                    else str(so["recent_14d_nc_count"])
                )
                qi_str = (
                    "unknown(role-hidden)"
                    if so["recent_14d_rejected_qi_count"] is None
                    else str(so["recent_14d_rejected_qi_count"])
                )
                bom_str = ", ".join(so.get("bom_incoming_supply") or []) or "none"
                f_lines.append(
                    f"- {so['sales_order_id']} ({so['sku']}, due={so['delivery_date']}, days_to_due={so['days_to_due']}, "
                    f"fifo_rank={so['fifo_rank']}): rem={so['remaining_qty']}, competing_ahead={so['competing_ahead_qty']}, "
                    f"shippable_fg={so['released_fg_stock']}, fg_quar={so['quarantine_fg_stock']}, "
                    f"net_fg={so['net_fg_surplus_shortfall']}, 7d_fg_prod={so.get('recent_7d_fg_released_qty', 0)}, "
                    f"open_WOs={so['open_work_orders_count']}(rem={so['open_work_orders_remaining_qty']}), "
                    f"14d_NC={nc_str}, 14d_rej_QI={qi_str}, 30d_done={so['recent_30d_completed_orders_on_sku']}"
                )
                if bom_str != "none":
                    f_lines.append(f"  * Incoming BOM component supply: {bom_str}")
            sections.append("\n".join(f_lines))

        # 5. Induced Decision Norms & State-Transition Dynamics (INCLUDING approvals after flag clearance!)
        norm_lines = ["[Induced Decision Norms & Next-Review Transitions (Observable <= Cutoff)]"]
        cadence = norms.get("review_cadence_days")
        cap = norms.get("deferral_cap")
        norm_lines.append(
            f"- Cadence: {cadence if cadence is not None else 'n/a'}d "
            f"(n={norms.get('review_cadence_samples', 0)}); deferral cap: {cap if cap is not None else 'n/a'} reviews; "
            f"total observed mail approvals={norms.get('total_mail_approvals', 0)}."
        )
        # Transition probabilities P(action_{t+1} | prior_flag) — surfaces approvals!
        trans_map = norms.get("transition_after_flag") or {}
        if trans_map:
            for fl, tinfo in sorted(trans_map.items()):
                tot = int(tinfo.get("total_transitions", 0))
                n_acts = tinfo.get("next_actions") or {}
                t_str = ", ".join(f"{a}={d['count']}/{tot} ({d['share']:.0%})" for a, d in n_acts.items())
                norm_lines.append(
                    f"- Next-review transition after `{fl}` hold: {t_str} "
                    f"(note: approvals occur when the underlying flag clears via stock burn or competing PO removal)."
                )
        for rule in active_store.rules[:6]:
            if rule.scope == "decision_norms" and rule.rule_id.startswith("flag_norm_"):
                ev = f" [refs: {', '.join(rule.evidence_ids[:2])}]" if rule.evidence_ids else ""
                norm_lines.append(f"- {rule.rule_text}{ev}")
        sections.append("\n".join(norm_lines))

        # Line-aware budgeting (never slice mid-ID!)
        out_lines: list[str] = []
        used = 0
        for sec in sections:
            for line in sec.splitlines():
                cost = len(line) + 1
                if used + cost > budget:
                    break
                out_lines.append(line)
                used += cost
            if used + 1 <= budget:
                out_lines.append("")
                used += 1
        return "\n".join(out_lines).strip()

    def build_augmented_prompt(self, task: dict[str, Any], knowledge_brief: str) -> str:
        """Prepend the Event-Clock World Model brief to the exact opaque task prompt."""
        base_prompt = build_base_prompt(task)
        return (
            f"{knowledge_brief}\n\n"
            f"Verification Discipline:\n"
            f"- The Event-Clock World Model Brief above was computed purely from files in this workspace "
            f"(records <= cutoff_date). Verify every figure, BOM/receipt path, and flag status directly "
            f"against the workspace JSONL files before finalizing your answer.\n"
            f"- Cite exact workspace record IDs (`canonical_id` or `native_id`) in `citations`.\n\n"
            f"---\n\n"
            f"{base_prompt}"
        )

    def solve(self, sandbox_dir: Path, task: dict[str, Any], out_dir: Path) -> dict[str, Any]:
        """Fit OCEL 2.0 + World Model, run locked LLM, and run AutoHarness executable verifier with bounded retry."""
        out_dir.mkdir(parents=True, exist_ok=True)
        cutoff_date = str(task.get("as_of") or task.get("cutoff_date") or "")
        ocel_kg = TemporalOCELGraph.build_from_sandbox(sandbox_dir, cutoff_date)
        store = self.fit(sandbox_dir, cutoff_date)
        brief = self.build_world_model_brief(task, store=store, max_chars=self.brief_max_chars)

        (out_dir / "event_clock_brief.txt").write_text(brief + "\n", encoding="utf-8")
        serializable_wm = {k: v for k, v in store.world_model.items() if not k.startswith("_")}
        (out_dir / "world_model.json").write_text(
            json.dumps(serializable_wm, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "ocel_kg_summary.json").write_text(
            json.dumps(ocel_kg.export_summary(), indent=2) + "\n", encoding="utf-8"
        )
        store_to_save = KnowledgeStore(
            version=store.version,
            cutoff_date=store.cutoff_date,
            rules=list(store.rules),
            corrections=list(store.corrections),
            world_model=serializable_wm,
        )
        store_to_save.save(out_dir / "knowledge_store.json")

        base_aug_prompt = self.build_augmented_prompt(task, brief)
        schema_path = resolve_schema_path(task, self.schemas_dir)

        verifier_history: list[dict[str, Any]] = []
        prompt = base_aug_prompt
        result: dict[str, Any] = {}

        max_attempts = 1 if self.dry_run else (1 + max(0, self.max_verifier_retries))
        for attempt in range(1, max_attempts + 1):
            result = run_codex_exec(
                sandbox_dir=sandbox_dir,
                task_id=str(task["task_id"]),
                prompt=prompt,
                schema_path=schema_path,
                out_dir=out_dir,
                model=self.model,
                timeout_s=self.timeout_s,
                dry_run=self.dry_run,
            )
            if self.dry_run:
                break

            ver = verify_prediction(
                result.get("prediction"),
                task,
                sandbox_dir,
                store.world_model,
                ocel_kg=ocel_kg,
            )
            verifier_history.append({"attempt": attempt, **ver.to_dict()})
            if ver.passed or attempt == max_attempts:
                break

            # Bounded AutoHarness repair retry with concrete counterexamples
            prev_json = json.dumps(result.get("prediction"), indent=2)
            prompt = (
                f"{base_aug_prompt}\n\n"
                f"Previous attempt JSON:\n```json\n{prev_json}\n```\n\n"
                f"{ver.repair_prompt}"
            )

        (out_dir / "verifier_log.json").write_text(
            json.dumps(verifier_history, indent=2) + "\n", encoding="utf-8"
        )
        result["verifier_history"] = verifier_history
        return result
