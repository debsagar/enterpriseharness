"""Offline tests for KnowledgeStore, replay.analyze_sandbox, and EnterpriseHarness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from enterpriseharness.harness import EnterpriseHarness
from enterpriseharness.knowledge_store import KnowledgeStore, LearnedRule
from enterpriseharness.replay import analyze_sandbox
from enterpriseharness.runners.base import HarnessAdapter
from enterpriseharness.runners.codex_cli import CodexRunner
from enterpriseharness.sandbox import (
    STANDARD_APP_DIRS,
    STANDARD_APP_ENTITIES,
    safe_entity_filename,
)


def _build_synthetic_sandbox(root: Path, records_by_relpath: dict[str, list[dict[str, Any]]]) -> Path:
    """Materialize a complete 9-app, 43-file uniform synthetic sandbox in ``tmp_path``."""
    for app_dir in STANDARD_APP_DIRS:
        (root / app_dir).mkdir(parents=True, exist_ok=True)
        for ent in STANDARD_APP_ENTITIES[app_dir]:
            rel = f"{app_dir}/{safe_entity_filename(ent)}"
            rows = records_by_relpath.get(rel, [])
            out_file = root / rel
            if rows:
                out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            else:
                out_file.write_text("", encoding="utf-8")
    (root / "README.md").write_text(
        "Task ID: T3-SYNTH\nRole: ALL\nCutoff Date: 2027-02-12\n", encoding="utf-8"
    )
    return root


@pytest.fixture()
def synthetic_9app_sandbox(tmp_path: Path) -> Path:
    """Synthetic 9-app enterprise sandbox with cutoff=2027-02-12 and a future 2027-02-15 leak trap."""
    records: dict[str, list[dict[str, Any]]] = {
        "erp/Item.jsonl": [
            {
                "canonical_id": "Item/BOT400",
                "source": "erp",
                "entity": "Item",
                "native_id": "BOT400",
                "business_date": "2027-01-01",
                "payload": {"item_code": "BOT400", "item_name": "Bottle 400ml", "stock_uom": "Nos"},
            },
            {
                "canonical_id": "Item/SKU-100",
                "source": "erp",
                "entity": "Item",
                "native_id": "SKU-100",
                "business_date": "2027-01-01",
                "payload": {"item_code": "SKU-100", "item_name": "Finished Serum", "stock_uom": "Nos"},
            },
        ],
        "erp/Stock_Ledger_Entry.jsonl": [
            # Released stock receipt on 2027-01-30: +500
            {
                "canonical_id": "Stock Ledger Entry/SLE-0001",
                "source": "erp",
                "entity": "Stock Ledger Entry",
                "native_id": "SLE-0001",
                "business_date": "2027-01-30",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Stores - N",
                    "actual_qty": 500.0,
                    "posting_date": "2027-01-30",
                    "is_cancelled": 0,
                },
            },
            # Quarantine stock receipt: +120 (must stay separate from released)
            {
                "canonical_id": "Stock Ledger Entry/SLE-0002",
                "source": "erp",
                "entity": "Stock Ledger Entry",
                "native_id": "SLE-0002",
                "business_date": "2027-02-05",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Quarantine - N",
                    "actual_qty": 120.0,
                    "posting_date": "2027-02-05",
                    "is_cancelled": 0,
                },
            },
            # 14-day burn inside [2027-01-30, 2027-02-12]: -70 on 02-06, -70 on 02-10 -> 140 over 14d = 10/d
            {
                "canonical_id": "Stock Ledger Entry/SLE-0003",
                "source": "erp",
                "entity": "Stock Ledger Entry",
                "native_id": "SLE-0003",
                "business_date": "2027-02-06",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Stores - N",
                    "actual_qty": -70.0,
                    "posting_date": "2027-02-06",
                    "is_cancelled": 0,
                },
            },
            {
                "canonical_id": "Stock Ledger Entry/SLE-0004",
                "source": "erp",
                "entity": "Stock Ledger Entry",
                "native_id": "SLE-0004",
                "business_date": "2027-02-10",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Stores - N",
                    "actual_qty": -70.0,
                    "posting_date": "2027-02-10",
                    "is_cancelled": 0,
                },
            },
            # Cancelled SLE must be ignored
            {
                "canonical_id": "Stock Ledger Entry/SLE-0005",
                "source": "erp",
                "entity": "Stock Ledger Entry",
                "native_id": "SLE-0005",
                "business_date": "2027-02-11",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Stores - N",
                    "actual_qty": -999.0,
                    "posting_date": "2027-02-11",
                    "is_cancelled": 1,
                },
            },
            # Finished goods stock for SKU-100: 100 released, 30 quarantine
            {
                "canonical_id": "Stock Ledger Entry/SLE-0006",
                "source": "erp",
                "entity": "Stock Ledger Entry",
                "native_id": "SLE-0006",
                "business_date": "2027-02-08",
                "payload": {
                    "item_code": "SKU-100",
                    "warehouse": "Finished Goods - N",
                    "actual_qty": 100.0,
                    "posting_date": "2027-02-08",
                    "is_cancelled": 0,
                },
            },
            {
                "canonical_id": "Stock Ledger Entry/SLE-0007",
                "source": "erp",
                "entity": "Stock Ledger Entry",
                "native_id": "SLE-0007",
                "business_date": "2027-02-09",
                "payload": {
                    "item_code": "SKU-100",
                    "warehouse": "Quarantine - N",
                    "actual_qty": 30.0,
                    "posting_date": "2027-02-09",
                    "is_cancelled": 0,
                },
            },
            # Future record (> 2027-02-12) MUST be excluded
            {
                "canonical_id": "Stock Ledger Entry/SLE-FUTURE",
                "source": "erp",
                "entity": "Stock Ledger Entry",
                "native_id": "SLE-FUTURE",
                "business_date": "2027-02-15",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Stores - N",
                    "actual_qty": 9000.0,
                    "posting_date": "2027-02-15",
                    "is_cancelled": 0,
                },
            },
        ],
        "erp/Purchase_Order.jsonl": [
            # Active submitted PO: 200 qty, 50 received -> 150 remaining
            {
                "canonical_id": "Purchase Order/PUR-ORD-2027-00010",
                "source": "erp",
                "entity": "Purchase Order",
                "native_id": "PUR-ORD-2027-00010",
                "business_date": "2027-02-05",
                "payload": {
                    "name": "PUR-ORD-2027-00010",
                    "docstatus": 1,
                    "status": "To Receive and Bill",
                    "supplier": "GlassCo",
                    "transaction_date": "2027-02-05",
                    "schedule_date": "2027-02-16",
                    "items": [{"item_code": "BOT400", "qty": 200.0, "received_qty": 50.0}],
                },
            },
            # Deferred Draft PO: must be excluded from active competing supply
            {
                "canonical_id": "Purchase Order/PUR-ORD-2027-00011",
                "source": "erp",
                "entity": "Purchase Order",
                "native_id": "PUR-ORD-2027-00011",
                "business_date": "2027-02-02",
                "payload": {
                    "name": "PUR-ORD-2027-00011",
                    "docstatus": 0,
                    "status": "Draft",
                    "supplier": "GlassCo",
                    "transaction_date": "2027-02-02",
                    "schedule_date": "2027-02-18",
                    "items": [{"item_code": "BOT400", "qty": 300.0, "received_qty": 0.0}],
                },
            },
            # Active Draft PO (pending review, not deferred): 80 remaining
            {
                "canonical_id": "Purchase Order/PUR-ORD-2027-00012",
                "source": "erp",
                "entity": "Purchase Order",
                "native_id": "PUR-ORD-2027-00012",
                "business_date": "2027-02-10",
                "payload": {
                    "name": "PUR-ORD-2027-00012",
                    "docstatus": 0,
                    "status": "Draft",
                    "supplier": "GlassCo",
                    "transaction_date": "2027-02-10",
                    "schedule_date": "2027-02-20",
                    "items": [{"item_code": "BOT400", "qty": 80.0, "received_qty": 0.0}],
                },
            },
        ],
        "mail/Mail_Message.jsonl": [
            # Review 1 on PUR-ORD-2027-00012 (2027-02-10)
            {
                "canonical_id": "Mail Message/MAIL-001",
                "source": "mail",
                "entity": "Mail Message",
                "native_id": "MAIL-001",
                "business_date": "2027-02-10",
                "payload": {
                    "subject": "Decision on PUR-ORD-2027-00012: request_info",
                    "body": "Holding PUR-ORD-2027-00012 due to flag duplicate_open_order.",
                },
            },
            # Review 2 on PUR-ORD-2027-00012 (2027-02-12) -> 2-day cadence
            {
                "canonical_id": "Mail Message/MAIL-002",
                "source": "mail",
                "entity": "Mail Message",
                "native_id": "MAIL-002",
                "business_date": "2027-02-12",
                "payload": {
                    "subject": "Decision on PUR-ORD-2027-00012: request_info",
                    "body": "Still holding PUR-ORD-2027-00012 due to flag duplicate_open_order.",
                },
            },
            # Future mail (> 2027-02-12) MUST be excluded
            {
                "canonical_id": "Mail Message/MAIL-FUTURE-SECRET",
                "source": "mail",
                "entity": "Mail Message",
                "native_id": "MAIL-FUTURE-SECRET",
                "business_date": "2027-02-15",
                "payload": {
                    "subject": "Decision on PUR-ORD-2027-00012: approve",
                    "body": "FUTURE_LEAK_SENTINEL approved after cutoff.",
                },
            },
        ],
        "erp/ToDo.jsonl": [
            # Deferral ToDo establishing deferral cap = 3 reviews and marking PUR-ORD-2027-00011 deferred
            {
                "canonical_id": "ToDo/TODO-DEFER-11",
                "source": "erp",
                "entity": "ToDo",
                "native_id": "TODO-DEFER-11",
                "business_date": "2027-02-08",
                "payload": {
                    "reference_name": "PUR-ORD-2027-00011",
                    "description": "PUR-ORD-2027-00011 deferred automatically after 3 reviews without reply.",
                },
            },
            # Next review scheduled 2 days ahead for PUR-ORD-2027-00012
            {
                "canonical_id": "ToDo/TODO-REV-12",
                "source": "erp",
                "entity": "ToDo",
                "native_id": "TODO-REV-12",
                "business_date": "2027-02-12",
                "payload": {
                    "reference_name": "PUR-ORD-2027-00012",
                    "description": "Pending review 2027-02-14 for PUR-ORD-2027-00012.",
                },
            },
        ],
        "erp/Sales_Order.jsonl": [
            # Overdue earlier SO (FIFO rank 1): 60 remaining
            {
                "canonical_id": "Sales Order/SAL-ORD-2027-00001",
                "source": "erp",
                "entity": "Sales Order",
                "native_id": "SAL-ORD-2027-00001",
                "business_date": "2027-02-01",
                "payload": {
                    "name": "SAL-ORD-2027-00001",
                    "docstatus": 1,
                    "status": "To Deliver and Bill",
                    "customer": "Alpha Retail",
                    "transaction_date": "2027-02-01",
                    "delivery_date": "2027-02-10",
                    "items": [{"item_code": "SKU-100", "qty": 60.0, "delivered_qty": 0.0}],
                },
            },
            # Target SO (FIFO rank 2): 80 remaining, due 2027-02-19
            {
                "canonical_id": "Sales Order/SAL-ORD-2027-00002",
                "source": "erp",
                "entity": "Sales Order",
                "native_id": "SAL-ORD-2027-00002",
                "business_date": "2027-02-05",
                "payload": {
                    "name": "SAL-ORD-2027-00002",
                    "docstatus": 1,
                    "status": "To Deliver and Bill",
                    "customer": "Beta Retail",
                    "transaction_date": "2027-02-05",
                    "delivery_date": "2027-02-19",
                    "items": [{"item_code": "SKU-100", "qty": 80.0, "delivered_qty": 0.0}],
                },
            },
        ],
        "erp/Work_Order.jsonl": [
            {
                "canonical_id": "Work Order/MFG-WO-2027-00001",
                "source": "erp",
                "entity": "Work Order",
                "native_id": "MFG-WO-2027-00001",
                "business_date": "2027-02-11",
                "payload": {
                    "name": "MFG-WO-2027-00001",
                    "docstatus": 1,
                    "status": "In Process",
                    "production_item": "SKU-100",
                    "qty": 50.0,
                    "produced_qty": 10.0,
                    "planned_start_date": "2027-02-11",
                },
            }
        ],
        "qms/Quality_Inspection.jsonl": [
            {
                "canonical_id": "Quality Inspection/QI-0001",
                "source": "qms",
                "entity": "Quality Inspection",
                "native_id": "QI-0001",
                "business_date": "2027-02-09",
                "payload": {
                    "name": "QI-0001",
                    "item_code": "SKU-100",
                    "status": "Rejected",
                    "report_date": "2027-02-09",
                },
            }
        ],
        "qms/Non_Conformance.jsonl": [
            {
                "canonical_id": "Non Conformance/QA-NC-00001",
                "source": "qms",
                "entity": "Non Conformance",
                "native_id": "QA-NC-00001",
                "business_date": "2027-02-09",
                "payload": {
                    "custom_failed_inspection": "QI-0001",
                },
            }
        ],
    }
    return _build_synthetic_sandbox(tmp_path / "synth_sandbox", records)


# ---------------------------------------------------------------------------
# 1. KnowledgeStore Tests
# ---------------------------------------------------------------------------


def test_knowledge_store_save_load_corrections_and_brief(tmp_path: Path) -> None:
    store = KnowledgeStore(cutoff_date="2027-02-12")
    assert store.version == 1

    r1 = store.add_rule(
        LearnedRule(
            rule_id="cadence",
            scope="decision_norms",
            rule_text="Observed review cadence is 2 days.",
            confidence=0.95,
            evidence_ids=["ToDo/TODO-REV-12"],
        )
    )
    assert r1.version == 1

    # Updating the same rule_id bumps rule version
    r2 = store.add_rule(
        LearnedRule(
            rule_id="cadence",
            scope="decision_norms",
            rule_text="Observed review cadence is 2 days (confirmed).",
            confidence=0.98,
            evidence_ids=["ToDo/TODO-REV-12"],
        )
    )
    assert r2.version == 2
    assert len(store.rules) == 1

    # Ingesting corrections bumps store version and entry version (v1 -> v2)
    c1 = store.ingest_correction(
        correction_id="corr_draft_po",
        scope="supply_state",
        rule_text="Exclude deferred Draft POs from competing supply.",
        source_evidence=["ToDo/TODO-DEFER-11"],
    )
    assert c1.version == 1
    assert store.version == 2

    c2 = store.ingest_correction(
        correction_id="corr_draft_po",
        scope="supply_state",
        rule_text="Exclude both deferred and rejected Draft POs from competing supply.",
        source_evidence=["ToDo/TODO-DEFER-11", "Mail Message/MAIL-001"],
    )
    assert c2.version == 2
    assert store.version == 3
    assert len(store.latest_corrections()) == 1
    assert store.latest_corrections()[0].version == 2

    # Save & load round-trip
    out_path = tmp_path / "ks" / "store.json"
    store.save(out_path)
    loaded = KnowledgeStore.load(out_path)
    assert loaded.version == 3
    assert loaded.cutoff_date == "2027-02-12"
    assert len(loaded.rules) == 1
    assert loaded.rules[0].version == 2
    assert len(loaded.latest_corrections()) == 1
    assert "deferred and rejected Draft POs" in loaded.latest_corrections()[0].rule_text

    # Render brief respects precedence and max_chars budget
    brief = loaded.render_brief(max_chars=2000)
    assert "[Expert Corrections (Highest Precedence)]" in brief
    assert "[Induced Operational Rules (Observable Records <= Cutoff)]" in brief
    assert "corr_draft_po v2" in brief
    assert "ToDo/TODO-DEFER-11" in brief

    short_brief = loaded.render_brief(max_chars=120)
    assert len(short_brief) <= 120
    assert short_brief.endswith("... [brief truncated to budget]")


# ---------------------------------------------------------------------------
# 2. replay.analyze_sandbox() Tests
# ---------------------------------------------------------------------------


def test_replay_analyze_sandbox_all_event_clock_mechanics(synthetic_9app_sandbox: Path) -> None:
    wm = analyze_sandbox(synthetic_9app_sandbox, "2027-02-12")

    # A. Decision norms: review cadence & deferral cap
    norms = wm["decision_norms"]
    assert norms["review_cadence_days"] == 2
    assert norms["deferral_cap"] == 3
    assert "PUR-ORD-2027-00011" in norms["deferred_po_ids"]
    assert "duplicate_open_order" in norms["action_frequencies_by_flag"]
    assert (
        norms["action_frequencies_by_flag"]["duplicate_open_order"]["actions"]["request_info"]["count"] == 2
    )

    # Future mail on 2027-02-15 must NOT have marked PUR-ORD-2027-00012 approved
    pending_ids = {p["po_id"] for p in norms["pending_review_pos"]}
    assert "PUR-ORD-2027-00012" in pending_ids

    # B. Supply snapshot: quarantine vs released, deferred Draft PO exclusion, 14d burn & 2d projection
    bot = wm["supply_snapshot"]["items"]["BOT400"]
    # Released = 500 - 70 - 70 = 360 (cancelled -999 and future +9000 excluded)
    assert bot["released_stock"] == pytest.approx(360.0)
    # Quarantine = 120 (separate from released)
    assert bot["quarantine_stock"] == pytest.approx(120.0)
    # Active competing POs = submitted 150 (00010) + active draft 80 (00012) = 230; deferred 300 (00011) excluded
    assert bot["submitted_open_po_qty"] == pytest.approx(150.0)
    assert bot["active_draft_po_qty"] == pytest.approx(80.0)
    assert bot["active_competing_po_qty"] == pytest.approx(230.0)
    assert [p["po_id"] for p in bot["excluded_draft_pos"]] == ["PUR-ORD-2027-00011"]
    # 14-day burn = 140 over 14 days = 10.0/d -> 2-day projection = 360 - 20 = 340.0
    assert bot["recent_14d_burn_qty"] == pytest.approx(140.0)
    assert bot["burn_window_days"] == 14
    assert bot["daily_burn_rate"] == pytest.approx(10.0)
    assert bot["projected_2d_released_stock"] == pytest.approx(340.0)
    assert bot["projected_next_review_released_stock"] == pytest.approx(340.0)

    # C. Fulfilment pressure: FIFO competing demand, FG surplus/shortfall, open WOs, QMS holds
    fulfil = wm["fulfilment_pressure"]
    assert fulfil["total_open_sales_orders"] == 2
    assert fulfil["overdue_sales_orders"] == 1
    by_so = {so["sales_order_id"]: so for so in fulfil["open_sales_orders"]}

    so1 = by_so["SAL-ORD-2027-00001"]
    assert so1["fifo_rank"] == 1
    assert so1["competing_ahead_qty"] == pytest.approx(0.0)
    assert so1["net_fg_surplus_shortfall"] == pytest.approx(40.0)  # 100 - 0 - 60

    so2 = by_so["SAL-ORD-2027-00002"]
    assert so2["fifo_rank"] == 2
    assert so2["competing_ahead_qty"] == pytest.approx(60.0)
    assert so2["competing_overdue_ahead_qty"] == pytest.approx(60.0)
    assert so2["released_fg_stock"] == pytest.approx(100.0)
    assert so2["quarantine_fg_stock"] == pytest.approx(30.0)
    assert so2["net_fg_surplus_shortfall"] == pytest.approx(-40.0)  # 100 - 60 - 80
    assert so2["open_work_orders_count"] == 1
    assert so2["open_work_orders_remaining_qty"] == pytest.approx(40.0)
    assert so2["recent_14d_nc_count"] == 1
    assert so2["recent_14d_rejected_qi_count"] == 1


# ---------------------------------------------------------------------------
# 3. EnterpriseHarness.fit() + build_augmented_prompt() + Adapter Protocol
# ---------------------------------------------------------------------------


def test_harness_adapter_protocol_conformance() -> None:
    assert isinstance(EnterpriseHarness(), HarnessAdapter)
    assert isinstance(CodexRunner(), HarnessAdapter)


def test_enterprise_harness_fit_and_augmented_prompt_no_future_leak(
    synthetic_9app_sandbox: Path,
) -> None:
    harness = EnterpriseHarness(brief_max_chars=3000)
    harness.ingest_correction(
        correction_id="corr_quarantine",
        scope="supply_state",
        rule_text="Never include Quarantine warehouse stock in released supply.",
        source_evidence=["Stock Ledger Entry/SLE-0002"],
    )

    store = harness.fit(synthetic_9app_sandbox, "2027-02-12")
    assert store.cutoff_date == "2027-02-12"
    assert len(store.latest_corrections()) == 1
    assert any(r.rule_id == "decision_cadence_and_deferral_cap" for r in store.rules)
    assert any(r.rule_id == "draft_po_exclusion_accounting" for r in store.rules)

    task = {
        "task_id": "T3-SYNTH",
        "role": "SC_MGR",
        "as_of": "2027-02-12",
        "prompt": (
            "As of end of day 2027-02-12, supplier order PUR-ORD-2027-00012 for material BOT400 "
            "is pending review. Determine effective supply and next review outcome."
        ),
    }
    brief = harness.build_world_model_brief(task, store=store)
    assert len(brief) <= 3000
    assert "as_of=2027-02-12" in brief
    assert "PUR-ORD-2027-00012" in brief
    assert "PUR-ORD-2027-00011" in brief  # listed under excluded deferred drafts
    assert "BOT400" in brief
    assert "corr_quarantine v1" in brief
    # Zero future-date leakage
    assert "2027-02-15" not in brief
    assert "FUTURE_LEAK_SENTINEL" not in brief
    assert "SLE-FUTURE" not in brief
    assert "9000" not in brief

    augmented = harness.build_augmented_prompt(task, brief)
    assert brief in augmented
    assert "Verification Discipline:" in augmented
    assert task["prompt"] in augmented
    assert "2027-02-15" not in augmented
    assert "FUTURE_LEAK_SENTINEL" not in augmented
