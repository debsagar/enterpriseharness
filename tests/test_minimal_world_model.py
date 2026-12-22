"""Offline unit tests for the domain-agnostic MinimalWorldModel."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from enterpriseharness.world_model import MinimalWorldModel


def test_minimal_world_model_jsonl_ledger_cutoff_and_cards(tmp_path: Path) -> None:
    erp = tmp_path / "erp"
    erp.mkdir()
    # 0-byte role-hidden table -> treated as unknown
    (erp / "Hidden_Table.jsonl").write_text("", encoding="utf-8")

    # Signed ledger with released + quarantine buckets, plus one future row (> cutoff)
    sles = [
        {
            "native_id": "SLE-1",
            "canonical_id": "Stock Ledger Entry/SLE-1",
            "business_date": "2027-02-10",
            "payload": {"item_code": "BOT400", "warehouse": "Raw Materials - NCC", "actual_qty": 300.0},
        },
        {
            "native_id": "SLE-2",
            "canonical_id": "Stock Ledger Entry/SLE-2",
            "business_date": "2027-02-11",
            "payload": {"item_code": "BOT400", "warehouse": "Raw Materials - NCC", "actual_qty": -36.0},
        },
        {
            "native_id": "SLE-3",
            "canonical_id": "Stock Ledger Entry/SLE-3",
            "business_date": "2027-02-11",
            "payload": {"item_code": "BOT400", "warehouse": "Quarantine - NCC", "actual_qty": 0.0},
        },
        {
            "native_id": "SLE-FUTURE",
            "canonical_id": "Stock Ledger Entry/SLE-FUTURE",
            "business_date": "2027-02-15",
            "payload": {"item_code": "BOT400", "warehouse": "Raw Materials - NCC", "actual_qty": 999.0},
        },
    ]
    (erp / "Stock_Ledger_Entry.jsonl").write_text(
        "\n".join(json.dumps(r) for r in sles) + "\n", encoding="utf-8"
    )

    # Nested child array normalization
    pos = [
        {
            "native_id": "PUR-ORD-2027-00053",
            "canonical_id": "Purchase Order/PUR-ORD-2027-00053",
            "business_date": "2027-02-09",
            "payload": {
                "status": "Draft",
                "docstatus": 0,
                "items": [{"item_code": "BOT400", "qty": 324.0, "received_qty": 0.0}],
            },
        }
    ]
    (erp / "Purchase_Order.jsonl").write_text("\n".join(json.dumps(r) for r in pos) + "\n", encoding="utf-8")

    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    assert "erp/Hidden_Table.jsonl" in wm.hidden_or_empty_tables
    assert wm.dropped_future == 1
    assert wm.verify_citations(["Stock Ledger Entry/SLE-1", "Purchase Order/PUR-ORD-2027-00053"])["ok"]
    assert not wm.verify_citations(["Stock Ledger Entry/SLE-FUTURE"])["ok"]

    # Trailing punctuation should not break entity detection ("BOT400.")
    assert "BOT400" in wm.find_mentioned_entities("Check supply for BOT400.")

    ledgers = wm.generic_ledger_balances("BOT400")
    assert len(ledgers) == 1
    assert ledgers[0]["total"] == 264.0
    assert ledgers[0]["grouped"]["warehouse"]["Raw Materials - NCC"] == 264.0

    # Versioned expert rule cards
    c1 = wm.add_expert_rule("supply_rule", "procurement", "v1 text", valid_from="2027-01-01")
    c2 = wm.add_expert_rule("supply_rule", "procurement", "v2 text", valid_from="2027-02-01")
    assert c1.version == 1 and c2.version == 2
    brief = wm.build_brief("Review BOT400.")
    assert "v2 text" in brief
    assert "264.0" in brief
    assert "324.0" in brief


def test_minimal_world_model_sqlite_joins_custom_tables_and_transitions(tmp_path: Path) -> None:
    db = tmp_path / "sample.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE Opportunity (Id TEXT, Name TEXT, StageName TEXT)")
    conn.execute(
        "CREATE TABLE VoiceCallTranscript__c (Id TEXT, OpportunityId__c TEXT, Body TEXT, CreatedDate TEXT)"
    )
    conn.execute("CREATE TABLE events (case_id TEXT, event_index INTEGER, activity TEXT, event_time TEXT)")
    conn.executemany(
        "INSERT INTO Opportunity VALUES (?, ?, ?)",
        [
            ("006000000000001AAA", "Deal A", "Prospecting"),
            ("006000000000002AAA", "Deal B", "Closed Won"),
        ],
    )
    conn.executemany(
        "INSERT INTO VoiceCallTranscript__c VALUES (?, ?, ?, ?)",
        [
            ("a00000000000001AAA", "006000000000001AAA", "Discussed pricing", "2026-05-01"),
            ("a00000000000002AAA", "006000000000002AAA", "Signed contract", "2026-05-02"),
        ],
    )
    ev_rows = []
    for i in range(6):
        cid = f"CASE-00{i}"
        ev_rows.extend(
            [
                (cid, 0, "Create PO", "2026-01-01"),
                (cid, 1, "Record GR", "2026-01-02"),
                (cid, 2, "Clear Invoice", "2026-01-03"),
            ]
        )
    conn.executemany("INSERT INTO events VALUES (?, ?, ?, ?)", ev_rows)
    conn.commit()
    conn.close()

    wm = MinimalWorldModel.from_sqlite(db)
    # Custom Salesforce __c table must NOT be treated as a child array table
    assert "VoiceCallTranscript__c" not in wm.child_tables
    # Auto-discovered value-overlap join between Opportunity.Id and VoiceCallTranscript__c.OpportunityId__c
    join_pairs = {(j.left_table, j.left_col, j.right_table, j.right_col) for j in wm.joins}
    assert ("Opportunity", "Id", "VoiceCallTranscript__c", "OpportunityId__c") in join_pairs

    tl = wm.object_timeline("006000000000001AAA")
    assert any(ev["table"] == "VoiceCallTranscript__c" for ev in tl)

    trans = wm.induce_transitions()
    assert "events.activity" in trans
    assert trans["events.activity"]["Create PO"][0][0] == "Record GR"
    assert trans["events.activity"]["Create PO"][0][2] == 1.0
