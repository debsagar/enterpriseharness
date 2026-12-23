"""Property-based, metamorphic, differential, and real-sandbox tests for EnterpriseHarness v0.3.

Designed to prevent brittle mock-only coverage and catch real semantic regressions:
  1. Differential parity (v0.3 vs v0.2/Bare): strict superset of tools, Turn-0 brief, base prompt, turns.
  2. Metamorphic invariants:
     - Newest-record survival under 12 KB truncation (catches oldest-first truncation bugs).
     - Post-cutoff injection invariance (adding future rows cannot alter any tool output).
     - Rule completeness (no mid-sentence slicing in _index).
  3. Adversarial / fault-injection: malformed workspace args, malformed submit_answer JSON,
     plain-JSON fallback through _gate, entity-scoped denial memory.
  4. Real Norvale sandbox check (skipped gracefully if external sandbox dir is absent):
     verifies T3-0020's newest open PO survives inside the 12 KB truncated wm_ledger string.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from enterpriseharness.runners.codex_cli import build_base_prompt
from enterpriseharness.runners.v03_runner import _index, _truncate_json, run_v03_task
from enterpriseharness.wm_artifact import ActionSpec, build_artifact
from enterpriseharness.wm_tools import WorldModelToolkit
from enterpriseharness.world_model import MinimalWorldModel

REAL_T3_0020 = Path("/data/enterprise/enterpriseharness/benchmarks/type3_prospective/sandboxes/T3-0020")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Metamorphic: newest-record dominance under 12 KB tool truncation
# ---------------------------------------------------------------------------


def test_metamorphic_newest_orders_survive_12kb_ledger_truncation(tmp_path: Path) -> None:
    """Adding 80 old POs must NEVER push the newest open PO past the 12 KB tool cap."""
    pos = []
    for i in range(1, 81):
        day = f"2027-01-{(i % 28) + 1:02d}"
        po_id = f"PUR-ORD-2027-{i:05d}"
        pos.append(
            {
                "native_id": po_id,
                "canonical_id": f"Purchase Order/{po_id}",
                "business_date": day,
                "payload": {
                    "name": po_id,
                    "status": "Draft",
                    "transaction_date": day,
                    "supplier": f"Supplier-{i} " + ("x" * 120),
                    "items": [
                        {
                            "item_code": "OIL",
                            "qty": 100,
                            "received_qty": 0,
                            "schedule_date": "2027-03-01",
                        }
                    ],
                },
            }
        )
    # Newest critical open order right before cutoff
    newest_id = "PUR-ORD-2027-99999"
    pos.append(
        {
            "native_id": newest_id,
            "canonical_id": f"Purchase Order/{newest_id}",
            "business_date": "2027-02-20",
            "payload": {
                "name": newest_id,
                "status": "To Receive and Bill",
                "transaction_date": "2027-02-20",
                "supplier": "CriticalVendor",
                "items": [
                    {
                        "item_code": "OIL",
                        "qty": 324,
                        "received_qty": 0,
                        "schedule_date": "2027-02-25",
                    }
                ],
            },
        }
    )
    _write_jsonl(tmp_path / "Purchase_Order.jsonl", pos)
    # Also create 60 dated emails mentioning OIL so wm_timeline truncation is exercised too
    mails = [
        {
            "native_id": f"EM-{i:04d}",
            "canonical_id": f"Mail Message/EM-{i:04d}",
            "business_date": f"2027-01-{(i % 28) + 1:02d}",
            "payload": {"subject": f"Old OIL note {i}", "body": ("OIL " + "y" * 250)},
        }
        for i in range(1, 61)
    ]
    mails.append(
        {
            "native_id": "EM-NEWEST",
            "canonical_id": "Mail Message/EM-NEWEST",
            "business_date": "2027-02-20",
            "payload": {
                "subject": f"Critical OIL update for {newest_id}",
                "body": f"OIL {newest_id} approved",
            },
        }
    )
    _write_jsonl(tmp_path / "Mail_Message.jsonl", mails)

    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-21")
    tk = WorldModelToolkit(wm, role="SC_MGR", artifact=build_artifact(wm, role="SC_MGR"))

    ledger_out = tk.wm_ledger("OIL")
    truncated = _truncate_json(ledger_out, 12000)
    assert newest_id in truncated, "Newest open PO was truncated out of 12 KB wm_ledger output!"
    assert ledger_out["linked_rows"][0]["parent_id"] == newest_id

    tl_out = tk.wm_timeline("OIL", limit=30)
    tl_dates = [ev["date"] for ev in tl_out["events"]]
    assert tl_dates == sorted(tl_dates, reverse=True)
    assert newest_id in _truncate_json(tl_out, 12000)


# ---------------------------------------------------------------------------
# 2. Metamorphic: future-record injection invariance
# ---------------------------------------------------------------------------


def test_metamorphic_future_records_do_not_change_any_output(tmp_path: Path) -> None:
    """Injecting post-cutoff rows into a workspace must leave tool outputs & brief unchanged."""
    clean_dir = tmp_path / "a" / "ws"
    dirty_dir = tmp_path / "b" / "ws"
    clean_dir.mkdir(parents=True)
    base_rows = [
        {
            "native_id": "LED-1",
            "canonical_id": "Ledger/LED-1",
            "business_date": "2027-02-01",
            "payload": {"item_code": "BOT400", "warehouse": "MAIN", "actual_qty": 50},
        },
        {
            "native_id": "EM-1",
            "canonical_id": "Mail Message/EM-1",
            "business_date": "2027-02-05",
            "payload": {"subject": "BOT400 status", "body": "Approved 50 units for BOT400."},
        },
    ]
    _write_jsonl(clean_dir / "Ledger.jsonl", [base_rows[0]])
    _write_jsonl(clean_dir / "Mail_Message.jsonl", [base_rows[1]])
    shutil.copytree(clean_dir, dirty_dir)

    # Inject post-cutoff rows into dirty_dir
    with (dirty_dir / "Ledger.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "native_id": "LED-FUTURE",
                    "canonical_id": "Ledger/LED-FUTURE",
                    "business_date": "2027-02-15",
                    "payload": {"item_code": "BOT400", "warehouse": "MAIN", "actual_qty": 9999},
                }
            )
            + "\n"
        )
    with (dirty_dir / "Mail_Message.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "native_id": "EM-FUTURE",
                    "canonical_id": "Mail Message/EM-FUTURE",
                    "business_date": "2027-02-20",
                    "payload": {"subject": "SECRET FUTURE", "body": "BOT400 cancelled tomorrow."},
                }
            )
            + "\n"
        )

    wm_clean = MinimalWorldModel.from_jsonl_dir(clean_dir, cutoff_date="2027-02-10")
    wm_dirty = MinimalWorldModel.from_jsonl_dir(dirty_dir, cutoff_date="2027-02-10")
    tk_clean = WorldModelToolkit(wm_clean, role="SC_MGR", artifact=build_artifact(wm_clean, "SC_MGR"))
    tk_dirty = WorldModelToolkit(wm_dirty, role="SC_MGR", artifact=build_artifact(wm_dirty, "SC_MGR"))

    assert tk_clean.wm_ledger("BOT400") == tk_dirty.wm_ledger("BOT400")
    assert tk_clean.wm_timeline("BOT400") == tk_dirty.wm_timeline("BOT400")
    import re

    b_clean = re.sub(
        r"dropped_future=\d+",
        "dropped_future=X",
        wm_clean.build_brief("What is BOT400 stock?", max_chars=3800),
    )
    b_dirty = re.sub(
        r"dropped_future=\d+",
        "dropped_future=X",
        wm_dirty.build_brief("What is BOT400 stock?", max_chars=3800),
    )
    assert b_clean == b_dirty
    assert wm_dirty.dropped_future == 2


# ---------------------------------------------------------------------------
# 3. Differential Parity: v0.3 strictly dominates v0.2/Bare on prompt & tools
# ---------------------------------------------------------------------------


def test_differential_v03_parity_with_v02_brief_tools_and_rules(tmp_path: Path) -> None:
    """v0.3 must deliver Turn-0 brief, all intact rules, workspace tools, and no unavailable tools."""
    _write_jsonl(
        tmp_path / "Ledger.jsonl",
        [
            {
                "native_id": "LED-1",
                "canonical_id": "Ledger/LED-1",
                "business_date": "2027-02-01",
                "payload": {"item_code": "BOT400", "warehouse": "MAIN", "actual_qty": 120},
            }
        ],
    )
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-10")
    rules = [
        {
            "rule_id": f"rule_{i}",
            "text": f"When condition_{i} holds for item replenishment, follow action_{i} and verify open POs.",
            "support_count": 20 - i,
            "learned_at": "2027-02-09",
            "valid_from": "2027-02-01",
            "retired": False,
        }
        for i in range(10)
    ]
    art = replace(build_artifact(wm, role="SC_MGR", version=3), rules=rules)

    # All 10 rules (~1000 chars total) must appear intact (no mid-sentence 900-byte cut)
    idx_text = _index(WorldModelToolkit(wm, role="SC_MGR", artifact=art))
    assert "advisory only" in idx_text.lower()
    for i in range(10):
        assert f"rule_{i}" in idx_text
        assert f"action_{i} and verify open POs." in idx_text

    captured_payload: dict[str, Any] = {}

    def fake_chat(payload: dict[str, Any], key: str, timeout: int) -> dict[str, Any]:
        captured_payload.update(payload)
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"answer": "120", "citations": ["Ledger/LED-1"]}),
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.001},
        }

    task = {
        "task_id": "T3-TEST",
        "role": "SC_MGR",
        "cutoff_date": "2027-02-10",
        "prompt": "What is BOT400 stock?",
    }
    res = run_v03_task(
        build_base_prompt(task),
        wm,
        art,
        role="SC_MGR",
        model="mock",
        brief_query=task["prompt"],
        workspace_dir=tmp_path,
        chat_fn=fake_chat,
    )
    # Plain-JSON submission passed through _gate cleanly
    assert res["status"] == "submitted"
    assert res["answer"]["answer"] == "120"

    # Differential checks against v0.2/Bare
    tool_names = {t["function"]["name"] for t in captured_payload["tools"]}
    for required_tool in (
        "list_files",
        "read_file",
        "run_python",
        "wm_ledger",
        "wm_timeline",
        "wm_read_record",
    ):
        assert required_tool in tool_names
    assert "wm_fork_simulate" not in tool_names  # hidden when fork_runner is None
    assert "wm_check_action" not in tool_names  # hidden when artifact has 0 actions/invariants
    assert "max_tokens" not in captured_payload  # no artificial completion cap
    assert "temperature" not in captured_payload  # provider default

    sys_msg = captured_payload["messages"][0]["content"]
    user_msg = captured_payload["messages"][1]["content"]
    assert "run_python" in sys_msg and "16 turns" in sys_msg
    assert "BOT400" in user_msg and "T3-TEST" in user_msg  # both brief AND base prompt present


# ---------------------------------------------------------------------------
# 4. Adversarial / Fault-Injection: bad args must never crash the runner
# ---------------------------------------------------------------------------


def test_adversarial_bad_workspace_args_and_malformed_submit_do_not_crash(tmp_path: Path) -> None:
    """Bad read_file args (start_line='abc') and malformed submit JSON must return errors, not raise."""
    _write_jsonl(
        tmp_path / "Ledger.jsonl",
        [
            {
                "native_id": "LED-1",
                "canonical_id": "Ledger/LED-1",
                "business_date": "2027-02-01",
                "payload": {"item_code": "BOT400", "warehouse": "MAIN", "actual_qty": 10},
            }
        ],
    )
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-10")
    art = build_artifact(wm, role="SC_MGR")

    turns = iter(
        [
            # Turn 0: bad start_line type on read_file
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps(
                                            {"path": "Ledger.jsonl", "start_line": "abc"}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "cost": 0.0},
            },
            # Turn 1: malformed JSON on submit_answer
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c2",
                                    "type": "function",
                                    "function": {"name": "submit_answer", "arguments": "{bad json"},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "cost": 0.0},
            },
            # Turn 2: valid recovery
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c3",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_answer",
                                        "arguments": json.dumps(
                                            {"answer": "10", "citations": ["Ledger/LED-1"]}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 5, "cost": 0.0},
            },
        ]
    )
    res = run_v03_task(
        "Check BOT400",
        wm,
        art,
        role="SC_MGR",
        model="mock",
        workspace_dir=tmp_path,
        max_submit_retries=2,
        chat_fn=lambda payload, key, timeout: next(turns),
    )
    assert res["status"] == "submitted"
    assert res["gate_checks"][0]["error"] == "invalid_json_arguments"


def test_denial_memory_is_scoped_to_action_and_entity(tmp_path: Path) -> None:
    """Denying 'approve' on ENTITY-A must NOT block a permitted action or different entity."""
    _write_jsonl(
        tmp_path / "Ledger.jsonl",
        [
            {
                "native_id": "LED-1",
                "canonical_id": "Ledger/LED-1",
                "business_date": "2027-02-01",
                "payload": {"item_code": "ENTITY-A", "warehouse": "MAIN", "actual_qty": 10},
            }
        ],
    )
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-10")
    art = build_artifact(
        wm,
        role="INTERN",
        actions=[
            ActionSpec(
                name="approve",
                target_type="item",
                authorized_roles=["MANAGER"],
                evidence_ids=["Ledger/LED-1"],
                learned_at="2027-02-01",
            ),
            ActionSpec(
                name="review",
                target_type="item",
                authorized_roles=["INTERN"],
                evidence_ids=["Ledger/LED-1"],
                learned_at="2027-02-01",
            ),
        ],
    )
    turns = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "s1",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_answer",
                                        "arguments": json.dumps(
                                            {
                                                "answer": "approve",
                                                "action": "approve",
                                                "entity_id": "ENTITY-A",
                                                "citations": ["Ledger/LED-1"],
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "s2",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_answer",
                                        "arguments": json.dumps(
                                            {
                                                "answer": "review",
                                                "action": "review",
                                                "entity_id": "ENTITY-A",
                                                "citations": ["Ledger/LED-1"],
                                            }
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ]
    )
    res = run_v03_task(
        "Decide",
        wm,
        art,
        role="INTERN",
        model="mock",
        max_submit_retries=2,
        chat_fn=lambda payload, key, timeout: next(turns),
    )
    assert res["status"] == "submitted"
    assert res["gate_checks"][0]["error"] == "action_denied"
    assert res["answer"]["action"] == "review"


# ---------------------------------------------------------------------------
# 5. Real Norvale Sandbox Regression (T3-0020 newest open PO survival)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_T3_0020.is_dir(), reason="External Norvale T3-0020 sandbox not present")
def test_real_norvale_t3_0020_newest_po_survives_truncation() -> None:
    """On real T3-0020 (cutoff 2027-02-23), PUR-ORD-2027-00071 MUST survive 12 KB wm_ledger output,
    and MUST be hidden one day earlier (2027-02-22)."""
    wm_at = MinimalWorldModel.from_jsonl_dir(REAL_T3_0020, cutoff_date="2027-02-23")
    tk_at = WorldModelToolkit(wm_at, role="SC_MGR", artifact=build_artifact(wm_at, role="SC_MGR"))
    truncated = _truncate_json(tk_at.wm_ledger("OIL"), 12000)
    assert "PUR-ORD-2027-00071" in truncated

    wm_prev = MinimalWorldModel.from_jsonl_dir(REAL_T3_0020, cutoff_date="2027-02-22")
    tk_prev = WorldModelToolkit(wm_prev, role="SC_MGR", artifact=build_artifact(wm_prev, role="SC_MGR"))
    assert "PUR-ORD-2027-00071" not in _truncate_json(tk_prev.wm_ledger("OIL"), 12000)


def test_scheduled_date_does_not_hide_observed_record(tmp_path):
    rows = [
        dict(
            native_id=name,
            canonical_id=f"Tasks/{name}",
            business_date="2027-02-10",
            payload=dict(creation="2027-02-10", date="2027-02-11", modified=modified),
        )
        for name, modified in [("visible", "2027-02-10"), ("edited", "2027-02-11")]
    ]
    _write_jsonl(tmp_path / "Tasks.jsonl", rows)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-10")
    assert wm.verify_citations(["Tasks/visible"])["ok"]
    assert not wm.verify_citations(["Tasks/edited"])["ok"]


@pytest.mark.skipif(not REAL_T3_0020.is_dir(), reason="External Norvale sandboxes not present")
def test_real_live_order_in_brief():
    root = REAL_T3_0020.parent
    wm = MinimalWorldModel.from_jsonl_dir(root / "T3-0004", cutoff_date="2027-03-04")
    rows = wm.linked_order_or_line_rows("OIL", limit=8)
    assert "PUR-ORD-2027-00071" in {r["parent_id"] for r in rows}


@pytest.mark.skipif(not REAL_T3_0020.is_dir(), reason="External Norvale sandboxes not present")
def test_cutoff_day_assignments_remain_citable_across_workspaces():
    checked = 0
    for workspace in sorted(REAL_T3_0020.parent.glob("T3-*")):
        lines = (workspace / "README.md").read_text().splitlines()
        cutoff = next(line.split(": ")[1] for line in lines if line.startswith("Cutoff Date: "))
        records = map(json.loads, (workspace / "erp/ToDo.jsonl").read_text().splitlines())
        ids = [
            r["canonical_id"]
            for r in records
            if r["business_date"] == cutoff
            and r["payload"].get("date", "") > cutoff
            and r["payload"]["modified"][:10] <= cutoff
        ]
        if ids:
            wm = MinimalWorldModel.from_jsonl_dir(workspace, cutoff_date=cutoff)
            for record_id in ids:
                assert wm.verify_citations([record_id])["ok"], (workspace.name, record_id)
            checked += len(ids)
    assert checked > 0
