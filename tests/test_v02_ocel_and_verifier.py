"""Offline tests for v0.2 OCEL 2.0 Temporal KG, AutoHarness Verifier, and audited bug fixes."""

from __future__ import annotations

import json
from pathlib import Path

from enterpriseharness.harness import EnterpriseHarness
from enterpriseharness.knowledge_store import KnowledgeStore
from enterpriseharness.ocel_kg import TemporalOCELGraph
from enterpriseharness.replay import analyze_sandbox
from enterpriseharness.verifier import verify_prediction


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_ocel_kg_quarantines_undated_drops_future_and_marks_hidden(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "erp" / "Purchase_Order.jsonl",
        [
            {
                "canonical_id": "Purchase Order/PO-1",
                "native_id": "PO-1",
                "business_date": "2027-02-10",
                "payload": {
                    "name": "PO-1",
                    "docstatus": 0,
                    "status": "Draft",
                    "items": [{"item_code": "BOT400", "qty": 100}],
                },
            },
            # Undated -> must be quarantined (fail closed)
            {
                "canonical_id": "Purchase Order/PO-UNDATED",
                "native_id": "PO-UNDATED",
                "payload": {"name": "PO-UNDATED", "docstatus": 0, "status": "Draft"},
            },
            # Future -> must be dropped
            {
                "canonical_id": "Purchase Order/PO-FUTURE",
                "native_id": "PO-FUTURE",
                "business_date": "2027-02-20",
                "payload": {"name": "PO-FUTURE", "docstatus": 1, "status": "To Receive"},
            },
        ],
    )
    # 0-byte role-hidden table
    qms_p = tmp_path / "qms" / "Non_Conformance.jsonl"
    qms_p.parent.mkdir(parents=True, exist_ok=True)
    qms_p.write_text("", encoding="utf-8")

    kg = TemporalOCELGraph.build_from_sandbox(tmp_path, "2027-02-15")
    assert kg.quarantined_undated_count == 1
    assert kg.dropped_future_count == 1
    assert "PO-1" in kg.objects
    assert "PO-UNDATED" not in kg.objects
    assert "PO-FUTURE" not in kg.objects
    assert kg.is_table_visible("erp/Purchase_Order.jsonl") is True
    assert kg.is_table_visible("qms/Non_Conformance.jsonl") is False
    assert any(n["object_id"] == "BOT400" for n in kg.query_neighbors("PO-1"))
    assert len(kg.query_object_timeline("PO-1")) == 1


def test_autoharness_verifier_catches_invariants_and_passes_clean(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "erp" / "Purchase_Order.jsonl",
        [
            {
                "canonical_id": "Purchase Order/PUR-ORD-2027-00050",
                "native_id": "PUR-ORD-2027-00050",
                "business_date": "2027-02-10",
                "payload": {"name": "PUR-ORD-2027-00050", "docstatus": 0, "status": "Draft"},
            }
        ],
    )
    kg = TemporalOCELGraph.build_from_sandbox(tmp_path, "2027-02-15")

    # 1. Probability contradiction + fabricated citation (using REAL schema fields!)
    bad_fulfil = verify_prediction(
        {
            "task_id": "EC-0001",
            "predicted_complete": True,
            "completion_probability": 0.95,
            "expected_fill_rate_at_due": 0.10,
            "bottleneck_factors": [],
            "citations": ["FAKE-ID-999"],
            "reasoning": "test",
        },
        {"family": "fulfilment_forecast", "as_of": "2027-02-15"},
        tmp_path,
        {},
        ocel_kg=kg,
    )
    assert bad_fulfil.passed is False
    assert any("Citation provenance" in v for v in bad_fulfil.violations)
    assert any("Mathematical probability contradiction" in v for v in bad_fulfil.violations)

    # 1b. Invalid triage action (e.g. launch_rocket) must be rejected
    bad_triage = verify_prediction(
        {
            "task_id": "EC-0002",
            "action": "launch_rocket",
            "blocking_flags": [],
            "citations": ["Purchase Order/PUR-ORD-2027-00050"],
            "reasoning": "test",
        },
        {"family": "policy_triage", "as_of": "2027-02-15"},
        tmp_path,
        {},
        ocel_kg=kg,
    )
    assert bad_triage.passed is False
    assert any("Invalid `action`" in v for v in bad_triage.violations)

    # 2. Approve + will_be_deferred_on_next_review contradiction (REAL schema fields!)
    bad_rev = verify_prediction(
        {
            "task_id": "EC-0003",
            "current_round": 2,
            "next_decision_action": "approve",
            "will_be_deferred_on_next_review": True,
            "next_review_date": "2027-02-17",
            "citations": ["Purchase Order/PUR-ORD-2027-00050"],
            "reasoning": "test",
        },
        {"family": "review_loop_dynamics", "as_of": "2027-02-15"},
        tmp_path,
        {},
        ocel_kg=kg,
    )
    assert bad_rev.passed is False
    assert any("Logical contradiction" in v for v in bad_rev.violations)

    # 3. Clean prediction passes
    clean = verify_prediction(
        {
            "task_id": "EC-0003",
            "current_round": 2,
            "next_decision_action": "approve",
            "will_be_deferred_on_next_review": False,
            "next_review_date": "2027-02-17",
            "citations": ["Purchase Order/PUR-ORD-2027-00050"],
            "reasoning": "test",
        },
        {"family": "review_loop_dynamics", "as_of": "2027-02-15"},
        tmp_path,
        {},
        ocel_kg=kg,
    )
    assert clean.passed is True
    assert clean.violations == []


def test_v02_fixes_focal_po_exclusion_negation_transfer_burn_and_valid_from(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "erp" / "Purchase_Order.jsonl",
        [
            {
                "canonical_id": "Purchase Order/PUR-ORD-2027-00010",
                "native_id": "PUR-ORD-2027-00010",
                "business_date": "2027-02-10",
                "payload": {
                    "name": "PUR-ORD-2027-00010",
                    "docstatus": 0,
                    "status": "Draft",
                    "items": [{"item_code": "BOT400", "qty": 300, "received_qty": 0}],
                },
            }
        ],
    )
    # Negated deferral should NOT exclude PO-00010
    _write_jsonl(
        tmp_path / "erp" / "ToDo.jsonl",
        [
            {
                "canonical_id": "ToDo/TD-1",
                "native_id": "TD-1",
                "business_date": "2027-02-11",
                "payload": {
                    "reference_name": "PUR-ORD-2027-00010",
                    "description": "PUR-ORD-2027-00010 must NOT be deferred; review 2027-02-13",
                },
            }
        ],
    )
    # Internal transfer between two released warehouses must NOT count as burn
    _write_jsonl(
        tmp_path / "erp" / "Stock_Ledger_Entry.jsonl",
        [
            {
                "canonical_id": "SLE/1",
                "native_id": "SLE-1",
                "business_date": "2027-02-10",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Raw Materials - NCC",
                    "actual_qty": 200,
                    "voucher_no": "MAT-PRE-1",
                },
            },
            {
                "canonical_id": "SLE/2",
                "native_id": "SLE-2",
                "business_date": "2027-02-11",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Raw Materials - NCC",
                    "actual_qty": -50,
                    "voucher_no": "MAT-STE-XFER",
                },
            },
            {
                "canonical_id": "SLE/3",
                "native_id": "SLE-3",
                "business_date": "2027-02-11",
                "payload": {
                    "item_code": "BOT400",
                    "warehouse": "Finished Goods - NCC",
                    "actual_qty": 50,
                    "voucher_no": "MAT-STE-XFER",
                },
            },
        ],
    )
    # Approval transition after flagged request_info must be captured
    _write_jsonl(
        tmp_path / "mail" / "Mail_Message.jsonl",
        [
            {
                "canonical_id": "Mail/M1",
                "native_id": "M1",
                "business_date": "2027-02-05",
                "payload": {
                    "subject": "Decision on PUR-ORD-2027-00001: request_info",
                    "body": "flag stock_above_reorder_target triggered.",
                },
            },
            {
                "canonical_id": "Mail/M2",
                "native_id": "M2",
                "business_date": "2027-02-07",
                "payload": {
                    "subject": "Decision on PUR-ORD-2027-00001: approve",
                    "body": "Stock dropped below target; approved.",
                },
            },
        ],
    )

    wm = analyze_sandbox(tmp_path, "2027-02-12")
    assert "PUR-ORD-2027-00010" not in wm["decision_norms"]["deferred_po_ids"]
    assert wm["decision_norms"]["total_mail_approvals"] == 1
    assert (
        wm["decision_norms"]["transition_after_flag"]["stock_above_reorder_target"]["next_actions"][
            "approve"
        ]["count"]
        == 1
    )
    assert wm["supply_snapshot"]["items"]["BOT400"]["recent_14d_burn_qty"] == 0.0
    assert wm["supply_snapshot"]["items"]["BOT400"]["shippable_fg_stock"] == 50.0
    assert wm["supply_snapshot"]["items"]["BOT400"]["raw_material_stock"] == 150.0

    # Focal PO excluded from competing supply in brief
    store = KnowledgeStore()
    store.ingest_correction("C-FUTURE", "general", "March rule", valid_from="2027-03-01")
    store.ingest_correction("C-PAST", "general", "Feb rule", valid_from="2027-02-01")
    harness = EnterpriseHarness(knowledge_store=store)
    fitted = harness.fit(tmp_path, "2027-02-12")
    brief = harness.build_world_model_brief(
        {"prompt": "Evaluate PUR-ORD-2027-00010 for BOT400"},
        store=fitted,
    )
    assert "other_active_competing_po_qty=0" in brief
    assert "focal_po_excluded=True" in brief
    assert "Feb rule" in brief
    assert "March rule" not in brief


def test_general_harness_works_on_non_erp_stack_and_expanded_40_task_suite(tmp_path: Path) -> None:
    # Arbitrary non-ERP company (Jira + Slack + Billing) — zero ERPNext files!
    _write_jsonl(
        tmp_path / "jira" / "Ticket.jsonl",
        [
            {
                "canonical_id": "Ticket/ENG-404",
                "native_id": "ENG-404",
                "business_date": "2027-04-01",
                "payload": {"name": "ENG-404", "status": "Open", "subject": "API latency spike on billing"},
            }
        ],
    )
    _write_jsonl(
        tmp_path / "slack" / "Message.jsonl",
        [
            {
                "canonical_id": "Message/SLK-99",
                "native_id": "SLK-99",
                "business_date": "2027-04-02",
                "payload": {"reference_name": "ENG-404", "body": "Escalating ENG-404 to on-call lead."},
            }
        ],
    )
    hidden = tmp_path / "billing" / "Invoice.jsonl"
    hidden.parent.mkdir(parents=True, exist_ok=True)
    hidden.write_text("", encoding="utf-8")

    harness = EnterpriseHarness()
    store = harness.fit(tmp_path, "2027-04-05")
    brief = harness.build_world_model_brief({"prompt": "What is the next action for ENG-404?"}, store=store)
    assert "OCEL 2.0 Temporal KG — Focal Object Timelines & Neighbors" in brief
    assert "ENG-404" in brief
    assert "SLK-99" in brief
    assert "billing/Invoice.jsonl" in brief

    # Verify locked 25-task Event-Clock Prospective core integrity + key self-test
    from enterpriseharness.grader import aggregate_results, grade_task
    from enterpriseharness.runners.openrouter import OpenRouterRunner, _exec_tool

    bench_dir = Path(__file__).resolve().parents[1] / "benchmarks" / "event_clock_prospective"
    tasks = [
        json.loads(x) for x in (bench_dir / "tasks" / "tasks.jsonl").read_text().splitlines() if x.strip()
    ]
    keys = [
        json.loads(x)
        for x in (bench_dir / "tasks" / "answer_key.jsonl").read_text().splitlines()
        if x.strip()
    ]
    assert len(tasks) == 25
    assert len(keys) == 25
    allowed_fams = {"policy_triage", "supply_accounting", "fulfilment_forecast", "review_loop_dynamics"}
    gold_grades = []
    for t, k in zip(tasks, keys, strict=True):
        assert t["task_id"] == k["task_id"]
        assert t["task_id"].startswith("EC-")
        assert t["family"] in allowed_fams
        assert (bench_dir / "schemas" / f"{t['family']}.json").exists()
        gt = k.get("expected") or k.get("ground_truth") or k
        fam = t["family"]
        if fam == "policy_triage":
            gold = {
                "task_id": t["task_id"],
                "action": gt["recorded_action"],
                "blocking_flags": [],
                "citations": ["C1"],
                "reasoning": "gold",
            }
        elif fam == "supply_accounting":
            tgt = gt["reorder_target"]
            gold = {
                "task_id": t["task_id"],
                "effective_supply": gt["effective_supply"],
                "reorder_target": tgt,
                "is_ambiguous": False,
                "permitted_targets": [tgt],
                "citations": ["C1"],
                "reasoning": "gold",
            }
        elif fam == "fulfilment_forecast":
            comp = bool(gt["completed_by_due_date"])
            gold = {
                "task_id": t["task_id"],
                "completion_probability": 1.0 if comp else 0.0,
                "expected_fill_rate_at_due": float(gt["actual_fill_rate_at_due"]),
                "predicted_complete": comp,
                "bottleneck_factors": [],
                "citations": ["C1"],
                "reasoning": "gold",
            }
        else:
            gold = {
                "task_id": t["task_id"],
                "current_round": gt["current_round"],
                "next_review_date": gt["next_review_date"],
                "will_be_deferred_on_next_review": gt["will_be_deferred_on_next_review"],
                "next_decision_action": gt["next_decision_action"],
                "citations": ["C1"],
                "reasoning": "gold",
            }
        g = grade_task(gold, k, sandbox_dir=None)
        assert g["passed"] is True, f"Gold key self-test failed for {t['task_id']}: {g}"
        gold_grades.append(g)

    agg = aggregate_results(gold_grades)
    assert agg["overall"]["overall_pass_rate"] == 1.0
    assert "action_acc" in agg["by_family"]["policy_triage"]
    assert "checkpoint_accuracy" in agg["by_family"]["review_loop_dynamics"]
    assert "supply_acc" in agg["by_family"]["supply_accounting"]
    assert "mean_brier" in agg["by_family"]["fulfilment_forecast"]

    # Verify OpenRouterRunner blocks path traversal and runs verifier repair inside the shared loop
    assert "ERROR" in _exec_tool("read_file", {"path": "../secret.txt"}, tmp_path)
    assert "ERROR" in _exec_tool("run_python", {"code": "open('../answer_key.jsonl')"}, tmp_path)

    turn_idx = {"n": 0}

    def _mock_chat(payload: dict, api_key: str, timeout_s: int) -> dict:
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            bad_args = json.dumps(
                {
                    "task_id": "EC-TEST",
                    "completion_probability": 0.95,
                    "expected_fill_rate_at_due": 0.10,
                    "predicted_complete": True,
                    "bottleneck_factors": [],
                    "citations": ["Ticket/ENG-404"],
                    "reasoning": "first try",
                }
            )
            return {
                "provider": "MockProvider",
                "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "tc1",
                                    "type": "function",
                                    "function": {"name": "submit_answer", "arguments": bad_args},
                                }
                            ],
                        }
                    }
                ],
            }
        good_args = json.dumps(
            {
                "task_id": "EC-TEST",
                "completion_probability": 0.10,
                "expected_fill_rate_at_due": 0.25,
                "predicted_complete": False,
                "bottleneck_factors": [],
                "citations": ["Ticket/ENG-404"],
                "reasoning": "repaired",
            }
        )
        return {
            "provider": "MockProvider",
            "usage": {"prompt_tokens": 120, "completion_tokens": 20, "cost": 0.001},
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "tc2",
                                "type": "function",
                                "function": {"name": "submit_answer", "arguments": good_args},
                            }
                        ],
                    }
                }
            ],
        }

    runner = OpenRouterRunner(
        model="mock/model",
        arm="harness_generic",
        schemas_dir=bench_dir / "schemas",
        api_key="sk-or-v1-test",
        chat_fn=_mock_chat,
    )
    res = runner.solve(
        tmp_path,
        {
            "task_id": "EC-TEST",
            "family": "fulfilment_forecast",
            "schema_name": "fulfilment_forecast",
            "as_of": "2027-04-05",
            "prompt": "Check ENG-404",
        },
        tmp_path / "out_or",
    )
    assert res["exit_code"] == 0
    assert res["prediction"]["completion_probability"] == 0.10
    assert len(res["tool_transcript"]["verifier_history"]) == 2
    assert res["tool_transcript"]["verifier_history"][0]["passed"] is False
    assert res["tool_transcript"]["verifier_history"][1]["passed"] is True
