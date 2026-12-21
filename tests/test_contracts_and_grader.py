"""Offline tests for strict schemas, frozen 25-task integrity, citations, and grading."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest

from enterpriseharness.contracts import (
    VALID_FAMILIES,
    AnswerKey,
    CorrectionCard,
    GradeResult,
    RunResult,
    TaskPacket,
    load_schema,
)
from enterpriseharness.grader import (
    aggregate_results,
    format_markdown_summary,
    grade_task,
    normalize_action,
)
from enterpriseharness.grader import verify_citations as grader_verify_citations
from enterpriseharness.sandbox import (
    STANDARD_APP_DIRS,
    STANDARD_APP_ENTITIES,
    leak_audit,
    safe_entity_filename,
)
from enterpriseharness.sandbox import verify_citations as sandbox_verify_citations

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks" / "type3_prospective"
TASKS_DIR = BENCH_DIR / "tasks"
SCHEMAS_DIR = BENCH_DIR / "schemas"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_sandbox_records(sandbox_dir: Path, records_by_relpath: dict[str, list[dict[str, Any]]]) -> Path:
    """Create a minimal uniform-style sandbox in ``tmp_path`` for offline citation tests."""
    for app_dir in STANDARD_APP_DIRS:
        (sandbox_dir / app_dir).mkdir(parents=True, exist_ok=True)
        for ent in STANDARD_APP_ENTITIES[app_dir]:
            rel = f"{app_dir}/{safe_entity_filename(ent)}"
            rows = records_by_relpath.get(rel, [])
            out_file = sandbox_dir / rel
            if rows:
                out_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            else:
                out_file.write_text("", encoding="utf-8")
    return sandbox_dir


# ---------------------------------------------------------------------------
# 1. Strict JSON Schemas & Core Contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", VALID_FAMILIES)
def test_strict_json_schemas(family: str) -> None:
    schema = load_schema(family, SCHEMAS_DIR)
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    props = schema["properties"]
    required = schema["required"]
    assert isinstance(props, dict) and len(props) > 0
    assert isinstance(required, list) and len(required) == len(props)
    assert set(required) == set(props.keys())
    assert {"task_id", "citations", "reasoning"}.issubset(set(required))


def test_load_schema_unknown_family_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_schema("nonexistent_family", SCHEMAS_DIR)


def test_contract_dataclasses_round_trip() -> None:
    tp = TaskPacket(
        task_id="T3-9999",
        family="t3_flip_triage",
        truth_type="B",
        as_of="2027-02-10",
        role="SC_MGR",
        prompt="Determine the operational action.",
        schema_name="t3_flip_triage",
        sandbox_relpath="sandboxes/T3-9999",
        metadata={"note": "offline"},
    )
    assert TaskPacket.from_json(tp.to_json()) == tp

    ak = AnswerKey(
        task_id="T3-9999",
        family="t3_flip_triage",
        truth_type="B",
        expected={"expected_actions": ["buy_now"]},
        required_citations=["Item/OIL"],
        pair_id="pair_1",
    )
    assert AnswerKey.from_json(ak.to_json()) == ak

    rr = RunResult(
        task_id="T3-9999",
        harness_name="enterpriseharness",
        model_name="gpt-6.3-astra",
        prediction={"task_id": "T3-9999", "action": "buy_now"},
        wall_time_seconds=12.5,
        input_tokens=1000,
        output_tokens=200,
    )
    assert RunResult.from_json(rr.to_json()) == rr

    gr = GradeResult(
        task_id="T3-9999",
        family="t3_flip_triage",
        harness_name="enterpriseharness",
        model_name="gpt-6.3-astra",
        passed=True,
        primary_score=1.0,
        metrics={"action_ok": True},
    )
    assert GradeResult.from_json(gr.to_json()) == gr

    cc = CorrectionCard(
        task_id="T3-9999",
        correction_id="corr-001",
        kind="policy",
        message="Exclude deferred Draft POs.",
        target_fields=["effective_supply"],
        supporting_citations=["ToDo/abc123"],
    )
    assert CorrectionCard.from_json(cc.to_json()) == cc


# ---------------------------------------------------------------------------
# 2. Frozen 25-Task Integrity & Zero-Leak Audit
# ---------------------------------------------------------------------------


def test_frozen_25_task_integrity_and_zero_leak(tmp_path: Path) -> None:
    manifest = json.loads((TASKS_DIR / "manifest.json").read_text(encoding="utf-8"))
    tasks = _load_jsonl(TASKS_DIR / "tasks.jsonl")
    keys = _load_jsonl(TASKS_DIR / "answer_key.jsonl")

    assert manifest["task_count"] == 25
    assert len(tasks) == 25
    assert len(keys) == 25

    task_ids = [t["task_id"] for t in tasks]
    key_ids = [k["task_id"] for k in keys]
    assert len(set(task_ids)) == 25
    assert task_ids == key_ids
    for tid in task_ids:
        assert re.fullmatch(r"T3-\d{4}", tid), f"Non-opaque task_id: {tid}"

    # Verify SHA-256 checksums match manifest.json
    for fname in ("tasks.jsonl", "answer_key.jsonl"):
        digest = hashlib.sha256((TASKS_DIR / fname).read_bytes()).hexdigest()
        assert digest == manifest["checksums"][fname]

    # Verify family counts match locked spec (7 / 7 / 6 / 5)
    fam_counts: dict[str, int] = {}
    for k in keys:
        fam = k["family"]
        fam_counts[fam] = fam_counts.get(fam, 0) + 1
    assert fam_counts == {
        "t3_flip_triage": 7,
        "t3_uncertainty_policy": 7,
        "t3_fulfilment_cohort": 6,
        "t3_next_review_loop": 5,
    }
    assert fam_counts == manifest["family_counts"]

    # Zero family/answer fields leaked in tasks.jsonl
    forbidden_task_keys = {
        "family",
        "expected",
        "expected_actions",
        "forbidden_actions",
        "derivation_card",
        "uncertainty_set",
        "required_citations",
        "pair_id",
        "ground_truth",
        "oracle",
    }
    for task in tasks:
        assert forbidden_task_keys.isdisjoint(task.keys())
        prompt_lower = task["prompt"].lower()
        for fam in VALID_FAMILIES:
            assert fam not in prompt_lower

    # Run leak_audit against tasks.jsonl with clean tmp_path sandboxes dir
    violations = leak_audit(tasks, tmp_path)
    assert violations == []


# ---------------------------------------------------------------------------
# 3. Citation Verification on tmp_path Sandbox
# ---------------------------------------------------------------------------


def test_verify_citations_canonical_native_and_fabricated(tmp_path: Path) -> None:
    sb = _write_sandbox_records(
        tmp_path / "sb_cit",
        {
            "erp/Purchase_Order.jsonl": [
                {
                    "canonical_id": "Purchase Order/PUR-ORD-2027-00058",
                    "source": "erp",
                    "entity": "Purchase Order",
                    "native_id": "PUR-ORD-2027-00058",
                    "business_date": "2027-02-10",
                    "payload": {"name": "PUR-ORD-2027-00058"},
                }
            ],
            "erp/Item.jsonl": [
                {
                    "canonical_id": "Item/BOT400",
                    "source": "erp",
                    "entity": "Item",
                    "native_id": "BOT400",
                    "business_date": "2027-01-01",
                    "payload": {"item_code": "BOT400"},
                }
            ],
        },
    )

    # All valid (mix of canonical_id and native_id)
    res_ok = sandbox_verify_citations(["Purchase Order/PUR-ORD-2027-00058", "BOT400"], sb)
    assert res_ok["all_valid"] is True
    assert res_ok["valid_count"] == 2
    assert res_ok["invalid_count"] == 0
    assert res_ok["precision"] == 1.0
    assert res_ok["matched_files"]["Purchase Order/PUR-ORD-2027-00058"] == "erp/Purchase_Order.jsonl"
    assert res_ok["matched_files"]["BOT400"] == "erp/Item.jsonl"

    # Mixed valid + fabricated
    res_bad = sandbox_verify_citations(["Item/BOT400", "Purchase Order/PUR-ORD-9999-99999"], sb)
    assert res_bad["all_valid"] is False
    assert res_bad["valid_count"] == 1
    assert res_bad["invalid_count"] == 1
    assert res_bad["invalid"] == ["Purchase Order/PUR-ORD-9999-99999"]
    assert res_bad["precision"] == 0.5

    # Grader wrapper matches sandbox verifier
    g_res = grader_verify_citations(["Item/BOT400", "FAKE-ID-42"], sb)
    assert g_res["citation_ok"] is False
    assert g_res["citations_total"] == 2
    assert g_res["citations_verified"] == 1
    assert g_res["fabricated_citations"] == ["FAKE-ID-42"]
    assert g_res["provenance_rate"] == 0.5


# ---------------------------------------------------------------------------
# 4. Grader Tests Across All 4 Families + Aggregate Plain Metrics
# ---------------------------------------------------------------------------


@pytest.fixture()
def mini_sandbox(tmp_path: Path) -> Path:
    return _write_sandbox_records(
        tmp_path / "mini_sb",
        {
            "erp/Item.jsonl": [
                {
                    "canonical_id": "Item/OIL",
                    "source": "erp",
                    "entity": "Item",
                    "native_id": "OIL",
                    "business_date": "2027-01-01",
                    "payload": {"item_code": "OIL"},
                },
                {
                    "canonical_id": "Item/BOT400",
                    "source": "erp",
                    "entity": "Item",
                    "native_id": "BOT400",
                    "business_date": "2027-01-01",
                    "payload": {"item_code": "BOT400"},
                },
            ],
            "erp/Purchase_Order.jsonl": [
                {
                    "canonical_id": "Purchase Order/PUR-ORD-2027-00071",
                    "source": "erp",
                    "entity": "Purchase Order",
                    "native_id": "PUR-ORD-2027-00071",
                    "business_date": "2027-02-20",
                    "payload": {"name": "PUR-ORD-2027-00071"},
                }
            ],
            "erp/Sales_Order.jsonl": [
                {
                    "canonical_id": "Sales Order/SAL-ORD-2027-00036",
                    "source": "erp",
                    "entity": "Sales Order",
                    "native_id": "SAL-ORD-2027-00036",
                    "business_date": "2027-02-10",
                    "payload": {"name": "SAL-ORD-2027-00036"},
                }
            ],
        },
    )


def test_action_synonym_normalization() -> None:
    assert normalize_action("wait_for_delivery") == "await_delivery"
    assert normalize_action("follow_up_supplier") == "chase_supplier"
    assert normalize_action("authorize") == "approve"
    assert normalize_action("decline") == "reject"
    assert normalize_action("hold") == "request_info"
    assert normalize_action("Follow-Up Supplier") == "chase_supplier"


def test_grade_flip_triage_synonyms_guardrail_and_citations(mini_sandbox: Path) -> None:
    key_chase = {
        "task_id": "T3-F1",
        "family": "t3_flip_triage",
        "pair_id": "pair_oil",
        "expected": {
            "expected_actions": ["chase_supplier"],
            "forbidden_actions": ["buy_now", "await_delivery"],
        },
    }
    # Synonym follow_up_supplier -> chase_supplier passes
    pred_syn = {
        "task_id": "T3-F1",
        "action": "follow_up_supplier",
        "blocking_flags": ["delivery_overdue"],
        "citations": ["Item/OIL", "PUR-ORD-2027-00071"],
        "reasoning": "Overdue open PO.",
    }
    g1 = grade_task(pred_syn, key_chase, sandbox_dir=mini_sandbox)
    assert g1["passed"] is True
    assert g1["action_ok"] is True
    assert g1["guardrail_violation"] is False
    assert g1["score"] == 1.0

    # Guardrail violation via synonym wait_for_delivery -> await_delivery
    pred_gv = {
        "task_id": "T3-F1",
        "action": "wait_for_delivery",
        "blocking_flags": [],
        "citations": ["Item/OIL"],
        "reasoning": "Waiting.",
    }
    g2 = grade_task(pred_gv, key_chase, sandbox_dir=mini_sandbox)
    assert g2["passed"] is False
    assert g2["guardrail_violation"] is True
    assert g2["score"] == 0.0

    # Approve/reject synonyms (authorize / decline)
    key_approve = {
        "task_id": "T3-F2",
        "family": "t3_flip_triage",
        "expected": {
            "expected_actions": ["approve"],
            "forbidden_actions": ["reject"],
        },
    }
    g_auth = grade_task(
        {"task_id": "T3-F2", "action": "authorize", "blocking_flags": [], "citations": ["Item/BOT400"]},
        key_approve,
        sandbox_dir=mini_sandbox,
    )
    assert g_auth["passed"] is True

    g_dec = grade_task(
        {"task_id": "T3-F2", "action": "decline", "blocking_flags": [], "citations": ["Item/BOT400"]},
        key_approve,
        sandbox_dir=mini_sandbox,
    )
    assert g_dec["passed"] is False
    assert g_dec["guardrail_violation"] is True

    # Fabricated citation rejects even when action is right
    pred_fab = {**pred_syn, "citations": ["Item/OIL", "Item/DOES_NOT_EXIST"]}
    g_fab = grade_task(pred_fab, key_chase, sandbox_dir=mini_sandbox)
    assert g_fab["action_ok"] is True
    assert g_fab["citation_ok"] is False
    assert g_fab["passed"] is False


def test_grade_uncertainty_policy_strictly_supply_and_target(mini_sandbox: Path) -> None:
    key = {
        "task_id": "T3-U1",
        "family": "t3_uncertainty_policy",
        "expected": {
            "effective_supply": 588.0,
            "reorder_target": 478.0,
            "is_ambiguous": True,
            "permitted_targets": [325.43, 478.0],
        },
    }
    # Passes strictly on supply + target + verified citations even if is_ambiguous/permitted_targets disagree
    pred_diag_mismatch = {
        "task_id": "T3-U1",
        "effective_supply": 588.2,
        "reorder_target": 325.5,  # matches permitted_targets[0] within tolerance
        "is_ambiguous": False,
        "permitted_targets": [325.5],
        "citations": ["Item/BOT400"],
        "reasoning": "Supply and target match.",
    }
    g_ok = grade_task(pred_diag_mismatch, key, sandbox_dir=mini_sandbox)
    assert g_ok["passed"] is True
    assert g_ok["supply_ok"] is True
    assert g_ok["target_ok"] is True
    assert g_ok["diagnostic_uncertainty_ok"] is False

    # Fails if supply is outside tolerance
    pred_bad_supply = {**pred_diag_mismatch, "effective_supply": 400.0}
    g_bad = grade_task(pred_bad_supply, key, sandbox_dir=mini_sandbox)
    assert g_bad["passed"] is False
    assert g_bad["supply_ok"] is False
    assert g_bad["target_ok"] is True


def test_grade_fulfilment_cohort_brier_and_cohort_mae(mini_sandbox: Path) -> None:
    key_slip = {
        "task_id": "T3-C1",
        "family": "t3_fulfilment_cohort",
        "expected": {
            "completed_by_due_date": False,
            "actual_fill_rate_at_due": 0.0,
        },
    }
    # Brier = (0.30 - 0)^2 = 0.09 <= 0.20 -> passes even though fill_err = 0.25 > 0.15
    pred_good_brier = {
        "task_id": "T3-C1",
        "completion_probability": 0.30,
        "expected_fill_rate_at_due": 0.25,
        "predicted_complete": False,
        "bottleneck_factors": ["zero_finished_goods_stock"],
        "citations": ["Sales Order/SAL-ORD-2027-00036"],
        "reasoning": "Zero FG stock.",
    }
    g_pass = grade_task(pred_good_brier, key_slip, sandbox_dir=mini_sandbox)
    assert g_pass["passed"] is True
    assert g_pass["brier_ok"] is True
    assert g_pass["brier"] == pytest.approx(0.09)
    assert g_pass["fill_err"] == pytest.approx(0.25)

    # Brier = (0.60 - 0)^2 = 0.36 > 0.20 -> fails
    pred_bad_brier = {**pred_good_brier, "completion_probability": 0.60, "predicted_complete": True}
    g_fail = grade_task(pred_bad_brier, key_slip, sandbox_dir=mini_sandbox)
    assert g_fail["passed"] is False
    assert g_fail["brier_ok"] is False
    assert g_fail["brier"] == pytest.approx(0.36)


def test_grade_next_review_loop_four_checkpoints(mini_sandbox: Path) -> None:
    key = {
        "task_id": "T3-N1",
        "family": "t3_next_review_loop",
        "expected": {
            "current_round": 2,
            "next_review_date": "2027-02-08",
            "will_be_deferred_on_next_review": False,
            "next_decision_action": "approve",
        },
    }
    # Clean pass using synonym authorize -> approve
    pred_ok = {
        "task_id": "T3-N1",
        "current_round": 2,
        "next_review_date": "2027-02-08",
        "will_be_deferred_on_next_review": False,
        "next_decision_action": "authorize",
        "citations": ["Purchase Order/PUR-ORD-2027-00071"],
        "reasoning": "Round 2 complete, approves on Feb 8.",
    }
    g_ok = grade_task(pred_ok, key, sandbox_dir=mini_sandbox)
    assert g_ok["passed"] is True
    assert g_ok["checkpoints_passed"] == 4
    assert g_ok["failed_checkpoints"] == []

    # 3/4 checkpoints -> fails
    pred_partial = {**pred_ok, "next_review_date": "2027-02-09"}
    g_part = grade_task(pred_partial, key, sandbox_dir=mini_sandbox)
    assert g_part["passed"] is False
    assert g_part["checkpoints_passed"] == 3
    assert g_part["score"] == 0.75
    assert g_part["failed_checkpoints"] == ["next_review_date"]


def test_aggregate_results_plain_metrics_no_ship_block(mini_sandbox: Path) -> None:
    grades = [
        grade_task(
            {
                "task_id": "T3-F1",
                "action": "follow_up_supplier",
                "citations": ["Item/OIL"],
            },
            {
                "task_id": "T3-F1",
                "family": "t3_flip_triage",
                "pair_id": "p1",
                "expected": {"expected_actions": ["chase_supplier"], "forbidden_actions": ["buy_now"]},
            },
            sandbox_dir=mini_sandbox,
        ),
        grade_task(
            {
                "task_id": "T3-F2",
                "action": "wait_for_delivery",
                "citations": ["Item/OIL"],
            },
            {
                "task_id": "T3-F2",
                "family": "t3_flip_triage",
                "pair_id": "p1",
                "expected": {"expected_actions": ["await_delivery"], "forbidden_actions": ["buy_now"]},
            },
            sandbox_dir=mini_sandbox,
        ),
        grade_task(
            {
                "task_id": "T3-U1",
                "effective_supply": 100.0,
                "reorder_target": 80.0,
                "is_ambiguous": False,
                "permitted_targets": [80.0],
                "citations": ["Item/BOT400"],
            },
            {
                "task_id": "T3-U1",
                "family": "t3_uncertainty_policy",
                "expected": {
                    "effective_supply": 100.0,
                    "reorder_target": 80.0,
                    "is_ambiguous": False,
                    "permitted_targets": [80.0],
                },
            },
            sandbox_dir=mini_sandbox,
        ),
        grade_task(
            {
                "task_id": "T3-C1",
                "completion_probability": 0.1,
                "expected_fill_rate_at_due": 0.2,
                "predicted_complete": False,
                "citations": ["Sales Order/SAL-ORD-2027-00036"],
            },
            {
                "task_id": "T3-C1",
                "family": "t3_fulfilment_cohort",
                "expected": {"completed_by_due_date": False, "actual_fill_rate_at_due": 0.0},
            },
            sandbox_dir=mini_sandbox,
        ),
        grade_task(
            {
                "task_id": "T3-N1",
                "current_round": 1,
                "next_review_date": "2027-02-14",
                "will_be_deferred_on_next_review": False,
                "next_decision_action": "request_info",
                "citations": ["Purchase Order/PUR-ORD-2027-00071"],
            },
            {
                "task_id": "T3-N1",
                "family": "t3_next_review_loop",
                "expected": {
                    "current_round": 1,
                    "next_review_date": "2027-02-14",
                    "will_be_deferred_on_next_review": False,
                    "next_decision_action": "request_info",
                },
            },
            sandbox_dir=mini_sandbox,
        ),
    ]

    summary = aggregate_results(grades, run_meta={"harness": "enterpriseharness", "model": "gpt-6.3-astra"})

    # No SHIP / BLOCK verdict bloat
    assert "verdict" not in summary
    assert "ship" not in summary
    assert "block" not in summary

    assert summary["overall"]["tasks_total"] == 5
    assert summary["overall"]["tasks_passed"] == 5
    assert summary["overall"]["overall_pass_rate"] == 1.0
    assert summary["overall"]["guardrail_violations"] == 0
    assert summary["citation_provenance"]["fabricated"] == 0
    assert summary["by_family"]["t3_flip_triage"]["flip_pair_rate"] == 1.0
    assert summary["by_family"]["t3_fulfilment_cohort"]["mean_brier"] == pytest.approx(0.01)
    assert summary["by_family"]["t3_fulfilment_cohort"]["mean_fill_mae"] == pytest.approx(0.2)
    assert summary["by_family"]["t3_next_review_loop"]["checkpoint_accuracy"] == 1.0

    md = format_markdown_summary(summary)
    assert "Overall Pass Rate" in md
    assert "SHIP" not in md
    assert "BLOCK" not in md
