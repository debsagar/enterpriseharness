"""Offline unit, security regression, and portability tests for WorldModelToolkit."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from enterpriseharness.wm_artifact import (
    ActionSpec,
    EntityLink,
    Invariant,
    TypedTextEvent,
    WorldModelArtifact,
)
from enterpriseharness.wm_tools import WorldModelToolkit
from enterpriseharness.world_model import ExpertRuleCard, MinimalWorldModel


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _build_synthetic_workspace(
    root: Path,
    *,
    include_future: bool = False,
    hidden_ledger: bool = False,
    include_hidden_table: bool = True,
) -> None:
    app = root / "ops"
    app.mkdir(parents=True, exist_ok=True)

    # Optional 0-byte hidden table
    if include_hidden_table:
        (app / "Hidden_Ledger.jsonl").write_text("", encoding="utf-8")

    # Signed ledger rows (only populated if not hidden_ledger)
    ledger_rows = [
        {
            "native_id": "LED-1",
            "canonical_id": "Ledger/LED-1",
            "business_date": "2027-02-05",
            "payload": {"item_code": "ITEM-100", "bucket": "MAIN", "qty_delta": 100.0},
        },
        {
            "native_id": "LED-2",
            "canonical_id": "Ledger/LED-2",
            "business_date": "2027-02-08",
            "payload": {"item_code": "ITEM-100", "bucket": "MAIN", "qty_delta": -25.0},
        },
        {
            "native_id": "LED-3",
            "canonical_id": "Ledger/LED-3",
            "business_date": "2027-02-09",
            "payload": {"item_code": "ITEM-100", "bucket": "HOLD", "qty_delta": 10.0},
        },
    ]
    if include_future:
        ledger_rows.append(
            {
                "native_id": "LED-FUTURE",
                "canonical_id": "Ledger/LED-FUTURE",
                "business_date": "2027-02-13",
                "payload": {"item_code": "ITEM-100", "bucket": "MAIN", "qty_delta": 999.0},
            }
        )
    if hidden_ledger:
        (app / "Ledger.jsonl").write_text("", encoding="utf-8")
    else:
        _write_jsonl(app / "Ledger.jsonl", ledger_rows)

    # Orders with nested line items + 1-hop supplier reference
    order_rows = [
        {
            "native_id": "ORD-001",
            "canonical_id": "Order/ORD-001",
            "business_date": "2027-02-06",
            "payload": {
                "status": "On Hold",
                "docstatus": 0,
                "partner_id": "PARTNER-9",
                "due_date": "2027-02-10",
                "items": [{"item_code": "ITEM-100", "qty": 50.0, "received_qty": 0.0}],
            },
        },
        {
            "native_id": "ORD-002",
            "canonical_id": "Order/ORD-002",
            "business_date": "2027-02-07",
            "payload": {
                "status": "Completed",
                "docstatus": 1,
                "partner_id": "PARTNER-8",
                "items": [{"item_code": "ITEM-100", "qty": 20.0, "received_qty": 20.0}],
            },
        },
        {
            "native_id": "ORD-CREATED",
            "canonical_id": "Order/ORD-CREATED",
            "business_date": "2027-02-10",
            "payload": {
                "status": "Created",
                "docstatus": 0,
                "partner_id": "PARTNER-8",
            },
        },
    ]
    if include_future:
        order_rows.append(
            {
                "native_id": "ORD-FUTURE",
                "canonical_id": "Order/ORD-FUTURE",
                "business_date": "2027-02-13",
                "payload": {
                    "status": "Blocked",
                    "docstatus": 0,
                    "partner_id": "PARTNER-9",
                    "items": [{"item_code": "ITEM-100", "qty": 400.0, "received_qty": 0.0}],
                },
            }
        )
    _write_jsonl(app / "Order.jsonl", order_rows)

    # Partner table (1-hop neighbor with explicit hold + credit fields for invariant tests)
    partner_rows = [
        {
            "native_id": "PARTNER-9",
            "canonical_id": "Partner/PARTNER-9",
            "business_date": "2027-02-04",
            "payload": {
                "status": "Suspended",
                "on_hold": True,
                "subject": "Credit hold active",
                "credit": 10,
                "approved_flag": "no",
            },
        },
        {
            "native_id": "PARTNER-8",
            "canonical_id": "Partner/PARTNER-8",
            "business_date": "2027-02-04",
            "payload": {
                "status": "Closed",
                "on_hold": False,
                "subject": "Cleared",
                "credit": 500,
                "approved_flag": "yes",
            },
        },
        {
            "native_id": "PARTNER-UNK",
            "canonical_id": "Partner/PARTNER-UNK",
            "business_date": "2027-02-04",
            "payload": {
                "status": "Open",
                "credit": "UNKNOWN",
                "approved_flag": "yes",
            },
        },
    ]
    _write_jsonl(app / "Partner.jsonl", partner_rows)

    # Workflow events table for empirical transition induction
    wf_rows: list[dict[str, Any]] = []
    for i in range(4):
        cid = f"CASE-{i:03d}"
        wf_rows.extend(
            [
                {
                    "native_id": f"WF-{i}-0",
                    "canonical_id": f"Workflow/WF-{i}-0",
                    "business_date": "2027-02-01",
                    "payload": {
                        "case_id": cid,
                        "event_index": 0,
                        "activity": "Created",
                        "item_code": "ITEM-100",
                    },
                },
                {
                    "native_id": f"WF-{i}-1",
                    "canonical_id": f"Workflow/WF-{i}-1",
                    "business_date": "2027-02-02",
                    "payload": {
                        "case_id": cid,
                        "event_index": 1,
                        "activity": "Reviewed",
                        "item_code": "ITEM-100",
                    },
                },
                {
                    "native_id": f"WF-{i}-2",
                    "canonical_id": f"Workflow/WF-{i}-2",
                    "business_date": "2027-02-03",
                    "payload": {
                        "case_id": cid,
                        "event_index": 2,
                        "activity": "Approved",
                        "item_code": "ITEM-100",
                    },
                },
            ]
        )
    # Target case currently in "Created" state, linked to ORD-001 (1-hop blocker)
    wf_rows.append(
        {
            "native_id": "WF-TARGET-0",
            "canonical_id": "Workflow/WF-TARGET-0",
            "business_date": "2027-02-11",
            "payload": {
                "case_id": "CASE-TARGET",
                "event_index": 0,
                "activity": "Created",
                "reference_order": "ORD-001",
            },
        }
    )
    # Rare state case with n < 3 transitions
    wf_rows.extend(
        [
            {
                "native_id": "WF-RARE-0",
                "canonical_id": "Workflow/WF-RARE-0",
                "business_date": "2027-02-05",
                "payload": {"case_id": "CASE-RARE-1", "event_index": 0, "activity": "RareState"},
            },
            {
                "native_id": "WF-RARE-1",
                "canonical_id": "Workflow/WF-RARE-1",
                "business_date": "2027-02-06",
                "payload": {"case_id": "CASE-RARE-1", "event_index": 1, "activity": "Archived"},
            },
            {
                "native_id": "WF-RARE-T",
                "canonical_id": "Workflow/WF-RARE-T",
                "business_date": "2027-02-10",
                "payload": {"case_id": "CASE-RARE-TARGET", "event_index": 0, "activity": "RareState"},
            },
        ]
    )
    if include_future:
        wf_rows.append(
            {
                "native_id": "WF-TARGET-FUTURE",
                "canonical_id": "Workflow/WF-TARGET-FUTURE",
                "business_date": "2027-02-13",
                "payload": {
                    "case_id": "CASE-TARGET",
                    "event_index": 1,
                    "activity": "Shipped",
                    "reference_order": "ORD-001",
                },
            }
        )
    _write_jsonl(app / "Workflow.jsonl", wf_rows)


def _make_real_artifact(
    *,
    cutoff_date: str = "2027-02-12",
    include_future_items: bool = False,
) -> WorldModelArtifact:
    typed_events = [
        TypedTextEvent(
            event_id="evt:qual01",
            source_id="Email/EM-100",
            date="2027-02-10",
            event_type="approval",
            actor="qa_lead@example.com",
            target_entities=["ITEM-100"],
            summary="Batch inspection passed",
            raw_excerpt="Approved batch for ITEM-100",
        )
    ]
    links = [
        EntityLink(
            source_table="ops.Ledger",
            source_col="item_code",
            source_id="ITEM-100",
            target_table="ext.Catalog",
            target_col="sku",
            target_id="SKU-EXT-100",
            score=0.96,
            match_kind="normalized",
            status="active",
        ),
        EntityLink(
            source_table="ops.Ledger",
            source_col="item_code",
            source_id="ITEM-100",
            target_table="ext.Catalog",
            target_col="name",
            target_id="SKU-MAYBE-100",
            score=0.72,
            match_kind="fuzzy",
            status="candidate",
        ),
    ]
    actions = [
        ActionSpec(
            name="release_order",
            target_type="Order",
            preconditions=["approval_code"],
            authorized_roles=["MANAGER", "SC_MGR"],
            observed_side_effects=["Order.status->Released"],
            evidence_ids=["Order/ORD-001"],
            learned_at="2027-02-01",
            retired=False,
        ),
        ActionSpec(
            name="approve_credit",
            target_type="Partner",
            preconditions=["approved_flag"],
            authorized_roles=["SC_MGR"],
            evidence_ids=["Partner/PARTNER-8"],
            learned_at="2027-02-01",
            retired=False,
        ),
    ]
    rules = [
        {
            "rule_id": "R-ACTIVE",
            "version": 1,
            "scope": "release_order",
            "text": "Verify balance before releasing.",
            "valid_from": "2027-01-01",
            "learned_at": "2027-02-01",
            "retired": False,
            "evidence_ids": ["Ledger/LED-1"],
        },
        {
            "rule_id": "R-RETIRED",
            "version": 1,
            "scope": "release_order",
            "text": "Old retired rule.",
            "valid_from": "2027-01-01",
            "learned_at": "2027-02-01",
            "retired": True,
        },
    ]
    invariants = [
        Invariant(
            invariant_id="INV-NONNEG",
            scope="release_order",
            description="Ledger qty_delta must be >= 50",
            predicate_kind="numeric_min",
            params={"field": "qty_delta", "min": 50},
            evidence_ids=["Ledger/LED-1"],
            learned_at="2027-02-01",
            retired=False,
        ),
        Invariant(
            invariant_id="INV-CREDIT-MIN",
            scope="approve_credit",
            description="Partner credit must be >= 100",
            predicate_kind="numeric_min",
            params={"field": "credit", "min": 100},
            evidence_ids=["Partner/PARTNER-8"],
            learned_at="2027-02-01",
            retired=False,
        ),
    ]
    if include_future_items:
        typed_events.append(
            TypedTextEvent(
                event_id="evt:future",
                source_id="Email/EM-FUTURE",
                date="2027-02-13",
                event_type="hold",
                actor="ops@example.com",
                target_entities=["ITEM-100"],
                summary="Should never leak",
            )
        )
        actions.append(
            ActionSpec(
                name="release_order",
                target_type="Order",
                authorized_roles=["NONE"],
                learned_at="2027-02-13",
                retired=False,
            )
        )
        rules.append(
            {
                "rule_id": "R-FUTURE",
                "version": 1,
                "scope": "release_order",
                "text": "Future rule should not appear",
                "valid_from": "2027-02-13",
                "learned_at": "2027-02-13",
                "retired": False,
            }
        )
        invariants.append(
            Invariant(
                invariant_id="INV-FUTURE",
                scope="release_order",
                description="Future invariant",
                predicate_kind="numeric_max",
                params={"field": "qty_delta", "max": 0},
                learned_at="2027-02-13",
                retired=False,
            )
        )
    return WorldModelArtifact(
        version=1,
        parent_version=None,
        cutoff_date=cutoff_date,
        role="ALL",
        source_hash="test-hash",
        created_at="2027-02-12T00:00:00+00:00",
        hidden_tables=[],
        entity_links=links,
        typed_events=typed_events,
        actions=actions,
        invariants=invariants,
        rules=rules,
    )


def test_all_six_tools_schemas_and_dispatch(tmp_path: Path) -> None:
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    artifact = _make_real_artifact()

    def _mock_fork(intervention: dict[str, Any], horizon_days: int) -> dict[str, Any]:
        return {"simulated": True, "action": intervention.get("action"), "horizon_days": horizon_days}

    tk = WorldModelToolkit(wm=wm, role="MANAGER", artifact=artifact, fork_runner=_mock_fork)

    # 1. tool_schemas()
    schemas = tk.tool_schemas()
    assert len(schemas) == 7
    names = {s["function"]["name"] for s in schemas}
    assert names == {
        "wm_timeline",
        "wm_ledger",
        "wm_joins",
        "wm_predict_next",
        "wm_check_action",
        "wm_fork_simulate",
        "wm_read_record",
    }
    # role is locked at construction and not exposed as an overridable tool arg
    chk_schema = next(s for s in schemas if s["function"]["name"] == "wm_check_action")
    assert "role" not in chk_schema["function"]["parameters"]["properties"]
    json.dumps(schemas)

    # 2. wm_timeline with real TypedTextEvent(target_entities=[...]) and preserved source_id
    tl = tk.wm_timeline("ITEM-100", limit=30)
    assert tl["cutoff_date"] == "2027-02-12"
    assert any(ev["canonical_id"] == "Email/EM-100" for ev in tl["events"])
    assert any(ev["canonical_id"] == "Ledger/LED-1" for ev in tl["events"])
    assert "Email/EM-100" in tl["evidence_ids"]
    dates = [ev["date"] for ev in tl["events"]]
    assert dates == sorted(dates, reverse=True)
    json.dumps(tl)

    # 3. wm_ledger
    lg = tk.wm_ledger("ITEM-100")
    assert lg["status"] == "OK"
    assert lg["partial_visibility"] is False
    assert lg["balances"][0]["total"] == 85.0
    assert len(lg["linked_rows"]) == 1
    assert lg["linked_rows"][0]["parent_id"] == "ORD-001"
    assert "Ledger/LED-1" in lg["evidence_ids"]
    assert "Order/ORD-001" in lg["evidence_ids"]
    json.dumps(lg)

    # 4. wm_joins (default excludes candidates; include_candidates=True surfaces them tagged)
    j_default = tk.wm_joins("ITEM-100")
    assert len(j_default["active_links"]) == 1
    assert j_default["active_links"][0]["target_id"] == "SKU-EXT-100"
    assert j_default["active_links"][0]["confirmed"] is True
    assert j_default["candidate_links"] == []

    j_with_cand = tk.wm_joins("ITEM-100", include_candidates=True)
    assert len(j_with_cand["candidate_links"]) == 1
    assert j_with_cand["candidate_links"][0]["target_id"] == "SKU-MAYBE-100"
    assert j_with_cand["candidate_links"][0]["confirmed"] is False
    assert j_with_cand["candidate_links"][0]["warning"] == "unconfirmed_candidate_link"
    json.dumps(j_with_cand)

    # 5. wm_predict_next (sufficient evidence + 1-hop neighbor blocker)
    pred = tk.wm_predict_next("CASE-TARGET", horizon_days=7)
    assert pred["abstain"] is False
    assert pred["current_state"] == "Created"
    assert pred["sample_size"] == 4
    assert pred["predictions"][0]["next_state"] == "Reviewed"
    assert pred["predictions"][0]["probability"] == 1.0
    assert any(b["evidence_id"] == "Order/ORD-001" for b in pred["neighbor_blockers"])
    json.dumps(pred)

    # 6. wm_check_action (allowed yes / unknown on missing precondition)
    chk_ok = tk.wm_check_action("release_order", "ITEM-100", params={"approval_code": "APR-1"})
    assert chk_ok["allowed"] == "yes"
    assert chk_ok["violations"] == []
    assert chk_ok["unknowns"] == []
    assert any(r["rule_id"] == "R-ACTIVE" for r in chk_ok["applicable_rules"])
    assert not any(r["rule_id"] == "R-RETIRED" for r in chk_ok["applicable_rules"])

    chk_missing_param = tk.wm_check_action("release_order", "ITEM-100")
    assert chk_missing_param["allowed"] == "unknown"
    assert any(u["code"] == "unverified_precondition" for u in chk_missing_param["unknowns"])

    # 7. wm_fork_simulate with mock fork_runner
    sim = tk.wm_fork_simulate({"action": "release_order", "entity_id": "ITEM-100"}, horizon_days=5)
    assert sim["mode"] == "engine_fork"
    assert sim["result"]["simulated"] is True
    assert sim["result"]["horizon_days"] == 5

    # 8. dispatch() with dict, JSON string, bad JSON, unknown tool, bad args
    d1 = tk.dispatch("wm_ledger", {"entity_id": "ITEM-100"})
    assert d1["status"] == "OK"
    d2 = tk.dispatch("wm_timeline", json.dumps({"entity_id": "ITEM-100", "limit": 5}))
    assert d2["entity_id"] == "ITEM-100"
    d_bad_json = tk.dispatch("wm_ledger", "{not-json")
    assert d_bad_json["error"] == "invalid_json_arguments"
    d_unknown = tk.dispatch("wm_does_not_exist", {})
    assert d_unknown["error"] == "unknown_tool"
    d_bad_args = tk.dispatch("wm_ledger", {"wrong_kw": 123})
    assert d_bad_args["error"] == "invalid_arguments"


# ----------------------------------------------------------------------
# P0 / P1 / P2 Security & Cutoff Purity Regression Tests
# ----------------------------------------------------------------------


def test_p0_intern_cannot_escalate_role_argument(tmp_path: Path) -> None:
    """INTERN calling manager-only ActionSpec(authorized_roles=['SC_MGR']) -> allowed='no', even if role='SC_MGR' passed."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    artifact = _make_real_artifact()

    tk_intern = WorldModelToolkit(wm=wm, role="INTERN", artifact=artifact)
    res = tk_intern.wm_check_action("approve_credit", "PARTNER-8", role="SC_MGR")
    assert res["role"] == "INTERN"
    assert res["allowed"] == "no"
    assert any(v["code"] == "unauthorized_role" for v in res["violations"])


def test_p0_params_cannot_override_observed_entity_fields(tmp_path: Path) -> None:
    """Agent passing params={'credit': 1e9} cannot override observed credit=10 -> allowed='no'."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    artifact = _make_real_artifact()

    tk = WorldModelToolkit(wm=wm, role="SC_MGR", artifact=artifact)
    res = tk.wm_check_action(
        "approve_credit",
        "PARTNER-9",
        params={"credit": 1e9, "approved_flag": "yes"},
    )
    assert res["allowed"] == "no"
    assert any(
        v["code"] == "invariant_violated" and v["invariant_id"] == "INV-CREDIT-MIN" for v in res["violations"]
    )
    # Observed approved_flag="no" also cannot be overridden by params={"approved_flag": "yes"}
    assert any(
        v["code"] == "precondition_failed" and v["precondition"] == "approved_flag" for v in res["violations"]
    )


def test_p0_unknown_action_returns_unknown_never_yes(tmp_path: Path) -> None:
    """Unknown action ('drop_all') -> allowed='unknown' even when hidden_tables is empty."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    artifact = _make_real_artifact()

    tk = WorldModelToolkit(wm=wm, role="SC_MGR", artifact=artifact)
    res = tk.wm_check_action("drop_all", "ITEM-100")
    assert res["allowed"] == "unknown"
    assert any(u["code"] == "no_matching_action_spec" for u in res["unknowns"])


def test_p0_invariant_with_unknown_field_returns_unknown(tmp_path: Path) -> None:
    """Invariant evaluated against credit='UNKNOWN' -> allowed='unknown' (never 'yes')."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    artifact = _make_real_artifact()

    tk = WorldModelToolkit(wm=wm, role="SC_MGR", artifact=artifact)
    res = tk.wm_check_action("approve_credit", "PARTNER-UNK")
    assert res["allowed"] == "unknown"
    assert any(
        u["code"] == "invariant_unknown" and u["invariant_id"] == "INV-CREDIT-MIN" for u in res["unknowns"]
    )


def test_p0_hidden_table_with_bare_action_spec_returns_unknown(tmp_path: Path) -> None:
    """Hidden table present + bare ActionSpec (no explicit visible required_tables) -> allowed='unknown'."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=True)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    artifact = _make_real_artifact()

    tk = WorldModelToolkit(wm=wm, role="MANAGER", artifact=artifact)
    res = tk.wm_check_action("release_order", "ITEM-100", params={"approval_code": "APR-1"})
    assert res["allowed"] == "unknown"
    assert any(u["code"] == "unscoped_action_with_hidden_tables" for u in res["unknowns"])

    # wm_ledger also flags partial_visibility=True when hidden tables exist
    lg = tk.wm_ledger("ITEM-100")
    assert lg["partial_visibility"] is True


def test_p0_typed_text_event_source_id_preserved_in_timeline(tmp_path: Path) -> None:
    """Real TypedTextEvent(target_entities=[...], source_id=...) appears in wm_timeline with source_id in evidence_ids."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    artifact = _make_real_artifact()
    tk = WorldModelToolkit(wm=wm, role="MANAGER", artifact=artifact)

    # Even with tight limit=1 slicing to the newest event (2027-02-10), source_id must be preserved!
    tl = tk.wm_timeline("ITEM-100", limit=1)
    assert tl["count"] == 1
    assert tl["events"][0]["canonical_id"] == "Email/EM-100"
    assert tl["events"][0]["source_id"] == "Email/EM-100"
    assert "Email/EM-100" in tl["evidence_ids"]


def test_p0_future_artifact_cutoff_blocked(tmp_path: Path) -> None:
    """Artifact with cutoff_date > wm.cutoff_date must be ignored and emit artifact_warning."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    future_artifact = _make_real_artifact(cutoff_date="2027-02-20")

    tk = WorldModelToolkit(wm=wm, role="MANAGER", artifact=future_artifact)

    tl = tk.wm_timeline("ITEM-100")
    assert "artifact_warning" in tl
    assert not any(ev["source"] == "artifact" for ev in tl["events"])

    jn = tk.wm_joins("ITEM-100", include_candidates=True)
    assert "artifact_warning" in jn
    assert jn["active_links"] == []
    assert jn["candidate_links"] == []

    chk = tk.wm_check_action("release_order", "ITEM-100", params={"approval_code": "APR-1"})
    assert "artifact_warning" in chk
    assert chk["allowed"] == "unknown"
    assert any(u["code"] == "future_artifact_rejected" for u in chk["unknowns"])
    assert chk["applicable_rules"] == []


def test_retired_rule_in_artifact_not_resurrected_from_wm(tmp_path: Path) -> None:
    """If a rule is retired in artifact, it MUST NOT be resurrected from wm.rule_cards."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    wm.rule_cards.append(
        ExpertRuleCard(
            rule_id="R-RETIRED",
            scope="release_order",
            text="Resurrected rule text",
            version=5,
            valid_from="2027-01-01",
            learned_at="2027-02-01",
            retired=False,
            support_count=10,
        )
    )
    artifact = _make_real_artifact()
    tk = WorldModelToolkit(wm=wm, role="MANAGER", artifact=artifact)

    chk = tk.wm_check_action("release_order", "ITEM-100", params={"approval_code": "APR-1"})
    assert not any(r["rule_id"] == "R-RETIRED" for r in chk["applicable_rules"])


@pytest.mark.parametrize("falsy_val", ["no", "false", "0", "", False, None, 0])
def test_falsy_string_and_boolean_preconditions_fail(tmp_path: Path, falsy_val: Any) -> None:
    """String/boolean preconditions ('no', 'false', '0', '', False, None, 0) MUST fail."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    artifact = _make_real_artifact()
    tk = WorldModelToolkit(wm=wm, role="MANAGER", artifact=artifact)

    chk = tk.wm_check_action("release_order", "ITEM-100", params={"approval_code": falsy_val})
    assert chk["allowed"] == "no"
    assert any(
        v["code"] == "precondition_failed" and v["precondition"] == "approval_code" for v in chk["violations"]
    )


def test_blank_date_rows_rejected_when_cutoff_set(tmp_path: Path) -> None:
    """Rows with blank _date must be rejected when wm.cutoff_date is set."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    # Inject an undated row directly into wm.tables to verify toolkit does not leak it
    idx = len(wm.tables["ops.Partner"])
    wm.tables["ops.Partner"].append(
        {
            "_primary_id": "PARTNER-UNDATED",
            "_canonical_id": "Partner/PARTNER-UNDATED",
            "_date": "",
            "status": "Suspended",
            "on_hold": True,
            "credit": 999,
            "approved_flag": "yes",
        }
    )
    wm.entity_to_rows["PARTNER-UNDATED"].append(("ops.Partner", idx))

    tk = WorldModelToolkit(wm=wm, role="SC_MGR", artifact=_make_real_artifact())
    assert tk.wm_timeline("PARTNER-UNDATED")["events"] == []
    pred = tk.wm_predict_next("PARTNER-UNDATED")
    assert pred["abstain"] is True
    assert pred["current_state"] is None
    assert pred["neighbor_blockers"] == []
    # Undated credit=999 must not be read into context -> invariant returns unknown
    chk = tk.wm_check_action("approve_credit", "PARTNER-UNDATED", params={"approved_flag": "yes"})
    assert chk["allowed"] == "unknown"


def test_predict_next_never_borrows_from_unrelated_table(tmp_path: Path) -> None:
    """ORD-CREATED has status='Created' in ops.Order; must NOT borrow ops.Workflow transitions."""
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    tk = WorldModelToolkit(wm=wm)

    pred = tk.wm_predict_next("ORD-CREATED", horizon_days=7)
    assert pred["current_state"] == "Created"
    assert pred["abstain"] is True
    assert pred["sample_size"] == 0
    assert pred["predictions"] == []
    assert pred["transition_source"] is None


def test_fail_closed_unknown_behavior(tmp_path: Path) -> None:
    _build_synthetic_workspace(tmp_path, hidden_ledger=True, include_hidden_table=True)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    dict_artifact = {
        "cutoff_date": "2027-02-12",
        "actions": [
            {
                "name": "audit_hidden_ledger",
                "authorized_roles": ["MANAGER"],
                "required_tables": ["ops.Hidden_Ledger"],
                "learned_at": "2027-02-01",
            }
        ],
    }
    tk = WorldModelToolkit(wm=wm, role="MANAGER", artifact=dict_artifact)

    # wm_ledger must return UNKNOWN (never silently imply 0) when balances are empty & hidden_tables exist
    lg = tk.wm_ledger("ITEM-100")
    assert lg["status"] == "UNKNOWN"
    assert lg["partial_visibility"] is True
    assert lg["balances"] == []
    assert "ops/Ledger.jsonl" in lg["hidden_tables"]
    assert "ops/Hidden_Ledger.jsonl" in lg["hidden_tables"]

    # wm_check_action must fail closed to "unknown" when required table is hidden
    chk_hidden = tk.wm_check_action("audit_hidden_ledger", "ITEM-100")
    assert chk_hidden["allowed"] == "unknown"
    assert any(u["code"] == "hidden_or_missing_table" for u in chk_hidden["unknowns"])

    # wm_check_action with artifact=None must NOT silently approve
    tk_no_art = WorldModelToolkit(wm=wm, role="MANAGER", artifact=None)
    chk_no_art = tk_no_art.wm_check_action("release_order", "ITEM-100")
    assert chk_no_art["allowed"] == "unknown"
    assert any(u["code"] == "no_matching_action_spec" for u in chk_no_art["unknowns"])


def test_zero_future_leakage(tmp_path: Path) -> None:
    dir_base = tmp_path / "base"
    dir_future = tmp_path / "with_future"
    _build_synthetic_workspace(dir_base, include_future=False, include_hidden_table=False)
    _build_synthetic_workspace(dir_future, include_future=True, include_hidden_table=False)

    wm_base = MinimalWorldModel.from_jsonl_dir(dir_base, cutoff_date="2027-02-12")
    wm_future = MinimalWorldModel.from_jsonl_dir(dir_future, cutoff_date="2027-02-12")
    assert wm_future.dropped_future >= 3

    tk_base = WorldModelToolkit(
        wm=wm_base, role="MANAGER", artifact=_make_real_artifact(include_future_items=False)
    )
    tk_future = WorldModelToolkit(
        wm=wm_future, role="MANAGER", artifact=_make_real_artifact(include_future_items=True)
    )

    assert tk_base.wm_timeline("ITEM-100") == tk_future.wm_timeline("ITEM-100")
    assert tk_base.wm_ledger("ITEM-100") == tk_future.wm_ledger("ITEM-100")
    assert tk_base.wm_joins("ITEM-100", include_candidates=True) == tk_future.wm_joins(
        "ITEM-100", include_candidates=True
    )
    assert tk_base.wm_predict_next("CASE-TARGET") == tk_future.wm_predict_next("CASE-TARGET")
    assert tk_base.wm_check_action(
        "release_order", "ITEM-100", params={"approval_code": "APR-1"}
    ) == tk_future.wm_check_action("release_order", "ITEM-100", params={"approval_code": "APR-1"})
    assert tk_base.wm_fork_simulate({"action": "noop"}) == tk_future.wm_fork_simulate({"action": "noop"})


def test_predict_next_abstains_on_thin_evidence_and_unknown_state(tmp_path: Path) -> None:
    _build_synthetic_workspace(tmp_path)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")
    tk = WorldModelToolkit(wm=wm)

    # RareState has sample_size=1 (< 3) -> must abstain
    pred_thin = tk.wm_predict_next("CASE-RARE-TARGET", horizon_days=7)
    assert pred_thin["abstain"] is True
    assert pred_thin["current_state"] == "RareState"
    assert pred_thin["sample_size"] < 3
    assert pred_thin["predictions"] == []
    assert "Insufficient" in (pred_thin["abstain_reason"] or "")

    # Unknown entity -> must abstain
    pred_unk = tk.wm_predict_next("NONEXISTENT-ENTITY", horizon_days=7)
    assert pred_unk["abstain"] is True
    assert pred_unk["current_state"] is None
    assert pred_unk["predictions"] == []
    assert "unknown" in (pred_unk["abstain_reason"] or "").lower()


def test_fork_simulate_unavailable_and_dict_artifact(tmp_path: Path) -> None:
    _build_synthetic_workspace(tmp_path, include_hidden_table=False)
    wm = MinimalWorldModel.from_jsonl_dir(tmp_path, cutoff_date="2027-02-12")

    dict_artifact = {
        "cutoff_date": "2027-02-12",
        "typed_events": [
            {
                "event_id": "DICT-EV-1",
                "source_id": "Note/N-1",
                "target_entities": ["ITEM-100"],
                "date": "2027-02-09",
                "event_type": "decision",
                "summary": "Dict artifact event",
            }
        ],
        "entity_links": [
            {
                "source_id": "ITEM-100",
                "target_id": "DICT-ALIAS",
                "status": "active",
                "score": 0.95,
            }
        ],
    }
    tk = WorldModelToolkit(wm=wm, artifact=dict_artifact, fork_runner=None)

    sim = tk.wm_fork_simulate({"action": "expedite", "entity_id": "ITEM-100"}, horizon_days=7)
    assert sim["mode"] == "unavailable"
    assert sim["cutoff_date"] == "2027-02-12"
    assert "EnterpriseEngine.fork" in sim["reason"]

    tl = tk.wm_timeline("ITEM-100")
    assert any(ev["canonical_id"] == "Note/N-1" for ev in tl["events"])
    assert "Note/N-1" in tl["evidence_ids"]
    joins = tk.wm_joins("ITEM-100")
    assert any(lk["target_id"] == "DICT-ALIAS" for lk in joins["active_links"])


def test_portability_norvale_t3_0001_sandbox() -> None:
    sandbox_dir = Path("/data/enterprise/enterpriseharness/benchmarks/type3_prospective/sandboxes/T3-0001")
    if not sandbox_dir.is_dir():
        pytest.skip("Norvale T3-0001 JSONL sandbox not present")

    wm = MinimalWorldModel.from_jsonl_dir(sandbox_dir, cutoff_date="2027-02-12")
    tk = WorldModelToolkit(wm=wm)

    entity_id = "BOT400" if "BOT400" in wm.entity_to_rows else next(iter(wm.entity_to_rows))

    tl = tk.wm_timeline(entity_id, limit=15)
    assert tl["count"] > 0
    assert json.dumps(tl)

    lg = tk.wm_ledger(entity_id)
    assert lg["status"] in ("OK", "UNKNOWN", "NO_RECORDS")
    assert isinstance(lg["partial_visibility"], bool)
    assert json.dumps(lg)

    jn = tk.wm_joins(entity_id)
    assert isinstance(jn["table_joins"], list)
    assert json.dumps(jn)

    pr = tk.wm_predict_next(entity_id)
    assert isinstance(pr["abstain"], bool)
    assert json.dumps(pr)

    sim = tk.wm_fork_simulate({"entity_id": entity_id, "action": "inspect"})
    assert sim["mode"] == "unavailable"


def test_portability_bpi2019_sqlite() -> None:
    candidates = [
        Path("/data/enterprise/minimal-world-model-poc/live_results_v2/bpi2019/bpi2019_slice.sqlite"),
        Path("/data/enterprise/minimal-world-model-poc/extra_bench_results/bpi60/bpi2019_60.sqlite"),
    ]
    db_path = next((p for p in candidates if p.is_file()), None)
    if db_path is None:
        pytest.skip("BPI 2019 SQLite database not present")

    wm = MinimalWorldModel.from_sqlite(db_path, max_rows_per_table=5000)
    tk = WorldModelToolkit(wm=wm)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        assert tables
    finally:
        conn.close()

    entity_id = next(iter(wm.entity_to_rows))
    tl = tk.wm_timeline(entity_id, limit=10)
    assert tl["count"] >= 0
    assert json.dumps(tl)

    pr = tk.wm_predict_next(entity_id, horizon_days=7)
    assert isinstance(pr["abstain"], bool)
    assert json.dumps(pr)

    jn = tk.wm_joins(entity_id)
    assert isinstance(jn["table_joins"], list)
    assert json.dumps(jn)
