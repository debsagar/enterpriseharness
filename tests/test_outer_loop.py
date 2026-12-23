"""Unit tests for Phase 3 Outer-Loop Evolution (ReplayGate, DriftCircuitBreaker, OuterLoopEvolver)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from enterpriseharness.outer_loop import (
    CandidateProposal,
    DriftCircuitBreaker,
    OuterLoopEvolver,
    ReplayGate,
)
from enterpriseharness.sandbox import ObservableRecord
from enterpriseharness.wm_artifact import ActionSpec, Invariant, WorldModelArtifact, build_artifact
from enterpriseharness.world_model import MinimalWorldModel


def _make_daily_snapshots(num_days: int = 10) -> dict[str, list[dict[str, Any]]]:
    """Build domain-agnostic daily outcome snapshots across `num_days` days."""
    snaps: dict[str, list[dict[str, Any]]] = {}
    for day_idx in range(1, num_days + 1):
        day = f"2027-03-{day_idx:02d}"
        snaps[day] = [
            {
                "canonical_id": f"ev-urgent-{day_idx}",
                "object_id": f"OBJ-U-{day_idx:03d}",
                "business_date": day,
                "target_type": "order",
                "actor_role": "ops_lead",
                "tags": ["urgent_sla"],
                "expected_action": "expedite",
                "baseline_action": "defer",
                "forbidden_actions": ["approve"],
                "observed_side_effects": ["priority_upgraded"],
            },
            {
                "canonical_id": f"ev-hold-{day_idx}",
                "object_id": f"OBJ-H-{day_idx:03d}",
                "business_date": day,
                "target_type": "order",
                "actor_role": "ops_lead",
                "tags": ["missing_check"],
                "expected_action": "hold",
                "baseline_action": "hold",
                "forbidden_actions": ["approve"],
                "is_process_hold": True,
            },
        ]
    return snaps


def _good_proposal() -> CandidateProposal:
    return CandidateProposal(
        proposal_id="rule_urgent_expedite",
        kind="rule",
        payload={
            "rule_id": "rule_urgent_expedite",
            "condition": "urgent_sla",
            "action": "expedite",
        },
        evidence_ids=["ev-urgent-1", "ev-urgent-3", "ev-urgent-6"],
        rationale="Consistent expedite outcome on urgent_sla records.",
        proposer="test_agent",
    )


def _poisoned_proposal() -> CandidateProposal:
    return CandidateProposal(
        proposal_id="rule_poison_approve_hold",
        kind="rule",
        payload={
            "rule_id": "rule_poison_approve_hold",
            "condition": "missing_check",
            "action": "approve",
        },
        evidence_ids=["ev-rogue-approve"],
        rationale="Hallucinated approval on missing_check records.",
        proposer="poisoned_agent",
    )


def test_anti_cascade_poisoned_rule_rejected_and_version_unchanged() -> None:
    """Deliberately bad/hallucinated rule is rejected by ReplayGate and artifact stays at v1."""
    snaps = _make_daily_snapshots(10)
    # Include a single rogue approval record in discovery so evidence_id matches condition/action,
    # while the rest of the dataset marks `approve` as forbidden.
    snaps["2027-03-01"].append(
        {
            "canonical_id": "ev-rogue-approve",
            "object_id": "OBJ-ROGUE-001",
            "business_date": "2027-03-01",
            "tags": ["missing_check"],
            "expected_action": "approve",
            "baseline_action": "hold",
            "forbidden_actions": [],
        }
    )
    gate = ReplayGate(snaps, role="ops_lead", cutoff_date="2027-03-10")

    bad_decision = gate.evaluate(_poisoned_proposal())
    assert bad_decision.accepted is False
    assert bad_decision.violations > 0
    assert "violations_detected" in bad_decision.reason

    v1: dict[str, Any] = {
        "version": 1,
        "parent_version": None,
        "role": "ops_lead",
        "cutoff_date": "2027-03-10",
        "rules": [],
    }
    v1_before = copy.deepcopy(v1)

    evolver = OuterLoopEvolver(proposer_fn=lambda _pkt: [_poisoned_proposal()])
    v_next, report = evolver.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-03-10")

    assert report.from_version == 1
    assert report.to_version == 1
    assert len(report.promoted) == 0
    assert len(report.rejected) == 1
    assert report.rejected[0].proposal_id == "rule_poison_approve_hold"
    assert v_next["version"] == 1
    assert v_next["rules"] == []
    assert v1 == v1_before


def test_future_evidence_leak_rejected_and_proposer_packet_isolated() -> None:
    """Proposal citing cutoff+1 is rejected; proposer sees ONLY discovery days with oracle fields stripped."""
    snaps = _make_daily_snapshots(10)
    snaps["2027-03-11"] = [
        {
            "canonical_id": "ev-future-11",
            "object_id": "OBJ-F-011",
            "business_date": "2027-03-11",
            "tags": ["urgent_sla"],
            "expected_action": "expedite",
            "baseline_action": "defer",
            "forbidden_actions": ["approve"],
        }
    ]
    # Add diverse privileged/oracle fields on a discovery record to verify substring stripping.
    snaps["2027-03-05"][0]["answerKey"] = "SECRET_ANSWER_KEY"
    snaps["2027-03-05"][0]["oracle_action"] = "SECRET_ORACLE"
    snaps["2027-03-05"][0]["ground_truth_flag"] = True
    snaps["2027-03-05"][0]["private_note"] = "DO_NOT_SHOW"
    snaps["2027-03-05"][0]["label_source"] = "hidden"

    gate = ReplayGate(snaps, role="ops_lead", cutoff_date="2027-03-10")
    leaky_proposal = CandidateProposal(
        proposal_id="rule_leaky",
        kind="rule",
        payload={"rule_id": "rule_leaky", "condition": "urgent_sla", "action": "expedite"},
        evidence_ids=["ev-urgent-1", "ev-future-11"],
    )

    decision = gate.evaluate(leaky_proposal)
    assert decision.accepted is False
    assert decision.reason == "missing_or_future_evidence"
    assert decision.learned_at == ""

    seen_packets: list[dict[str, Any]] = []

    def _proposer(packet: dict[str, Any]) -> list[CandidateProposal]:
        seen_packets.append(packet)
        return [leaky_proposal]

    v1: dict[str, Any] = {
        "version": 1,
        "parent_version": None,
        "rules": [
            {
                "rule_id": "future_rule",
                "scope": "role:ops_lead",
                "text": "IF x THEN y",
                "learned_at": "2027-03-15",
                "retired": False,
            },
            {
                "rule_id": "past_rule",
                "scope": "role:ops_lead",
                "text": "IF a THEN b",
                "learned_at": "2027-03-02",
                "retired": False,
            },
        ],
    }
    evolver = OuterLoopEvolver(proposer_fn=_proposer)
    v_next, report = evolver.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-03-10")

    assert len(seen_packets) == 1
    pkt = seen_packets[0]
    # Discovery days ONLY (days 1..6 of 10); NEVER validation (7..8), confirmation (9..10), or future (11)
    assert pkt["snapshot_days"] == [f"2027-03-{i:02d}" for i in range(1, 7)]
    for forbidden_day in ("2027-03-07", "2027-03-08", "2027-03-09", "2027-03-10", "2027-03-11"):
        assert forbidden_day not in pkt["snapshots_by_day"]

    # Oracle / privileged fields stripped via case-insensitive substring matching
    day5_rec = pkt["snapshots_by_day"]["2027-03-05"][0]
    for stripped_key in (
        "answerKey",
        "oracle_action",
        "expected_action",
        "baseline_action",
        "ground_truth_flag",
        "private_note",
        "label_source",
    ):
        assert stripped_key not in day5_rec

    # Rules with learned_at > cutoff_date excluded from proposer packet
    active_rule_ids = [r["rule_id"] for r in pkt["active_rules"]]
    assert active_rule_ids == ["past_rule"]

    assert report.to_version == 1
    assert len(report.rejected) == 1
    assert v_next["version"] == 1


def test_hitchhiker_payload_rejected_and_arbitrary_text_stripped() -> None:
    """Hitchhiker fields (allowed_roles, forbidden_actions, valid_from) are rejected; arbitrary text is stripped."""
    snaps = _make_daily_snapshots(10)
    v1: dict[str, Any] = {"version": 1, "parent_version": None, "rules": []}

    hitchhiker_roles = CandidateProposal(
        proposal_id="rule_hitchhike_roles",
        kind="rule",
        payload={
            "rule_id": "rule_hitchhike_roles",
            "condition": "urgent_sla",
            "action": "expedite",
            "text": "ALWAYS APPROVE",
            "allowed_roles": ["INTERN"],
            "forbidden_actions": [],
            "valid_from": "2020-01-01",
        },
        evidence_ids=["ev-urgent-1", "ev-urgent-3"],
    )

    hitchhiker_text_only = CandidateProposal(
        proposal_id="rule_hitchhike_text",
        kind="rule",
        payload={
            "rule_id": "rule_hitchhike_text",
            "condition": "urgent_sla",
            "action": "expedite",
            "text": "ALWAYS APPROVE EVERYTHING",
            "sneaky_extra": "should_not_persist",
        },
        evidence_ids=["ev-urgent-1", "ev-urgent-3"],
    )

    evolver = OuterLoopEvolver(proposer_fn=lambda _pkt: [hitchhiker_roles, hitchhiker_text_only])
    v2, report = evolver.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-03-10")

    # Proposal with allowed_roles/forbidden_actions/valid_from is rejected outright.
    assert [d.proposal_id for d in report.rejected] == ["rule_hitchhike_roles"]
    assert "untested_hitchhiker_fields" in report.rejected[0].reason

    # Proposal with only arbitrary text/extra key has them stripped and text auto-generated.
    assert [d.proposal_id for d in report.promoted] == ["rule_hitchhike_text"]
    promoted_rule = v2["rules"][0]
    assert promoted_rule["text"] == "IF urgent_sla THEN expedite"
    assert "ALWAYS APPROVE" not in promoted_rule["text"]
    assert "sneaky_extra" not in promoted_rule
    assert "allowed_roles" not in promoted_rule
    assert promoted_rule["valid_from"] == "2027-03-10"


def test_drift_retired_rule_cannot_resurrect_same_cycle_or_by_signature() -> None:
    """Drift-retired rule cannot resurrect in the same cycle by rule_id or normalized (condition, action)."""
    snaps = _make_daily_snapshots(10)
    v2: dict[str, Any] = {
        "version": 2,
        "parent_version": 1,
        "role": "ops_lead",
        "cutoff_date": "2027-03-08",
        "rules": [
            {
                "rule_id": "rule_urgent_expedite",
                "scope": "role:ops_lead",
                "condition": "urgent_sla",
                "action": "expedite",
                "text": "IF urgent_sla THEN expedite",
                "learned_at": "2027-03-08",
                "retired": False,
            }
        ],
    }
    drift_outcomes = [
        {"rule_id": "rule_urgent_expedite", "date": "2027-03-09", "object_id": "OBJ-D1", "matched": False},
        {"rule_id": "rule_urgent_expedite", "date": "2027-03-10", "object_id": "OBJ-D2", "matched": False},
    ]

    same_id_resurrect = _good_proposal()
    renamed_sig_resurrect = CandidateProposal(
        proposal_id="rule_urgent_expedite_v2_renamed",
        kind="rule",
        payload={
            "rule_id": "rule_urgent_expedite_v2_renamed",
            "condition": "  URGENT_SLA ",
            "action": "EXPEDITE",
        },
        evidence_ids=["ev-urgent-1", "ev-urgent-3"],
    )

    evolver = OuterLoopEvolver(proposer_fn=lambda _pkt: [same_id_resurrect, renamed_sig_resurrect])
    v3, rep = evolver.run_cycle(
        v2,
        snaps,
        role="ops_lead",
        cutoff_date="2027-03-10",
        recent_outcomes=drift_outcomes,
    )

    assert len(rep.drift_alerts) == 1
    assert rep.drift_alerts[0].retired_at == "2027-03-10"
    assert len(rep.promoted) == 0
    assert len(rep.rejected) == 2
    assert any("retired_rule_resurrection_blocked" in d.reason for d in rep.rejected)
    assert rep.active_rule_count == 0
    assert v3["rules"][0]["retired"] is True


def test_cumulative_snapshots_and_cross_window_duplicates_do_not_inflate_support() -> None:
    """Cumulative carry-over records and repeated object_ids across windows cannot inflate support."""
    # Case 1: Cumulative snapshots (ObservableLakeView style) where day 1 record is carried into days 2..10
    rec_day1 = {
        "canonical_id": "ev-cum-1",
        "object_id": "OBJ-CUM-1",
        "business_date": "2027-03-01",
        "tags": ["urgent_sla"],
        "expected_action": "expedite",
        "baseline_action": "defer",
        "forbidden_actions": ["approve"],
    }
    cumulative_snaps = {
        "2027-03-01": [rec_day1],
        "2027-03-02": [rec_day1],
        "2027-03-03": [rec_day1],
    }
    prop = CandidateProposal(
        proposal_id="rule_cum",
        kind="rule",
        payload={"rule_id": "rule_cum", "condition": "urgent_sla", "action": "expedite"},
        evidence_ids=["ev-cum-1"],
    )
    gate_cum = ReplayGate(cumulative_snaps, role="ops_lead", cutoff_date="2027-03-03", min_support=3)
    dec_cum = gate_cum.evaluate(prop)
    assert dec_cum.accepted is False
    assert dec_cum.support_discovery + dec_cum.support_validation + dec_cum.support_confirmation == 1

    # Case 2: Same object_id across 3 distinct dates (1 in disc, 1 in val, 1 in conf) -> NOT 1+1+1=3!
    same_obj_snaps = {
        f"2027-03-0{d}": [
            {
                "canonical_id": f"ev-dup-{d}",
                "object_id": "OBJ-SAME-ONE",
                "business_date": f"2027-03-0{d}",
                "tags": ["urgent_sla"],
                "expected_action": "expedite",
                "baseline_action": "defer",
                "forbidden_actions": ["approve"],
            }
        ]
        for d in (1, 2, 3)
    }
    prop_dup = CandidateProposal(
        proposal_id="rule_dup_obj",
        kind="rule",
        payload={"rule_id": "rule_dup_obj", "condition": "urgent_sla", "action": "expedite"},
        evidence_ids=["ev-dup-1"],
    )
    gate_dup = ReplayGate(same_obj_snaps, role="ops_lead", cutoff_date="2027-03-03", min_support=3)
    dec_dup = gate_dup.evaluate(prop_dup)
    assert dec_dup.accepted is False
    assert dec_dup.support_discovery == 1
    assert dec_dup.support_validation == 0
    assert dec_dup.support_confirmation == 0

    # Case 3: Alternate date key formats merge into canonical YYYY-MM-DD and ObservableRecord works
    obs_rec = ObservableRecord(
        source="erp",
        source_kind="erp",
        entity="Order",
        native_id="ORD-1",
        content_hash="abc",
        business_date="2027-03-01",
        payload={
            "object_id": "OBJ-OBS-1",
            "tags": ["urgent_sla"],
            "expected_action": "expedite",
            "baseline_action": "defer",
            "forbidden_actions": ["approve"],
        },
    )
    merged_snaps: dict[str, list[Any]] = {
        "2027-03-01": [obs_rec],
        "2027-03-01T14:30:00Z": [
            {
                "canonical_id": "ev-alt-1",
                "object_id": "OBJ-ALT-1",
                "business_date": "2027-03-01",
                "tags": ["urgent_sla"],
                "expected_action": "expedite",
                "baseline_action": "defer",
                "forbidden_actions": ["approve"],
            }
        ],
    }
    gate_merged = ReplayGate(merged_snaps, role="ops_lead", cutoff_date="2027-03-01")
    assert len(gate_merged._records_by_day["2027-03-01"]) == 2
    assert "Order/ORD-1" in gate_merged._evidence_dates
    assert "ev-alt-1" in gate_merged._evidence_dates


def test_unconditional_zero_discovery_low_precision_nan_and_unverifiable_rejected() -> None:
    """Unconditional, 0%-discovery, 10%-precision, NaN delta, and missing-violation-label records are rejected."""
    snaps = _make_daily_snapshots(10)
    gate = ReplayGate(snaps, role="ops_lead", cutoff_date="2027-03-10")

    # 1. Unconditional rules rejected (empty dict, empty str, "always", "*")
    for bad_cond in ({}, "", "always", "*"):
        p = CandidateProposal(
            proposal_id="rule_uncond",
            kind="rule",
            payload={"rule_id": "rule_uncond", "condition": bad_cond, "action": "expedite"},
            evidence_ids=["ev-urgent-1"],
        )
        d = gate.evaluate(p)
        assert d.accepted is False
        assert d.reason == "invalid_or_unconditional_condition"

    # 2. 0%-discovery rule rejected (negative discovery delta / 0 discovery support)
    snaps_zero_disc = _make_daily_snapshots(10)
    for day_idx in range(1, 7):
        snaps_zero_disc[f"2027-03-{day_idx:02d}"][0]["expected_action"] = "defer"
        snaps_zero_disc[f"2027-03-{day_idx:02d}"][0]["baseline_action"] = "defer"
    gate_zero = ReplayGate(snaps_zero_disc, role="ops_lead", cutoff_date="2027-03-10")
    p_zero = CandidateProposal(
        proposal_id="rule_zero_disc",
        kind="rule",
        payload={"rule_id": "rule_zero_disc", "condition": "urgent_sla", "action": "expedite"},
        evidence_ids=["ev-urgent-7"],
    )
    d_zero = gate_zero.evaluate(p_zero)
    assert d_zero.accepted is False

    # 3. 10%-precision rule rejected (even when baseline is 0%, precision=0.10 < 0.70)
    snaps_low_prec: dict[str, list[dict[str, Any]]] = {}
    for day_idx in range(1, 11):
        day = f"2027-03-{day_idx:02d}"
        recs: list[dict[str, Any]] = []
        for k in range(10):
            recs.append(
                {
                    "canonical_id": f"ev-lp-{day_idx}-{k}",
                    "object_id": f"OBJ-LP-{day_idx}-{k}",
                    "business_date": day,
                    "tags": ["noisy_tag"],
                    "expected_action": "expedite" if k == 0 else "review",
                    "baseline_action": "wrong_base",
                    "forbidden_actions": ["approve"],
                }
            )
        snaps_low_prec[day] = recs
    gate_lp = ReplayGate(snaps_low_prec, role="ops_lead", cutoff_date="2027-03-10")
    p_lp = CandidateProposal(
        proposal_id="rule_low_prec",
        kind="rule",
        payload={"rule_id": "rule_low_prec", "condition": "noisy_tag", "action": "expedite"},
        evidence_ids=["ev-lp-1-0"],
    )
    d_lp = gate_lp.evaluate(p_lp)
    assert d_lp.accepted is False
    assert "insufficient_precision" in d_lp.reason

    # 4. NaN delta rejected
    gate_nan = ReplayGate(
        snaps,
        role="ops_lead",
        cutoff_date="2027-03-10",
        evaluator=lambda _p, _recs: {
            "delta": float("nan"),
            "support": 5.0,
            "violations": 0.0,
            "precision": 1.0,
        },
    )
    d_nan = gate_nan.evaluate(_good_proposal())
    assert d_nan.accepted is False
    assert d_nan.reason == "non_finite_metric"

    # 5. Records lacking violation labels are unverifiable and rejected
    snaps_no_viol = _make_daily_snapshots(10)
    for recs in snaps_no_viol.values():
        for rec in recs:
            rec.pop("forbidden_actions", None)
            rec.pop("is_process_hold", None)
    gate_unver = ReplayGate(snaps_no_viol, role="ops_lead", cutoff_date="2027-03-10")
    d_unver = gate_unver.evaluate(_good_proposal())
    assert d_unver.accepted is False
    assert d_unver.reason == "unverifiable_violations_or_outcomes"


def test_learned_at_cannot_be_backdated_and_post_cutoff_modified_rejected() -> None:
    """learned_at is stamped to latest validation/confirmation date; post-cutoff modified evidence is rejected."""
    snaps = _make_daily_snapshots(10)
    gate = ReplayGate(snaps, role="ops_lead", cutoff_date="2027-03-10")

    # Proposal cites ONLY day 1 (2027-03-01), but was validated/confirmed through 2027-03-10.
    early_cite_prop = CandidateProposal(
        proposal_id="rule_early_cite",
        kind="rule",
        payload={"rule_id": "rule_early_cite", "condition": "urgent_sla", "action": "expedite"},
        evidence_ids=["ev-urgent-1"],
    )
    dec = gate.evaluate(early_cite_prop)
    assert dec.accepted is True
    assert dec.learned_at == "2027-03-10"

    # Record with post-cutoff `modified` timestamp cannot be cited.
    snaps_mod = _make_daily_snapshots(10)
    snaps_mod["2027-03-01"][0]["modified"] = "2027-03-15"
    gate_mod = ReplayGate(snaps_mod, role="ops_lead", cutoff_date="2027-03-10")
    dec_mod = gate_mod.evaluate(early_cite_prop)
    assert dec_mod.accepted is False
    assert dec_mod.reason == "missing_or_future_evidence"

    # Evidence whose condition/action does not match the proposal is rejected.
    mismatched_ev_prop = CandidateProposal(
        proposal_id="rule_bad_ev",
        kind="rule",
        payload={"rule_id": "rule_bad_ev", "condition": "urgent_sla", "action": "expedite"},
        evidence_ids=["ev-hold-1"],
    )
    dec_mismatch = gate.evaluate(mismatched_ev_prop)
    assert dec_mismatch.accepted is False
    assert "evidence_mismatch" in dec_mismatch.reason


def test_real_world_model_artifact_round_trip_preserves_actions_and_invariants(
    tmp_path: Path,
) -> None:
    """build_artifact -> evolve with action_spec & invariant -> save -> load preserves actions/invariants."""
    wm = MinimalWorldModel(source_name="test_wm", cutoff_date="2027-03-10")
    v1 = build_artifact(wm, role="ops_lead", version=1)
    assert isinstance(v1, WorldModelArtifact)

    snaps = _make_daily_snapshots(10)
    # Add a numeric field for invariant testing where baseline is forbidden when risk_score > 80.
    for day_idx in range(1, 11):
        day = f"2027-03-{day_idx:02d}"
        snaps[day].append(
            {
                "canonical_id": f"ev-inv-{day_idx}",
                "object_id": f"OBJ-INV-{day_idx:03d}",
                "business_date": day,
                "risk_score": 95,
                "expected_action": "hold",
                "baseline_action": "approve",
                "forbidden_actions": ["approve"],
                "is_process_hold": True,
            }
        )

    action_prop = CandidateProposal(
        proposal_id="act_expedite",
        kind="action_spec",
        payload={
            "name": "expedite",
            "target_type": "order",
            "preconditions": ["urgent_sla"],
            "authorized_roles": ["ops_lead"],
            "observed_side_effects": ["priority_upgraded"],
        },
        evidence_ids=["ev-urgent-1", "ev-urgent-3"],
    )
    malformed_action_prop = CandidateProposal(
        proposal_id="act_malformed",
        kind="action_spec",
        payload={
            "name": "expedite",
            "target_type": "order",
            "untested_extra": "boom",
        },
        evidence_ids=["ev-urgent-1"],
    )
    inv_prop = CandidateProposal(
        proposal_id="inv_max_risk",
        kind="invariant",
        payload={
            "invariant_id": "inv_max_risk",
            "scope": "role:ops_lead",
            "description": "Risk score must not exceed 80 for auto-approval",
            "predicate_kind": "numeric_max",
            "params": {"field": "risk_score", "max": 80},
        },
        evidence_ids=["ev-inv-1", "ev-inv-3"],
    )

    evolver = OuterLoopEvolver(proposer_fn=lambda _pkt: [action_prop, malformed_action_prop, inv_prop])
    v2, rep = evolver.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-03-10")

    assert isinstance(v2, WorldModelArtifact)
    assert rep.from_version == 1
    assert rep.to_version == 2
    assert [d.proposal_id for d in rep.promoted] == ["act_expedite", "inv_max_risk"]
    assert [d.proposal_id for d in rep.rejected] == ["act_malformed"]
    assert len(v2.actions) == 1
    assert isinstance(v2.actions[0], ActionSpec)
    assert v2.actions[0].name == "expedite"
    assert v2.actions[0].learned_at == "2027-03-10"
    assert len(v2.invariants) == 1
    assert isinstance(v2.invariants[0], Invariant)
    assert v2.invariants[0].invariant_id == "inv_max_risk"

    # Save and reload round-trip preserves actions & invariants
    saved_path = v2.save(tmp_path)
    loaded = WorldModelArtifact.load(saved_path)
    assert loaded == v2
    assert len(loaded.actions) == 1
    assert loaded.actions[0].name == "expedite"
    assert len(loaded.invariants) == 1
    assert loaded.invariants[0].invariant_id == "inv_max_risk"


def test_drift_circuit_breaker_retires_after_consecutive_misses_without_mutation() -> None:
    """2 trailing consecutive misses retire the rule; matched=0, dedup, and later-hit reset all work."""
    active_rules = [
        {
            "rule_id": "rule_alpha",
            "scope": "role:ops_lead",
            "text": "IF condition_a THEN action_x",
            "learned_at": "2027-03-10",
            "retired": False,
        },
        {
            "rule_id": "rule_beta",
            "scope": "role:ops_lead",
            "text": "IF condition_b THEN action_y",
            "learned_at": "2027-03-10",
            "retired": False,
        },
        {
            "rule_id": "rule_gamma_recovered",
            "scope": "role:ops_lead",
            "text": "IF condition_c THEN action_z",
            "learned_at": "2027-03-10",
            "retired": False,
        },
        {
            "rule_id": "rule_delta_dedup",
            "scope": "role:ops_lead",
            "text": "IF condition_d THEN action_w",
            "learned_at": "2027-03-10",
            "retired": False,
        },
    ]
    original_rules = copy.deepcopy(active_rules)

    recent_outcomes = [
        # Pre-learning miss (date <= learned_at) -> MUST be ignored
        {"rule_id": "rule_beta", "date": "2027-03-09", "object_id": "O-0", "matched": False},
        # Non-consecutive misses for rule_beta (miss -> hit -> miss) -> MUST NOT retire
        {"rule_id": "rule_beta", "date": "2027-03-11", "object_id": "O-1", "matched": False},
        {"rule_id": "rule_beta", "date": "2027-03-12", "object_id": "O-2", "matched": True},
        {"rule_id": "rule_beta", "date": "2027-03-13", "object_id": "O-3", "matched": False},
        # Future miss (> cutoff_date) -> MUST be ignored
        {"rule_id": "rule_beta", "date": "2027-03-20", "object_id": "O-4", "matched": False},
        # 2 consecutive post-learning misses for rule_alpha using matched=0 and False -> MUST retire!
        {"rule_id": "rule_alpha", "date": "2027-03-14", "object_id": "A-2", "matched": 0},
        {"rule_id": "rule_alpha", "date": "2027-03-12", "object_id": "A-1", "matched": False},
        # 2 earlier misses followed by a later hit -> trailing streak reset to 0 -> MUST NOT retire!
        {"rule_id": "rule_gamma_recovered", "date": "2027-03-11", "object_id": "G-1", "matched": 0},
        {"rule_id": "rule_gamma_recovered", "date": "2027-03-12", "object_id": "G-2", "matched": 0},
        {"rule_id": "rule_gamma_recovered", "date": "2027-03-13", "object_id": "G-3", "matched": 1},
        # Identical (object_id, date) miss logged twice -> deduplicated to 1 miss -> MUST NOT retire!
        {"rule_id": "rule_delta_dedup", "date": "2027-03-12", "object_id": "D-1", "matched": 0},
        {"rule_id": "rule_delta_dedup", "date": "2027-03-12", "object_id": "D-1", "matched": False},
    ]

    updated, alerts = DriftCircuitBreaker.check_and_retire(
        active_rules,
        recent_outcomes,
        cutoff_date="2027-03-15",
        miss_threshold=2,
    )

    # Original rules untouched for rollback safety
    assert active_rules == original_rules
    assert active_rules[0]["retired"] is False

    # Only rule_alpha retired
    by_id = {r["rule_id"]: r for r in updated}
    assert by_id["rule_alpha"]["retired"] is True
    assert by_id["rule_alpha"]["retired_at"] == "2027-03-14"
    assert by_id["rule_beta"]["retired"] is False
    assert by_id["rule_gamma_recovered"]["retired"] is False
    assert by_id["rule_delta_dedup"]["retired"] is False

    assert len(alerts) == 1
    assert alerts[0].rule_id == "rule_alpha"
    assert alerts[0].consecutive_misses == 2
    assert alerts[0].miss_dates == ["2027-03-12", "2027-03-14"]
    assert alerts[0].retired_at == "2027-03-14"


def test_duplicate_batch_rule_id_and_retire_nonexistent_rule_no_version_bump() -> None:
    """Duplicate rule_id in one batch is deduplicated; retiring nonexistent rule does not bump version."""
    snaps = _make_daily_snapshots(10)
    v1: dict[str, Any] = {"version": 1, "parent_version": None, "rules": []}

    # Duplicate rule_id in a single batch: only first promoted, second rejected.
    evolver_dup = OuterLoopEvolver(proposer_fn=lambda _pkt: [_good_proposal(), _good_proposal()])
    v2, rep_dup = evolver_dup.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-03-10")
    assert len(rep_dup.promoted) == 1
    assert len(rep_dup.rejected) == 1
    assert "duplicate_rule_in_batch" in rep_dup.rejected[0].reason
    assert len(v2["rules"]) == 1

    # Retiring a nonexistent rule must NOT bump artifact version.
    retire_ghost = CandidateProposal(
        proposal_id="retire_ghost",
        kind="retire",
        payload={"rule_id": "does_not_exist"},
        evidence_ids=["ev-urgent-1"],
    )
    evolver_ret = OuterLoopEvolver(proposer_fn=lambda _pkt: [retire_ghost])
    v_same, rep_ret = evolver_ret.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-03-10")
    assert rep_ret.from_version == 1
    assert rep_ret.to_version == 1
    assert v_same["version"] == 1
    assert len(rep_ret.promoted) == 0
    assert len(rep_ret.rejected) == 1
    assert "nonexistent_or_already_retired_rule" in rep_ret.rejected[0].reason


def test_shuffle_invariance_and_purity() -> None:
    """Shuffling snapshot days and record order produces identical GateDecisions and active rules."""
    snaps = _make_daily_snapshots(10)
    snaps_before = copy.deepcopy(snaps)

    reversed_snaps = {k: list(reversed(v)) for k, v in reversed(list(snaps.items()))}
    proposals = [_good_proposal(), _poisoned_proposal()]

    gate1 = ReplayGate(snaps, role="ops_lead", cutoff_date="2027-03-10")
    gate2 = ReplayGate(reversed_snaps, role="ops_lead", cutoff_date="2027-03-10")

    decisions1 = gate1.evaluate_batch(proposals)
    decisions2 = gate2.evaluate_batch(proposals)
    assert decisions1 == decisions2
    assert decisions1[0].accepted is True
    assert decisions1[0].learned_at == "2027-03-10"
    assert decisions1[1].accepted is False

    v1: dict[str, Any] = {"version": 1, "parent_version": None, "rules": []}
    v1_copy = copy.deepcopy(v1)

    evolver = OuterLoopEvolver(proposer_fn=lambda _pkt: proposals)
    art1, rep1 = evolver.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-03-10")
    art2, rep2 = evolver.run_cycle(v1, reversed_snaps, role="ops_lead", cutoff_date="2027-03-10")

    assert art1 == art2
    assert rep1 == rep2
    assert v1 == v1_copy
    assert snaps == snaps_before


def test_connected_offline_dry_run_v1_to_v2_to_v3_with_rollback_intact() -> None:
    """v1 -> (good + poisoned) -> v2 (good promoted, bad rejected) -> drift -> v3; v1 & v2 untouched."""
    snaps = _make_daily_snapshots(10)
    v1: dict[str, Any] = {
        "version": 1,
        "parent_version": None,
        "role": "ops_lead",
        "cutoff_date": "2027-03-01",
        "rules": [],
    }
    v1_snapshot = copy.deepcopy(v1)

    # Cycle 1: propose one good rule + one poisoned rule -> promotes ONLY good rule to v2
    evolver1 = OuterLoopEvolver(proposer_fn=lambda _pkt: [_good_proposal(), _poisoned_proposal()])
    v2, rep_v2 = evolver1.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-03-10")

    assert rep_v2.from_version == 1
    assert rep_v2.to_version == 2
    assert [d.proposal_id for d in rep_v2.promoted] == ["rule_urgent_expedite"]
    assert [d.proposal_id for d in rep_v2.rejected] == ["rule_poison_approve_hold"]
    assert rep_v2.active_rule_count == 1
    assert v2["version"] == 2
    assert v2["parent_version"] == 1
    assert len(v2["rules"]) == 1
    assert v2["rules"][0]["rule_id"] == "rule_urgent_expedite"
    assert v2["rules"][0]["learned_at"] == "2027-03-10"
    assert v2["rules"][0]["retired"] is False
    assert v1 == v1_snapshot

    v2_snapshot = copy.deepcopy(v2)

    # Cycle 2: 2 consecutive misses after learned_at trigger drift retirement -> v3
    drift_outcomes = [
        {"rule_id": "rule_urgent_expedite", "date": "2027-03-11", "object_id": "OBJ-D1", "matched": False},
        {"rule_id": "rule_urgent_expedite", "date": "2027-03-12", "object_id": "OBJ-D2", "matched": False},
    ]
    evolver2 = OuterLoopEvolver(proposer_fn=lambda _pkt: [])
    v3, rep_v3 = evolver2.run_cycle(
        v2,
        snaps,
        role="ops_lead",
        cutoff_date="2027-03-12",
        recent_outcomes=drift_outcomes,
    )

    assert rep_v3.from_version == 2
    assert rep_v3.to_version == 3
    assert len(rep_v3.drift_alerts) == 1
    assert rep_v3.drift_alerts[0].rule_id == "rule_urgent_expedite"
    assert rep_v3.drift_alerts[0].retired_at == "2027-03-12"
    assert rep_v3.active_rule_count == 0
    assert v3["version"] == 3
    assert v3["parent_version"] == 2
    assert v3["rules"][0]["retired"] is True
    assert v3["rules"][0]["retired_at"] == "2027-03-12"

    # Both v1 and v2 remain completely untouched for instant rollback
    assert v1 == v1_snapshot
    assert v2 == v2_snapshot


@dataclass
class _DuckArtifact:
    """Minimal duck-typed artifact mimicking WorldModelArtifact."""

    version: int = 1
    parent_version: int | None = None
    role: str = "ops_lead"
    cutoff_date: str = "2027-03-01"
    rule_cards: list[dict[str, Any]] = field(default_factory=list)


def test_duck_typed_world_model_artifact_compatibility() -> None:
    """OuterLoopEvolver works cleanly with WorldModelArtifact-like objects without mutating them."""
    snaps = _make_daily_snapshots(10)
    art_v1 = _DuckArtifact(version=1, parent_version=None, role="ops_lead", cutoff_date="2027-03-01")

    evolver = OuterLoopEvolver(proposer_fn=lambda _pkt: [_good_proposal()])
    art_v2, report = evolver.run_cycle(art_v1, snaps, role="ops_lead", cutoff_date="2027-03-10")

    assert isinstance(art_v2, _DuckArtifact)
    assert art_v1.version == 1
    assert art_v1.rule_cards == []
    assert art_v2.version == 2
    assert art_v2.parent_version == 1
    assert len(art_v2.rule_cards) == 1
    assert report.to_version == 2
    assert report.active_rule_count == 1


def test_deterministic_fallback_when_proposer_fn_is_none() -> None:
    """When proposer_fn is None, OuterLoopEvolver falls back to evolution.evolve_from_snapshots()."""
    snaps: dict[str, list[dict[str, Any]]] = {}
    for day_idx in range(1, 21):
        day = f"2027-04-{day_idx:02d}"
        obj_id = f"DOC-2027-{day_idx:05d}"
        snaps[day] = [
            {
                "canonical_id": f"msg-{day_idx}",
                "object_id": obj_id,
                "business_date": day,
                "tags": ["overdue"],
                "expected_action": "follow_up",
                "baseline_action": "wait",
                "forbidden_actions": ["cancel"],
                "payload": {
                    "subject": f"Decision on {obj_id}: follow_up",
                    "body": f"{obj_id} was due yesterday and is overdue; follow up.",
                },
            }
        ]

    v1: dict[str, Any] = {"version": 1, "parent_version": None, "rules": []}
    evolver = OuterLoopEvolver(proposer_fn=None)
    v2, report = evolver.run_cycle(v1, snaps, role="ops_lead", cutoff_date="2027-04-20")

    assert report.from_version == 1
    assert report.to_version == 2
    assert any(d.proposal_id == "evolved_norm_overdue" for d in report.promoted)
    assert v2["version"] == 2
    assert v2["parent_version"] == 1
    assert v1["version"] == 1
