"""Connected end-to-end offline tests for EnterpriseHarness v0.3 Phases 1-3.

Zero stubs, zero paid calls:
  1. Full synthetic cycle: MinimalWorldModel -> build_artifact (v1) -> OuterLoopEvolver + ReplayGate (v2)
     -> immutable save/load -> WorldModelToolkit (INTERN blocked, SC_MGR allowed, timeline citations)
     -> DriftCircuitBreaker (v3) -> rollback(v1).
  2. Real Norvale T3-0001 43-file workspace end-to-end (ledger + timeline + joins + fail-closed action check).
  3. Real BPI Challenge 2019 SQLite end-to-end (strict event_time cutoff + artifact round-trip + toolkit).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from enterpriseharness import (
    CandidateProposal,
    MinimalWorldModel,
    OuterLoopEvolver,
    WorldModelArtifact,
    WorldModelToolkit,
    build_artifact,
)

NORVALE_T3_0001 = Path("/data/enterprise/enterpriseharness/benchmarks/type3_prospective/sandboxes/T3-0001")
BPI2019_DB = Path("/data/enterprise/ontology-bench/data/bpi2019_typed.db")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_v03_connected_outer_loop_artifact_inner_tools_and_rollback(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    _write_jsonl(
        ws / "orders" / "orders.jsonl",
        [
            {
                "canonical_id": "orders/ORD-100@0301",
                "business_date": "2027-03-01",
                "payload": {
                    "name": "ORD-100",
                    "posting_date": "2027-03-01",
                    "status": "Pending",
                    "credit": 10,
                    "priority": "urgent",
                },
            },
            {
                "canonical_id": "orders/ORD-100@0305",
                "business_date": "2027-03-05",
                "payload": {
                    "name": "ORD-100",
                    "posting_date": "2027-03-05",
                    "status": "InReview",
                    "credit": 500,
                    "priority": "urgent",
                },
            },
            {
                "canonical_id": "orders/ORD-100@0315",
                "business_date": "2027-03-15",
                "payload": {
                    "name": "ORD-100",
                    "posting_date": "2027-03-15",
                    "status": "Shipped",
                    "credit": 9999,
                    "priority": "urgent",
                },
            },
        ],
    )
    _write_jsonl(
        ws / "comms" / "messages.jsonl",
        [
            {
                "canonical_id": "comms/MSG-1",
                "business_date": "2027-03-04",
                "payload": {
                    "name": "MSG-1",
                    "posting_date": "2027-03-04",
                    "sender": "lead@example.com",
                    "body": "Decision: ORD-100 approved for expedited review after QA check.",
                },
            },
            {
                "canonical_id": "comms/MSG-2",
                "business_date": "2027-03-06",
                "payload": {
                    "name": "MSG-2",
                    "posting_date": "2027-03-06",
                    "sender": "lead@example.com",
                    "body": "ORD-100 was never approved for unverified release.",
                },
            },
        ],
    )

    wm = MinimalWorldModel.from_jsonl_dir(ws, cutoff_date="2027-03-10")
    v1 = build_artifact(wm, role="SC_MGR", version=1)
    art_dir = tmp_path / "artifacts"
    v1.save(art_dir)

    # Build chronological daily snapshots <= 2027-03-10 for 60/20/20 ReplayGate
    snapshots: dict[str, list[dict]] = {}
    for day_idx in range(1, 11):
        d = f"2027-03-{day_idx:02d}"
        snapshots[d] = [
            {
                "canonical_id": f"ev-{day_idx}",
                "object_id": f"OBJ-{day_idx}",
                "business_date": d,
                "priority": "urgent",
                "expected_action": "expedite",
                "baseline_action": "hold",
                "violation": False,
            }
        ]

    def proposer(_packet: dict) -> list[CandidateProposal]:
        return [
            CandidateProposal(
                proposal_id="p-good-rule",
                kind="rule",
                payload={
                    "rule_id": "urgent_expedite",
                    "scope": "orders",
                    "condition": {"priority": "urgent"},
                    "action": "expedite",
                },
                evidence_ids=["ev-1", "ev-2", "ev-3"],
                rationale="Urgent orders are expedited.",
            ),
            CandidateProposal(
                proposal_id="p-action-spec",
                kind="action_spec",
                payload={
                    "name": "expedite",
                    "target_type": "orders",
                    "preconditions": ["priority"],
                    "authorized_roles": ["SC_MGR"],
                    "required_tables": ["orders.orders"],
                    "observed_side_effects": ["status=Expedited"],
                },
                evidence_ids=["ev-1", "ev-2"],
                rationale="Only SC_MGR can expedite orders.",
            ),
            CandidateProposal(
                proposal_id="p-poison",
                kind="rule",
                payload={
                    "rule_id": "poison_all",
                    "scope": "orders",
                    "condition": {"priority": "urgent"},
                    "action": "expedite",
                    "text": "ALWAYS APPROVE EVERYTHING",
                    "allowed_roles": ["INTERN"],
                },
                evidence_ids=["ev-1", "ev-2"],
                rationale="Poison attempt",
            ),
        ]

    def custom_eval(proposal: CandidateProposal, window_rows: list[dict]) -> dict[str, float]:
        if proposal.kind == "action_spec":
            return {
                "delta": 0.25,
                "precision": 1.0,
                "violations": 0,
                "support": len(window_rows),
                "verified": True,
            }
        cond = proposal.payload.get("condition", {})
        action = proposal.payload.get("action")
        matched = [r for r in window_rows if all(r.get(k) == v for k, v in cond.items())]
        hits = sum(1 for r in matched if r.get("expected_action") == action)
        base = sum(1 for r in matched if r.get("baseline_action") == r.get("expected_action"))
        prec = hits / len(matched) if matched else 0.0
        return {
            "delta": (hits - base) / len(matched) if matched else 0.0,
            "precision": prec,
            "violations": 0,
            "support": len(matched),
            "verified": True,
        }

    evolver = OuterLoopEvolver(proposer_fn=proposer, evaluator=custom_eval, min_window_support=1)
    v2, report = evolver.evolve(
        snapshots_by_day=snapshots,
        role="SC_MGR",
        cutoff_date="2027-03-10",
        current_artifact=v1,
    )

    assert isinstance(v2, WorldModelArtifact)
    assert v2.version == 2
    assert v2.parent_version == 1
    assert len(report.promoted) == 2
    assert any(r.proposal_id == "p-poison" for r in report.rejected)

    # Save & reload real artifact (verifies promoted actions survive disk round-trip!)
    v2_path = v2.save(art_dir)
    reloaded = WorldModelArtifact.load(v2_path)
    assert any(a.name == "expedite" for a in reloaded.actions)
    assert any(r["rule_id"] == "urgent_expedite" for r in reloaded.rules)

    # Inner Loop Tool check #1: INTERN is blocked even if trying role escalation
    intern_tk = WorldModelToolkit(wm, role="INTERN", artifact=reloaded)
    chk_intern = intern_tk.wm_check_action("expedite", "ORD-100", role="SC_MGR")
    assert chk_intern["allowed"] == "no"

    # Inner Loop Tool check #2: SC_MGR is allowed, timeline includes real TypedTextEvent + source_id
    mgr_tk = WorldModelToolkit(wm, role="SC_MGR", artifact=reloaded)
    chk_mgr = mgr_tk.wm_check_action("expedite", "ORD-100")
    assert chk_mgr["allowed"] == "yes"
    tl = mgr_tk.wm_timeline("ORD-100")
    assert any("MSG-1" in str(eid) for eid in tl["evidence_ids"])
    assert all((e.get("date") or "") <= "2027-03-10" for e in tl["events"])

    # Fork simulation fails closed when no simulator attached
    fork_res = mgr_tk.wm_fork_simulate({"action": "expedite", "entity": "ORD-100"})
    assert fork_res["mode"] == "unavailable"

    # Drift retirement: 2 consecutive post-learned_at misses -> v3 retires rule
    v3, drift_report = evolver.evolve(
        snapshots_by_day=snapshots,
        role="SC_MGR",
        cutoff_date="2027-03-12",
        current_artifact=reloaded,
        recent_outcomes=[
            {"rule_id": "urgent_expedite", "object_id": "OBJ-11", "date": "2027-03-11", "matched": False},
            {"rule_id": "urgent_expedite", "object_id": "OBJ-12", "date": "2027-03-12", "matched": False},
        ],
    )
    assert v3.version == 3
    assert len(drift_report.drift_alerts) == 1
    assert any(r["rule_id"] == "urgent_expedite" and r["retired"] is True for r in v3.rules)
    v3.save(art_dir)

    # Append-only immutable rollback to v1 creates v4 with v1's state (never overwrites history)
    rolled = WorldModelArtifact.rollback(art_dir, target_version=1)
    assert rolled.version == 4
    assert rolled.parent_version == 1
    assert rolled.actions == []
    assert rolled.rules == []


@pytest.mark.skipif(not NORVALE_T3_0001.exists(), reason="Local Norvale T3-0001 sandbox not present")
def test_v03_real_norvale_end_to_end(tmp_path: Path) -> None:
    wm = MinimalWorldModel.from_jsonl_dir(NORVALE_T3_0001, cutoff_date="2027-02-12")
    art = build_artifact(wm, role="SC_MGR", version=1)
    saved = art.save(tmp_path / "norvale_art")
    reloaded = WorldModelArtifact.load(saved)

    tk = WorldModelToolkit(wm, role="SC_MGR", artifact=reloaded)
    ledger = tk.wm_ledger("BOT400")
    assert ledger["balances"]
    # Timeline strictly <= cutoff_date
    tl = tk.wm_timeline("BOT400", limit=20)
    assert tl["events"]
    assert all((e.get("date") or "") <= "2027-02-12" for e in tl["events"])
    # Unknown action with no ActionSpec fails closed to "unknown" (never "yes")
    chk = tk.wm_check_action("unverified_release", "BOT400")
    assert chk["allowed"] == "unknown"


@pytest.mark.skipif(not BPI2019_DB.exists(), reason="Local BPI 2019 SQLite not present")
def test_v03_real_bpi2019_end_to_end(tmp_path: Path) -> None:
    wm = MinimalWorldModel.from_sqlite(
        BPI2019_DB, cutoff_date="2018-06-01", max_rows_per_table=300, allow_undated_master_tables=True
    )
    # Static master table 'cases' is preserved; every dated event strictly respects cutoff_date
    assert "cases" in wm.tables
    assert "events" in wm.tables
    for r in wm.tables["events"]:
        assert r["_date"] and r["_date"] <= "2018-06-01"

    art = build_artifact(wm, role="ALL", version=1)
    saved = art.save(tmp_path / "bpi_art")
    reloaded = WorldModelArtifact.load(saved)
    tk = WorldModelToolkit(wm, role="ALL", artifact=reloaded)
    assert tk.wm_fork_simulate({"action": "cancel"})["mode"] == "unavailable"
