"""Offline unit tests for CompanyExpertProposer (zero paid LLM calls)."""

from __future__ import annotations

import json

from enterpriseharness.company_expert import CompanyExpertProposer, combine_proposers, parse_proposals
from enterpriseharness.outer_loop import CandidateProposal, OuterLoopEvolver


def test_parse_proposals_strips_fences_and_drops_invalid() -> None:
    raw = """```json
    {
      "company_summary": "Supply chain approvals require manager signoff.",
      "proposals": [
        {
          "proposal_id": "p1",
          "kind": "rule",
          "payload": {"rule_id": "r1", "scope": "po", "condition": {"priority": "high"}, "action": "expedite"},
          "evidence_ids": ["ev-1", "ev-2"],
          "rationale": "Observed across 2 orders."
        },
        {
          "proposal_id": "bad_kind",
          "kind": "unknown_kind",
          "payload": {},
          "evidence_ids": ["ev-1"],
          "rationale": "Should be skipped."
        },
        {
          "proposal_id": "no_evidence",
          "kind": "rule",
          "payload": {"rule_id": "r2", "scope": "po", "condition": {"a": "b"}, "action": "hold"},
          "evidence_ids": [],
          "rationale": "Empty evidence must be skipped."
        }
      ]
    }
    ```"""
    summary, proposals = parse_proposals(raw, proposer="test_astra")
    assert "Supply chain" in summary
    assert len(proposals) == 1
    assert proposals[0].proposal_id == "p1"
    assert proposals[0].proposer == "test_astra"


def test_company_expert_chat_proposer_plugs_into_outer_loop() -> None:
    snapshots = {
        f"2027-03-{d:02d}": [
            {
                "canonical_id": f"ev-{d}",
                "object_id": f"OBJ-{d}",
                "business_date": f"2027-03-{d:02d}",
                "priority": "urgent",
                "expected_action": "expedite",
                "baseline_action": "hold",
                "forbidden_actions": [],
                "violation": False,
            }
        ]
        for d in range(1, 11)
    }

    seen_packets: list[dict] = []

    def fake_chat(messages: list[dict[str, str]]) -> str:
        pkt = json.loads(messages[-1]["content"])
        seen_packets.append(pkt)
        return json.dumps(
            {
                "company_summary": "Urgent items are expedited.",
                "proposals": [
                    {
                        "proposal_id": "astra-r1",
                        "kind": "rule",
                        "payload": {
                            "rule_id": "urgent_expedite",
                            "scope": "orders",
                            "condition": {"priority": "urgent"},
                            "action": "expedite",
                        },
                        "evidence_ids": ["ev-1", "ev-2", "ev-3"],
                        "rationale": "Consistent across discovery days.",
                    }
                ],
            }
        )

    proposer = CompanyExpertProposer(mode="chat", model="mock-astra", chat_fn=fake_chat)
    evolver = OuterLoopEvolver(proposer_fn=proposer, min_window_support=1)
    v2, report = evolver.evolve(
        snapshots_by_day=snapshots,
        role="SC_MGR",
        cutoff_date="2027-03-10",
        current_artifact={"version": 1, "rules": [], "actions": [], "invariants": []},
    )
    assert seen_packets
    # Discovery-only guarantee: validation/confirmation days (07..10) must NOT be in proposer packet
    assert max(seen_packets[0]["snapshot_days"]) <= "2027-03-06"
    assert proposer.last_summary == "Urgent items are expedited."
    assert v2["version"] == 2
    assert len(report.promoted) == 1


def test_combine_proposers_deduplicates_ids() -> None:
    p1 = CandidateProposal("id-1", "rule", {"rule_id": "r1"}, ["ev-1"])
    p2 = CandidateProposal("id-2", "rule", {"rule_id": "r2"}, ["ev-2"])
    combined = combine_proposers(lambda _: [p1], lambda _: [p1, p2])
    out = combined({})
    assert [p.proposal_id for p in out] == ["id-1", "id-2"]
