"""Edge-case unit tests for the v0.3 Evolution Loop and OCEL 2.0 KG export."""

from __future__ import annotations

from enterpriseharness.evolution import evolve_from_snapshots
from enterpriseharness.world_model import MinimalWorldModel


def _make_synthetic_snapshots() -> dict[str, list[dict]]:
    """Build 15 daily snapshots with overdue -> chase_supplier judgment + process holds."""
    snaps: dict[str, list[dict]] = {}
    for day_idx in range(1, 26):
        day = f"2027-01-{day_idx:02d}"
        po_id = f"PUR-ORD-2027-{day_idx:05d}"
        # Genuine manager judgment on overdue orders
        recs = [
            {
                "canonical_id": f"Mail Message/mail-{day_idx}",
                "business_date": day,
                "payload": {
                    "subject": f"Decision on {po_id}: chase_supplier",
                    "body": f"{po_id} was due yesterday and is overdue; chase supplier.",
                },
            },
            # Process hold (should be EXCLUDED from manager judgment induction!)
            {
                "canonical_id": f"Mail Message/hold-{day_idx}",
                "business_date": day,
                "payload": {
                    "subject": f"Decision on PUR-ORD-2027-9{day_idx:04d}: request_info",
                    "body": "Approval did not name required flag; held by policy.",
                },
            },
        ]
        snaps[day] = recs
    return snaps


def test_evolution_pure_shuffle_and_future_invariance() -> None:
    snaps = _make_synthetic_snapshots()
    rep1 = evolve_from_snapshots(snaps, role="SC_MGR", cutoff_date="2027-01-25")
    assert any(c.rule_id == "evolved_norm_overdue" for c in rep1.promoted_cards)
    # Process holds must be separated and logged
    assert any("process/guardrail holds" in note for note in rep1.observations_only)

    # Shuffle dict insertion order -> byte-identical promoted cards
    reversed_snaps = {k: list(reversed(v)) for k, v in reversed(list(snaps.items()))}
    rep2 = evolve_from_snapshots(reversed_snaps, role="SC_MGR", cutoff_date="2027-01-25")
    assert [c.text for c in rep1.promoted_cards] == [c.text for c in rep2.promoted_cards]

    # Add fake future records > cutoff_date -> byte-identical promoted cards (zero future leakage!)
    with_future = dict(snaps)
    with_future["2027-01-28"] = [
        {
            "canonical_id": "Mail Message/future-999",
            "business_date": "2027-01-28",
            "payload": {"subject": "Decision on PUR-ORD-2027-99999: reject", "body": "overdue reject"},
        }
    ]
    rep3 = evolve_from_snapshots(with_future, role="SC_MGR", cutoff_date="2027-01-25")
    assert [c.text for c in rep1.promoted_cards] == [c.text for c in rep3.promoted_cards]
    assert all(c.learned_at <= "2027-01-25" for c in rep3.promoted_cards)


def test_bitemporal_learned_at_and_retired_card_gating() -> None:
    wm = MinimalWorldModel("test", cutoff_date="2027-02-10")
    # Card backdated valid_from=2027-02-01, but learned_at=2027-02-13 (> cutoff!) -> MUST be hidden!
    wm.add_expert_rule(
        "future_learned", "proc", "leaked rule", valid_from="2027-02-01", learned_at="2027-02-13"
    )
    # Valid card learned on 2027-02-09
    wm.add_expert_rule("valid_rule", "proc", "good v1", valid_from="2027-02-01", learned_at="2027-02-09")
    # Retired card
    wm.add_expert_rule("old_rule", "proc", "stale", valid_from="2027-01-01", learned_at="2027-01-05")
    wm.add_expert_rule(
        "old_rule", "proc", "stale", valid_from="2027-01-01", learned_at="2027-02-08", retired=True
    )

    active_ids = {c.rule_id for c in wm.active_rule_cards()}
    assert active_ids == {"valid_rule"}
