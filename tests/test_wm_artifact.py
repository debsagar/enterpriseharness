from __future__ import annotations

import json
import random
import sqlite3
from pathlib import Path

import pytest

from enterpriseharness.wm_artifact import (
    ActionSpec,
    Invariant,
    WorldModelArtifact,
    build_artifact,
    evaluate_invariant,
    extract_typed_text_events,
    resolve_entity_links,
)
from enterpriseharness.world_model import MinimalWorldModel


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r) for r in rows]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _build_sample_sandbox(
    root: Path,
    *,
    include_future: bool = False,
    shuffle_seed: int | None = None,
    add_hidden_empty: bool = False,
) -> Path:
    orders = [
        {
            "business_date": "2026-03-01",
            "native_id": "PO-0042",
            "canonical_id": "erp/PO-0042",
            "payload": {
                "order_code": "PO-0042",
                "vendor_name": "Acme Corp",
                "account_ref": "0015g00000AbCdE",
                "line_num": "100",
                "status": "Open",
            },
        },
        {
            "business_date": "2026-03-02",
            "native_id": "PO-0043",
            "canonical_id": "erp/PO-0043",
            "payload": {
                "order_code": "PO-0043",
                "vendor_name": "Beta Logistics",
                "account_ref": "0015g00000XyZ12",
                "line_num": "200",
                "status": "Open",
            },
        },
    ]
    messages = [
        {
            "business_date": "2026-03-03",
            "native_id": "MSG-101",
            "canonical_id": "mail/MSG-101",
            "payload": {
                "subject": "Approval for PO-0042 shipment",
                "body": "Finance approved PO-0042 after reviewing credit terms.",
                "sender": "controller@example.test",
                "order_ref": "PO 0042",
                "partner_label": "ACME Corporation",
                "external_id": "0015g00000AbCdEAAV",
                "seq": "100",
            },
        },
        {
            "business_date": "2026-03-04",
            "native_id": "MSG-102",
            "canonical_id": "mail/MSG-102",
            "payload": {
                "subject": "Hold placed on PO-0043",
                "body": "Order PO-0043 is placed on hold pending inspection.",
                "sender": "ops@example.test",
                "order_ref": "PO-0043",
                "partner_label": "Beta Logistics.",
                "external_id": "0015g00000XyZ12AAF",
                "seq": "200",
            },
        },
        {
            "business_date": "2026-03-05",
            "native_id": "MSG-103",
            "canonical_id": "mail/MSG-103",
            "payload": {
                "subject": "Policy update for approvals",
                "body": "Updated policy effective immediately: orders over 50k require escalation.",
                "sender": "policy@example.test",
            },
        },
    ]

    if include_future:
        orders.append(
            {
                "business_date": "2026-03-06",
                "native_id": "PO-9999",
                "canonical_id": "erp/PO-9999",
                "payload": {
                    "order_code": "PO-9999",
                    "vendor_name": "Future Vendor",
                    "account_ref": "0015g00000FuTuR",
                    "status": "Open",
                },
            }
        )
        messages.append(
            {
                "business_date": "2026-03-06",
                "native_id": "MSG-999",
                "canonical_id": "mail/MSG-999",
                "payload": {
                    "subject": "Override granted for PO-9999",
                    "body": "Executive override granted for PO-9999 after cutoff.",
                    "sender": "exec@example.test",
                    "order_ref": "PO 9999",
                },
            }
        )

    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        rng.shuffle(orders)
        rng.shuffle(messages)

    _write_jsonl(root / "erp" / "orders.jsonl", orders)
    _write_jsonl(root / "mail" / "messages.jsonl", messages)

    if add_hidden_empty:
        hidden_path = root / "finance" / "restricted_ledger.jsonl"
        hidden_path.parent.mkdir(parents=True, exist_ok=True)
        hidden_path.write_bytes(b"")

    return root


def test_save_load_diff_rollback_and_immutable_refusal(tmp_path: Path) -> None:
    sb = _build_sample_sandbox(tmp_path / "sb", add_hidden_empty=True)
    wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date="2026-03-05")
    wm.add_expert_rule(
        rule_id="R-001",
        scope="orders",
        text="Require approval before release.",
        valid_from="2026-03-01",
        learned_at="2026-03-02",
        support_count=3,
        evidence_ids=["erp/PO-0042"],
    )

    store_dir = tmp_path / "artifacts"
    assert WorldModelArtifact.load_latest(store_dir) is None

    act1 = ActionSpec(
        name="release_order",
        target_type="order",
        preconditions=["approved"],
        authorized_roles=["finance"],
        observed_side_effects=["status=Released"],
        evidence_ids=["mail/MSG-101"],
        learned_at="2026-03-03",
    )
    inv1 = Invariant(
        invariant_id="INV-1",
        scope="orders",
        description="Status must be Open",
        predicate_kind="field_equals",
        params={"field": "status", "expected": "Open"},
        evidence_ids=["erp/PO-0042"],
        learned_at="2026-03-03",
    )

    v1 = build_artifact(wm, role="OPS", version=1, actions=[act1], invariants=[inv1])
    v1_path = v1.save(store_dir)
    assert v1_path.name == "wm_v1.json"

    # Idempotent save with identical content succeeds.
    assert v1.save(store_dir) == v1_path

    # Overwriting existing version with different content is refused.
    v1_tampered = build_artifact(wm, role="FINANCE", version=1)
    with pytest.raises(FileExistsError):
        v1_tampered.save(store_dir)

    loaded_v1 = WorldModelArtifact.load(v1_path)
    assert loaded_v1 == v1

    # Create v2 with an added rule.
    wm.add_expert_rule(
        rule_id="R-002",
        scope="mail",
        text="Hold orders pending inspection.",
        valid_from="2026-03-04",
        learned_at="2026-03-04",
        support_count=2,
        evidence_ids=["mail/MSG-102"],
    )
    v2 = build_artifact(wm, role="OPS", version=2, parent_version=1, actions=[act1], invariants=[inv1])
    v2.save(store_dir)

    latest = WorldModelArtifact.load_latest(store_dir)
    assert latest is not None
    assert latest.version == 2

    diff = v1.diff(v2)
    assert diff["has_changes"] is True
    assert diff["from_version"] == 1
    assert diff["to_version"] == 2
    assert [r["rule_id"] for r in diff["rules"]["added"]] == ["R-002"]
    assert diff["rules"]["removed"] == []

    # Rollback to v1 appends v3 with v1's content while preserving v1 and v2 on disk.
    v3 = WorldModelArtifact.rollback(store_dir, target_version=1)
    assert v3.version == 3
    assert v3.parent_version == 1
    assert v3.rules == v1.rules
    assert v3.entity_links == v1.entity_links
    assert v3.typed_events == v1.typed_events
    assert (store_dir / "wm_v1.json").exists()
    assert (store_dir / "wm_v2.json").exists()
    assert (store_dir / "wm_v3.json").exists()
    latest_after = WorldModelArtifact.load_latest(store_dir)
    assert latest_after is not None
    assert latest_after.version == 3
    assert v1.diff(v3)["has_changes"] is False


def test_zero_future_leakage(tmp_path: Path) -> None:
    sb_base = _build_sample_sandbox(tmp_path / "base", include_future=False)
    sb_future = _build_sample_sandbox(tmp_path / "future", include_future=True)

    wm_base = MinimalWorldModel.from_jsonl_dir(sb_base, cutoff_date="2026-03-05")
    wm_future = MinimalWorldModel.from_jsonl_dir(sb_future, cutoff_date="2026-03-05")

    for wm in (wm_base, wm_future):
        wm.add_expert_rule(
            rule_id="R-PAST",
            scope="orders",
            text="Valid past rule.",
            valid_from="2026-03-01",
            learned_at="2026-03-03",
            support_count=2,
            evidence_ids=["erp/PO-0042"],
        )
    # Add a future rule only to wm_future; it must be excluded at cutoff 2026-03-05.
    wm_future.add_expert_rule(
        rule_id="R-FUTURE",
        scope="orders",
        text="Future rule learned after cutoff.",
        valid_from="2026-03-06",
        learned_at="2026-03-06",
        support_count=5,
        evidence_ids=["erp/PO-0042"],
    )

    art_base = build_artifact(wm_base, role="ALL", version=1).to_dict()
    art_future = build_artifact(wm_future, role="ALL", version=1).to_dict()
    art_base.pop("created_at")
    art_future.pop("created_at")

    assert json.dumps(art_base, sort_keys=True) == json.dumps(art_future, sort_keys=True)


def test_shuffle_invariance(tmp_path: Path) -> None:
    sb_a = _build_sample_sandbox(tmp_path / "order_a", shuffle_seed=11)
    sb_b = _build_sample_sandbox(tmp_path / "order_b", shuffle_seed=99)

    wm_a = MinimalWorldModel.from_jsonl_dir(sb_a, cutoff_date="2026-03-05")
    wm_b = MinimalWorldModel.from_jsonl_dir(sb_b, cutoff_date="2026-03-05")

    art_a = build_artifact(wm_a)
    art_b = build_artifact(wm_b)

    assert art_a.source_hash == art_b.source_hash
    assert art_a.entity_links == art_b.entity_links
    assert art_a.typed_events == art_b.typed_events


def test_hidden_table_and_fail_closed_invariant_evaluation(tmp_path: Path) -> None:
    sb = _build_sample_sandbox(tmp_path / "hidden_sb", add_hidden_empty=True)
    wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date="2026-03-05")
    art = build_artifact(wm, role="RESTRICTED")

    assert "finance/restricted_ledger.jsonl" in art.hidden_tables

    inv_hidden = Invariant(
        invariant_id="INV-HIDDEN",
        scope="finance",
        description="Credit balance must be >= 0",
        predicate_kind="numeric_min",
        params={"field": "credit_balance", "min": 0, "source_table": "finance/restricted_ledger.jsonl"},
    )
    res_hidden = evaluate_invariant(
        inv_hidden,
        {"credit_balance": 500, "hidden_tables": art.hidden_tables},
    )
    assert res_hidden["status"] == "unknown"
    assert res_hidden["ok"] is None

    # Test all 6 generic predicate kinds (pass, fail, unknown)
    inv_eq = Invariant("INV-EQ", "s", "eq", "field_equals", {"field": "state", "expected": "approved"})
    assert evaluate_invariant(inv_eq, {"state": "approved"})["status"] == "pass"
    assert evaluate_invariant(inv_eq, {"state": "rejected"})["status"] == "fail"
    assert evaluate_invariant(inv_eq, {"state": "UNKNOWN"})["status"] == "unknown"
    assert evaluate_invariant(inv_eq, {})["status"] == "unknown"

    inv_in = Invariant("INV-IN", "s", "in", "field_in", {"field": "tier", "allowed": ["A", "B"]})
    assert evaluate_invariant(inv_in, {"tier": "A"})["status"] == "pass"
    assert evaluate_invariant(inv_in, {"tier": "C"})["status"] == "fail"
    assert evaluate_invariant(inv_in, {"tier": None})["status"] == "unknown"

    inv_min = Invariant("INV-MIN", "s", "min", "numeric_min", {"field": "qty", "min": 10})
    assert evaluate_invariant(inv_min, {"qty": 12})["status"] == "pass"
    assert evaluate_invariant(inv_min, {"qty": 5})["status"] == "fail"
    assert evaluate_invariant(inv_min, {"qty": "UNKNOWN"})["status"] == "unknown"

    inv_max = Invariant("INV-MAX", "s", "max", "numeric_max", {"field": "discount", "max": 0.2})
    assert evaluate_invariant(inv_max, {"discount": 0.15})["status"] == "pass"
    assert evaluate_invariant(inv_max, {"discount": 0.5})["status"] == "fail"
    assert evaluate_invariant(inv_max, {})["status"] == "unknown"

    inv_date = Invariant(
        "INV-DATE",
        "s",
        "not expired",
        "date_not_expired",
        {"field": "expires_on", "as_of": "2026-03-05"},
    )
    assert evaluate_invariant(inv_date, {"expires_on": "2026-03-10"})["status"] == "pass"
    assert evaluate_invariant(inv_date, {"expires_on": "2026-03-01"})["status"] == "fail"
    assert evaluate_invariant(inv_date, {"expires_on": "UNKNOWN"})["status"] == "unknown"

    inv_req = Invariant("INV-REQ", "s", "non-unknown", "requires_non_unknown", {"field": "credit_limit"})
    assert evaluate_invariant(inv_req, {"credit_limit": 10000})["status"] == "pass"
    assert evaluate_invariant(inv_req, {"credit_limit": "UNKNOWN"})["status"] == "unknown"
    assert evaluate_invariant(inv_req, {})["status"] == "unknown"


def test_unified_entity_link_resolver(tmp_path: Path) -> None:
    sb = _build_sample_sandbox(tmp_path / "links_sb")
    wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date="2026-03-05")
    links = resolve_entity_links(wm)

    # Exact match: PO-0043 <-> PO-0043
    exact_matches = [
        lk
        for lk in links
        if lk.match_kind == "exact" and lk.source_id == "PO-0043" and lk.target_id == "PO-0043"
    ]
    assert exact_matches
    assert all(lk.score == 1.0 and lk.status == "active" for lk in exact_matches)

    # Normalized match: "PO-0042" <-> "PO 0042" and "Beta Logistics" <-> "Beta Logistics."
    norm_pairs = {(lk.source_id, lk.target_id) for lk in links if lk.match_kind == "normalized"}
    assert ("PO-0042", "PO 0042") in norm_pairs or ("PO 0042", "PO-0042") in norm_pairs
    assert ("Beta Logistics", "Beta Logistics.") in norm_pairs or (
        "Beta Logistics.",
        "Beta Logistics",
    ) in norm_pairs
    assert all(lk.score == 0.88 and lk.status == "candidate" for lk in links if lk.match_kind == "normalized")

    # 15-vs-18-char alphanumeric ID match (checksum-verified)
    prefix_links = [lk for lk in links if lk.match_kind == "prefix_15"]
    prefix_pairs = {(lk.source_id, lk.target_id) for lk in prefix_links}
    assert ("0015g00000AbCdE", "0015g00000AbCdEAAV") in prefix_pairs or (
        "0015g00000AbCdEAAV",
        "0015g00000AbCdE",
    ) in prefix_pairs
    assert all(lk.score == 0.95 and lk.status == "active" for lk in prefix_links)

    # Fuzzy match: "Acme Corp" <-> "ACME Corporation" -> candidate (< 0.9), never active
    fuzzy_links = [lk for lk in links if lk.match_kind == "fuzzy"]
    fuzzy_pairs = {(lk.source_id, lk.target_id) for lk in fuzzy_links}
    assert ("Acme Corp", "ACME Corporation") in fuzzy_pairs or (
        "ACME Corporation",
        "Acme Corp",
    ) in fuzzy_pairs
    assert all(lk.score < 0.9 and lk.status == "candidate" for lk in fuzzy_links)

    # Pure numeric IDs ("100", "200") must NOT produce entity links.
    assert not any(lk.source_id in ("100", "200") or lk.target_id in ("100", "200") for lk in links)


def test_typed_text_event_extraction(tmp_path: Path) -> None:
    sb = _build_sample_sandbox(tmp_path / "events_sb")
    wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date="2026-03-05")
    events = extract_typed_text_events(wm)

    by_source = {e.source_id: e for e in events}
    assert "mail/MSG-101" in by_source
    assert by_source["mail/MSG-101"].event_type == "approval"
    assert by_source["mail/MSG-101"].actor == "controller@example.test"
    assert "PO-0042" in by_source["mail/MSG-101"].target_entities

    assert "mail/MSG-102" in by_source
    assert by_source["mail/MSG-102"].event_type == "hold"
    assert "PO-0043" in by_source["mail/MSG-102"].target_entities

    assert "mail/MSG-103" in by_source
    assert by_source["mail/MSG-103"].event_type == "policy_update"

    # Every extracted event must have a verifiable source_id and date <= cutoff.
    for ev in events:
        assert wm.verify_citations([ev.source_id])["ok"]
        assert ev.date <= "2026-03-05"


@pytest.mark.parametrize(
    ("label", "path_str", "kind", "cutoff"),
    [
        (
            "norvale_sandbox",
            "/data/enterprise/enterpriseharness/benchmarks/type3_prospective/sandboxes/T3-0001",
            "jsonl",
            "2027-02-12",
        ),
        (
            "bpi2019_sqlite",
            "/data/enterprise/ontology-bench/data/bpi2019_typed.db",
            "sqlite",
            None,
        ),
        (
            "crmarena_sqlite",
            "/data/enterprise/enterpriseharness/external_benchmarks/crmarena_pro/snapshot/crmarena_b2b.sqlite",
            "sqlite",
            None,
        ),
    ],
)
def test_three_dataset_offline_portability_smoke(
    tmp_path: Path,
    label: str,
    path_str: str,
    kind: str,
    cutoff: str | None,
) -> None:
    src = Path(path_str)
    if not src.exists():
        pytest.skip(f"Local dataset not present: {src}")

    if kind == "jsonl":
        wm = MinimalWorldModel.from_jsonl_dir(src, cutoff_date=cutoff)
    else:
        wm = MinimalWorldModel.from_sqlite(src, cutoff_date=cutoff, max_rows_per_table=1500)

    art = build_artifact(wm, role="ALL", version=1)
    saved = art.save(tmp_path / label)
    reloaded = WorldModelArtifact.load(saved)

    assert reloaded == art
    assert reloaded.metadata["visible_tables"] > 0
    assert all(lk.status == ("active" if lk.score >= 0.9 else "candidate") for lk in reloaded.entity_links)
    for ev in reloaded.typed_events:
        assert wm.verify_citations([ev.source_id])["ok"]
        if cutoff:
            assert ev.date <= cutoff


def test_sqlite_event_time_eventdate_and_undated_fail_closed(tmp_path: Path) -> None:
    db = tmp_path / "bpi_like.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE events (id TEXT, event_time TEXT, activity TEXT)")
    conn.execute("CREATE TABLE audit (id TEXT, EventDate TEXT, note TEXT)")
    conn.execute("CREATE TABLE undated (id TEXT, label TEXT)")
    conn.executemany(
        "INSERT INTO events VALUES (?, ?, ?)",
        [
            ("EV-1", "2019-01-15T10:00:00", "Create PO"),
            ("EV-2", "", "Missing timestamp"),
        ],
    )
    conn.executemany(
        "INSERT INTO audit VALUES (?, ?, ?)",
        [
            ("AU-1", "2019-02-01", "Checked"),
        ],
    )
    conn.executemany(
        "INSERT INTO undated VALUES (?, ?)",
        [
            ("UN-1", "No date column at all"),
        ],
    )
    conn.commit()
    conn.close()

    wm = MinimalWorldModel.from_sqlite(db, cutoff_date="1900-01-01")
    total_rows = sum(len(rows) for rows in wm.tables.values())
    assert total_rows == 0
    assert wm.dropped_future == 2
    assert wm.quarantined_undated == 2


def test_modified_after_cutoff_is_dropped(tmp_path: Path) -> None:
    db = tmp_path / "mutated.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE orders (id TEXT, created_at TEXT, modified TEXT, status TEXT)")
    conn.executemany(
        "INSERT INTO orders VALUES (?, ?, ?, ?)",
        [
            ("ORD-SAFE", "2026-03-01", "2026-03-05", "Open"),
            ("ORD-LEAK", "2026-03-01", "2026-06-01", "Closed"),
        ],
    )
    conn.commit()
    conn.close()

    wm_sql = MinimalWorldModel.from_sqlite(db, cutoff_date="2026-03-10")
    assert [r["id"] for r in wm_sql.tables["orders"]] == ["ORD-SAFE"]
    assert wm_sql.dropped_future == 1

    sb = tmp_path / "mutated_jsonl"
    _write_jsonl(
        sb / "erp" / "orders.jsonl",
        [
            {
                "business_date": "2026-03-01",
                "native_id": "ORD-SAFE",
                "payload": {"modified": "2026-03-05", "status": "Open"},
            },
            {
                "business_date": "2026-03-01",
                "native_id": "ORD-LEAK",
                "payload": {"modified": "2026-06-01", "status": "Closed"},
            },
        ],
    )
    wm_jsonl = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date="2026-03-10")
    assert [r["_primary_id"] for r in wm_jsonl.tables["erp.orders"]] == ["ORD-SAFE"]
    assert wm_jsonl.dropped_future == 1


def test_future_only_jsonl_file_not_in_hidden_tables(tmp_path: Path) -> None:
    sb = tmp_path / "future_only_sb"
    _write_jsonl(
        sb / "erp" / "past_orders.jsonl",
        [{"business_date": "2026-03-01", "native_id": "PO-1", "payload": {"status": "Open"}}],
    )
    _write_jsonl(
        sb / "erp" / "future_only.jsonl",
        [{"business_date": "2026-04-01", "native_id": "PO-9", "payload": {"status": "Open"}}],
    )
    empty_file = sb / "finance" / "truly_hidden.jsonl"
    empty_file.parent.mkdir(parents=True, exist_ok=True)
    empty_file.write_bytes(b"")

    wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date="2026-03-10")
    art = build_artifact(wm)
    assert "finance/truly_hidden.jsonl" in art.hidden_tables
    assert "erp/future_only.jsonl" not in art.hidden_tables
    assert "erp.future_only" not in wm.tables


def test_safe_entity_link_resolution_regressions(tmp_path: Path) -> None:
    sb = tmp_path / "safe_links"
    _write_jsonl(
        sb / "a" / "left.jsonl",
        [
            {
                "business_date": "2026-03-01",
                "native_id": "L-1",
                "payload": {
                    "inv_code": "INV-1-12",
                    "po_code": "PO-1.5",
                    "sf_case": "0015g00000AbCdE",
                    "sf_bogus": "0015g00000XyZ12",
                    "city": "London",
                    "country": "UK",
                },
            }
        ],
    )
    _write_jsonl(
        sb / "b" / "right.jsonl",
        [
            {
                "business_date": "2026-03-01",
                "native_id": "R-1",
                "payload": {
                    "inv_code": "INV-11-2",
                    "po_code": "PO-15",
                    "sf_case": "0015g00000abcde",
                    "sf_bogus": "0015g00000XyZ12ZZZ",
                    "city": "London",
                    "country": "UK",
                },
            }
        ],
    )

    wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date="2026-03-10")
    links = resolve_entity_links(wm)
    active_pairs = {(lk.source_id, lk.target_id) for lk in links if lk.status == "active"}
    all_pairs = {(lk.source_id, lk.target_id) for lk in links}

    forbidden = [
        ("INV-1-12", "INV-11-2"),
        ("PO-1.5", "PO-15"),
        ("0015g00000AbCdE", "0015g00000abcde"),
        ("0015g00000XyZ12", "0015g00000XyZ12ZZZ"),
        ("London", "London"),
        ("UK", "UK"),
    ]
    for left_val, right_val in forbidden:
        assert (left_val, right_val) not in active_pairs
        assert (right_val, left_val) not in active_pairs
        assert (left_val, right_val) not in all_pairs
        assert (right_val, left_val) not in all_pairs


def test_typed_text_event_negation_guard(tmp_path: Path) -> None:
    sb = tmp_path / "neg_events"
    _write_jsonl(
        sb / "mail" / "messages.jsonl",
        [
            {
                "business_date": "2026-03-02",
                "native_id": "M-1",
                "canonical_id": "mail/M-1",
                "payload": {"subject": "Status", "body": "Order PO-100 was never approved by finance."},
            },
            {
                "business_date": "2026-03-02",
                "native_id": "M-2",
                "canonical_id": "mail/M-2",
                "payload": {"subject": "Status", "body": "Order PO-101 cannot be approved at this time."},
            },
            {
                "business_date": "2026-03-02",
                "native_id": "M-3",
                "canonical_id": "mail/M-3",
                "payload": {"subject": "Status", "body": "Order PO-102 can't be approved without review."},
            },
            {
                "business_date": "2026-03-02",
                "native_id": "M-4",
                "canonical_id": "mail/M-4",
                "payload": {"subject": "Status", "body": "Order PO-103 is not yet approved."},
            },
            {
                "business_date": "2026-03-02",
                "native_id": "M-5",
                "canonical_id": "mail/M-5",
                "payload": {"subject": "Status", "body": "Order PO-104 shipped without approval."},
            },
        ],
    )
    wm = MinimalWorldModel.from_jsonl_dir(sb, cutoff_date="2026-03-10")
    events = extract_typed_text_events(wm)
    assert not any(ev.event_type == "approval" for ev in events)


def test_evaluate_invariant_normalized_hidden_table_names() -> None:
    inv_path = Invariant(
        invariant_id="INV-NORM-1",
        scope="finance",
        description="Credit balance >= 0",
        predicate_kind="numeric_min",
        params={"field": "credit_balance", "min": 0, "source_table": "a/CreditLedger.jsonl"},
    )
    res1 = evaluate_invariant(inv_path, {"credit_balance": 100, "hidden_tables": ["CreditLedger"]})
    assert res1["status"] == "unknown"
    assert res1["ok"] is None

    inv_dotted = Invariant(
        invariant_id="INV-NORM-2",
        scope="finance",
        description="Credit balance >= 0",
        predicate_kind="numeric_min",
        params={"field": "credit_balance", "min": 0, "source_table": "a.CreditLedger"},
    )
    res2 = evaluate_invariant(
        inv_dotted,
        {"credit_balance": 100, "hidden_tables": ["a/CreditLedger.jsonl"]},
    )
    assert res2["status"] == "unknown"
    assert res2["ok"] is None


def test_artifact_rule_version_child_parent_hash_and_action_required_tables(tmp_path: Path) -> None:
    sb1 = tmp_path / "sb1"
    sb2 = tmp_path / "sb2"
    _write_jsonl(
        sb1 / "erp" / "orders.jsonl",
        [
            {
                "business_date": "2026-03-01",
                "native_id": "PO-1",
                "payload": {"items": [{"sku": "SKU-1", "qty": 5}]},
            },
            {
                "business_date": "2026-03-01",
                "native_id": "PO-2",
                "payload": {"items": [{"sku": "SKU-2", "qty": 5}]},
            },
        ],
    )
    # Swap child rows between parents so only _parent_id differs on child table rows
    _write_jsonl(
        sb2 / "erp" / "orders.jsonl",
        [
            {
                "business_date": "2026-03-01",
                "native_id": "PO-1",
                "payload": {"items": [{"sku": "SKU-2", "qty": 5}]},
            },
            {
                "business_date": "2026-03-01",
                "native_id": "PO-2",
                "payload": {"items": [{"sku": "SKU-1", "qty": 5}]},
            },
        ],
    )

    wm1 = MinimalWorldModel.from_jsonl_dir(sb1, cutoff_date="2026-03-10")
    wm2 = MinimalWorldModel.from_jsonl_dir(sb2, cutoff_date="2026-03-10")
    wm1.add_expert_rule("R-VER", "orders", "v1", valid_from="2026-03-01")
    wm1.add_expert_rule("R-VER", "orders", "v2", valid_from="2026-03-02")

    act = ActionSpec(
        name="release",
        target_type="order",
        required_tables=["erp/orders.jsonl"],
    )
    art1 = build_artifact(wm1, actions=[act])
    art2 = build_artifact(wm2, actions=[act])

    assert art1.rules[0]["version"] == 2
    assert art1.source_hash != art2.source_hash
    assert art1.actions[0].required_tables == ["erp/orders.jsonl"]

    # Backward compatibility: ActionSpec.from_dict without required_tables defaults to []
    legacy = ActionSpec.from_dict({"name": "legacy_act", "target_type": "order"})
    assert legacy.required_tables == []
