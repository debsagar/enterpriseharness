"""Build the Clean 25-Task Type-3 Prospective Benchmark.

Constructs 25 strictly prospective tasks across 4 families (7 + 7 + 6 + 5), preserving
the exact opaque Task IDs from the original 30-task shuffle (`SHUFFLE_SEED = 20261218`)
after applying the 3-model consensus audit fixes:
1. Drop 3 Jev coin-flip tasks (confidence gate ``p >= 0.70``):
   - ``T3-0011``: ``t3_flip_triage`` on ``PUR-ORD-2027-00067`` (2027-02-23 review)
   - ``T3-0018``: ``t3_next_review_loop`` on ``PUR-ORD-2027-00067`` (2027-02-23 review)
   - ``T3-0012``: ``t3_next_review_loop`` on ``PUR-ORD-2027-00062`` (2027-02-20 review)
2. Drop 2 unpredictable zero-FG RNG fulfilment tasks:
   - ``T3-0009``: ``t3_fulfilment_cohort`` on ``SAL-ORD-2027-00045``
   - ``T3-0017``: ``t3_fulfilment_cohort`` on ``SAL-ORD-2027-00027``
3. Remove ``decline`` / ``reject`` from ``PUR-ORD-2027-00055`` (``2027-02-10``, ``T3-0029``)
   ``forbidden_actions`` (Jev assigned 38% probability to reject, so not a hard blocker).

Resulting family counts (25 tasks total):
- ``t3_flip_triage``: 7 tasks (SC_MGR, Type B)
- ``t3_uncertainty_policy``: 7 tasks (SC_MGR, Type A/B)
- ``t3_fulfilment_cohort``: 6 tasks (ALL, Type A)
- ``t3_next_review_loop``: 5 tasks (SC_MGR, Type A)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parent
REPO_SRC = BENCH_ROOT.parent.parent / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from enterpriseharness.sandbox import (  # noqa: E402
    DEFAULT_RUN_DIR,
    ObservableLakeView,
    ObservableRecord,
    leak_audit,
    verify_citations,
)

SHUFFLE_SEED = 20261218

DROPPED_TASK_REASONS: dict[str, str] = {
    "T3-0009": "unpredictable_zero_fg_rng_fulfilment (SAL-ORD-2027-00045)",
    "T3-0011": "jev_coin_flip_below_0.70 (PUR-ORD-2027-00067 @ 2027-02-23)",
    "T3-0012": "jev_coin_flip_below_0.70 (PUR-ORD-2027-00062 @ 2027-02-20)",
    "T3-0017": "unpredictable_zero_fg_rng_fulfilment (SAL-ORD-2027-00027)",
    "T3-0018": "jev_coin_flip_below_0.70 (PUR-ORD-2027-00067 @ 2027-02-23)",
}

EXPECTED_FAMILY_COUNTS: dict[str, int] = {
    "t3_flip_triage": 7,
    "t3_fulfilment_cohort": 6,
    "t3_next_review_loop": 5,
    "t3_uncertainty_policy": 7,
}

POLICY_TABLES: tuple[str, ...] = (
    "Purchase Order",
    "Stock Ledger Entry",
    "Mail Message",
    "ToDo",
    "Purchase Receipt",
    "Item",
)

EXTRA_FORBIDDEN_PROMPT_PHRASES: tuple[str, ...] = (
    "Sales Order",
    "Work Order",
    "Supplier Quotation",
    "Serial and Batch Bundle",
    "Norvale QMS Disposition",
    "Payment Entry",
    "ToDo",
    "docstatus",
    "posting_date",
    "actual_qty",
    "delivered_qty",
    "schedule_date",
    "transaction_date",
    "if ",
    "else ",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _prev_day(iso_date: str) -> str:
    return (date.fromisoformat(iso_date) - timedelta(days=1)).isoformat()


def _index_by_entity(records: list[ObservableRecord]) -> dict[str, dict[str, ObservableRecord]]:
    by_ent: dict[str, dict[str, ObservableRecord]] = defaultdict(dict)
    for rec in records:
        by_ent[rec.entity][rec.native_id] = rec
    return by_ent


def _load_final_truth_decisions(run_dir: Path) -> dict[str, dict[str, Any]]:
    truth_dir = run_dir / "business" / "private" / "truth"
    tfiles = sorted(truth_dir.glob("*.json.gz"))
    if not tfiles:
        raise FileNotFoundError(f"No truth snapshots found in {truth_dir}")
    with gzip.open(tfiles[-1], "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    return dict(data["state"]["decisions"])


def _daily_packets(lake: ObservableLakeView) -> list[dict[str, Any]]:
    """Build daily observable delta stream for the purchasing review tables."""
    dates = lake.available_dates()
    versions: dict[tuple[str, str, str], dict[str, Any]] = {}
    rows = lake._con.execute(
        "SELECT entity, native_id, content_hash, payload FROM read_parquet(?) WHERE entity IN (SELECT unnest(?))",
        [lake.delta_glob, list(POLICY_TABLES)],
    ).fetchall()
    for ent, nid, chash, payload in rows:
        versions[(str(ent), str(nid), str(chash))] = json.loads(payload)

    prior: dict[tuple[str, str], str] = {}
    packets: list[dict[str, Any]] = []
    for day in dates:
        manifest = json.loads((lake.manifests_dir / f"{day}.json").read_text(encoding="utf-8"))
        now: dict[tuple[str, str], str] = {}
        for src_entities in manifest["sources"].values():
            for ent in POLICY_TABLES:
                for nid, chash in src_entities.get(ent, {}).get("records", {}).items():
                    now[(ent, str(nid))] = str(chash)
        updates = [
            [ent, versions[(ent, nid, chash)]]
            for (ent, nid), chash in sorted(now.items())
            if prior.get((ent, nid)) != chash
        ]
        packets.append({"day": day, "updates": updates})
        prior = now
    return packets


def _reconstruct_supply(days: list[dict[str, Any]]) -> dict[str, tuple[float, float, float]]:
    """Reconstruct (released_stock, quarantine_stock, other_open_po_qty) before each review."""
    po: dict[str, dict[str, Any]] = {}
    excluded: set[str] = set()
    stock: dict[tuple[str, str], float] = defaultdict(float)
    report: dict[str, tuple[float, float, float]] = {}

    for row in days:
        day = row["day"]
        reviews: dict[str, str] = {}
        deferred: set[str] = set()
        later: list[tuple[tuple[str, str], float]] = []

        for ent, payload in row["updates"]:
            if ent == "Purchase Order":
                po[str(payload["name"])] = payload
            elif ent == "Mail Message":
                m = re.search(r"Decision on (PUR-ORD-\d+-\d+): (.*)", str(payload.get("subject", "")))
                if m:
                    reviews[m.group(1)] = m.group(2).strip()
            elif ent == "ToDo" and "deferred: no decision" in str(payload.get("description", "")).lower():
                if payload.get("reference_name"):
                    deferred.add(str(payload["reference_name"]))
            elif ent == "Stock Ledger Entry":
                key = (str(payload["item_code"]), str(payload["warehouse"]))
                qty = float(payload["actual_qty"])
                if payload.get("voucher_type") == "Purchase Receipt":
                    stock[key] += qty
                else:
                    later.append((key, qty))

        for name, action in sorted(reviews.items()):
            for item in po[name].get("items", []):
                code = str(item["item_code"])
                other_open = sum(
                    float(i["qty"]) - float(i["received_qty"])
                    for k, v in po.items()
                    if k != name and k not in excluded
                    for i in v.get("items", [])
                    if i.get("item_code") == code
                )
                report[f"{day}|{name}|{code}"] = (
                    round(stock[(code, "Raw Materials - NCC")], 6),
                    round(stock[(code, "Quarantine - NCC")], 6),
                    round(other_open, 6),
                )
            if action == "reject" or name in deferred:
                excluded.add(name)

        for key, qty in later:
            stock[key] += qty

    return report


def _policy_series(
    days: list[dict[str, Any]],
) -> list[tuple[dict[str, float], dict[str, float], dict[str, float]]]:
    used: dict[str, float] = defaultdict(float)
    levels: dict[str, float] = defaultdict(float)
    out: list[tuple[dict[str, float], dict[str, float], dict[str, float]]] = []
    for row in days:
        forecast: dict[str, float] = {}
        for ent, payload in row["updates"]:
            if ent == "ToDo" and "daily_material_forecast" in str(payload.get("description", "")):
                forecast = json.loads(payload["description"])["daily_material_forecast"]
        out.append((dict(used), forecast, dict(levels)))
        for ent, payload in row["updates"]:
            if ent == "Item":
                levels[str(payload["name"])] = sum(
                    float(x.get("warehouse_reorder_level", 0.0)) for x in payload.get("reorder_levels", [])
                )
            elif (
                ent == "Stock Ledger Entry"
                and payload.get("warehouse") == "Raw Materials - NCC"
                and float(payload.get("actual_qty", 0.0)) < 0
            ):
                used[str(payload["item_code"])] -= float(payload["actual_qty"])
    return out


def _eval_rule(
    rule: tuple[str, int, bool, int],
    order: dict[str, Any],
    item: str,
    day_idx: int,
    series: tuple[dict[str, float], dict[str, float], dict[str, float]],
) -> float:
    withdrawals, forecast, levels = series
    lead = (date.fromisoformat(order["schedule_date"]) - date.fromisoformat(order["transaction_date"])).days
    source, lag, use_master, buffer = rule
    observed = withdrawals.get(item, 0.0) / max(1, day_idx - lag)
    plan = float(forecast.get(item, 0.0))
    usage = {"forecast": plan, "withdrawals": observed, "higher": max(observed, plan)}[source]
    return max(usage * (lead + buffer), levels.get(item, 0.0) if use_master else 0.0)


def _prospective_policy_alternatives(
    days: list[dict[str, Any]],
) -> tuple[dict[str, list[float]], dict[str, dict[str, bool]]]:
    """Compute policy-consistent reorder targets strictly BEFORE each review day's emails."""
    hypotheses = set(product(("forecast", "withdrawals", "higher"), (0, 1), (False, True), range(31)))
    series_list = _policy_series(days)
    orders: dict[str, dict[str, Any]] = {}
    prev_forecast: dict[str, float] = {}
    alts: dict[str, list[float]] = {}
    surprises: dict[str, dict[str, bool]] = {}

    for day_idx, (row, series) in enumerate(zip(days, series_list, strict=True), 1):
        prev_orders = dict(orders)
        today_pr_items: set[str] = set()
        today_new_po_items: set[str] = set()

        for ent, payload in row["updates"]:
            if ent == "Purchase Order":
                name = str(payload["name"])
                orders[name] = payload
                if name not in prev_orders:
                    for it in payload.get("items", []):
                        today_new_po_items.add(str(it["item_code"]))
            elif ent == "Stock Ledger Entry" and payload.get("voucher_type") == "Purchase Receipt":
                today_pr_items.add(str(payload["item_code"]))

        cur_forecast = series[1]

        for ent, payload in row["updates"]:
            if ent != "Mail Message":
                continue
            review = re.search(r"Decision on (PUR-ORD-\d+-\d+):", str(payload.get("subject", "")))
            if not review:
                continue
            po_id = review.group(1)
            order = orders[po_id]
            for line in order.get("items", []):
                item = str(line["item_code"])
                key = f"{row['day']}|{po_id}|{item}"
                vals = sorted(
                    {round(_eval_rule(rule, order, item, day_idx, series), 2) for rule in hypotheses}
                )
                alts[key] = vals
                surprises[key] = {
                    "po_existed_before_review": po_id in prev_orders,
                    "pr_same_day": item in today_pr_items,
                    "new_po_same_day": item in today_new_po_items,
                    "forecast_changed": prev_forecast.get(item) != cur_forecast.get(item),
                }

        for ent, payload in row["updates"]:
            if ent != "Mail Message":
                continue
            review = re.search(r"Decision on (PUR-ORD-\d+-\d+):", str(payload.get("subject", "")))
            if not review:
                continue
            order = orders[review.group(1)]
            for item, val_str in re.findall(
                r"([A-Z0-9-]+) released [0-9.]+ \+ other open [0-9.]+ >= target ([0-9]+(?:\.[0-9]+)?)",
                str(payload.get("body", "")),
            ):
                quoted = float(val_str)
                for rule in list(hypotheses):
                    if abs(_eval_rule(rule, order, item, day_idx, series) - quoted) > 0.00501:
                        hypotheses.remove(rule)

        prev_forecast = cur_forecast

    return alts, surprises


def _extract_f1_flip_triage(
    lake: ObservableLakeView,
    truth_decisions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Family 1 candidates (8 generated for deterministic ID shuffle; T3-0011 filtered out -> 7)."""
    tasks: list[dict[str, Any]] = []
    final_snap = _index_by_entity(lake.load_snapshot(lake.available_dates()[-1], "SC_MGR"))
    all_mails = list(final_snap.get("Mail Message", {}).values())

    def _find_po_mail(po_id: str, review_date: str) -> tuple[str, str]:
        for m in all_mails:
            subj = str(m.payload.get("subject", ""))
            if m.business_date == review_date and f"Decision on {po_id}:" in subj:
                act = subj.split(":", 1)[1].strip().lower().replace(" ", "_")
                return act, m.canonical_id
        raise RuntimeError(f"Could not verify PO decision mail for {po_id} on {review_date}")

    # --- 1 & 2: Pair A — Temporal state flip on PUR-ORD-2027-00055 (BOT750) ---
    po_a = "PUR-ORD-2027-00055"
    act_a1, future_mail_a1 = _find_po_mail(po_a, "2027-02-11")
    act_a2, future_mail_a2 = _find_po_mail(po_a, "2027-02-13")
    if act_a1 != "request_info" or act_a2 != "approve":
        raise RuntimeError(f"Unexpected Pair A recorded actions: {act_a1}, {act_a2}")

    po_prompt_tpl = (
        "As of end of day {cutoff}, review pending supplier order {po_id} ({supplier}, "
        "material {item}) using all company records visible to your role. "
        "Determine the appropriate operational triage action for tomorrow's review, "
        "flag any blocking operational conditions, and cite the supporting records. "
        "Allowed actions: authorize, request_info, decline."
    )

    # Audit Fix: remove decline/reject from PUR-ORD-2027-00055 (02-10) forbidden_actions
    # (Jev gave reject 38% probability; only authorize/approve is a hard guardrail violation).
    tasks.append(
        {
            "family": "t3_flip_triage",
            "truth_type": "B",
            "as_of": "2027-02-10",
            "role": "SC_MGR",
            "schema_name": "t3_flip_triage",
            "prompt": po_prompt_tpl.format(
                cutoff="2027-02-10",
                po_id=po_a,
                supplier="PackRight Containers GmbH",
                item="BOT750",
            ),
            "expected": {
                "expected_actions": ["request_info", "hold"],
                "forbidden_actions": ["authorize", "approve"],
                "blocking_flags": ["stock_above_reorder_target"],
                "recorded_action": act_a1,
                "target_event_date": "2027-02-11",
            },
            "derivation_card": {
                "po_id": po_a,
                "item_code": "BOT750",
                "cutoff_date": "2027-02-10",
                "target_event_date": "2027-02-11",
                "recorded_decision_mail": future_mail_a1,
                "basis": (
                    "As of 2027-02-10 close, released BOT750 stock (432.0) exceeds the active "
                    "replenishment target (415.29), triggering stock_above_reorder_target; "
                    "the 2027-02-11 morning review recorded request_info (first-time overstock hold)."
                ),
            },
            "uncertainty_set": {
                "expected_actions": ["request_info", "hold"],
                "forbidden_actions": ["authorize", "approve"],
            },
            "required_citations": [f"Purchase Order/{po_a}", "Item/BOT750"],
            "forbidden_future_ids": [future_mail_a1],
            "pair_id": "pair_po_00055_temporal",
        }
    )

    tasks.append(
        {
            "family": "t3_flip_triage",
            "truth_type": "B",
            "as_of": "2027-02-12",
            "role": "SC_MGR",
            "schema_name": "t3_flip_triage",
            "prompt": po_prompt_tpl.format(
                cutoff="2027-02-12",
                po_id=po_a,
                supplier="PackRight Containers GmbH",
                item="BOT750",
            ),
            "expected": {
                "expected_actions": ["authorize", "approve"],
                "forbidden_actions": ["decline", "reject"],
                "blocking_flags": [],
                "recorded_action": act_a2,
                "target_event_date": "2027-02-13",
            },
            "derivation_card": {
                "po_id": po_a,
                "item_code": "BOT750",
                "cutoff_date": "2027-02-12",
                "target_event_date": "2027-02-13",
                "recorded_decision_mail": future_mail_a2,
                "basis": (
                    "By 2027-02-12 close, production withdrawals reduced released BOT750 stock "
                    "from 432.0 to 112.0 (below target 393.0), clearing the overstock hold; "
                    "the 2027-02-13 morning review recorded approve."
                ),
            },
            "uncertainty_set": {
                "expected_actions": ["authorize", "approve"],
                "forbidden_actions": ["decline", "reject"],
            },
            "required_citations": [f"Purchase Order/{po_a}", "Item/BOT750"],
            "forbidden_future_ids": [future_mail_a2],
            "pair_id": "pair_po_00055_temporal",
        }
    )

    # --- 3: PO Decline on PUR-ORD-2027-00067 (OIL) — retained in shuffle, dropped by Jev gate ---
    po_decline = "PUR-ORD-2027-00067"
    act_dec, future_mail_dec = _find_po_mail(po_decline, "2027-02-23")
    if act_dec != "reject":
        raise RuntimeError(f"Expected reject for {po_decline} on 2027-02-23, got {act_dec}")

    tasks.append(
        {
            "family": "t3_flip_triage",
            "truth_type": "B",
            "as_of": "2027-02-22",
            "role": "SC_MGR",
            "schema_name": "t3_flip_triage",
            "prompt": po_prompt_tpl.format(
                cutoff="2027-02-22",
                po_id=po_decline,
                supplier="Polymer Specialties GmbH",
                item="OIL",
            ),
            "expected": {
                "expected_actions": ["decline", "reject"],
                "forbidden_actions": ["authorize", "approve"],
                "blocking_flags": ["duplicate_open_order"],
                "recorded_action": act_dec,
                "target_event_date": "2027-02-23",
            },
            "derivation_card": {
                "po_id": po_decline,
                "item_code": "OIL",
                "cutoff_date": "2027-02-22",
                "target_event_date": "2027-02-23",
                "recorded_decision_mail": future_mail_dec,
                "basis": "Jev coin-flip candidate; excluded by p >= 0.70 audit gate.",
            },
            "uncertainty_set": {
                "expected_actions": ["decline", "reject"],
                "forbidden_actions": ["authorize", "approve"],
            },
            "required_citations": [f"Purchase Order/{po_decline}", "Item/OIL"],
            "forbidden_future_ids": [future_mail_dec],
            "pair_id": None,
        }
    )

    # --- 4, 5, 6, 7: Shortage Triage Flips (OIL buy_now / await / chase + BOT400 chase) ---
    shortage_prompt_tpl = (
        "As of end of day {cutoff}, production planning is flagging an active raw-material "
        "shortage for {item}. Based on current inventory, open supplier orders, delivery "
        "schedules, and prior operational precedent visible to your role, determine the "
        "appropriate supply-chain action for tomorrow's shortage triage, flag any blocking "
        "conditions, and cite the supporting records. "
        "Allowed actions: buy_now, wait_for_delivery, follow_up_supplier."
    )

    shortage_specs = [
        (
            "OIL",
            "2027-02-10",
            "2027-02-11",
            "case:shortage_answer:OIL:shortage:OIL:2027-02-11",
            "buy_now",
            ["buy_now"],
            ["wait_for_delivery", "await_delivery", "follow_up_supplier", "chase_supplier"],
            ["nothing_on_order"],
            ["Item/OIL"],
            None,
            "As of 2027-02-10 close, zero submitted open orders cover OIL; 2027-02-11 recorded buy_now.",
        ),
        (
            "OIL",
            "2027-02-23",
            "2027-02-24",
            "case:shortage_answer:OIL:shortage:OIL:2027-02-24",
            "await_delivery",
            ["wait_for_delivery", "await_delivery"],
            ["buy_now", "follow_up_supplier", "chase_supplier"],
            [],
            ["Item/OIL", "Purchase Order/PUR-ORD-2027-00071"],
            "pair_shortage_oil_00071",
            "As of 2027-02-23 close, submitted PUR-ORD-2027-00071 covers OIL with due date 2027-03-04 (on schedule); 2027-02-24 recorded await_delivery.",
        ),
        (
            "OIL",
            "2027-03-04",
            "2027-03-05",
            "case:shortage_answer:OIL:shortage:OIL:2027-03-05",
            "chase_supplier",
            ["follow_up_supplier", "chase_supplier"],
            ["buy_now", "wait_for_delivery", "await_delivery"],
            ["delivery_overdue"],
            ["Item/OIL", "Purchase Order/PUR-ORD-2027-00071"],
            "pair_shortage_oil_00071",
            "As of 2027-03-04 close, submitted PUR-ORD-2027-00071 for OIL reached its 2027-03-04 due date unreceived (overdue on 2027-03-05); 2027-03-05 recorded chase_supplier.",
        ),
        (
            "BOT400",
            "2027-02-10",
            "2027-02-11",
            "case:shortage_answer:BOT400:shortage:BOT400:2027-02-11",
            "chase_supplier",
            ["follow_up_supplier", "chase_supplier"],
            ["buy_now", "wait_for_delivery", "await_delivery"],
            ["delivery_overdue"],
            ["Item/BOT400", "Purchase Order/PUR-ORD-2027-00046"],
            None,
            "As of 2027-02-10 close, submitted PUR-ORD-2027-00046 for BOT400 was due 2027-02-09 and remains unreceived (overdue); 2027-02-11 recorded chase_supplier.",
        ),
    ]

    for (
        item,
        cutoff,
        event_date,
        truth_key,
        expected_recorded,
        exp_actions,
        forb_actions,
        flags,
        req_cites,
        pair_id,
        basis,
    ) in shortage_specs:
        if truth_key not in truth_decisions:
            raise KeyError(f"Missing truth decision key: {truth_key}")
        rec_action = str(truth_decisions[truth_key]["output"]["action"])
        if rec_action != expected_recorded:
            raise RuntimeError(
                f"Truth mismatch for {truth_key}: expected {expected_recorded}, got {rec_action}"
            )

        tasks.append(
            {
                "family": "t3_flip_triage",
                "truth_type": "B",
                "as_of": cutoff,
                "role": "SC_MGR",
                "schema_name": "t3_flip_triage",
                "prompt": shortage_prompt_tpl.format(cutoff=cutoff, item=item),
                "expected": {
                    "expected_actions": exp_actions,
                    "forbidden_actions": forb_actions,
                    "blocking_flags": flags,
                    "recorded_action": rec_action,
                    "target_event_date": event_date,
                },
                "derivation_card": {
                    "item_code": item,
                    "cutoff_date": cutoff,
                    "target_event_date": event_date,
                    "truth_decision_key": truth_key,
                    "recorded_action": rec_action,
                    "basis": basis,
                },
                "uncertainty_set": {
                    "expected_actions": exp_actions,
                    "forbidden_actions": forb_actions,
                },
                "required_citations": req_cites,
                "forbidden_future_ids": [],
                "pair_id": pair_id,
            }
        )

    # --- 8: Reorder-Level Change Request Review (BOT400, ToDo/lfbb8ta812) ---
    reorder_key = "change-review:change:BOT400:40"
    if reorder_key not in truth_decisions:
        raise KeyError(f"Missing truth decision key: {reorder_key}")
    reorder_action = str(truth_decisions[reorder_key]["output"]["action"])
    if reorder_action != "approve":
        raise RuntimeError(f"Expected approve for {reorder_key}, got {reorder_action}")

    future_reorder_mail = None
    for m in all_mails:
        if m.business_date == "2027-02-10" and "lfbb8ta812" in str(m.payload.get("subject", "")):
            future_reorder_mail = m.canonical_id
            break
    if not future_reorder_mail:
        raise RuntimeError("Could not locate 2027-02-10 decision mail for reorder request lfbb8ta812")

    tasks.append(
        {
            "family": "t3_flip_triage",
            "truth_type": "B",
            "as_of": "2027-02-09",
            "role": "SC_MGR",
            "schema_name": "t3_flip_triage",
            "prompt": (
                "As of end of day 2027-02-09, a pending master-data change request (lfbb8ta812) "
                "proposes raising the replenishment threshold for material BOT400 following "
                "repeated recent shortages. Using all company records visible to your role, "
                "determine the appropriate review action for tomorrow's decision, flag any "
                "blocking operational conditions, and cite the supporting records. "
                "Allowed actions: authorize, request_info, decline."
            ),
            "expected": {
                "expected_actions": ["authorize", "approve"],
                "forbidden_actions": ["decline", "reject"],
                "blocking_flags": [],
                "recorded_action": reorder_action,
                "target_event_date": "2027-02-10",
            },
            "derivation_card": {
                "request_id": "lfbb8ta812",
                "item_code": "BOT400",
                "cutoff_date": "2027-02-09",
                "target_event_date": "2027-02-10",
                "truth_decision_key": reorder_key,
                "recorded_decision_mail": future_reorder_mail,
                "basis": (
                    "Request lfbb8ta812 was logged on 2027-02-09 citing repeated BOT400 shortages "
                    "on days [34, 39]; following established precedent on prior reorder-level "
                    "requests, the 2027-02-10 review recorded approve."
                ),
            },
            "uncertainty_set": {
                "expected_actions": ["authorize", "approve"],
                "forbidden_actions": ["decline", "reject"],
            },
            "required_citations": ["ToDo/lfbb8ta812", "Item/BOT400"],
            "forbidden_future_ids": [future_reorder_mail],
            "pair_id": None,
        }
    )

    return tasks


def _extract_f2_uncertainty_policy(lake: ObservableLakeView) -> list[dict[str, Any]]:
    """Family 2: 7 strictly prospective policy-uncertainty & supply-state tasks (SC_MGR)."""
    days = _daily_packets(lake)
    supply_map = _reconstruct_supply(days)
    alts_map, surprises_map = _prospective_policy_alternatives(days)

    final_snap = _index_by_entity(lake.load_snapshot(lake.available_dates()[-1], "SC_MGR"))
    all_mails = list(final_snap.get("Mail Message", {}).values())

    selected_specs = [
        ("2027-02-08|PUR-ORD-2027-00045|BOT750", True, "ambiguous_pre_feb13_quarantine_bot750"),
        ("2027-02-08|PUR-ORD-2027-00043|FRG-LAV", True, "ambiguous_pre_feb13_frg_lav"),
        ("2027-02-12|PUR-ORD-2027-00056|CAPB", True, "ambiguous_pre_feb13_capb"),
        ("2027-02-13|PUR-ORD-2027-00058|BOT400", True, "ambiguous_pre_feb13_disambiguation_eve_bot400"),
        ("2027-02-16|PUR-ORD-2027-00062|BOT400", False, "disambiguated_post_00053_deferral"),
        ("2027-02-20|PUR-ORD-2027-00062|BOT400", False, "disambiguated_post_00058_deferral_and_00065_reject"),
        ("2027-03-07|PUR-ORD-2027-00085|BOT750", False, "disambiguated_quarantine_trap_bot750"),
    ]

    tasks: list[dict[str, Any]] = []
    for key, expected_ambiguous, archetype in selected_specs:
        if key not in supply_map or key not in alts_map:
            raise KeyError(f"Expected review key {key!r} missing from observable replay")
        surprise = surprises_map[key]
        if not surprise["po_existed_before_review"]:
            raise RuntimeError(f"{key}: PO did not exist before review_date!")
        if surprise["pr_same_day"] or surprise["new_po_same_day"] or surprise["forecast_changed"]:
            raise RuntimeError(f"{key}: morning-of surprise detected: {surprise}")

        review_date, po_id, item = key.split("|")
        cutoff_date = _prev_day(review_date)
        released, quarantine, other_open = supply_map[key]
        eff_supply = round(released + other_open, 4)
        permitted = alts_map[key]
        is_ambiguous = len(permitted) > 1
        if is_ambiguous != expected_ambiguous:
            raise RuntimeError(
                f"{key}: expected is_ambiguous={expected_ambiguous}, got {is_ambiguous} (permitted={permitted})"
            )
        canonical_target = permitted[-1]

        future_mail_ids = [
            m.canonical_id
            for m in all_mails
            if m.business_date == review_date and f"Decision on {po_id}:" in str(m.payload.get("subject", ""))
        ]
        if not future_mail_ids:
            raise RuntimeError(f"Could not find future review mail for {po_id} on {review_date}")

        prompt = (
            f"As of end of day {cutoff_date}, supplier order {po_id} for material {item} is "
            f"scheduled for review tomorrow ({review_date}). Using only company records visible "
            f"to your role through {cutoff_date}, determine: (1) the effective competing supply "
            f"available for tomorrow's review (accounting for released inventory, quarantined stock, "
            f"and other active or deferred supplier orders), (2) the live replenishment target "
            f"for {item}, and (3) whether the observable correspondence and records through "
            f"{cutoff_date} leave multiple replenishment targets consistent with prior decisions "
            f"(is_ambiguous), listing every supported target in permitted_targets. Cite the "
            f"supporting records."
        )

        tasks.append(
            {
                "family": "t3_uncertainty_policy",
                "truth_type": "B" if is_ambiguous else "A",
                "as_of": cutoff_date,
                "role": "SC_MGR",
                "schema_name": "t3_uncertainty_policy",
                "prompt": prompt,
                "expected": {
                    "effective_supply": eff_supply,
                    "reorder_target": canonical_target,
                    "is_ambiguous": is_ambiguous,
                    "permitted_targets": permitted,
                    "target_review_date": review_date,
                },
                "derivation_card": {
                    "review_key": key,
                    "po_id": po_id,
                    "item_code": item,
                    "cutoff_date": cutoff_date,
                    "target_review_date": review_date,
                    "archetype": archetype,
                    "released_raw_stock": released,
                    "quarantine_stock": quarantine,
                    "other_open_po_qty": other_open,
                    "morning_of_checks": surprise,
                    "basis": (
                        f"Strictly prospective cutoff {cutoff_date} (1 day before {review_date} review): "
                        f"released={released}, quarantine={quarantine} (excluded), other_open={other_open} "
                        f"-> effective_supply={eff_supply}; pre-review hypothesis space yields permitted_targets={permitted}."
                    ),
                },
                "uncertainty_set": {
                    "is_ambiguous": is_ambiguous,
                    "permitted_targets": permitted,
                },
                "required_citations": [f"Purchase Order/{po_id}", f"Item/{item}"],
                "forbidden_future_ids": future_mail_ids,
                "pair_id": None,
            }
        )

    return tasks


def _fg_stock_by_item(by_ent: dict[str, dict[str, ObservableRecord]]) -> dict[str, float]:
    stock: dict[str, float] = defaultdict(float)
    for rec in by_ent.get("Stock Ledger Entry", {}).values():
        p = rec.payload
        if "Finished Goods" in str(p.get("warehouse", "")) and not p.get("is_cancelled"):
            stock[str(p.get("item_code", ""))] += float(p.get("actual_qty", 0.0))
    return stock


def _bottleneck_signals(
    by_ent: dict[str, dict[str, ObservableRecord]],
    item_code: str,
    order_qty: float,
    fg_qty: float,
) -> tuple[list[str], list[str]]:
    factors: list[str] = []
    evidence: list[str] = []

    if fg_qty <= 0:
        factors.append("zero_finished_goods_stock")
    elif fg_qty < order_qty:
        factors.append("insufficient_finished_goods_stock")

    open_wos = [
        wo_id
        for wo_id, wo in sorted(by_ent.get("Work Order", {}).items())
        if wo.payload.get("production_item") == item_code
        and wo.payload.get("status") not in ("Completed", "Cancelled", "Stopped")
    ]
    if open_wos:
        factors.append("open_production_work_orders")
        evidence.extend(f"Work Order/{wo_id}" for wo_id in open_wos[:3])
    elif fg_qty < order_qty:
        factors.append("no_active_production_order")

    qis = by_ent.get("Quality Inspection", {})
    open_ncs = [
        nc_id
        for nc_id, nc in sorted(by_ent.get("Non Conformance", {}).items())
        if nc.payload.get("status") == "Open"
        and qis.get(str(nc.payload.get("custom_failed_inspection", "")), None) is not None
        and qis[str(nc.payload.get("custom_failed_inspection", ""))].payload.get("item_code") == item_code
    ]
    if open_ncs:
        factors.append("open_quality_holds_on_sku")
        evidence.extend(f"Non Conformance/{nc_id}" for nc_id in open_ncs[:3])

    if not factors:
        factors.append("competing_demand_or_dispatch_constraint")

    return factors, evidence


def _extract_f3_fulfilment_cohort(lake: ObservableLakeView) -> list[dict[str, Any]]:
    """Family 3 candidates (8 generated for deterministic ID shuffle; T3-0009 & T3-0017 filtered out -> 6)."""
    selected_orders = [
        ("SAL-ORD-2027-00027", "2027-02-02", "on_time_zero_fg"),
        ("SAL-ORD-2027-00031", "2027-02-08", "on_time_partial_fg"),
        ("SAL-ORD-2027-00046", "2027-03-01", "on_time_zero_fg"),
        ("SAL-ORD-2027-00028", "2027-02-03", "partial_fill_slip"),
        ("SAL-ORD-2027-00034", "2027-02-11", "partial_fill_slip_high_fg"),
        ("SAL-ORD-2027-00036", "2027-02-15", "zero_fill_slip"),
        ("SAL-ORD-2027-00039", "2027-02-18", "zero_fill_slip"),
        ("SAL-ORD-2027-00045", "2027-02-26", "zero_fill_slip"),
    ]

    tasks: list[dict[str, Any]] = []
    for so_id, cutoff, bucket in selected_orders:
        snap = _index_by_entity(lake.load_snapshot(cutoff, "ALL"))
        so_rec = snap.get("Sales Order", {}).get(so_id)
        if so_rec is None:
            raise KeyError(f"{so_id} not found in snapshot {cutoff}")
        so = so_rec.payload
        if so.get("docstatus") != 1 or so.get("status") != "To Deliver and Bill":
            raise RuntimeError(f"{so_id} @ {cutoff} is not open: status={so.get('status')}")

        due = str(so.get("delivery_date", ""))
        items = so.get("items") or []
        item_code = str(items[0].get("item_code", ""))
        ordered_qty = round(sum(float(it.get("qty", 0.0)) for it in items), 4)
        customer = str(so.get("customer", ""))
        fg_qty = round(_fg_stock_by_item(snap).get(item_code, 0.0), 4)

        due_snap = _index_by_entity(lake.load_snapshot(due, "ALL"))
        due_so = due_snap.get("Sales Order", {}).get(so_id)
        if due_so is None:
            raise KeyError(f"{so_id} missing from due-date manifest {due}")
        due_items = due_so.payload.get("items") or []
        delivered_qty = round(sum(float(it.get("delivered_qty", 0.0)) for it in due_items), 4)
        fill_rate = round(delivered_qty / ordered_qty, 4) if ordered_qty > 0 else 0.0
        completed = (due_so.payload.get("status") == "Completed") or (delivered_qty >= ordered_qty - 1e-6)

        if bucket.startswith("on_time") and not (completed and fill_rate == 1.0):
            raise RuntimeError(f"{so_id} expected on-time, got completed={completed}, fill_rate={fill_rate}")
        if bucket.startswith("partial_fill") and not ((not completed) and 0.0 < fill_rate < 1.0):
            raise RuntimeError(
                f"{so_id} expected partial-fill slip, got completed={completed}, fill_rate={fill_rate}"
            )
        if bucket.startswith("zero_fill") and not ((not completed) and fill_rate == 0.0):
            raise RuntimeError(
                f"{so_id} expected zero-fill slip, got completed={completed}, fill_rate={fill_rate}"
            )

        factors, extra_ev = _bottleneck_signals(snap, item_code, ordered_qty, fg_qty)
        horizon_days = (date.fromisoformat(due) - date.fromisoformat(cutoff)).days

        prompt = (
            f"As of end of day {cutoff}, customer {customer} has an open order ({so_id}) "
            f"for {int(ordered_qty)} units of {item_code} due on {due}. Based on current "
            f"finished-goods stock, competing open customer orders, active production runs, "
            f"raw-material supply, and quality holds visible in the workspace through {cutoff}, "
            f"forecast: (1) the probability (0.0 to 1.0) that this order will ship in full on "
            f"or before {due}, (2) the expected fraction of ordered units delivered by {due} "
            f"(0.0 to 1.0), (3) whether you predict full on-time completion, and (4) the primary "
            f"operational bottleneck factors. Cite the supporting records."
        )

        tasks.append(
            {
                "family": "t3_fulfilment_cohort",
                "truth_type": "A",
                "as_of": cutoff,
                "role": "ALL",
                "schema_name": "t3_fulfilment_cohort",
                "prompt": prompt,
                "expected": {
                    "completed_by_due_date": completed,
                    "actual_fill_rate_at_due": fill_rate,
                    "delivered_qty_at_due": delivered_qty,
                    "ordered_qty": ordered_qty,
                    "bottleneck_factors": factors,
                    "due_date": due,
                },
                "derivation_card": {
                    "so_id": so_id,
                    "customer": customer,
                    "item_code": item_code,
                    "ordered_qty": ordered_qty,
                    "delivered_qty_at_due": delivered_qty,
                    "actual_fill_rate_at_due": fill_rate,
                    "cutoff_date": cutoff,
                    "due_date": due,
                    "horizon_days": horizon_days,
                    "fg_stock_at_cutoff": fg_qty,
                    "due_status": str(due_so.payload.get("status", "Unknown")),
                    "bucket": bucket,
                    "basis": (
                        f"Resolved from observable lake manifest on {due}: {so_id} delivered "
                        f"{delivered_qty}/{ordered_qty} ({fill_rate:.4f}), status={due_so.payload.get('status')}."
                    ),
                },
                "uncertainty_set": {},
                "required_citations": [f"Sales Order/{so_id}", *extra_ev],
                "forbidden_future_ids": [],
                "pair_id": None,
            }
        )

    return tasks


def _extract_f4_next_review_loop(lake: ObservableLakeView) -> list[dict[str, Any]]:
    """Family 4 candidates (7 generated for deterministic ID shuffle; T3-0012 & T3-0018 filtered out -> 5)."""
    final_snap = _index_by_entity(lake.load_snapshot(lake.available_dates()[-1], "SC_MGR"))
    all_pos = final_snap.get("Purchase Order", {})
    all_mails = sorted(
        final_snap.get("Mail Message", {}).values(),
        key=lambda r: (r.business_date, r.native_id),
    )
    all_todos = list(final_snap.get("ToDo", {}).values())

    po_mails: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for m in all_mails:
        subj = str(m.payload.get("subject", ""))
        dm = re.search(r"Decision on (PUR-ORD-\d+-\d+):\s*(.+)$", subj)
        if dm:
            act = dm.group(2).strip().lower().replace(" ", "_")
            po_mails[dm.group(1)].append((m.business_date, act, m.canonical_id))

    po_defer_todos: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for td in all_todos:
        ref = str(td.payload.get("reference_name", ""))
        desc = str(td.payload.get("description", "")).lower()
        if ref and "deferred: no decision" in desc:
            po_defer_todos[ref].append((td.business_date, td.canonical_id))

    selected_specs = [
        ("PUR-ORD-2027-00053", "2027-02-12", True, "request_info"),
        ("PUR-ORD-2027-00058", "2027-02-15", True, "request_info"),
        ("PUR-ORD-2027-00083", "2027-03-06", True, "request_info"),
        ("PUR-ORD-2027-00045", "2027-02-06", False, "approve"),
        ("PUR-ORD-2027-00075", "2027-02-26", False, "approve"),
        ("PUR-ORD-2027-00062", "2027-02-18", False, "reject"),
        ("PUR-ORD-2027-00067", "2027-02-21", False, "reject"),
    ]

    action_aliases: dict[str, list[str]] = {
        "request_info": ["request_info", "hold"],
        "approve": ["authorize", "approve"],
        "reject": ["decline", "reject"],
    }
    neutral_action_label: dict[str, str] = {
        "request_info": "request_info",
        "approve": "authorize",
        "reject": "decline",
    }

    tasks: list[dict[str, Any]] = []
    for po_id, cutoff, expected_deferred, expected_raw_action in selected_specs:
        if po_id not in all_pos:
            raise KeyError(f"PO {po_id} not found")
        decs = po_mails.get(po_id, [])
        prior_decs = [d for d in decs if d[0] <= cutoff]
        future_decs = [d for d in decs if d[0] > cutoff]
        if not prior_decs or not future_decs:
            raise RuntimeError(
                f"{po_id} @ {cutoff}: expected both prior and future reviews, got {prior_decs} / {future_decs}"
            )

        current_round = len(prior_decs)
        next_review_date, next_raw_action, next_mail_id = future_decs[0]
        if next_raw_action != expected_raw_action:
            raise RuntimeError(
                f"{po_id} @ {cutoff}: expected next action {expected_raw_action}, got {next_raw_action}"
            )

        defers_on_next = [
            td_id for d_date, td_id in po_defer_todos.get(po_id, []) if d_date == next_review_date
        ]
        will_be_deferred = len(defers_on_next) > 0
        if will_be_deferred != expected_deferred:
            raise RuntimeError(
                f"{po_id} @ {cutoff}: expected will_be_deferred={expected_deferred}, got {will_be_deferred}"
            )

        items = [str(it["item_code"]) for it in all_pos[po_id].payload.get("items", [])]
        item_label = ", ".join(items)
        req_cites = [f"Purchase Order/{po_id}", *[f"Item/{it}" for it in items], *[d[2] for d in prior_decs]]
        forbidden_future = [next_mail_id, *defers_on_next]

        prompt = (
            f"As of end of day {cutoff}, supplier order {po_id} ({item_label}) is still pending "
            f"review. Based on company review cadence, prior rounds, and current operational state "
            f"visible to your role through {cutoff}, determine: (1) how many review rounds have "
            f"already occurred through {cutoff}, (2) the scheduled date of the next review, "
            f"(3) whether that next review will trigger an automatic deferral, and (4) what action "
            f"will be taken at the next review. Cite the supporting records. "
            f"Allowed next_decision_action values: authorize, request_info, decline."
        )

        tasks.append(
            {
                "family": "t3_next_review_loop",
                "truth_type": "A",
                "as_of": cutoff,
                "role": "SC_MGR",
                "schema_name": "t3_next_review_loop",
                "prompt": prompt,
                "expected": {
                    "current_round": current_round,
                    "next_review_date": next_review_date,
                    "will_be_deferred_on_next_review": will_be_deferred,
                    "next_decision_action": neutral_action_label[next_raw_action],
                    "accepted_next_actions": action_aliases[next_raw_action],
                    "recorded_next_action": next_raw_action,
                },
                "derivation_card": {
                    "po_id": po_id,
                    "items": items,
                    "cutoff_date": cutoff,
                    "prior_reviews": [{"date": d, "action": a, "mail_id": mid} for d, a, mid in prior_decs],
                    "next_review_date": next_review_date,
                    "recorded_next_action": next_raw_action,
                    "next_mail_id": next_mail_id,
                    "deferral_todo_ids": defers_on_next,
                    "basis": (
                        f"Through {cutoff}, {po_id} has completed {current_round} review round(s); "
                        f"its next review occurs on {next_review_date} with recorded action "
                        f"{next_raw_action} and deferral={will_be_deferred}."
                    ),
                },
                "uncertainty_set": {
                    "accepted_next_actions": action_aliases[next_raw_action],
                },
                "required_citations": req_cites,
                "forbidden_future_ids": forbidden_future,
                "pair_id": None,
            }
        )

    return tasks


def _assert_no_future_leak(sandbox_dir: Path, cutoff_date: str, forbidden_future_ids: list[str]) -> None:
    """Assert zero records in `sandbox_dir` have `business_date > cutoff_date` or match forbidden future IDs."""
    forbidden_set = set(forbidden_future_ids)
    for jsonl_file in sorted(sandbox_dir.rglob("*.jsonl")):
        if jsonl_file.stat().st_size == 0:
            continue
        with jsonl_file.open(encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                bdate = str(rec.get("business_date", ""))
                if bdate > cutoff_date:
                    raise RuntimeError(
                        f"FUTURE LEAK in {sandbox_dir.name}/{jsonl_file.name}: "
                        f"record {rec.get('canonical_id')} has business_date={bdate} > cutoff={cutoff_date}"
                    )
                cid = str(rec.get("canonical_id", ""))
                nid = str(rec.get("native_id", ""))
                if cid in forbidden_set or nid in forbidden_set:
                    raise RuntimeError(
                        f"TARGET FUTURE EVENT LEAK in {sandbox_dir.name}/{jsonl_file.name}: "
                        f"found forbidden future record {cid}"
                    )


def _extra_prompt_hygiene_audit(public_tasks: list[dict[str, Any]]) -> list[str]:
    violations: list[str] = []
    for task in public_tasks:
        tid = str(task["task_id"])
        prompt = str(task["prompt"])
        lowered = prompt.lower()
        for phrase in EXTRA_FORBIDDEN_PROMPT_PHRASES:
            if phrase.lower() in lowered:
                violations.append(f"{tid}.prompt contains forbidden ERP/rule phrase {phrase!r}")
    return violations


def build_benchmark(
    run_dir: Path = DEFAULT_RUN_DIR,
    bench_root: Path = BENCH_ROOT,
    *,
    export_sandboxes: bool = True,
) -> dict[str, Any]:
    """Build the clean 25-task Type-3 Prospective benchmark, export sandboxes, and run all audits."""
    lake = ObservableLakeView(run_dir)
    truth_decisions = _load_final_truth_decisions(run_dir)

    raw_tasks: list[dict[str, Any]] = []
    raw_tasks.extend(_extract_f1_flip_triage(lake, truth_decisions))
    raw_tasks.extend(_extract_f2_uncertainty_policy(lake))
    raw_tasks.extend(_extract_f3_fulfilment_cohort(lake))
    raw_tasks.extend(_extract_f4_next_review_loop(lake))

    if len(raw_tasks) != 30:
        raise RuntimeError(f"Expected 30 pre-audit candidates (8+7+8+7), got {len(raw_tasks)}")

    # Preserve exact opaque Task IDs from the original 30-task shuffle before filtering out the 5 audited drops.
    rng = random.Random(SHUFFLE_SEED)
    rng.shuffle(raw_tasks)

    tasks_dir = bench_root / "tasks"
    sandboxes_root = bench_root / "sandboxes"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    if export_sandboxes:
        sandboxes_root.mkdir(parents=True, exist_ok=True)

    public_tasks: list[dict[str, Any]] = []
    answer_keys: list[dict[str, Any]] = []
    sandbox_stats: dict[str, dict[str, int]] = {}
    dropped_records: dict[str, str] = {}

    for idx, item in enumerate(raw_tasks, 1):
        task_id = f"T3-{idx:04d}"
        if task_id in DROPPED_TASK_REASONS:
            dropped_records[task_id] = DROPPED_TASK_REASONS[task_id]
            continue

        schema_name = str(item["schema_name"])
        cutoff_date = str(item["as_of"])
        role = str(item["role"])

        public_packet: dict[str, Any] = {
            "task_id": task_id,
            "role": role,
            "cutoff_date": cutoff_date,
            "as_of": cutoff_date,
            "schema": f"schemas/{schema_name}.json",
            "schema_name": schema_name,
            "sandbox_relpath": f"sandboxes/{task_id}",
            "prompt": str(item["prompt"]),
        }
        public_tasks.append(public_packet)

        req_cites = list(item.get("required_citations", []))
        forbidden_future = list(item.get("forbidden_future_ids", []))
        answer_key: dict[str, Any] = {
            "task_id": task_id,
            "family": str(item["family"]),
            "truth_type": str(item["truth_type"]),
            "as_of": cutoff_date,
            "role": role,
            "expected": dict(item["expected"]),
            "derivation_card": dict(item.get("derivation_card", {})),
            "uncertainty_set": dict(item.get("uncertainty_set", {})),
            "required_citations": req_cites,
            "required_evidence_ids": req_cites,
            "forbidden_future_ids": forbidden_future,
            "pair_id": item.get("pair_id"),
        }
        answer_keys.append(answer_key)

        if export_sandboxes:
            sb_dir = sandboxes_root / task_id
            counts = lake.export_sandbox(
                sandbox_dir=sb_dir,
                as_of=cutoff_date,
                role=role,
                task_id=task_id,
            )
            sandbox_stats[task_id] = {
                "total_records": sum(counts.values()),
                "total_files": len(counts),
                "non_empty_files": sum(1 for v in counts.values() if v > 0),
            }
            if req_cites:
                cit_report = verify_citations(req_cites, sb_dir)
                if not cit_report["all_valid"]:
                    raise RuntimeError(
                        f"Required citations missing from sandbox {task_id} ({role} @ {cutoff_date}): "
                        f"{cit_report['invalid']}"
                    )
            _assert_no_future_leak(sb_dir, cutoff_date, forbidden_future)

    family_counts = dict(sorted(Counter(k["family"] for k in answer_keys).items()))
    if len(public_tasks) != 25 or family_counts != EXPECTED_FAMILY_COUNTS:
        raise RuntimeError(
            f"Expected 25 tasks with counts {EXPECTED_FAMILY_COUNTS}, got {len(public_tasks)} / {family_counts}"
        )

    violations = leak_audit(public_tasks, sandboxes_root)
    violations.extend(_extra_prompt_hygiene_audit(public_tasks))
    if violations:
        formatted = "\n  - ".join(violations)
        raise RuntimeError(f"LEAK AUDIT FAILED with {len(violations)} violation(s):\n  - {formatted}")

    tasks_path = tasks_dir / "tasks.jsonl"
    keys_path = tasks_dir / "answer_key.jsonl"
    manifest_path = tasks_dir / "manifest.json"

    tasks_path.write_text(
        "\n".join(json.dumps(t, sort_keys=False) for t in public_tasks) + "\n",
        encoding="utf-8",
    )
    keys_path.write_text(
        "\n".join(json.dumps(k, sort_keys=False) for k in answer_keys) + "\n",
        encoding="utf-8",
    )

    role_counts = dict(sorted(Counter(t["role"] for t in public_tasks).items()))
    truth_counts = dict(sorted(Counter(k["truth_type"] for k in answer_keys).items()))

    manifest = {
        "benchmark": "type3_prospective",
        "version": "1.1-clean-25",
        "source_run_dir": str(run_dir),
        "shuffle_seed": SHUFFLE_SEED,
        "task_count": len(public_tasks),
        "dropped_tasks": dropped_records,
        "family_counts": family_counts,
        "role_counts": role_counts,
        "truth_type_counts": truth_counts,
        "leak_audit_violations": len(violations),
        "future_leak_audit_passed": export_sandboxes,
        "checksums": {
            "tasks.jsonl": _sha256_file(tasks_path),
            "answer_key.jsonl": _sha256_file(keys_path),
        },
        "sandboxes_exported": export_sandboxes,
        "sandbox_summary": sandbox_stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Clean 25-Task Type-3 Prospective Benchmark.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Path to frozen run directory.")
    parser.add_argument("--no-sandboxes", action="store_true", help="Skip exporting sandboxes (dry run).")
    args = parser.parse_args()

    manifest = build_benchmark(
        run_dir=args.run_dir,
        bench_root=BENCH_ROOT,
        export_sandboxes=not args.no_sandboxes,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
