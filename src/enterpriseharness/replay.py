"""Pure observable-record Event-Clock World Model analyzer.

Reads ONLY role-scoped JSONL records with ``business_date <= cutoff_date`` from
any enterprise sandbox following the standard 9-app schema. Contains zero
company-specific task IDs, zero hardcoded answers, and zero future leakage.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import median
from typing import Any

# Generic patterns for ERP document identifiers and decision text
_PO_ID_RE = re.compile(r"\b([A-Z]{2,5}-ORD-\d{4}-\d+)\b")
_FLAG_EXPLICIT_RE = re.compile(r"\bflag\s+([a-z][a-z0-9]*_[a-z0-9_]+)\b", re.IGNORECASE)
_REVIEW_DATE_RE = re.compile(r"\breview\s+(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)
_DEFERRED_REVIEWS_RE = re.compile(r"\bafter\s+(\d+)\s+reviews?\b", re.IGNORECASE)
_NEGATED_DEFER_RE = re.compile(
    r"\b(?:not|never|don't|do not|cannot|can't)\s+(?:be\s+)?deferred\b", re.IGNORECASE
)
_DECISION_SUBJ_RE = re.compile(
    r"Decision\s+on\s+([A-Z0-9_-]+(?:\s+[A-Z0-9_-]+)?)\s*:\s*([a-zA-Z_ ]+)",
    re.IGNORECASE,
)
_ITEM_ACTION_RE = re.compile(
    r"^\s*([A-Z0-9][A-Z0-9_-]{1,20})\s*:\s*(chase supplier|buy now|wait|approve|reject|request info|escalate)\b",
    re.IGNORECASE,
)

_NON_RELEASED_WAREHOUSE_TOKENS = (
    "quarantine",
    "work in progress",
    "wip",
    "goods in transit",
    "in transit",
    "scrap",
    "rejected",
)
_CLOSED_ORDER_STATUSES = {"completed", "closed", "cancelled", "canceled", "stopped"}


def _parse_date(val: Any) -> date | None:
    if not val:
        return None
    s = str(val).strip()
    if len(s) >= 10:
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            return None
    return None


def _record_date(rec: dict[str, Any]) -> date | None:
    for key in ("business_date", "date", "posting_date", "transaction_date", "report_date"):
        d = _parse_date(rec.get(key))
        if d is not None:
            return d
    payload = rec.get("payload")
    if isinstance(payload, dict):
        for key in ("posting_date", "transaction_date", "date", "report_date", "effective_at", "creation"):
            d = _parse_date(payload.get(key))
            if d is not None:
                return d
    return None


def _load_jsonl(path: Path, cutoff: date) -> list[dict[str, Any]]:
    """Load JSONL records strictly filtered to ``record_date <= cutoff``."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        rec_d = _record_date(rec)
        # Fail closed: drop undated or future records
        if rec_d is None or rec_d > cutoff:
            continue
        rows.append(rec)
    return rows


def _normalize_action(raw: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    aliases = {
        "request_information": "request_info",
        "req_info": "request_info",
        "chase": "chase_supplier",
        "order_now": "buy_now",
    }
    return aliases.get(s, s)


def _extract_flags_from_text(text: str) -> list[str]:
    """Extract explicit or clearly evidenced blocking flags from mail/ToDo text."""
    flags: list[str] = []
    seen: set[str] = set()

    def _add(flag: str) -> None:
        if flag not in seen:
            seen.add(flag)
            flags.append(flag)

    for m in _FLAG_EXPLICIT_RE.finditer(text):
        _add(m.group(1).lower())

    low = text.lower()
    if "already has" in low and "other open purchase order" in low:
        _add("duplicate_open_order")
    if "released" in low and "+ other open" in low and ">=" in low and "target" in low:
        _add("stock_above_reorder_target")
    if "was due " in low and ("chase supplier" in low or "overdue" in low):
        _add("delivery_overdue")
    if "nothing is on order" in low or "no open purchase order covers" in low:
        _add("no_open_order_shortage")
    if "quote" in low and ("mismatch" in low or "exceeds quote" in low or "differs from quote" in low):
        _add("quote_mismatch")
    return flags


def _classify_warehouse(warehouse_name: str) -> str:
    low = warehouse_name.lower()
    if "quarantine" in low:
        return "quarantine"
    for tok in _NON_RELEASED_WAREHOUSE_TOKENS:
        if tok in low:
            return "non_released"
    if "finished" in low or low.startswith("fg") or " fg " in f" {low} ":
        return "finished_goods"
    if "raw material" in low or "raw_material" in low or "rm -" in low:
        return "raw_material"
    return "released_other"


# ---------------------------------------------------------------------------
# A. Decision-Precedent Induction
# ---------------------------------------------------------------------------


def induce_decision_norms(sandbox_dir: Path, cutoff_date: str) -> dict[str, Any]:
    """Induce operational decision norms from visible mail and ToDos <= cutoff_date."""
    cutoff = _parse_date(cutoff_date)
    if cutoff is None:
        raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")

    mails = _load_jsonl(sandbox_dir / "mail" / "Mail_Message.jsonl", cutoff)
    todos = _load_jsonl(sandbox_dir / "erp" / "ToDo.jsonl", cutoff)
    pos = _load_jsonl(sandbox_dir / "erp" / "Purchase_Order.jsonl", cutoff)

    po_status_by_id: dict[str, dict[str, Any]] = {}
    for po in pos:
        payload = po.get("payload") or {}
        po_id = str(po.get("native_id") or payload.get("name") or "")
        if po_id:
            po_status_by_id[po_id] = {
                "canonical_id": str(po.get("canonical_id") or f"Purchase Order/{po_id}"),
                "docstatus": payload.get("docstatus"),
                "status": str(payload.get("status") or ""),
            }

    # Track per-document event timelines and flag->action frequencies
    doc_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    flag_action_counts: dict[str, Counter[str]] = defaultdict(Counter)
    flag_action_citations: dict[tuple[str, str], list[str]] = defaultdict(list)
    cadence_gaps: list[int] = []
    explicit_deferral_caps: list[int] = []
    deferral_cap_citations: list[str] = []

    deferred_docs: dict[str, dict[str, Any]] = {}
    rejected_docs: dict[str, dict[str, Any]] = {}
    approved_docs: dict[str, dict[str, Any]] = {}

    # 1. Scan Mail_Message.jsonl
    for rec in mails:
        payload = rec.get("payload") or {}
        subj = str(payload.get("subject") or "")
        body = str(payload.get("body") or "")
        combined = f"{subj}\n{body}"
        cid = str(rec.get("canonical_id") or rec.get("native_id") or "")
        rec_d = _record_date(rec)
        rec_d_str = rec_d.isoformat() if rec_d else ""

        action: str | None = None
        doc_id: str | None = None

        m_dec = _DECISION_SUBJ_RE.search(subj)
        if m_dec:
            raw_target = m_dec.group(1).strip()
            action = _normalize_action(m_dec.group(2))
            po_matches = _PO_ID_RE.findall(raw_target) or _PO_ID_RE.findall(body)
            doc_id = po_matches[0] if po_matches else raw_target
        else:
            m_item = _ITEM_ACTION_RE.search(body)
            if m_item:
                doc_id = m_item.group(1).strip()
                action = _normalize_action(m_item.group(2))

        flags = _extract_flags_from_text(combined)
        if action:
            for fl in flags:
                flag_action_counts[fl][action] += 1
                cits = flag_action_citations[(fl, action)]
                if cid and cid not in cits and len(cits) < 5:
                    cits.append(cid)

            if doc_id:
                doc_events[doc_id].append(
                    {
                        "date": rec_d_str,
                        "action": action,
                        "flags": flags,
                        "source": "mail",
                        "citation": cid,
                    }
                )
                if action == "reject":
                    rejected_docs[doc_id] = {
                        "po_id": doc_id,
                        "date": rec_d_str,
                        "disposition": "rejected",
                        "reason": body.strip().replace("\r\n", " ").replace("\n", " ")[:180],
                        "citation": cid,
                    }
                elif action == "approve":
                    approved_docs[doc_id] = {
                        "po_id": doc_id,
                        "date": rec_d_str,
                        "disposition": "approved",
                        "citation": cid,
                    }

    # 2. Scan ToDo.jsonl
    for rec in todos:
        payload = rec.get("payload") or {}
        desc = str(payload.get("description") or "")
        if "daily_material_forecast" in desc:
            continue
        cid = str(rec.get("canonical_id") or rec.get("native_id") or "")
        rec_d = _record_date(rec)
        rec_d_str = rec_d.isoformat() if rec_d else ""
        ref_name = str(payload.get("reference_name") or "").strip()

        po_matches = _PO_ID_RE.findall(desc)
        doc_id = ref_name if ref_name else (po_matches[0] if po_matches else None)

        # Check explicit next review date gap
        m_rev = _REVIEW_DATE_RE.search(desc)
        next_rev_str: str | None = None
        if m_rev:
            next_rev_str = m_rev.group(1)
            next_rev_d = _parse_date(next_rev_str)
            if rec_d and next_rev_d and next_rev_d > rec_d:
                cadence_gaps.append((next_rev_d - rec_d).days)

        # Check deferred ToDos (negation-safe)
        low_desc = desc.lower()
        if "deferred" in low_desc and not _NEGATED_DEFER_RE.search(desc):
            m_cap = _DEFERRED_REVIEWS_RE.search(desc)
            if m_cap:
                explicit_deferral_caps.append(int(m_cap.group(1)))
                if cid and len(deferral_cap_citations) < 5:
                    deferral_cap_citations.append(cid)
            if doc_id:
                deferred_docs[doc_id] = {
                    "po_id": doc_id,
                    "date": rec_d_str,
                    "disposition": "deferred",
                    "reason": desc.strip()[:180],
                    "citation": cid,
                }
                doc_events[doc_id].append(
                    {
                        "date": rec_d_str,
                        "action": "deferred",
                        "flags": _extract_flags_from_text(desc),
                        "source": "todo",
                        "citation": cid,
                    }
                )
        elif m_rev and doc_id:
            doc_events[doc_id].append(
                {
                    "date": rec_d_str,
                    "action": "review_scheduled",
                    "next_review_date": next_rev_str,
                    "flags": _extract_flags_from_text(desc),
                    "source": "todo",
                    "citation": cid,
                }
            )

    # 3. Compute consecutive review day gaps AND chronological state transitions P(action_{t+1} | prior_flag)
    transition_after_flag: dict[str, Counter[str]] = defaultdict(Counter)
    transition_citations: dict[tuple[str, str], list[str]] = defaultdict(list)
    total_mail_approvals = 0
    for _doc_id, evs in doc_events.items():
        mail_evs = sorted(
            [e for e in evs if e["source"] == "mail" and _parse_date(e["date"]) is not None],
            key=lambda x: x["date"],
        )
        for e in mail_evs:
            if e["action"] == "approve":
                total_mail_approvals += 1
        for prev_ev, next_ev in zip(mail_evs, mail_evs[1:], strict=False):
            d1 = _parse_date(prev_ev["date"])
            d2 = _parse_date(next_ev["date"])
            if d1 and d2:
                gap = (d2 - d1).days
                if 0 < gap <= 14:
                    cadence_gaps.append(gap)
            if prev_ev["action"] == "request_info":
                prev_flags = prev_ev.get("flags") or ["unflagged_hold"]
                nxt_act = next_ev["action"]
                for fl in prev_flags:
                    transition_after_flag[fl][nxt_act] += 1
                    tc = transition_citations[(fl, nxt_act)]
                    if next_ev.get("citation") and next_ev["citation"] not in tc and len(tc) < 4:
                        tc.append(next_ev["citation"])

    transition_summary: dict[str, dict[str, Any]] = {}
    for fl, counter in sorted(transition_after_flag.items()):
        tot = sum(counter.values())
        transition_summary[fl] = {
            "total_transitions": tot,
            "next_actions": {
                act: {
                    "count": cnt,
                    "share": round(cnt / tot, 4) if tot else 0.0,
                    "sample_citations": transition_citations.get((fl, act), []),
                }
                for act, cnt in counter.most_common()
            },
        }

    review_cadence_days: int | float | None = None
    if cadence_gaps:
        med = median(cadence_gaps)
        review_cadence_days = int(med) if float(med).is_integer() else round(float(med), 2)

    deferral_cap: int | None = None
    if explicit_deferral_caps:
        deferral_cap = Counter(explicit_deferral_caps).most_common(1)[0][0]
    else:
        # Infer from review counts of deferred docs
        inferred_caps: list[int] = []
        for doc_id in deferred_docs:
            n_reviews = sum(
                1
                for e in doc_events.get(doc_id, [])
                if e["source"] == "mail" and e["action"] == "request_info"
            )
            if n_reviews > 0:
                inferred_caps.append(n_reviews)
        if inferred_caps:
            deferral_cap = int(round(float(median(inferred_caps))))

    # 4. Format action frequencies by blocking flag
    action_frequencies_by_flag: dict[str, dict[str, Any]] = {}
    for flag, counter in sorted(flag_action_counts.items()):
        total = sum(counter.values())
        breakdown: dict[str, Any] = {}
        for act, cnt in counter.most_common():
            breakdown[act] = {
                "count": cnt,
                "share": round(cnt / total, 4) if total else 0.0,
                "sample_citations": flag_action_citations.get((flag, act), []),
            }
        action_frequencies_by_flag[flag] = {
            "total": total,
            "actions": breakdown,
        }

    # 5. Resolve latest chronological disposition per PO (handles reopened drafts cleanly)
    latest_disposition: dict[str, dict[str, Any]] = {}
    for doc_id, evs in doc_events.items():
        ordered = sorted(evs, key=lambda x: (x.get("date") or "", 1 if x.get("source") == "mail" else 0))
        if ordered:
            latest_disposition[doc_id] = ordered[-1]

    deferred_or_rejected_draft_pos: list[dict[str, Any]] = []
    excluded_active_ids: set[str] = set()
    for doc_id, info in sorted({**rejected_docs, **deferred_docs}.items()):
        last_ev = latest_disposition.get(doc_id)
        # If a newer request_info/review_scheduled/approve event occurred after rejection/deferral, it was reopened
        if (
            last_ev
            and last_ev.get("date", "") > info.get("date", "")
            and last_ev.get("action")
            in (
                "request_info",
                "review_scheduled",
                "approve",
            )
        ):
            continue
        excluded_active_ids.add(doc_id)
        po_meta = po_status_by_id.get(doc_id)
        is_still_draft = bool(po_meta and (po_meta.get("docstatus") == 0 or po_meta.get("status") == "Draft"))
        entry = {
            **info,
            "erp_status": po_meta.get("status") if po_meta else "unknown",
            "erp_docstatus": po_meta.get("docstatus") if po_meta else None,
            "is_still_draft_in_erp": is_still_draft,
        }
        deferred_or_rejected_draft_pos.append(entry)

    pending_review_pos: list[dict[str, Any]] = []
    for doc_id, evs in sorted(doc_events.items()):
        if doc_id in excluded_active_ids or doc_id in approved_docs:
            continue
        po_meta = po_status_by_id.get(doc_id)
        if po_meta and po_meta.get("docstatus") != 0 and po_meta.get("status") != "Draft":
            continue
        req_evs = [e for e in evs if e["source"] == "mail" and e["action"] == "request_info"]
        rev_evs = [e for e in evs if e.get("next_review_date")]
        if not req_evs and not rev_evs:
            continue
        req_evs_sorted = sorted(req_evs, key=lambda x: x["date"])
        # Use the latest scheduling event by date (not max(next_review_date), which fails on earlier reschedules)
        rev_evs_sorted = sorted(rev_evs, key=lambda x: x["date"])
        next_rev = rev_evs_sorted[-1]["next_review_date"] if rev_evs_sorted else None
        last_flags: list[str] = []
        for e in sorted(
            evs, key=lambda x: (x.get("date") or "", 1 if x.get("source") == "mail" else 0), reverse=True
        ):
            if e.get("flags"):
                last_flags = list(e["flags"])
                break
        pending_review_pos.append(
            {
                "po_id": doc_id,
                "review_count": len(req_evs_sorted),
                "last_review_date": req_evs_sorted[-1]["date"] if req_evs_sorted else "",
                "next_review_date": next_rev,
                "last_flags": last_flags,
                "citations": [e["citation"] for e in req_evs_sorted[-3:] if e.get("citation")],
            }
        )

    return {
        "review_cadence_days": review_cadence_days,
        "review_cadence_samples": len(cadence_gaps),
        "deferral_cap": deferral_cap,
        "deferral_cap_citations": deferral_cap_citations,
        "total_mail_approvals": total_mail_approvals,
        "action_frequencies_by_flag": action_frequencies_by_flag,
        "transition_after_flag": transition_summary,
        "deferred_or_rejected_draft_pos": deferred_or_rejected_draft_pos,
        "deferred_po_ids": sorted(deferred_docs.keys()),
        "rejected_po_ids": sorted(rejected_docs.keys()),
        "pending_review_pos": pending_review_pos,
    }


# ---------------------------------------------------------------------------
# B. Inventory & Competing Supply State
# ---------------------------------------------------------------------------


def compute_supply_snapshot(
    sandbox_dir: Path,
    cutoff_date: str,
    decision_norms: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute per-item released/quarantine stock, active competing POs, and burn projections."""
    cutoff = _parse_date(cutoff_date)
    if cutoff is None:
        raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")

    if decision_norms is None:
        decision_norms = induce_decision_norms(sandbox_dir, cutoff_date)

    excluded_po_map: dict[str, dict[str, Any]] = {
        str(entry["po_id"]): entry for entry in decision_norms.get("deferred_or_rejected_draft_pos", [])
    }

    items_raw = _load_jsonl(sandbox_dir / "erp" / "Item.jsonl", cutoff)
    sles_raw = _load_jsonl(sandbox_dir / "erp" / "Stock_Ledger_Entry.jsonl", cutoff)
    pos_raw = _load_jsonl(sandbox_dir / "erp" / "Purchase_Order.jsonl", cutoff)
    todos_raw = _load_jsonl(sandbox_dir / "erp" / "ToDo.jsonl", cutoff)

    # Latest planner daily_material_forecast from ToDo (if available <= cutoff)
    latest_forecast_date = ""
    latest_forecast_cid = ""
    latest_forecast_map: dict[str, float] = {}
    for rec in todos_raw:
        payload = rec.get("payload") or {}
        desc = str(payload.get("description") or "")
        if "daily_material_forecast" not in desc:
            continue
        try:
            parsed = json.loads(desc)
        except json.JSONDecodeError:
            continue
        f_date = str(parsed.get("as_of") or payload.get("date") or "")
        f_d = _parse_date(f_date)
        if f_d is None or f_d > cutoff:
            continue
        if f_date >= latest_forecast_date and isinstance(parsed.get("daily_material_forecast"), dict):
            latest_forecast_date = f_date
            latest_forecast_cid = str(rec.get("canonical_id") or "")
            latest_forecast_map = {str(k): float(v) for k, v in parsed["daily_material_forecast"].items()}

    item_meta: dict[str, dict[str, Any]] = {}
    for rec in items_raw:
        payload = rec.get("payload") or {}
        code = str(payload.get("item_code") or rec.get("native_id") or "")
        if not code:
            continue
        item_meta[code] = {
            "canonical_id": str(rec.get("canonical_id") or f"Item/{code}"),
            "item_name": str(payload.get("item_name") or code),
            "item_group": str(payload.get("item_group") or ""),
            "stock_uom": str(payload.get("stock_uom") or ""),
            "reorder_levels": payload.get("reorder_levels") or [],
        }

    released_stock: dict[str, float] = defaultdict(float)
    shippable_fg_stock: dict[str, float] = defaultdict(float)
    raw_material_stock: dict[str, float] = defaultdict(float)
    quarantine_stock: dict[str, float] = defaultdict(float)
    other_stock: dict[str, float] = defaultdict(float)
    # Net SLEs by (voucher_no, item_code, sle_date) so internal transfers don't masquerade as consumption
    voucher_released_net: dict[tuple[str, str, date], float] = defaultdict(float)
    fg_prod_7d_qty: dict[str, float] = defaultdict(float)
    earliest_sle_date: date | None = None

    window_start = cutoff - timedelta(days=13)
    prod_window_start = cutoff - timedelta(days=6)

    for rec in sles_raw:
        payload = rec.get("payload") or {}
        if payload.get("is_cancelled") in (1, True):
            continue
        if payload.get("docstatus") == 2:
            continue
        code = str(payload.get("item_code") or "")
        if not code:
            continue
        qty = float(payload.get("actual_qty") or 0.0)
        wh = str(payload.get("warehouse") or "")
        wh_class = _classify_warehouse(wh)

        if wh_class == "quarantine":
            quarantine_stock[code] += qty
        elif wh_class == "finished_goods":
            released_stock[code] += qty
            shippable_fg_stock[code] += qty
        elif wh_class == "raw_material":
            released_stock[code] += qty
            raw_material_stock[code] += qty
        elif wh_class == "released_other":
            released_stock[code] += qty
        else:
            other_stock[code] += qty

        sle_d = _parse_date(payload.get("posting_date")) or _record_date(rec)
        if sle_d is not None:
            if earliest_sle_date is None or sle_d < earliest_sle_date:
                earliest_sle_date = sle_d
            if (
                wh_class in ("finished_goods", "raw_material", "released_other")
                and window_start <= sle_d <= cutoff
            ):
                vno = str(payload.get("voucher_no") or rec.get("native_id") or "")
                voucher_released_net[(vno, code, sle_d)] += qty
            if wh_class == "finished_goods" and qty > 0 and prod_window_start <= sle_d <= cutoff:
                fg_prod_7d_qty[code] += qty

    burn_14d_qty: dict[str, float] = defaultdict(float)
    for (_vno, code, _sle_d), net_qty in voucher_released_net.items():
        if net_qty < 0:
            burn_14d_qty[code] += abs(net_qty)

    # Effective denominator for 14-day empirical burn rate (bounded by available history)
    if earliest_sle_date is not None:
        observed_window_days = max(1, min(14, (cutoff - max(earliest_sle_date, window_start)).days + 1))
    else:
        observed_window_days = 14

    # Active competing POs vs excluded (deferred/rejected) Draft POs
    active_pos_by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded_pos_by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in pos_raw:
        payload = rec.get("payload") or {}
        po_id = str(rec.get("native_id") or payload.get("name") or "")
        po_cid = str(rec.get("canonical_id") or f"Purchase Order/{po_id}")
        docstatus = payload.get("docstatus")
        status = str(payload.get("status") or "")
        status_low = status.lower()

        if docstatus == 2 or status_low in _CLOSED_ORDER_STATUSES:
            continue

        is_draft = docstatus == 0 or status_low == "draft"
        excl_info = excluded_po_map.get(po_id)

        for row in payload.get("items") or []:
            if not isinstance(row, dict):
                continue
            code = str(row.get("item_code") or "")
            if not code:
                continue
            qty = float(row.get("qty") or 0.0)
            received = float(row.get("received_qty") or 0.0)
            remaining = max(0.0, qty - received)
            if remaining <= 0.0:
                continue

            entry = {
                "po_id": po_id,
                "canonical_id": po_cid,
                "status": status,
                "docstatus": docstatus,
                "is_draft": is_draft,
                "supplier": str(payload.get("supplier") or ""),
                "qty": round(qty, 4),
                "remaining_qty": round(remaining, 4),
                "transaction_date": str(payload.get("transaction_date") or ""),
                "schedule_date": str(row.get("schedule_date") or payload.get("schedule_date") or ""),
            }
            if is_draft and excl_info is not None:
                entry["excluded_disposition"] = excl_info.get("disposition")
                entry["excluded_date"] = excl_info.get("date")
                entry["excluded_citation"] = excl_info.get("citation")
                excluded_pos_by_item[code].append(entry)
            else:
                active_pos_by_item[code].append(entry)

    cadence = decision_norms.get("review_cadence_days")
    next_review_days = float(cadence) if isinstance(cadence, (int, float)) and cadence > 0 else 2.0

    all_codes = sorted(
        set(item_meta.keys())
        | set(released_stock.keys())
        | set(quarantine_stock.keys())
        | set(active_pos_by_item.keys())
        | set(excluded_pos_by_item.keys())
    )

    items_out: dict[str, dict[str, Any]] = {}
    for code in all_codes:
        meta = item_meta.get(code, {})
        rel = round(released_stock.get(code, 0.0), 4)
        quar = round(quarantine_stock.get(code, 0.0), 4)
        oth = round(other_stock.get(code, 0.0), 4)
        active_list = sorted(
            active_pos_by_item.get(code, []), key=lambda x: (x["transaction_date"], x["po_id"])
        )
        excl_list = sorted(
            excluded_pos_by_item.get(code, []), key=lambda x: (x["transaction_date"], x["po_id"])
        )

        submitted_open_qty = round(sum(p["remaining_qty"] for p in active_list if not p["is_draft"]), 4)
        active_draft_qty = round(sum(p["remaining_qty"] for p in active_list if p["is_draft"]), 4)
        active_total_qty = round(submitted_open_qty + active_draft_qty, 4)

        burn_qty = round(burn_14d_qty.get(code, 0.0), 4)
        daily_burn = round(burn_qty / observed_window_days, 4)
        forecast_daily = latest_forecast_map.get(code)

        proj_2d = round(max(0.0, rel - 2.0 * daily_burn), 4)
        proj_next_rev = round(max(0.0, rel - next_review_days * daily_burn), 4)

        items_out[code] = {
            "item_code": code,
            "canonical_id": meta.get("canonical_id", f"Item/{code}"),
            "item_name": meta.get("item_name", code),
            "item_group": meta.get("item_group", ""),
            "stock_uom": meta.get("stock_uom", ""),
            "reorder_levels": meta.get("reorder_levels", []),
            "released_stock": rel,
            "shippable_fg_stock": round(shippable_fg_stock.get(code, 0.0), 4),
            "raw_material_stock": round(raw_material_stock.get(code, 0.0), 4),
            "quarantine_stock": quar,
            "other_non_released_stock": oth,
            "submitted_open_po_qty": submitted_open_qty,
            "active_draft_po_qty": active_draft_qty,
            "active_competing_po_qty": active_total_qty,
            "active_competing_pos": active_list,
            "excluded_draft_pos": excl_list,
            "recent_14d_burn_qty": burn_qty,
            "burn_window_days": observed_window_days,
            "daily_burn_rate": daily_burn,
            "recent_7d_fg_released_qty": round(fg_prod_7d_qty.get(code, 0.0), 4),
            "planner_forecast_daily": round(forecast_daily, 4) if forecast_daily is not None else None,
            "projected_2d_released_stock": proj_2d,
            "projected_next_review_released_stock": proj_next_rev,
        }

    return {
        "cutoff_date": cutoff_date,
        "burn_window_days": observed_window_days,
        "latest_planner_forecast_date": latest_forecast_date,
        "latest_planner_forecast_citation": latest_forecast_cid,
        "items": items_out,
    }


# ---------------------------------------------------------------------------
# C. Order-Queue & Bottleneck Pressure
# ---------------------------------------------------------------------------


def compute_fulfilment_pressure(
    sandbox_dir: Path,
    cutoff_date: str,
    supply_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute FIFO queue pressure, FG surplus/shortfall, open WOs, and QMS failures per open SO."""
    cutoff = _parse_date(cutoff_date)
    if cutoff is None:
        raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")

    if supply_snapshot is None:
        supply_snapshot = compute_supply_snapshot(sandbox_dir, cutoff_date)

    sos_raw = _load_jsonl(sandbox_dir / "erp" / "Sales_Order.jsonl", cutoff)
    wos_raw = _load_jsonl(sandbox_dir / "erp" / "Work_Order.jsonl", cutoff)
    boms_raw = _load_jsonl(sandbox_dir / "erp" / "BOM.jsonl", cutoff)
    ncs_path = sandbox_dir / "qms" / "Non_Conformance.jsonl"
    qis_path = sandbox_dir / "qms" / "Quality_Inspection.jsonl"
    qms_nc_visible = ncs_path.exists() and ncs_path.stat().st_size > 0
    qms_qi_visible = qis_path.exists() and qis_path.stat().st_size > 0
    ncs_raw = _load_jsonl(ncs_path, cutoff) if qms_nc_visible else []
    qis_raw = _load_jsonl(qis_path, cutoff) if qms_qi_visible else []
    batches_raw = _load_jsonl(sandbox_dir / "erp" / "Batch.jsonl", cutoff)

    # Map SKU -> BOM raw-material components for recovery capacity estimation
    bom_components_by_sku: dict[str, list[dict[str, Any]]] = {}
    for rec in boms_raw:
        payload = rec.get("payload") or {}
        if payload.get("docstatus") == 2:
            continue
        sku = str(payload.get("item") or "")
        if not sku:
            continue
        comps: list[dict[str, Any]] = []
        for row in payload.get("items") or []:
            if isinstance(row, dict) and row.get("item_code"):
                comps.append({"item_code": str(row["item_code"]), "qty": float(row.get("qty") or 0.0)})
        if comps:
            bom_components_by_sku[sku] = comps

    # Map QI and Batch -> item_code for joining Non_Conformance records to SKUs
    qi_item: dict[str, str] = {}
    qi_rejected_14d: dict[str, list[str]] = defaultdict(list)
    window_start = cutoff - timedelta(days=13)

    for rec in qis_raw:
        payload = rec.get("payload") or {}
        name = str(rec.get("native_id") or payload.get("name") or "")
        code = str(payload.get("item_code") or "")
        if name and code:
            qi_item[name] = code
        status = str(payload.get("status") or "").lower()
        qi_d = _parse_date(payload.get("report_date")) or _record_date(rec)
        if code and status == "rejected" and qi_d is not None and window_start <= qi_d <= cutoff:
            qi_rejected_14d[code].append(str(rec.get("canonical_id") or name))

    batch_item: dict[str, str] = {}
    for rec in batches_raw:
        payload = rec.get("payload") or {}
        bname = str(rec.get("native_id") or payload.get("name") or payload.get("batch_id") or "")
        code = str(payload.get("item") or payload.get("item_code") or "")
        if bname and code:
            batch_item[bname] = code

    nc_14d_by_sku: dict[str, list[str]] = defaultdict(list)
    for rec in ncs_raw:
        payload = rec.get("payload") or {}
        nc_d = _record_date(rec)
        if nc_d is not None and not (window_start <= nc_d <= cutoff):
            continue
        failed_qi = str(payload.get("custom_failed_inspection") or "")
        qms_batch = str(payload.get("custom_qms_batch") or "")
        sku = qi_item.get(failed_qi) or batch_item.get(qms_batch) or str(payload.get("item_code") or "")
        cid = str(rec.get("canonical_id") or rec.get("native_id") or "")
        if sku:
            nc_14d_by_sku[sku].append(cid)

    # Open Work Orders by SKU and by Sales Order
    open_wos_by_sku: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in wos_raw:
        payload = rec.get("payload") or {}
        status = str(payload.get("status") or "")
        if payload.get("docstatus") == 2 or status.lower() in _CLOSED_ORDER_STATUSES:
            continue
        sku = str(payload.get("production_item") or "")
        qty = float(payload.get("qty") or 0.0)
        produced = float(payload.get("produced_qty") or 0.0)
        rem = max(0.0, qty - produced)
        if sku:
            open_wos_by_sku[sku].append(
                {
                    "wo_id": str(rec.get("native_id") or payload.get("name") or ""),
                    "canonical_id": str(rec.get("canonical_id") or ""),
                    "status": status,
                    "sales_order": str(payload.get("sales_order") or ""),
                    "qty": round(qty, 4),
                    "produced_qty": round(produced, 4),
                    "remaining_qty": round(rem, 4),
                    "planned_start_date": str(payload.get("planned_start_date") or ""),
                }
            )

    # Parse open & completed Sales Orders
    open_so_lines: list[dict[str, Any]] = []
    completed_30d_by_sku: dict[str, int] = Counter()
    hist_window_start = cutoff - timedelta(days=29)

    for rec in sos_raw:
        payload = rec.get("payload") or {}
        if payload.get("docstatus") != 1:
            continue
        so_id = str(rec.get("native_id") or payload.get("name") or "")
        so_cid = str(rec.get("canonical_id") or f"Sales Order/{so_id}")
        status = str(payload.get("status") or "")
        status_low = status.lower()
        tx_date = str(payload.get("transaction_date") or "")
        hdr_deliv = str(payload.get("delivery_date") or "")
        customer = str(payload.get("customer") or "")

        for row in payload.get("items") or []:
            if not isinstance(row, dict):
                continue
            sku = str(row.get("item_code") or "")
            if not sku:
                continue
            qty = float(row.get("qty") or 0.0)
            delivered = float(row.get("delivered_qty") or 0.0)
            remaining = max(0.0, qty - delivered)
            deliv_str = str(row.get("delivery_date") or hdr_deliv)

            if status_low in _CLOSED_ORDER_STATUSES or remaining <= 0.0:
                rec_d = _record_date(rec)
                if status_low == "completed" and rec_d is not None and hist_window_start <= rec_d <= cutoff:
                    completed_30d_by_sku[sku] += 1
                continue

            deliv_d = _parse_date(deliv_str)
            days_to_due = (deliv_d - cutoff).days if deliv_d is not None else None
            open_so_lines.append(
                {
                    "sales_order_id": so_id,
                    "canonical_id": so_cid,
                    "customer": customer,
                    "sku": sku,
                    "status": status,
                    "transaction_date": tx_date,
                    "delivery_date": deliv_str,
                    "days_to_due": days_to_due,
                    "is_overdue": bool(days_to_due is not None and days_to_due < 0),
                    "ordered_qty": round(qty, 4),
                    "delivered_qty": round(delivered, 4),
                    "remaining_qty": round(remaining, 4),
                }
            )

    # Track empirical historical partial-delivery / 1-unit-short slip rate across visible SOs <= cutoff
    hist_with_deliveries = 0
    hist_one_unit_short = 0
    hist_completed_late = 0
    for rec in sos_raw:
        payload = rec.get("payload") or {}
        if payload.get("docstatus") != 1:
            continue
        status_low = str(payload.get("status") or "").lower()
        hdr_deliv = _parse_date(payload.get("delivery_date"))
        rec_d = _record_date(rec)
        for row in payload.get("items") or []:
            if not isinstance(row, dict):
                continue
            qty = float(row.get("qty") or 0.0)
            delivered = float(row.get("delivered_qty") or 0.0)
            if delivered > 0:
                hist_with_deliveries += 1
                if 0 < (qty - delivered) <= 2.0:
                    hist_one_unit_short += 1
                if status_low == "completed" and hdr_deliv and rec_d and rec_d > hdr_deliv:
                    hist_completed_late += 1

    # Sort open SOs per SKU in FIFO order: (delivery_date, transaction_date, sales_order_id)
    by_sku: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in open_so_lines:
        by_sku[line["sku"]].append(line)

    items_map = supply_snapshot.get("items", {})
    enriched_orders: list[dict[str, Any]] = []
    sku_pressure_summary: dict[str, dict[str, Any]] = {}

    for sku, lines in sorted(by_sku.items()):
        lines.sort(
            key=lambda x: (
                x["delivery_date"] or "9999-12-31",
                x["transaction_date"] or "",
                x["sales_order_id"],
            )
        )
        item_info = items_map.get(sku, {})
        # Use strictly shippable Finished Goods stock (never Raw Materials!)
        fg_released = float(item_info.get("shippable_fg_stock", item_info.get("released_stock", 0.0)))
        fg_quarantine = float(item_info.get("quarantine_stock", 0.0))
        fg_prod_7d = float(item_info.get("recent_7d_fg_released_qty", 0.0))
        open_wos = open_wos_by_sku.get(sku, [])
        open_wo_rem_qty = round(sum(w["remaining_qty"] for w in open_wos), 4)
        nc_cits = nc_14d_by_sku.get(sku, [])
        rej_qi_cits = qi_rejected_14d.get(sku, [])

        # Incoming submitted POs for BOM components (recovery capacity before deadline)
        bom_incoming: list[str] = []
        for comp in bom_components_by_sku.get(sku, []):
            c_info = items_map.get(comp["item_code"], {})
            for po in c_info.get("active_competing_pos") or []:
                if not po.get("is_draft") and po.get("remaining_qty", 0) > 0:
                    bom_incoming.append(
                        f"{comp['item_code']}:+{po['remaining_qty']}({po['po_id']} due {po.get('schedule_date') or 'n/a'})"
                    )

        competing_ahead = 0.0
        competing_overdue_ahead = 0.0
        for rank, line in enumerate(lines, start=1):
            rem = float(line["remaining_qty"])
            net_surplus = round(fg_released - competing_ahead - rem, 4)
            enriched = {
                **line,
                "fifo_rank": rank,
                "competing_ahead_qty": round(competing_ahead, 4),
                "competing_overdue_ahead_qty": round(competing_overdue_ahead, 4),
                "released_fg_stock": round(fg_released, 4),
                "quarantine_fg_stock": round(fg_quarantine, 4),
                "recent_7d_fg_released_qty": round(fg_prod_7d, 4),
                "bom_incoming_supply": bom_incoming[:4],
                "net_fg_surplus_shortfall": net_surplus,
                "open_work_orders_count": len(open_wos),
                "open_work_orders_remaining_qty": open_wo_rem_qty,
                "open_work_orders": open_wos,
                "recent_14d_nc_count": len(nc_cits) if qms_nc_visible else None,
                "recent_14d_nc_citations": nc_cits[:5] if qms_nc_visible else [],
                "recent_14d_rejected_qi_count": len(rej_qi_cits) if qms_qi_visible else None,
                "recent_14d_rejected_qi_citations": rej_qi_cits[:5] if qms_qi_visible else [],
                "recent_30d_completed_orders_on_sku": completed_30d_by_sku.get(sku, 0),
            }
            enriched_orders.append(enriched)
            competing_ahead += rem
            if line["is_overdue"] or (line["days_to_due"] is not None and line["days_to_due"] <= 0):
                competing_overdue_ahead += rem

        sku_pressure_summary[sku] = {
            "sku": sku,
            "open_orders_count": len(lines),
            "overdue_orders_count": sum(1 for x in lines if x["is_overdue"]),
            "total_open_demand_qty": round(sum(x["remaining_qty"] for x in lines), 4),
            "released_fg_stock": round(fg_released, 4),
            "quarantine_fg_stock": round(fg_quarantine, 4),
            "net_sku_fg_balance": round(fg_released - sum(x["remaining_qty"] for x in lines), 4),
            "open_work_orders_count": len(open_wos),
            "open_work_orders_remaining_qty": open_wo_rem_qty,
            "recent_14d_nc_count": len(nc_cits),
            "recent_14d_rejected_qi_count": len(rej_qi_cits),
        }

    enriched_orders.sort(key=lambda x: (x["delivery_date"] or "9999-12-31", x["sales_order_id"]))

    unique_open_so_ids = {x["sales_order_id"] for x in enriched_orders}
    unique_overdue_so_ids = {x["sales_order_id"] for x in enriched_orders if x["is_overdue"]}

    return {
        "cutoff_date": cutoff_date,
        "total_open_sales_orders": len(unique_open_so_ids),
        "overdue_sales_orders": len(unique_overdue_so_ids),
        "qms_visible": qms_nc_visible or qms_qi_visible,
        "historical_delivery_stats": {
            "orders_with_deliveries": hist_with_deliveries,
            "near_miss_1_to_2_short_count": hist_one_unit_short,
            "completed_late_count": hist_completed_late,
        },
        "open_sales_orders": enriched_orders,
        "sku_pressure_summary": sku_pressure_summary,
    }


# ---------------------------------------------------------------------------
# Unified Event-Clock Analyzer
# ---------------------------------------------------------------------------


def analyze_sandbox(sandbox_dir: Path, cutoff_date: str) -> dict[str, Any]:
    """Run all three pure observable-record Event-Clock analyses on ``sandbox_dir``."""
    sandbox_path = Path(sandbox_dir).resolve()
    decision_norms = induce_decision_norms(sandbox_path, cutoff_date)
    supply_snapshot = compute_supply_snapshot(sandbox_path, cutoff_date, decision_norms=decision_norms)
    fulfilment_pressure = compute_fulfilment_pressure(
        sandbox_path, cutoff_date, supply_snapshot=supply_snapshot
    )
    return {
        "cutoff_date": cutoff_date,
        "sandbox_dir": str(sandbox_path),
        "decision_norms": decision_norms,
        "supply_snapshot": supply_snapshot,
        "fulfilment_pressure": fulfilment_pressure,
    }
