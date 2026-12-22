"""Schema-agnostic OCEL 2.0 Temporal Knowledge Graph (IR) for EnterpriseHarness.

Auto-discovers every JSONL file in a role-scoped enterprise sandbox, strictly
enforces ``record_date <= cutoff_date`` (quarantining undated records instead
of failing open), tracks role-hidden/0-byte tables as ``unknown``, and builds
an Object-Centric Event Log (objects, events, E2O edges, O2O edges) queryable
by any downstream analyzer or LLM agent without hardcoding company schemas.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

_DOC_REF_RE = re.compile(r"\b([A-Z]{2,6}-[A-Z]{2,5}-\d{4}-\d+)\b")
_SF_ID_RE = re.compile(r"\b([0-9a-zA-Z]{15}(?:[0-9a-zA-Z]{3})?)\b")

_DATE_KEYS = (
    "business_date",
    "posting_date",
    "transaction_date",
    "report_date",
    "date",
    "effective_at",
    "creation",
    "CreatedDate",
    "MessageDate",
    "ActivityDate",
    "LastModifiedDate",
    "SystemModstamp",
)

_REF_FIELDS: tuple[tuple[str, str], ...] = (
    ("reference_name", "references"),
    ("sales_order", "for_sales_order"),
    ("purchase_order", "for_purchase_order"),
    ("work_order", "for_work_order"),
    ("item_code", "involves_item"),
    ("production_item", "produces_item"),
    ("item", "involves_item"),
    ("batch_no", "involves_batch"),
    ("custom_qms_batch", "involves_batch"),
    ("custom_failed_inspection", "from_inspection"),
    ("voucher_no", "from_voucher"),
    ("supplier", "with_supplier"),
    ("customer", "with_customer"),
)


def parse_iso_date(val: Any) -> date | None:
    if not val:
        return None
    s = str(val).strip()
    if len(s) >= 10:
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            return None
    return None


def extract_record_date(rec: dict[str, Any]) -> date | None:
    for key in ("business_date", "date", "posting_date", "transaction_date", "report_date"):
        d = parse_iso_date(rec.get(key))
        if d is not None:
            return d
    payload = rec.get("payload")
    if isinstance(payload, dict):
        for key in _DATE_KEYS:
            d = parse_iso_date(payload.get(key))
            if d is not None:
                return d
    return None


@dataclass
class OCELObject:
    object_id: str
    object_type: str
    app: str
    first_seen: str = ""
    last_seen: str = ""
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class OCELEvent:
    event_id: str
    event_type: str
    app: str
    event_date: str
    summary: str = ""
    object_refs: list[tuple[str, str]] = field(default_factory=list)


class TemporalOCELGraph:
    """In-memory OCEL 2.0 Temporal Knowledge Graph over a cutoff-enforced sandbox."""

    def __init__(self, cutoff_date: str) -> None:
        self.cutoff_date = cutoff_date
        self.objects: dict[str, OCELObject] = {}
        self.events: dict[str, OCELEvent] = {}
        self.e2o: dict[str, list[tuple[str, str]]] = defaultdict(list)  # object_id -> [(event_id, qualifier)]
        self.o2o: dict[str, list[tuple[str, str]]] = defaultdict(list)  # object_id -> [(other_id, relation)]
        self.visible_tables: dict[str, int] = {}
        self.hidden_or_empty_tables: set[str] = set()
        self.quarantined_undated_count: int = 0
        self.dropped_future_count: int = 0

    @classmethod
    def build_from_sandbox(cls, sandbox_dir: Path, cutoff_date: str) -> TemporalOCELGraph:
        cutoff = parse_iso_date(cutoff_date)
        if cutoff is None:
            raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")

        kg = cls(cutoff_date=cutoff_date)
        if not sandbox_dir.exists():
            return kg

        for path in sorted(sandbox_dir.rglob("*.jsonl")):
            rel = path.relative_to(sandbox_dir).as_posix()
            app = path.parent.name
            entity_type = path.stem

            if path.stat().st_size == 0:
                kg.hidden_or_empty_tables.add(rel)
                continue

            row_count = 0
            for idx, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue

                rec_d = extract_record_date(rec)
                if rec_d is None:
                    # Fail closed: quarantine undated records rather than leaking future state
                    kg.quarantined_undated_count += 1
                    continue
                if rec_d > cutoff:
                    kg.dropped_future_count += 1
                    continue

                row_count += 1
                d_str = rec_d.isoformat()
                payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
                native_id = str(
                    rec.get("native_id") or payload.get("name") or payload.get("id") or f"{entity_type}:{idx}"
                )
                canonical_id = str(rec.get("canonical_id") or f"{entity_type}/{native_id}")

                # Upsert primary object
                obj = kg.objects.get(native_id)
                if obj is None:
                    kg.objects[native_id] = OCELObject(
                        object_id=native_id,
                        object_type=entity_type,
                        app=app,
                        first_seen=d_str,
                        last_seen=d_str,
                        attrs={
                            "canonical_id": canonical_id,
                            "status": payload.get("status"),
                            "docstatus": payload.get("docstatus"),
                        },
                    )
                else:
                    if d_str < obj.first_seen or not obj.first_seen:
                        obj.first_seen = d_str
                    if d_str >= obj.last_seen:
                        obj.last_seen = d_str
                        obj.attrs["status"] = payload.get("status", obj.attrs.get("status"))
                        obj.attrs["docstatus"] = payload.get("docstatus", obj.attrs.get("docstatus"))

                # Extract E2O & O2O links from structured fields and text references
                refs: list[tuple[str, str]] = [(native_id, "subject")]
                seen_refs = {(native_id, "subject")}

                for field_name, qualifier in _REF_FIELDS:
                    val = payload.get(field_name)
                    if isinstance(val, str) and val.strip():
                        pair = (val.strip(), qualifier)
                        if pair not in seen_refs:
                            seen_refs.add(pair)
                            refs.append(pair)

                # Schema-agnostic foreign-key extraction for CRM/SaaS `*Id` fields (e.g. AccountId, WhatId, Lead__c)
                for field_name, val in payload.items():
                    if not isinstance(val, str):
                        continue
                    v = val.strip()
                    if not v or v == native_id:
                        continue
                    is_fk = (
                        field_name != "Id"
                        and (field_name.endswith("Id") or field_name.endswith("__c"))
                        and 15 <= len(v) <= 18
                        and v.isalnum()
                        and any(ch.isdigit() for ch in v)
                    )
                    if is_fk:
                        qual = field_name.lower()
                        pair = (v, qual)
                        if pair not in seen_refs:
                            seen_refs.add(pair)
                            refs.append(pair)

                for item_row in payload.get("items") or []:
                    if isinstance(item_row, dict):
                        ic = str(item_row.get("item_code") or "").strip()
                        if ic and (ic, "line_item") not in seen_refs:
                            seen_refs.add((ic, "line_item"))
                            refs.append((ic, "line_item"))

                text_blob = " ".join(
                    str(payload.get(k) or "")
                    for k in ("subject", "description", "body", "Subject", "Description", "TextBody", "Body")
                    if payload.get(k)
                )
                for m in _DOC_REF_RE.findall(text_blob):
                    if m != native_id and (m, "mentions") not in seen_refs:
                        seen_refs.add((m, "mentions"))
                        refs.append((m, "mentions"))

                ev_id = canonical_id
                summary = str(
                    payload.get("subject")
                    or payload.get("Subject")
                    or payload.get("Title")
                    or payload.get("Name")
                    or payload.get("description")
                    or payload.get("Description")
                    or payload.get("status")
                    or payload.get("Status")
                    or payload.get("StageName")
                    or ""
                )[:140]
                ev = OCELEvent(
                    event_id=ev_id,
                    event_type=f"{app}.{entity_type}",
                    app=app,
                    event_date=d_str,
                    summary=summary,
                    object_refs=refs,
                )
                kg.events[ev_id] = ev
                for ref_obj, qual in refs:
                    kg.e2o[ref_obj].append((ev_id, qual))
                    if ref_obj != native_id:
                        kg.o2o[native_id].append((ref_obj, qual))
                        kg.o2o[ref_obj].append((native_id, f"rev_{qual}"))

            if row_count == 0:
                kg.hidden_or_empty_tables.add(rel)
            else:
                kg.visible_tables[rel] = row_count

        return kg

    def is_table_visible(self, rel_path: str) -> bool:
        """Return True iff the table has at least one valid record <= cutoff_date."""
        return rel_path in self.visible_tables and self.visible_tables[rel_path] > 0

    def query_object_timeline(self, object_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Return chronological OCEL events touching ``object_id`` <= cutoff_date."""
        rows: list[dict[str, Any]] = []
        for ev_id, qual in self.e2o.get(object_id, []):
            ev = self.events.get(ev_id)
            if ev is None:
                continue
            rows.append(
                {
                    "event_id": ev.event_id,
                    "event_type": ev.event_type,
                    "event_date": ev.event_date,
                    "qualifier": qual,
                    "summary": ev.summary,
                }
            )
        rows.sort(key=lambda r: (r["event_date"], r["event_id"]))
        return rows[-limit:]

    def query_neighbors(self, object_id: str, *, max_neighbors: int = 25) -> list[dict[str, str]]:
        """Return direct O2O neighbor objects linked to ``object_id``."""
        seen: set[tuple[str, str]] = set()
        out: list[dict[str, str]] = []
        for other_id, rel in self.o2o.get(object_id, []):
            if (other_id, rel) in seen:
                continue
            seen.add((other_id, rel))
            other = self.objects.get(other_id)
            out.append(
                {
                    "object_id": other_id,
                    "object_type": other.object_type if other else "external",
                    "relation": rel,
                }
            )
            if len(out) >= max_neighbors:
                break
        return out

    def find_mentioned_objects(self, text: str, *, max_objects: int = 12) -> list[str]:
        """Schema-agnostically match any known OCEL object ID mentioned in ``text``."""
        if not text:
            return []
        found: list[str] = []
        seen: set[str] = set()
        # Fast exact token lookup for Salesforce 15/18-char IDs and doc IDs first
        for token in _SF_ID_RE.findall(text):
            if token in self.objects and token not in seen:
                seen.add(token)
                found.append(token)
                if len(found) >= max_objects:
                    return found
        # Fall back to longest-first substring scan for non-alnum / short IDs
        for obj_id in sorted(self.objects.keys(), key=len, reverse=True):
            if len(obj_id) < 3 or obj_id in seen:
                continue
            if obj_id in text:
                seen.add(obj_id)
                found.append(obj_id)
                if len(found) >= max_objects:
                    break
        return found

    def render_generic_brief(self, prompt_text: str, *, max_events_per_obj: int = 6) -> list[str]:
        """Render a 100% company-agnostic OCEL 2.0 brief for any objects mentioned in ``prompt_text``."""
        lines: list[str] = []
        mentioned = self.find_mentioned_objects(prompt_text)
        if not mentioned:
            return lines
        lines.append("[OCEL 2.0 Temporal KG — Focal Object Timelines & Neighbors]")
        for obj_id in mentioned[:8]:
            obj = self.objects[obj_id]
            status = obj.attrs.get("status")
            st_str = f", status={status}" if status is not None else ""
            lines.append(
                f"- {obj_id} ({obj.app}.{obj.object_type}{st_str}, seen={obj.first_seen}..{obj.last_seen})"
            )
            timeline = self.query_object_timeline(obj_id, limit=max_events_per_obj)
            for ev in timeline[-max_events_per_obj:]:
                summ = ev["summary"].replace("\n", " ")[:100]
                lines.append(
                    f"  * {ev['event_date']} [{ev['event_type']}/{ev['qualifier']}] {ev['event_id']}: {summ}"
                )
            neighbors = self.query_neighbors(obj_id, max_neighbors=6)
            if neighbors:
                n_str = ", ".join(f"{n['object_id']}({n['relation']})" for n in neighbors)
                lines.append(f"  * Linked objects: {n_str}")
        if self.hidden_or_empty_tables:
            hidden_preview = ", ".join(sorted(self.hidden_or_empty_tables)[:8])
            more = (
                f" (+{len(self.hidden_or_empty_tables) - 8} more)"
                if len(self.hidden_or_empty_tables) > 8
                else ""
            )
            lines.append(f"- Role-hidden/empty tables (treat as UNKNOWN, never 0): {hidden_preview}{more}")
        return lines

    def export_summary(self) -> dict[str, Any]:
        return {
            "cutoff_date": self.cutoff_date,
            "objects_count": len(self.objects),
            "events_count": len(self.events),
            "visible_tables_count": len(self.visible_tables),
            "hidden_or_empty_tables_count": len(self.hidden_or_empty_tables),
            "hidden_or_empty_tables": sorted(self.hidden_or_empty_tables),
            "quarantined_undated_count": self.quarantined_undated_count,
            "dropped_future_count": self.dropped_future_count,
        }
