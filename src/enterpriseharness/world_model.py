"""Minimal, domain-agnostic Enterprise World Model POC.

Zero hardcoded company names, zero hardcoded table/warehouse/regex rules.
Works identically on:
  - Cutoff-enforced multi-app JSONL sandboxes (e.g., Norvale 9-app workspaces)
  - Multi-system SQLite databases (e.g., norvale_dev30.db, CRMArena-Pro Salesforce SQLite)

Implements the four core pillars of the manager's architecture:
  1. Context Factory + Auto-Discovered Join Graph (exact value-overlap foreign keys)
  2. Cutoff-Enforced Chronological Object Timelines & Generic Ledger Summaries
  3. Empirical Cadence & Transition Induction from Observable History (<= cutoff)
  4. Versioned Expert Rule Cards (data, not code) + Universal Citation Provenance Check
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from statistics import median
from typing import Any

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_/-]{2,63}")

_DATE_FIELD_CANDIDATES = (
    "business_date",
    "posting_date",
    "transaction_date",
    "report_date",
    "date",
    "effective_at",
    "event_time",
    "event_date",
    "eventdate",
    "timestamp",
    "created_at",
    "created_date",
    "CreatedDate",
    "MessageDate",
    "ActivityDate",
    "CloseDate",
    "LastModifiedDate",
    "creation",
)

_DATE_FIELD_CANDIDATES_LOWER = tuple(k.lower() for k in _DATE_FIELD_CANDIDATES)

_OBSERVED_DATE_KEY_TOKENS = (
    "modified",
    "updated",
    "closed",
    "created",
    "creation",
    "event_time",
    "event_date",
    "eventdate",
    "timestamp",
    "posting_date",
    "transaction_date",
    "business_date",
    "report_date",
    "effective_at",
    "messagedate",
    "activitydate",
    "closedate",
    "lastmodifieddate",
    "systemmodstamp",
    "completed_at",
    "completed_date",
    "resolved_at",
    "resolved_date",
    "submitted_at",
    "cancelled_at",
    "canceled_at",
    "deleted_at",
)

_PLANNED_DATE_KEY_TOKENS = (
    "due",
    "expect",
    "schedul",
    "expir",
    "valid_until",
    "valid_to",
    "deadline",
    "required_by",
    "delivery_date",
    "target_date",
    "planned",
)

_ID_FIELD_CANDIDATES = (
    "native_id",
    "Id",
    "id",
    "name",
    "canonical_id",
)

_TEXT_FIELD_HINTS = (
    "subject",
    "body",
    "description",
    "title",
    "textbody",
    "comment",
    "summary",
    "message",
)

_STATUS_NOISE = frozenset(
    {
        "draft",
        "open",
        "closed",
        "active",
        "inactive",
        "completed",
        "cancelled",
        "canceled",
        "pending",
        "approved",
        "rejected",
        "true",
        "false",
        "none",
        "null",
        "yes",
        "no",
        "new",
        "working",
        "escalated",
        "high",
        "medium",
        "low",
        "normal",
        "usd",
        "eur",
        "nos",
        "kg",
        "ea",
        "unit",
    }
)


def parse_iso_date(val: Any) -> date | None:
    if not val:
        return None
    s = str(val).strip()
    if len(s) >= 10 and _ISO_DATE_RE.match(s):
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            return None
    return None


def _is_cancelled_row(row: dict[str, Any]) -> bool:
    if row.get("is_cancelled") in (1, True, "1", "true", "True"):
        return True
    if row.get("docstatus") in (2, "2"):
        return True
    st = str(row.get("status") or row.get("Status") or "").strip().lower()
    return st in ("cancelled", "canceled")


def _looks_like_id_value(v: str) -> bool:
    s = v.strip()
    if len(s) < 3 or len(s) > 64:
        return False
    if " " in s and not s.startswith("<"):
        return False
    if s.lower() in _STATUS_NOISE:
        return False
    if _ISO_DATE_RE.match(s):
        return False
    # Accept structured codes/IDs (contain a digit, hyphen, underscore, or uppercase token)
    has_digit = any(ch.isdigit() for ch in s)
    has_sep = any(ch in "-_/" for ch in s)
    is_upper_code = s.isupper() and s.isalpha() and len(s) <= 12
    return has_digit or has_sep or is_upper_code


@dataclass
class JoinEdge:
    left_table: str
    left_col: str
    right_table: str
    right_col: str
    overlap_count: int
    left_distinct: int
    right_distinct: int
    sample_values: list[str] = field(default_factory=list)


@dataclass
class ExpertRuleCard:
    rule_id: str
    scope: str
    text: str
    version: int = 1
    valid_from: str = ""
    learned_at: str = ""
    retired: bool = False
    support_count: int = 0
    evidence_ids: list[str] = field(default_factory=list)


class MinimalWorldModel:
    """Domain-agnostic enterprise world model built strictly from observable records."""

    def __init__(self, source_name: str, cutoff_date: str | None = None) -> None:
        self.source_name = source_name
        self.cutoff_date = cutoff_date
        self.cutoff: date | None = parse_iso_date(cutoff_date) if cutoff_date else None
        self.tables: dict[str, list[dict[str, Any]]] = {}
        self.hidden_or_empty_tables: set[str] = set()
        self.quarantined_undated: int = 0
        self.dropped_future: int = 0
        self.valid_ids: set[str] = set()
        self.valid_id_prefixes15: set[str] = set()
        self.entity_to_rows: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.joins: list[JoinEdge] = []
        self.signed_numeric_cols: dict[str, list[str]] = {}
        self.child_tables: set[str] = set()
        self.rule_cards: list[ExpertRuleCard] = []

    # ------------------------------------------------------------------
    # 1. Universal Ingestion (JSONL directory OR SQLite database)
    # ------------------------------------------------------------------

    @classmethod
    def from_jsonl_dir(cls, root: Path, cutoff_date: str | None = None) -> MinimalWorldModel:
        wm = cls(source_name=str(root), cutoff_date=cutoff_date)
        root = Path(root).resolve()
        for path in sorted(root.rglob("*.jsonl")):
            rel = path.relative_to(root).as_posix()
            tname = f"{path.parent.name}.{path.stem}"
            if path.stat().st_size == 0:
                wm.hidden_or_empty_tables.add(rel)
                continue

            rows: list[dict[str, Any]] = []
            child_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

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

                flat = wm._flatten_jsonl_record(rec, tname, idx)
                rec_d = wm._extract_row_date(flat)
                if wm.cutoff is not None:
                    if rec_d is None:
                        wm.quarantined_undated += 1
                        continue
                    if rec_d > wm.cutoff or wm._has_post_cutoff_date(flat):
                        wm.dropped_future += 1
                        continue
                flat["_date"] = rec_d.isoformat() if rec_d else ""
                rows.append(flat)

                # Generically normalize nested list-of-dicts (e.g. order lines) into child tables
                payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
                parent_id = flat["_primary_id"]
                parent_status = flat.get("status") or flat.get("Status") or ""
                parent_docstatus = flat.get("docstatus")
                for k, v in payload.items():
                    if isinstance(v, list) and v and isinstance(v[0], dict):
                        for item in v:
                            if not isinstance(item, dict):
                                continue
                            crow = {
                                "_parent_id": parent_id,
                                "_parent_canonical_id": flat["_canonical_id"],
                                "_parent_status": parent_status,
                                "_parent_docstatus": parent_docstatus,
                                "_date": flat["_date"],
                                **item,
                            }
                            child_rows[f"{tname}__{k}"].append(crow)

            if rows:
                wm.tables[tname] = rows
                for cname, crows in child_rows.items():
                    wm.tables[cname] = crows
                    wm.child_tables.add(cname)

        wm._build_indexes()
        return wm

    @classmethod
    def from_sqlite(
        cls,
        db_path: Path,
        cutoff_date: str | None = None,
        *,
        max_rows_per_table: int = 50000,
        allow_undated_master_tables: bool = False,
    ) -> MinimalWorldModel:
        wm = cls(source_name=str(db_path), cutoff_date=cutoff_date)
        uri = f"file:{Path(db_path).resolve()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            for tbl in tables:
                cur = conn.execute(f'SELECT * FROM "{tbl}" LIMIT ?', (max_rows_per_table,))
                fetched = cur.fetchall()
                if not fetched:
                    wm.hidden_or_empty_tables.add(tbl)
                    continue
                col_names = [str(k).lower() for k in fetched[0].keys()]
                table_has_date_col = any(
                    any(tok in c for tok in ("date", "time", "created", "modified", "updated"))
                    for c in col_names
                )
                rows: list[dict[str, Any]] = []
                for idx, r in enumerate(fetched):
                    d = dict(r)
                    rec_d = wm._extract_row_date(d)
                    if wm.cutoff is not None:
                        if rec_d is None and (table_has_date_col or not allow_undated_master_tables):
                            wm.quarantined_undated += 1
                            continue
                        if (rec_d is not None and rec_d > wm.cutoff) or wm._has_post_cutoff_date(d):
                            wm.dropped_future += 1
                            continue
                    pid = wm._extract_primary_id(d, tbl, idx)
                    d["_primary_id"] = pid
                    d["_canonical_id"] = f"{tbl}/{pid}"
                    d["_date"] = rec_d.isoformat() if rec_d else ""
                    rows.append(d)
                if rows:
                    wm.tables[tbl] = rows
        finally:
            conn.close()

        wm._build_indexes()
        return wm

    def _flatten_jsonl_record(self, rec: dict[str, Any], tname: str, idx: int) -> dict[str, Any]:
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
        flat: dict[str, Any] = {}
        for k, v in payload.items():
            if not isinstance(v, (list, dict)):
                flat[k] = v
        for k in ("business_date", "native_id", "canonical_id", "source", "entity"):
            if k in rec and rec[k] is not None:
                flat[k] = rec[k]
        pid = self._extract_primary_id(flat, tname, idx)
        flat["_primary_id"] = pid
        flat["_canonical_id"] = str(rec.get("canonical_id") or f"{tname}/{pid}")
        return flat

    @staticmethod
    def _extract_primary_id(row: dict[str, Any], tname: str, idx: int) -> str:
        for key in _ID_FIELD_CANDIDATES:
            val = row.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        return f"{tname}:{idx}"

    @staticmethod
    def _extract_row_date(row: dict[str, Any]) -> date | None:
        lower_map = {k.lower(): v for k, v in row.items()}
        for key in _DATE_FIELD_CANDIDATES_LOWER:
            if key in lower_map:
                d = parse_iso_date(lower_map[key])
                if d is not None:
                    return d
        return None

    def _has_post_cutoff_date(self, row: dict[str, Any]) -> bool:
        if self.cutoff is None:
            return False
        for k, v in row.items():
            if k.startswith("_"):
                continue
            kl = k.lower()
            # A bare date can be a deadline when the export dates observation and creation.
            # Explicit event and edit timestamps still apply.
            if (
                kl == "date"
                and "_canonical_id" in row
                and parse_iso_date(row.get("business_date"))
                and parse_iso_date(row.get("creation"))
            ):
                continue
            if kl in _DATE_FIELD_CANDIDATES_LOWER or (
                any(tok in kl for tok in _OBSERVED_DATE_KEY_TOKENS)
                and not any(skip in kl for skip in _PLANNED_DATE_KEY_TOKENS)
            ):
                d = parse_iso_date(v)
                if d is not None and d > self.cutoff:
                    return True
        return False

    # ------------------------------------------------------------------
    # 2. Index Building + Auto-Discovered Value-Overlap Join Graph
    # ------------------------------------------------------------------

    def _build_indexes(self) -> None:
        # 2a. Collect valid IDs and column value sets for join discovery
        col_values: dict[tuple[str, str], set[str]] = {}
        col_row_counts: dict[tuple[str, str], int] = {}

        for tname, rows in self.tables.items():
            num_pos: dict[str, int] = defaultdict(int)
            num_neg: dict[str, int] = defaultdict(int)
            col_seen: dict[str, set[str]] = defaultdict(set)

            for idx, row in enumerate(rows):
                pid = str(row.get("_primary_id") or "")
                cid = str(row.get("_canonical_id") or "")
                for vid in (pid, cid):
                    if vid:
                        self.valid_ids.add(vid)
                        if len(vid) in (15, 18) and vid.isalnum():
                            self.valid_id_prefixes15.add(vid[:15])
                if pid and _looks_like_id_value(pid):
                    self.entity_to_rows[pid].append((tname, idx))

                for k, v in row.items():
                    if k.startswith("_") and k != "_parent_id":
                        continue
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        if v > 0:
                            num_pos[k] += 1
                        elif v < 0:
                            num_neg[k] += 1
                    elif isinstance(v, str):
                        s = v.strip()
                        if _looks_like_id_value(s):
                            col_seen[k].add(s)
                            if s != pid:
                                self.entity_to_rows[s].append((tname, idx))

            # Identify signed ledger columns generically (both positive and negative movements exist)
            signed = [k for k in num_pos if num_neg.get(k, 0) > 0]
            if signed:
                self.signed_numeric_cols[tname] = sorted(signed)

            for k, vals in col_seen.items():
                if vals and k not in ("source", "entity"):
                    col_values[(tname, k)] = vals
                    col_row_counts[(tname, k)] = len(rows)

        # 2b. Scan free-text columns for mentions of known entity IDs (zero domain regexes!)
        mentionable_ids = {
            eid for eid in self.entity_to_rows if len(eid) >= 5 and any(c.isdigit() for c in eid)
        }
        if mentionable_ids:
            for tname, rows in self.tables.items():
                for idx, row in enumerate(rows):
                    for k, v in row.items():
                        if not isinstance(v, str) or len(v) < 8:
                            continue
                        if not any(h in k.lower() for h in _TEXT_FIELD_HINTS):
                            continue
                        for tok in set(_TOKEN_RE.findall(v)):
                            if tok in mentionable_ids:
                                if (tname, idx) not in self.entity_to_rows[tok]:
                                    self.entity_to_rows[tok].append((tname, idx))

        # 2c. Discover cross-table joins by exact value-set intersection
        self.joins = self._discover_joins(col_values)

    @staticmethod
    def _discover_joins(col_values: dict[tuple[str, str], set[str]]) -> list[JoinEdge]:
        # Invert value -> list[(table, col)] for O(N) join discovery instead of O(T^2)
        val_to_cols: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for tc, vals in col_values.items():
            # Skip ultra-dense non-ID noise columns
            if len(vals) > 25000:
                continue
            for v in vals:
                val_to_cols[v].append(tc)

        pair_overlaps: dict[tuple[tuple[str, str], tuple[str, str]], list[str]] = defaultdict(list)
        for val, tcs in val_to_cols.items():
            if len(tcs) < 2 or len(tcs) > 25:
                continue
            tcs_sorted = sorted(tcs)
            for i in range(len(tcs_sorted)):
                t1, c1 = tcs_sorted[i]
                for j in range(i + 1, len(tcs_sorted)):
                    t2, c2 = tcs_sorted[j]
                    if t1 == t2:
                        continue
                    pair = ((t1, c1), (t2, c2))
                    pair_overlaps[pair].append(val)

        edges: list[JoinEdge] = []
        for ((t1, c1), (t2, c2)), shared in pair_overlaps.items():
            ov = len(shared)
            d1 = len(col_values[(t1, c1)])
            d2 = len(col_values[(t2, c2)])
            min_d = min(d1, d2)
            ratio = ov / max(1, min_d)
            # Keep selective joins: either >=2 shared IDs, or 1 shared ID with >=50% containment
            if ov >= 2 or (ov == 1 and ratio >= 0.5 and any(ch.isdigit() for ch in shared[0])):
                edges.append(
                    JoinEdge(
                        left_table=t1,
                        left_col=c1,
                        right_table=t2,
                        right_col=c2,
                        overlap_count=ov,
                        left_distinct=d1,
                        right_distinct=d2,
                        sample_values=sorted(shared)[:4],
                    )
                )
        edges.sort(key=lambda e: (-e.overlap_count, e.left_table, e.right_table))
        return edges

    # ------------------------------------------------------------------
    # 3. Query: Focal Entity Detection, Generic Ledgers, Timelines & Norms
    # ------------------------------------------------------------------

    def find_mentioned_entities(self, query_text: str, *, max_entities: int = 10) -> list[str]:
        found: list[str] = []
        seen: set[str] = set()
        for tok in _TOKEN_RE.findall(query_text):
            # Skip pure numbers (e.g. order quantities like "204") so they don't match numeric row IDs
            if tok.isdigit():
                continue
            if tok in self.entity_to_rows and tok not in seen:
                seen.add(tok)
                found.append(tok)
                if len(found) >= max_entities:
                    return found
        return found

    def generic_ledger_balances(self, entity_id: str) -> list[dict[str, Any]]:
        """Generically aggregate signed numeric columns grouped by categorical columns (zero domain rules)."""
        out: list[dict[str, Any]] = []
        by_table: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for tname, idx in self.entity_to_rows.get(entity_id, []):
            if tname in self.signed_numeric_cols:
                by_table[tname].append(self.tables[tname][idx])

        for tname, rows in sorted(by_table.items()):
            active = [r for r in rows if not _is_cancelled_row(r)]
            if not active:
                continue
            for num_col in self.signed_numeric_cols[tname]:
                # Pick low-cardinality categorical bucket columns (exclude unique IDs, timestamps, vouchers)
                group_cols = []
                for k in active[0]:
                    if k.startswith("_") or k in (
                        "native_id",
                        "canonical_id",
                        "source",
                        "entity",
                        "name",
                        "id",
                        "Id",
                    ):
                        continue
                    kl = k.lower()
                    if any(
                        skip in kl
                        for skip in (
                            "date",
                            "time",
                            "voucher",
                            "bundle",
                            "batch",
                            "serial",
                            "creation",
                            "modified",
                        )
                    ):
                        continue
                    if not isinstance(active[0].get(k), str):
                        continue
                    distinct_vals = {str(r.get(k) or "") for r in active}
                    if 2 <= len(distinct_vals) <= min(12, max(2, len(active) // 2)):
                        group_cols.append((len(distinct_vals), k))
                group_cols.sort()
                chosen_gcols = [k for _, k in group_cols[:2]]
                if not chosen_gcols:
                    for k in active[0]:
                        if k.lower() in ("warehouse", "location", "account", "bucket", "stage", "status"):
                            chosen_gcols.append(k)
                total = round(sum(float(r.get(num_col) or 0.0) for r in active), 4)
                grouped: dict[str, dict[str, float]] = {}
                for gcol in chosen_gcols[:2]:
                    buckets: dict[str, float] = defaultdict(float)
                    for r in active:
                        buckets[str(r.get(gcol) or "unknown")] += float(r.get(num_col) or 0.0)
                    grouped[gcol] = {bk: round(val, 4) for bk, val in sorted(buckets.items())}
                out.append(
                    {
                        "table": tname,
                        "numeric_col": num_col,
                        "row_count": len(active),
                        "total": total,
                        "grouped": grouped,
                    }
                )
        return out

    def linked_order_or_line_rows(self, entity_id: str, *, limit: int = 12) -> list[dict[str, Any]]:
        """Surface non-closed child/line rows referencing `entity_id` with exact numeric columns."""
        results: list[dict[str, Any]] = []
        for tname, idx in self.entity_to_rows.get(entity_id, []):
            if tname not in self.child_tables:
                continue
            row = self.tables[tname][idx]
            if _is_cancelled_row(row):
                continue
            p_status = str(row.get("_parent_status") or "").strip()
            if p_status.lower() in ("completed", "closed", "cancelled", "canceled", "stopped"):
                continue
            if row.get("_parent_docstatus") in (2, "2"):
                continue
            nums = {
                k: round(float(v), 4)
                for k, v in row.items()
                if isinstance(v, (int, float))
                and not isinstance(v, bool)
                and any(tok in k.lower() for tok in ("qty", "amount", "rate", "price", "total"))
            }
            results.append(
                {
                    "table": tname,
                    "parent_id": row.get("_parent_id"),
                    "parent_canonical_id": row.get("_parent_canonical_id"),
                    "parent_status": p_status,
                    "date": row.get("_date", ""),
                    "numeric_fields": nums,
                }
            )
        results.sort(key=lambda r: (r["parent_status"].lower() != "draft", r["date"], str(r["parent_id"])))
        return sorted(results[-limit:], key=lambda r: (r["date"], str(r["parent_id"])))

    def object_timeline(self, entity_id: str, *, limit: int = 12) -> list[dict[str, Any]]:
        """Chronological dated events touching `entity_id` across ALL tables <= cutoff."""
        events: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for tname, idx in self.entity_to_rows.get(entity_id, []):
            if tname in self.child_tables:
                continue
            row = self.tables[tname][idx]
            cid = str(row.get("_canonical_id") or "")
            if (tname, cid) in seen:
                continue
            seen.add((tname, cid))
            summary = ""
            for k in (
                "activity",
                "Activity",
                "subject",
                "Subject",
                "Title",
                "Name",
                "description",
                "Description",
                "status",
                "Status",
            ):
                val = row.get(k)
                if isinstance(val, str) and val.strip():
                    summary = val.strip().replace("\n", " ")[:120]
                    break
            events.append(
                {
                    "date": row.get("_date", ""),
                    "table": tname,
                    "canonical_id": cid,
                    "summary": summary,
                }
            )
        events.sort(key=lambda e: (e["date"], e["canonical_id"]))
        return events[-limit:]

    def induce_transitions(
        self, *, max_states: int = 8
    ) -> dict[str, dict[str, list[tuple[str, int, float]]]]:
        """Domain-agnostic empirical state-transition model P(state_{t+1} | state_t) <= cutoff."""
        out: dict[str, dict[str, list[tuple[str, int, float]]]] = {}
        for tname, rows in self.tables.items():
            if tname in self.child_tables or len(rows) < 10:
                continue
            sample = rows[0]
            # Find an object-grouping column and a categorical state/activity column
            id_col = next(
                (
                    c
                    for c in ("case_id", "reference_name", "OpportunityId", "CaseId", "parent_id")
                    if c in sample
                ),
                None,
            )
            state_col = next(
                (c for c in ("activity", "StageName", "stage", "status", "Status", "action") if c in sample),
                None,
            )
            if not id_col or not state_col:
                continue
            by_obj: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
            for idx, r in enumerate(rows):
                oid = str(r.get(id_col) or "").strip()
                st = str(r.get(state_col) or "").strip()
                if not oid or not st:
                    continue
                order_key = str(r.get("event_time") or r.get("_date") or "")
                ev_idx = (
                    int(r.get("event_index") or idx) if str(r.get("event_index") or "").isdigit() else idx
                )
                by_obj[oid].append((order_key, ev_idx, st))
            counts: dict[str, Counter[str]] = defaultdict(Counter)
            for seq in by_obj.values():
                if len(seq) < 2:
                    continue
                seq.sort(key=lambda x: (x[0], x[1]))
                for (_, _, s1), (_, _, s2) in zip(seq, seq[1:], strict=False):
                    counts[s1][s2] += 1
            if not counts:
                continue
            table_trans: dict[str, list[tuple[str, int, float]]] = {}
            for s1, ctr in sorted(counts.items(), key=lambda kv: -sum(kv[1].values()))[:max_states]:
                tot = sum(ctr.values())
                table_trans[s1] = [(s2, cnt, round(cnt / tot, 3)) for s2, cnt in ctr.most_common(4)]
            out[f"{tname}.{state_col}"] = table_trans
        return out

    def induce_event_cadence(self) -> dict[str, Any]:
        """Generically measure inter-event day gaps for objects with repeated dated text/communication events."""
        gaps: list[int] = []
        per_table_counts: Counter[str] = Counter()
        for _eid, refs in self.entity_to_rows.items():
            if len(refs) < 2:
                continue
            dated_by_table: dict[str, list[date]] = defaultdict(list)
            for tname, idx in refs:
                if tname in self.child_tables:
                    continue
                row = self.tables[tname][idx]
                has_text = any(
                    isinstance(row.get(k), str) and len(str(row.get(k))) >= 20
                    for k in ("subject", "body", "description", "TextBody", "Description")
                )
                d = parse_iso_date(row.get("_date"))
                if has_text and d is not None:
                    dated_by_table[tname].append(d)
            for tname, dlist in dated_by_table.items():
                uniq = sorted(set(dlist))
                for d1, d2 in zip(uniq, uniq[1:], strict=False):
                    g = (d2 - d1).days
                    if 0 < g <= 14:
                        gaps.append(g)
                        per_table_counts[tname] += 1
        return {
            "median_inter_event_days": round(float(median(gaps)), 2) if gaps else None,
            "sample_intervals": len(gaps),
            "by_table": dict(per_table_counts.most_common(5)),
        }

    # ------------------------------------------------------------------
    # 4. Versioned Expert Rules + Universal Citation Verifier + Brief
    # ------------------------------------------------------------------

    def add_expert_rule(
        self,
        rule_id: str,
        scope: str,
        text: str,
        *,
        valid_from: str = "",
        learned_at: str = "",
        retired: bool = False,
        support_count: int = 0,
        evidence_ids: list[str] | None = None,
    ) -> ExpertRuleCard:
        prior = [r.version for r in self.rule_cards if r.rule_id == rule_id]
        card = ExpertRuleCard(
            rule_id=rule_id,
            scope=scope,
            text=text.strip(),
            version=(max(prior) + 1) if prior else 1,
            valid_from=valid_from,
            learned_at=learned_at,
            retired=retired,
            support_count=support_count,
            evidence_ids=list(evidence_ids or []),
        )
        self.rule_cards.append(card)
        return card

    def active_rule_cards(self, *, max_cards: int = 4) -> list[ExpertRuleCard]:
        """Return latest non-retired cards respecting BOTH learned_at <= cutoff AND valid_from <= cutoff."""
        latest: dict[str, ExpertRuleCard] = {}
        for card in self.rule_cards:
            if self.cutoff_date:
                if card.valid_from and card.valid_from > self.cutoff_date:
                    continue
                if card.learned_at and card.learned_at > self.cutoff_date:
                    continue
            if card.evidence_ids:
                if not self.verify_citations(card.evidence_ids)["ok"]:
                    continue
            prev = latest.get(card.rule_id)
            if prev is None or card.version >= prev.version:
                latest[card.rule_id] = card
        active = [c for c in latest.values() if not c.retired]
        active.sort(key=lambda c: (-c.support_count, c.rule_id))
        return active[:max_cards]

    def export_ocel_kg(self, *, max_objects: int = 120, max_events: int = 200) -> dict[str, Any]:
        """Export a converged OCEL 2.0 Temporal Knowledge Graph (objects, events, E2O, O2O, joins, rules)."""
        objects: dict[str, dict[str, Any]] = {}
        events: list[dict[str, Any]] = []
        e2o: list[dict[str, str]] = []
        o2o_set: set[tuple[str, str, str]] = set()

        for tname, rows in sorted(self.tables.items()):
            if tname in self.child_tables:
                continue
            for r in rows[:max_events]:
                pid = str(r.get("_primary_id") or "")
                cid = str(r.get("_canonical_id") or "")
                dt = str(r.get("_date") or "")
                if pid and len(objects) < max_objects and pid not in objects:
                    objects[pid] = {
                        "id": pid,
                        "canonical_id": cid,
                        "type": tname,
                        "status": r.get("status") or r.get("Status") or "",
                        "last_date": dt,
                    }
                if len(events) < max_events and dt:
                    ev_id = cid or f"{tname}:{pid}"
                    summary = ""
                    for k in ("subject", "Subject", "activity", "Title", "description", "status", "Status"):
                        v = r.get(k)
                        if isinstance(v, str) and v.strip():
                            summary = v.strip().replace("\n", " ")[:100]
                            break
                    events.append({"id": ev_id, "type": tname, "date": dt, "summary": summary})
                    if pid:
                        e2o.append({"event_id": ev_id, "object_id": pid, "qualifier": "subject"})
                    for k, v in r.items():
                        if k.startswith("_") or not isinstance(v, str):
                            continue
                        vs = v.strip()
                        if vs != pid and vs in objects:
                            e2o.append({"event_id": ev_id, "object_id": vs, "qualifier": k})
                            o2o_set.add((pid, vs, k))

        return {
            "format": "OCEL-2.0-TemporalKG",
            "source_name": self.source_name,
            "cutoff_date": self.cutoff_date,
            "objects": list(objects.values()),
            "events": events,
            "e2o": e2o[:400],
            "o2o": [{"source": a, "target": b, "relation": rel} for a, b, rel in sorted(o2o_set)[:300]],
            "joins": [asdict(j) for j in self.joins[:25]],
            "signed_ledger_tables": self.signed_numeric_cols,
            "transitions": self.induce_transitions(),
            "rule_cards": [asdict(c) for c in self.active_rule_cards(max_cards=10)],
            "hidden_or_empty_tables": sorted(self.hidden_or_empty_tables),
        }

    def verify_citations(self, citations: list[str]) -> dict[str, Any]:
        verified: list[str] = []
        invalid: list[str] = []
        for raw in citations:
            s = str(raw).strip()
            ok = s in self.valid_ids
            if not ok and "/" in s:
                tail = s.split("/", 1)[1].strip()
                ok = tail in self.valid_ids or (len(tail) >= 15 and tail[:15] in self.valid_id_prefixes15)
            if not ok and len(s) >= 15 and s[:15] in self.valid_id_prefixes15:
                ok = True
            (verified if ok else invalid).append(s)
        return {
            "verified": verified,
            "invalid": invalid,
            "ok": len(citations) > 0 and len(invalid) == 0,
        }

    def build_brief(self, query_text: str, *, max_chars: int = 3800) -> str:
        """Render a compact, domain-agnostic context brief for any enterprise question."""
        entities = self.find_mentioned_entities(query_text)
        lines: list[str] = [
            f"=== Minimal Enterprise World Model Brief (cutoff={self.cutoff_date or 'none'}) ===",
            f"Tables: {len(self.tables)} visible, {len(self.hidden_or_empty_tables)} hidden/empty (=UNKNOWN); "
            f"auto-discovered cross-table joins: {len(self.joins)}; "
            f"dropped_future={self.dropped_future}, quarantined_undated={self.quarantined_undated}.",
        ]

        # Active expert/evolved rule cards (filtered by learned_at <= cutoff AND valid_from <= cutoff)
        active_cards = self.active_rule_cards(max_cards=4)
        card_lines: list[str] = []
        if active_cards:
            card_lines.append("\n[Versioned Rule Cards (Active <= Cutoff)]")
            for c in active_cards:
                meta = f"v{c.version} | {c.scope}"
                if c.learned_at:
                    meta += f" | learned<={c.learned_at}"
                card_lines.append(f"- ({c.rule_id} {meta}) {c.text}")

        # Reserve budget for focal evidence FIRST so rule cards never crowd out raw records
        focal_lines: list[str] = []
        if entities:
            focal_lines.append(f"\n[Focal Entities Detected: {', '.join(entities[:6])}]")
            for eid in entities[:5]:
                ledgers = self.generic_ledger_balances(eid)
                for lg in ledgers:
                    focal_lines.append(
                        f"- Ledger {lg['table']}.{lg['numeric_col']} for {eid} "
                        f"(n={lg['row_count']}, total={lg['total']}): {json.dumps(lg['grouped'])}"
                    )
                linked = self.linked_order_or_line_rows(eid, limit=8)
                if linked:
                    focal_lines.append(f"- Open/Active line items referencing {eid}:")
                    for lr in linked:
                        focal_lines.append(
                            f"  * {lr['parent_canonical_id']} (status={lr['parent_status']}, "
                            f"date={lr['date']}): {json.dumps(lr['numeric_fields'])}"
                        )
                tl = self.object_timeline(eid, limit=6)
                if tl:
                    focal_lines.append(f"- Timeline for {eid} (latest {len(tl)} <= cutoff):")
                    for ev in tl:
                        focal_lines.append(
                            f"  * {ev['date']} [{ev['table']}] {ev['canonical_id']}: {ev['summary']}"
                        )

        lines.extend(focal_lines)
        lines.extend(card_lines)

        # Empirical cadence
        cadence = self.induce_event_cadence()
        if cadence["median_inter_event_days"] is not None:
            lines.append(
                f"\n[Empirical Event Cadence] median={cadence['median_inter_event_days']}d "
                f"(n={cadence['sample_intervals']} intervals across {cadence['by_table']})"
            )

        # Empirical state-transition dynamics P(next_state | current_state)
        transitions = self.induce_transitions()
        if transitions:
            lines.append("\n[Empirical State Transitions P(next | current) <= cutoff]")
            for key_name, tmap in list(transitions.items())[:2]:
                lines.append(f"- {key_name}:")
                for s1, nxts in list(tmap.items())[:6]:
                    n_str = ", ".join(f"{s2}={p:.0%} ({cnt})" for s2, cnt, p in nxts[:3])
                    lines.append(f"  * after `{s1}` -> {n_str}")

        # Top auto-discovered cross-table joins
        if self.joins:
            lines.append("\n[Top Auto-Discovered Cross-Table Joins (by exact value overlap)]")
            for j in self.joins[:8]:
                lines.append(
                    f"- {j.left_table}.{j.left_col} <-> {j.right_table}.{j.right_col} "
                    f"(matched={j.overlap_count}, samples={j.sample_values[:2]})"
                )

        # Line-safe truncation
        out: list[str] = []
        used = 0
        for ln in "\n".join(lines).splitlines():
            if used + len(ln) + 1 > max_chars:
                break
            out.append(ln)
            used += len(ln) + 1
        return "\n".join(out)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "cutoff_date": self.cutoff_date,
            "visible_tables": len(self.tables),
            "hidden_or_empty_tables": len(self.hidden_or_empty_tables),
            "total_rows": sum(len(v) for v in self.tables.values()),
            "valid_ids": len(self.valid_ids),
            "auto_discovered_joins": len(self.joins),
            "signed_ledger_tables": self.signed_numeric_cols,
            "dropped_future": self.dropped_future,
            "quarantined_undated": self.quarantined_undated,
            "top_joins": [asdict(j) for j in self.joins[:10]],
        }
