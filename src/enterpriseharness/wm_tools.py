"""Live, read-only, cutoff-enforced World Model tool layer for the Inner Loop agent.

Exposes six domain-agnostic, JSON-serializable tools backed by ``MinimalWorldModel``
and an optional ``WorldModelArtifact``:

1. ``wm_timeline`` — chronological events ``<= cutoff_date`` merged with typed events
2. ``wm_ledger`` — exact signed-ledger balances & open linked order/line rows (fail-closed ``UNKNOWN``)
3. ``wm_joins`` — auto-discovered cross-table joins & active entity links (candidates opt-in)
4. ``wm_predict_next`` — 1-hop neighbor-aware empirical next-state forecast with abstention
5. ``wm_check_action`` — role/precondition/rule/invariant action check (fail-closed ``unknown``)
6. ``wm_fork_simulate`` — counterfactual simulation hook (fails closed when unavailable)
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any

from enterpriseharness.wm_artifact import (
    Invariant,
    WorldModelArtifact,  # noqa: F401
    evaluate_invariant,
)
from enterpriseharness.world_model import MinimalWorldModel, parse_iso_date

_STATE_COLUMNS = (
    "activity",
    "StageName",
    "stage",
    "status",
    "Status",
    "state",
    "State",
    "action",
)

_SUMMARY_COLUMNS = (
    "subject",
    "Subject",
    "Title",
    "title",
    "Name",
    "name",
    "description",
    "Description",
    "summary",
    "activity",
    "status",
    "Status",
)

_DUE_DATE_COLUMNS = (
    "due_date",
    "expected_date",
    "target_date",
    "delivery_date",
    "schedule_date",
    "required_by",
    "DueDate",
    "CloseDate",
)

_BLOCKER_STATUS_TOKENS = (
    "hold",
    "held",
    "block",
    "blocked",
    "overdue",
    "escalat",
    "delay",
    "delayed",
    "quarantin",
    "suspend",
    "suspended",
    "pending",
    "failed",
    "reject",
    "past_due",
    "past due",
    "waiting",
    "stuck",
    "alert",
    "fault",
    "error",
    "dispute",
    "open",
    "draft",
)

_CLOSED_STATUS_TOKENS = (
    "closed",
    "completed",
    "complete",
    "cancelled",
    "canceled",
    "done",
    "resolved",
    "stopped",
    "paid",
    "archived",
)

_BLOCKER_BOOL_FIELDS = (
    "is_blocked",
    "blocked",
    "on_hold",
    "held",
    "is_held",
    "is_overdue",
    "overdue",
    "is_escalated",
    "escalated",
)

_FALSY_STRINGS = frozenset({"", "no", "false", "0", "n", "off"})

_TOOL_NAMES = (
    "wm_timeline",
    "wm_ledger",
    "wm_joins",
    "wm_predict_next",
    "wm_check_action",
    "wm_fork_simulate",
)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _get_first(obj: Any, keys: tuple[str, ...], default: Any = None) -> Any:
    for k in keys:
        val = _get(obj, k, None)
        if val is not None and val != "":
            return val
    return default


def _to_plain(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, date):
        return obj.isoformat()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _to_plain(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_to_plain(v) for v in obj]
    return str(obj)


def _dedupe_str_list(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = str(raw).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val.strip()] if val.strip() else []
    if isinstance(val, (list, tuple, set, frozenset)):
        return [str(v).strip() for v in val if v is not None and str(v).strip()]
    s = str(val).strip()
    return [s] if s else []


def _is_truthy_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "y")
    return False


def _is_unknown_token(val: Any) -> bool:
    return isinstance(val, str) and val.strip().upper() == "UNKNOWN"


def _is_falsy_precondition(val: Any) -> bool:
    if val is None or val is False:
        return True
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return val == 0
    if isinstance(val, str):
        return val.strip().lower() in _FALSY_STRINGS
    return False


def _is_closed_status(status: str) -> bool:
    low = status.strip().lower()
    return any(
        tok == low or low.startswith(tok + " ") or low.endswith(" " + tok) for tok in _CLOSED_STATUS_TOKENS
    )


def _table_matches(candidate: str, target: str) -> bool:
    c = candidate.strip().lower()
    t = target.strip().lower()
    if not c or not t:
        return False
    if c == t:
        return True
    c_stem = c.rsplit("/", 1)[-1].removesuffix(".jsonl").rsplit(".", 1)[-1]
    t_stem = t.rsplit("/", 1)[-1].removesuffix(".jsonl").rsplit(".", 1)[-1]
    return c_stem == t_stem


def _date_allowed(raw_date: Any, cutoff: date | None, *, require_date: bool = True) -> bool:
    if cutoff is None:
        return True
    if raw_date is None or str(raw_date).strip() == "":
        return not require_date
    parsed = parse_iso_date(raw_date)
    if parsed is None:
        return False
    return parsed <= cutoff


def _extract_evidence_ids(obj: Any) -> list[str]:
    out: list[str] = []
    for key in ("evidence_ids", "evidence_id", "source_id", "source_ids", "canonical_id"):
        val = _get(obj, key, None)
        if val:
            out.extend(_as_str_list(val))
    return _dedupe_str_list(out)


def _eval_comparison(actual: Any, op: str, expected: Any) -> bool | None:
    if _is_unknown_token(actual):
        return None
    op_norm = op.strip().lower()
    if op_norm == "exists":
        return not _is_falsy_precondition(actual)
    if actual is None:
        return None
    if op_norm in ("==", "eq", "equals"):
        if (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and isinstance(expected, (int, float))
            and not isinstance(expected, bool)
        ):
            return float(actual) == float(expected)
        return str(actual).strip().lower() == str(expected).strip().lower()
    if op_norm in ("!=", "ne", "not_equals"):
        if (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and isinstance(expected, (int, float))
            and not isinstance(expected, bool)
        ):
            return float(actual) != float(expected)
        return str(actual).strip().lower() != str(expected).strip().lower()
    if op_norm in (">", "gt", ">=", "gte", "<", "lt", "<=", "lte"):
        if isinstance(actual, bool) or isinstance(expected, bool):
            return None
        try:
            a_num = float(actual)
            e_num = float(expected)
        except (TypeError, ValueError):
            return None
        if op_norm in (">", "gt"):
            return a_num > e_num
        if op_norm in (">=", "gte"):
            return a_num >= e_num
        if op_norm in ("<", "lt"):
            return a_num < e_num
        return a_num <= e_num
    if op_norm == "in":
        if not isinstance(expected, (list, tuple, set, frozenset)):
            return None
        return str(actual).strip().lower() in {str(x).strip().lower() for x in expected}
    if op_norm == "not_in":
        if not isinstance(expected, (list, tuple, set, frozenset)):
            return None
        return str(actual).strip().lower() not in {str(x).strip().lower() for x in expected}
    return None


def _coerce_invariant(raw: Any) -> Invariant | None:
    if isinstance(raw, Invariant):
        return raw
    if isinstance(raw, Mapping) and raw.get("predicate_kind"):
        return Invariant(
            invariant_id=str(raw.get("invariant_id") or raw.get("id") or "invariant"),
            scope=str(raw.get("scope") or ""),
            description=str(raw.get("description") or ""),
            predicate_kind=str(raw["predicate_kind"]),
            params=dict(raw.get("params") or {}),
            evidence_ids=_as_str_list(raw.get("evidence_ids")),
            learned_at=str(raw.get("learned_at") or ""),
            retired=_is_truthy_flag(raw.get("retired", False)),
        )
    return None


class WorldModelToolkit:
    """Six live, read-only, cutoff-enforced tools for the Inner Loop agent."""

    def __init__(
        self,
        wm: MinimalWorldModel,
        role: str = "ALL",
        artifact: Any = None,
        fork_runner: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
    ) -> None:
        self.wm = wm
        self.role = (role or "ALL").strip() or "ALL"
        self.artifact = artifact
        self.fork_runner = fork_runner

    # ------------------------------------------------------------------
    # Internal helpers (read-only, cutoff-pure)
    # ------------------------------------------------------------------

    def _get_artifact(self) -> tuple[Any | None, str | None]:
        """Return ``(artifact, warning)``; reject any artifact with ``cutoff_date > wm.cutoff_date``."""
        if self.artifact is None:
            return None, None
        if self.wm.cutoff is not None:
            raw_cutoff = _get(self.artifact, "cutoff_date", None)
            if raw_cutoff is not None and str(raw_cutoff).strip() != "":
                art_cutoff = parse_iso_date(raw_cutoff)
                if art_cutoff is None:
                    return (
                        None,
                        f"Artifact cutoff_date '{raw_cutoff}' is unparseable; artifact ignored to preserve cutoff purity.",
                    )
                if art_cutoff > self.wm.cutoff:
                    return (
                        None,
                        f"Artifact cutoff_date '{art_cutoff.isoformat()}' exceeds world model cutoff_date "
                        f"'{self.wm.cutoff.isoformat()}'; artifact ignored to prevent future leakage.",
                    )
        return self.artifact, None

    def _hidden_tables(self) -> list[str]:
        hidden = getattr(self.wm, "hidden_or_empty_tables", None)
        if hidden is None:
            hidden = getattr(self.wm, "hidden_tables", ())
        return sorted(str(t) for t in hidden)

    def _is_table_hidden_or_missing(self, table_name: str) -> bool:
        hidden = self._hidden_tables()
        if any(_table_matches(h, table_name) for h in hidden):
            return True
        return not any(_table_matches(v, table_name) for v in self.wm.tables)

    def _artifact_typed_events(self, entity_id: str, artifact: Any) -> list[dict[str, Any]]:
        raw_events = _get(artifact, "typed_events", None)
        if not raw_events:
            return []
        matched: list[dict[str, Any]] = []
        for ev in raw_events:
            eids: list[str] = []
            for key in ("target_entities", "entity_id", "object_id", "entities", "entity_ids", "object_ids"):
                eids.extend(_as_str_list(_get(ev, key, None)))
            if entity_id not in eids:
                continue

            raw_dt = _get_first(ev, ("date", "event_date", "timestamp", "occurred_at", "business_date"))
            if not _date_allowed(raw_dt, self.wm.cutoff, require_date=True):
                continue
            parsed_dt = parse_iso_date(raw_dt)
            dt_str = parsed_dt.isoformat() if parsed_dt else str(raw_dt or "")

            source_id = str(_get(ev, "source_id", "") or "").strip()
            cid = source_id or str(
                _get_first(ev, ("canonical_id", "event_id", "id"), default=f"typed_event:{len(matched)}")
            )
            ev_type = str(_get_first(ev, ("event_type", "type", "activity"), default="typed_event"))
            tbl = str(_get_first(ev, ("table", "source_table", "source"), default="artifact.typed_events"))
            summary = str(_get_first(ev, ("summary", "description", "status", "state"), default=ev_type))

            ev_ids = _extract_evidence_ids(ev)
            if source_id and source_id not in ev_ids:
                ev_ids.insert(0, source_id)
            if cid and not cid.startswith("evt:") and cid not in ev_ids:
                ev_ids.append(cid)

            matched.append(
                {
                    "date": dt_str,
                    "table": tbl,
                    "canonical_id": cid,
                    "source_id": source_id,
                    "event_type": ev_type,
                    "summary": summary[:200],
                    "status": str(_get_first(ev, ("status", "state", "activity"), default="")),
                    "source": "artifact",
                    "evidence_ids": _dedupe_str_list(ev_ids),
                }
            )
        return matched

    def _artifact_links(self, artifact: Any) -> list[Any]:
        for key in ("entity_links", "links", "resolved_links", "aliases"):
            val = _get(artifact, key, None)
            if val is not None:
                return list(val)
        return []

    def _active_rules_merged(self, artifact: Any) -> list[dict[str, Any]]:
        """Merge active non-retired rules from wm and artifact <= cutoff.

        Rules retired in ``artifact`` are never resurrected from ``wm``.
        """
        latest: dict[str, dict[str, Any]] = {}
        retired_in_artifact: set[str] = set()
        cutoff = self.wm.cutoff

        def _consider(rule_obj: Any, source: str) -> None:
            learned_at = str(_get(rule_obj, "learned_at", "") or "")
            valid_from = str(_get(rule_obj, "valid_from", "") or "")
            if not _date_allowed(learned_at, cutoff, require_date=False):
                return
            if not _date_allowed(valid_from, cutoff, require_date=False):
                return
            rid = str(_get_first(rule_obj, ("rule_id", "id", "name"), default="")).strip()
            if not rid:
                return
            retired = _is_truthy_flag(_get(rule_obj, "retired", False))
            if source == "artifact" and retired:
                retired_in_artifact.add(rid)
                latest.pop(rid, None)
                return
            if rid in retired_in_artifact:
                return
            try:
                version = int(_get(rule_obj, "version", 1) or 1)
            except (TypeError, ValueError):
                version = 1
            raw_roles = _get(rule_obj, "authorized_roles", None)
            if raw_roles is None:
                raw_roles = _get_first(rule_obj, ("allowed_roles", "roles", "role"))
            rec = {
                "rule_id": rid,
                "version": version,
                "scope": str(_get(rule_obj, "scope", "") or ""),
                "text": str(_get_first(rule_obj, ("text", "description", "rule"), default="")).strip(),
                "valid_from": valid_from,
                "learned_at": learned_at,
                "retired": retired,
                "support_count": int(_get(rule_obj, "support_count", 0) or 0),
                "actions": _as_str_list(_get_first(rule_obj, ("actions", "applies_to_actions", "action"))),
                "authorized_roles": _as_str_list(raw_roles),
                "forbidden_actions": _as_str_list(_get(rule_obj, "forbidden_actions", None)),
                "required_tables": _as_str_list(
                    _get_first(rule_obj, ("required_tables", "depends_on_tables"))
                ),
                "evidence_ids": _extract_evidence_ids(rule_obj),
                "source": source,
            }
            prev = latest.get(rid)
            if prev is None or source == "artifact" or version >= prev["version"]:
                latest[rid] = rec

        # Pull from wm first
        if hasattr(self.wm, "active_rule_cards"):
            for card in self.wm.active_rule_cards(max_cards=100):
                _consider(card, "world_model")
        elif hasattr(self.wm, "active_rules"):
            for card in self.wm.active_rules():
                _consider(card, "world_model")
        elif hasattr(self.wm, "rules"):
            for card in self.wm.rules or ():
                _consider(card, "world_model")

        # Pull from artifact (authoritative over wm; retirements cannot be resurrected)
        for key in ("rules", "rule_cards", "expert_rules"):
            raw_rules = _get(artifact, key, None)
            if raw_rules:
                for r in raw_rules:
                    _consider(r, "artifact")

        active = [r for r in latest.values() if not r["retired"] and r["rule_id"] not in retired_in_artifact]
        active.sort(key=lambda r: (-r["support_count"], r["rule_id"]))
        return active

    def _entity_latest_field_values(self, entity_id: str) -> tuple[dict[str, Any], list[str]]:
        """Collect latest observed scalar field values for entity_id <= cutoff_date (strictly dated when cutoff set)."""
        rows_with_dates: list[tuple[str, int, str, dict[str, Any]]] = []
        for tname, idx in self.wm.entity_to_rows.get(entity_id, []):
            row = self.wm.tables[tname][idx]
            dt = str(row.get("_date") or "")
            if not _date_allowed(dt, self.wm.cutoff, require_date=True):
                continue
            rows_with_dates.append((dt, idx, tname, row))
        rows_with_dates.sort(key=lambda x: (x[0], x[1]))

        merged: dict[str, Any] = {}
        evidence_ids: list[str] = []
        for _dt, _idx, _tname, row in rows_with_dates:
            cid = str(row.get("_canonical_id") or "")
            if cid:
                evidence_ids.append(cid)
            for k, v in row.items():
                if k.startswith("_") or v is None or v == "":
                    continue
                if isinstance(v, (str, int, float, bool)):
                    merged[k] = v
        return merged, _dedupe_str_list(evidence_ids)

    # ------------------------------------------------------------------
    # Tool 1: wm_timeline
    # ------------------------------------------------------------------

    def wm_timeline(self, entity_id: str, limit: int = 30) -> dict[str, Any]:
        """Return chronological events <= cutoff_date for entity_id merged with artifact typed_events."""
        lim = max(1, int(limit))
        artifact, artifact_warning = self._get_artifact()
        base_events = self.wm.object_timeline(entity_id, limit=max(lim, 100))

        merged: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        for ev in base_events:
            dt = str(ev.get("date") or "")
            if not _date_allowed(dt, self.wm.cutoff, require_date=True):
                continue
            tbl = str(ev.get("table") or "")
            cid = str(ev.get("canonical_id") or "")
            key = (dt, tbl, cid)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(
                {
                    "date": dt,
                    "table": tbl,
                    "canonical_id": cid,
                    "summary": str(ev.get("summary") or ""),
                    "source": "world_model",
                    "_ev_ids": [cid] if cid else [],
                }
            )

        for tev in self._artifact_typed_events(entity_id, artifact):
            key = (tev["date"], tev["table"], tev["canonical_id"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            entry: dict[str, Any] = {
                "date": tev["date"],
                "table": tev["table"],
                "canonical_id": tev["canonical_id"],
                "event_type": tev["event_type"],
                "summary": tev["summary"],
                "source": "artifact",
                "_ev_ids": list(tev.get("evidence_ids") or []),
            }
            if tev.get("source_id"):
                entry["source_id"] = tev["source_id"]
            merged.append(entry)

        merged.sort(key=lambda e: (e["date"], e["canonical_id"], e["table"]))
        sliced = merged[-lim:]
        sliced.reverse()  # newest first so truncation never drops recent events

        sliced_eids: list[str] = []
        public_events: list[dict[str, Any]] = []
        for item in sliced:
            ev_ids = item.pop("_ev_ids", [])
            sliced_eids.extend(ev_ids)
            if item.get("source_id"):
                sliced_eids.append(item["source_id"])
            if item.get("canonical_id"):
                sliced_eids.append(item["canonical_id"])
            public_events.append(item)

        result: dict[str, Any] = {
            "entity_id": entity_id,
            "cutoff_date": self.wm.cutoff_date,
            "events": public_events,
            "count": len(public_events),
            "hidden_tables": self._hidden_tables(),
            "evidence_ids": _dedupe_str_list(sliced_eids),
        }
        if artifact_warning:
            result["artifact_warning"] = artifact_warning
        return result

    # ------------------------------------------------------------------
    # Tool 2: wm_ledger
    # ------------------------------------------------------------------

    def wm_ledger(self, entity_id: str) -> dict[str, Any]:
        """Return signed-ledger balances and open linked rows; fail closed to UNKNOWN when hidden tables exist."""
        balances = self.wm.generic_ledger_balances(entity_id)
        linked_rows = [
            lr
            for lr in self.wm.linked_order_or_line_rows(entity_id, limit=50)
            if _date_allowed(lr.get("date"), self.wm.cutoff, require_date=True)
        ]
        # Prioritize rows with an active parent_status (e.g. open orders) over status-less
        # movement rows, newest first within each group so truncation never drops open orders.
        linked_rows.sort(
            key=lambda r: (str(r.get("date") or ""), str(r.get("parent_id") or "")), reverse=True
        )
        linked_rows.sort(key=lambda r: 0 if str(r.get("parent_status") or "").strip() else 1)
        hidden_tables = self._hidden_tables()
        partial_visibility = bool(hidden_tables)

        evidence_ids: list[str] = []
        for tname, idx in self.wm.entity_to_rows.get(entity_id, []):
            if tname in self.wm.signed_numeric_cols:
                row = self.wm.tables[tname][idx]
                if not _date_allowed(row.get("_date"), self.wm.cutoff, require_date=True):
                    continue
                cid = str(row.get("_canonical_id") or "")
                if cid:
                    evidence_ids.append(cid)
        for lr in linked_rows:
            pcid = str(lr.get("parent_canonical_id") or "")
            if pcid:
                evidence_ids.append(pcid)
        evidence_ids = _dedupe_str_list(evidence_ids)

        if not balances and partial_visibility:
            status = "UNKNOWN"
            note = (
                "No visible signed-ledger rows found for entity and one or more tables are hidden/empty; "
                "balance is UNKNOWN (do not treat as 0)."
            )
        elif not balances and not linked_rows:
            status = "NO_RECORDS"
            note = "No signed-ledger or active linked line rows observed for entity <= cutoff_date."
        else:
            status = "OK"
            note = (
                "Computed from visible signed-ledger tables <= cutoff_date."
                if not partial_visibility
                else "Computed from visible tables <= cutoff_date; partial_visibility=True so check hidden_tables."
            )

        return {
            "entity_id": entity_id,
            "cutoff_date": self.wm.cutoff_date,
            "status": status,
            "partial_visibility": partial_visibility,
            "balances": balances,
            "linked_rows": linked_rows,
            "hidden_tables": hidden_tables,
            "evidence_ids": evidence_ids,
            "note": note,
        }

    # ------------------------------------------------------------------
    # Tool 3: wm_joins
    # ------------------------------------------------------------------

    def wm_joins(self, entity_or_table: str, include_candidates: bool = False) -> dict[str, Any]:
        """Return discovered cross-table joins and active entity links (candidates only when opted in)."""
        query = str(entity_or_table).strip()
        artifact, artifact_warning = self._get_artifact()
        matched_tables: set[str] = set()

        for tname in self.wm.tables:
            if _table_matches(tname, query):
                matched_tables.add(tname)

        for tname, idx in self.wm.entity_to_rows.get(query, []):
            row = self.wm.tables[tname][idx]
            if _date_allowed(row.get("_date"), self.wm.cutoff, require_date=True):
                matched_tables.add(tname)

        table_joins: list[dict[str, Any]] = []
        for edge in self.wm.joins:
            touches_table = edge.left_table in matched_tables or edge.right_table in matched_tables
            touches_query = (
                _table_matches(edge.left_table, query)
                or _table_matches(edge.right_table, query)
                or query in edge.sample_values
            )
            if touches_table or touches_query:
                table_joins.append(dataclasses.asdict(edge))

        active_links: list[dict[str, Any]] = []
        candidate_links: list[dict[str, Any]] = []
        evidence_ids: list[str] = []

        for link in self._artifact_links(artifact):
            learned_at = _get_first(link, ("learned_at", "date", "created_at"))
            if not _date_allowed(learned_at, self.wm.cutoff, require_date=False):
                continue

            src = str(_get_first(link, ("source_id", "left_id", "from_id", "entity_a"), default=""))
            dst = str(_get_first(link, ("target_id", "right_id", "to_id", "entity_b"), default=""))
            src_tbl = str(_get_first(link, ("source_table", "left_table"), default=""))
            dst_tbl = str(_get_first(link, ("target_table", "right_table"), default=""))

            matches = (
                query in (src, dst)
                or (src_tbl and _table_matches(src_tbl, query))
                or (dst_tbl and _table_matches(dst_tbl, query))
            )
            if not matches:
                continue

            status = str(_get(link, "status", "candidate") or "candidate").strip().lower()
            if status in ("retired", "rejected"):
                continue
            try:
                score = float(_get_first(link, ("score", "confidence"), default=0.0))
            except (TypeError, ValueError):
                score = 0.0

            link_eids = _extract_evidence_ids(link)
            entry: dict[str, Any] = {
                "source_id": src,
                "target_id": dst,
                "relation": str(
                    _get_first(link, ("match_kind", "relation", "link_type", "reason"), default="entity_link")
                ),
                "status": status,
                "score": round(score, 4),
                "evidence_ids": link_eids,
            }
            if status == "active" and score >= 0.9:
                entry["confirmed"] = True
                active_links.append(entry)
                evidence_ids.extend(link_eids)
            elif include_candidates:
                entry["status"] = "candidate"
                entry["confirmed"] = False
                entry["warning"] = "unconfirmed_candidate_link"
                candidate_links.append(entry)
                evidence_ids.extend(link_eids)

        result: dict[str, Any] = {
            "query": query,
            "cutoff_date": self.wm.cutoff_date,
            "matched_tables": sorted(matched_tables),
            "table_joins": table_joins,
            "active_links": active_links,
            "candidate_links": candidate_links if include_candidates else [],
            "include_candidates": bool(include_candidates),
            "hidden_tables": self._hidden_tables(),
            "evidence_ids": _dedupe_str_list(evidence_ids),
        }
        if artifact_warning:
            result["artifact_warning"] = artifact_warning
        return result

    # ------------------------------------------------------------------
    # Tool 4: wm_predict_next
    # ------------------------------------------------------------------

    def _find_latest_state(
        self, entity_id: str, artifact: Any
    ) -> tuple[str | None, str | None, str | None, str, str | None]:
        """Return (state, table, state_col, date_str, evidence_id) for entity_id <= cutoff_date."""
        candidates: list[tuple[str, str, int, str, str, str, str]] = []

        for tname, idx in self.wm.entity_to_rows.get(entity_id, []):
            if tname in self.wm.child_tables:
                continue
            row = self.wm.tables[tname][idx]
            dt = str(row.get("_date") or "")
            if not _date_allowed(dt, self.wm.cutoff, require_date=True):
                continue
            order_ts = str(row.get("event_time") or dt)
            ev_idx = int(row["event_index"]) if str(row.get("event_index") or "").isdigit() else idx
            cid = str(row.get("_canonical_id") or "")
            for scol in _STATE_COLUMNS:
                val = row.get(scol)
                if isinstance(val, str) and val.strip():
                    candidates.append((dt, order_ts, ev_idx, val.strip(), tname, scol, cid))
                    break

        for tev in self._artifact_typed_events(entity_id, artifact):
            st = tev.get("status") or tev.get("event_type") or ""
            if st:
                ev_cid = tev.get("source_id") or tev["canonical_id"]
                candidates.append((tev["date"], tev["date"], 10**9, st, tev["table"], "event_type", ev_cid))

        if not candidates:
            return None, None, None, "", None
        candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        dt, _ts, _ev_idx, st, tname, scol, cid = candidates[-1]
        return st, tname, scol, dt, cid or None

    def _inspect_row_blocker(
        self,
        row: dict[str, Any],
        tname: str,
        neighbor_id: str,
    ) -> dict[str, Any] | None:
        dt = str(row.get("_date") or "")
        if not _date_allowed(dt, self.wm.cutoff, require_date=True):
            return None

        status_val = ""
        for scol in _STATE_COLUMNS:
            v = row.get(scol)
            if isinstance(v, str) and v.strip():
                status_val = v.strip()
                break

        if status_val and _is_closed_status(status_val):
            return None

        signals: list[str] = []
        for bf in _BLOCKER_BOOL_FIELDS:
            if bf in row and _is_truthy_flag(row.get(bf)):
                signals.append(f"{bf}=true")

        if status_val:
            st_low = status_val.lower()
            for tok in _BLOCKER_STATUS_TOKENS:
                if tok in st_low:
                    signals.append(f"status:{status_val}")
                    break

        if self.wm.cutoff is not None:
            for dcol in _DUE_DATE_COLUMNS:
                due_d = parse_iso_date(row.get(dcol))
                if due_d is not None and due_d < self.wm.cutoff:
                    signals.append(f"overdue:{dcol}={due_d.isoformat()}")
                    break

        if not signals:
            return None

        summary = ""
        for k in _SUMMARY_COLUMNS:
            v = row.get(k)
            if isinstance(v, str) and v.strip():
                summary = v.strip().replace("\n", " ")[:120]
                break

        cid = str(row.get("_canonical_id") or row.get("_parent_canonical_id") or f"{tname}:{neighbor_id}")
        return {
            "neighbor_id": neighbor_id,
            "table": tname,
            "evidence_id": cid,
            "date": dt,
            "status": status_val,
            "signal": "; ".join(signals),
            "summary": summary,
        }

    def _collect_neighbor_blockers(self, entity_id: str, artifact: Any) -> list[dict[str, Any]]:
        blockers: list[dict[str, Any]] = []
        seen_eids: set[str] = set()

        def _add(b: dict[str, Any] | None) -> None:
            if b is None:
                return
            eid = b["evidence_id"]
            if eid in seen_eids:
                return
            seen_eids.add(eid)
            blockers.append(b)

        # (a) Open linked order/line child rows <= cutoff_date
        for lr in self.wm.linked_order_or_line_rows(entity_id, limit=30):
            lr_date = str(lr.get("date") or "")
            if not _date_allowed(lr_date, self.wm.cutoff, require_date=True):
                continue
            p_status = str(lr.get("parent_status") or "").strip()
            pcid = str(lr.get("parent_canonical_id") or "")
            pid = str(lr.get("parent_id") or "")
            if p_status and not _is_closed_status(p_status):
                p_low = p_status.lower()
                if any(t in p_low for t in _BLOCKER_STATUS_TOKENS):
                    _add(
                        {
                            "neighbor_id": pid or entity_id,
                            "table": str(lr.get("table") or ""),
                            "evidence_id": pcid or pid,
                            "date": lr_date,
                            "status": p_status,
                            "signal": f"linked_open_status:{p_status}",
                            "summary": f"Linked row parent {pid} in status {p_status}",
                        }
                    )

        # (b) Rows directly touching entity_id <= cutoff_date + 1-hop linked entity IDs
        one_hop_entities: set[str] = set()
        for tname, idx in self.wm.entity_to_rows.get(entity_id, []):
            row = self.wm.tables[tname][idx]
            if not _date_allowed(row.get("_date"), self.wm.cutoff, require_date=True):
                continue
            pid = str(row.get("_primary_id") or "")
            if tname not in self.wm.child_tables:
                _add(self._inspect_row_blocker(row, tname, pid or entity_id))
            for k, v in row.items():
                if k.startswith("_") and k != "_parent_id":
                    continue
                if isinstance(v, str):
                    vs = v.strip()
                    if vs and vs != entity_id and vs in self.wm.entity_to_rows:
                        one_hop_entities.add(vs)

        # Active confirmed links from artifact (<= cutoff)
        for link in self._artifact_links(artifact):
            learned_at = _get_first(link, ("learned_at", "date", "created_at"))
            if not _date_allowed(learned_at, self.wm.cutoff, require_date=False):
                continue
            status = str(_get(link, "status", "") or "").strip().lower()
            try:
                score = float(_get_first(link, ("score", "confidence"), default=0.0))
            except (TypeError, ValueError):
                score = 0.0
            if status == "active" and score >= 0.9:
                src = str(_get_first(link, ("source_id", "left_id", "from_id", "entity_a"), default=""))
                dst = str(_get_first(link, ("target_id", "right_id", "to_id", "entity_b"), default=""))
                if src == entity_id and dst:
                    one_hop_entities.add(dst)
                elif dst == entity_id and src:
                    one_hop_entities.add(src)

        for nid in sorted(one_hop_entities)[:40]:
            for tname, idx in self.wm.entity_to_rows.get(nid, []):
                if tname in self.wm.child_tables:
                    continue
                row = self.wm.tables[tname][idx]
                _add(self._inspect_row_blocker(row, tname, nid))

        blockers.sort(key=lambda b: (b["date"], b["evidence_id"]))
        return blockers[:25]

    def wm_predict_next(self, entity_id: str, horizon_days: int = 7) -> dict[str, Any]:
        """1-hop neighbor-aware empirical next-state forecast <= cutoff_date with abstention on thin evidence."""
        artifact, artifact_warning = self._get_artifact()
        current_state, st_table, st_col, st_date, st_eid = self._find_latest_state(entity_id, artifact)
        neighbor_blockers = self._collect_neighbor_blockers(entity_id, artifact)

        transitions = self.wm.induce_transitions(max_states=50)
        transition_source: str | None = None
        raw_next: list[tuple[str, int, float]] = []

        # Strictly use transitions from the entity's own table — never borrow from an unrelated table.
        if current_state is not None and st_table:
            preferred_key = f"{st_table}.{st_col}" if st_col else None
            if preferred_key and preferred_key in transitions and current_state in transitions[preferred_key]:
                transition_source = preferred_key
                raw_next = transitions[preferred_key][current_state]
            else:
                table_prefix = f"{st_table}."
                for tkey, tmap in transitions.items():
                    if tkey.startswith(table_prefix) and current_state in tmap:
                        transition_source = tkey
                        raw_next = tmap[current_state]
                        break

        sample_size = sum(cnt for _s2, cnt, _p in raw_next)
        abstain = False
        abstain_reason: str | None = None
        if current_state is None:
            abstain = True
            abstain_reason = "Current state for entity_id is unknown from records <= cutoff_date."
        elif sample_size < 3:
            abstain = True
            abstain_reason = (
                f"Insufficient empirical transition evidence for state '{current_state}' "
                f"in table '{st_table}' (sample_size={sample_size} < 3)."
            )

        predictions = (
            []
            if abstain
            else [{"next_state": s2, "count": cnt, "probability": prob} for s2, cnt, prob in raw_next]
        )

        evidence_ids: list[str] = []
        if st_eid:
            evidence_ids.append(st_eid)
        evidence_ids.extend(b["evidence_id"] for b in neighbor_blockers if b.get("evidence_id"))

        result: dict[str, Any] = {
            "entity_id": entity_id,
            "horizon_days": int(horizon_days),
            "cutoff_date": self.wm.cutoff_date,
            "current_state": current_state,
            "current_state_date": st_date,
            "transition_source": transition_source,
            "sample_size": sample_size,
            "predictions": predictions,
            "abstain": abstain,
            "abstain_reason": abstain_reason,
            "neighbor_blockers": neighbor_blockers,
            "hidden_tables": self._hidden_tables(),
            "evidence_ids": _dedupe_str_list(evidence_ids),
        }
        if artifact_warning:
            result["artifact_warning"] = artifact_warning
        return result

    # ------------------------------------------------------------------
    # Tool 5: wm_check_action
    # ------------------------------------------------------------------

    def _build_eval_context(
        self,
        entity_fields: dict[str, Any],
        ledger_balances: list[dict[str, Any]],
        params: dict[str, Any],
        hidden_tables: list[str],
    ) -> dict[str, Any]:
        """Build fail-closed evaluation context: observed entity data first; params cannot override observed fields."""
        context: dict[str, Any] = {
            "hidden_tables": list(hidden_tables),
            "cutoff_date": self.wm.cutoff_date,
            "as_of": self.wm.cutoff_date,
            "claimed_params": dict(params),
        }
        observed_lower: set[str] = {"hidden_tables", "cutoff_date", "as_of", "claimed_params"}

        for k, v in entity_fields.items():
            context[k] = v
            observed_lower.add(k.lower())

        # Map signed-ledger totals by exact numeric_col when unambiguous.
        by_col: dict[str, list[dict[str, Any]]] = {}
        for lg in ledger_balances:
            col = str(lg.get("numeric_col") or "")
            if col:
                by_col.setdefault(col, []).append(lg)
        for col, entries in by_col.items():
            if len(entries) == 1:
                context[col] = entries[0]["total"]
                observed_lower.add(col.lower())

        # Never silently feed an unrelated visible ledger's balance into generic balance keys
        # when hidden_tables is non-empty (or when multiple ledgers exist).
        if not hidden_tables and len(ledger_balances) == 1:
            total = ledger_balances[0]["total"]
            for generic_key in ("ledger_total", "balance", "total"):
                if generic_key not in observed_lower:
                    context[generic_key] = total
                    observed_lower.add(generic_key)

        # Agent-supplied params only fill keys NOT already present in observed entity/ledger fields.
        for k, v in params.items():
            if k.lower() not in observed_lower:
                context[k] = v

        return context

    @staticmethod
    def _lookup_context(field_name: str, context: dict[str, Any]) -> tuple[bool, Any]:
        if field_name in context:
            return True, context[field_name]
        fl = field_name.lower()
        for k, v in context.items():
            if k == "claimed_params":
                continue
            if k.lower() == fl:
                return True, v
        return False, None

    def wm_check_action(
        self,
        action: str,
        entity_id: str,
        role: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Check ActionSpecs, active rules, and hard Invariants <= cutoff_date; fail closed to 'unknown'."""
        action_clean = str(action).strip()
        action_low = action_clean.lower()
        # Lock role at WorldModelToolkit construction: ignore any caller-supplied role escalation.
        effective_role = self.role
        params_dict = dict(params or {})
        hidden_tables = self._hidden_tables()
        cutoff = self.wm.cutoff
        artifact, artifact_warning = self._get_artifact()

        violations: list[dict[str, Any]] = []
        unknowns: list[dict[str, Any]] = []
        applicable_rules: list[dict[str, Any]] = []
        evidence_ids: list[str] = []

        if artifact_warning:
            unknowns.append(
                {
                    "source": "artifact",
                    "code": "future_artifact_rejected",
                    "message": artifact_warning,
                }
            )

        entity_fields, entity_eids = self._entity_latest_field_values(entity_id)
        evidence_ids.extend(entity_eids)
        ledger_balances = self.wm.generic_ledger_balances(entity_id)
        eval_context = self._build_eval_context(entity_fields, ledger_balances, params_dict, hidden_tables)

        # (a) Matching non-retired ActionSpecs from artifact (learned_at <= cutoff, valid_from <= cutoff)
        raw_specs = _get_first(artifact, ("actions", "action_specs"), default=[]) or []
        matched_specs: list[Any] = []
        matched_target_types: set[str] = set()
        for spec in raw_specs:
            if _is_truthy_flag(_get(spec, "retired", False)):
                continue
            if not _date_allowed(_get(spec, "learned_at", ""), cutoff, require_date=False):
                continue
            if not _date_allowed(_get(spec, "valid_from", ""), cutoff, require_date=False):
                continue
            spec_name = str(
                _get_first(spec, ("name", "action", "action_name", "action_id"), default="")
            ).strip()
            if spec_name.lower() in (action_low, "*", "all"):
                matched_specs.append(spec)
                tt = str(_get(spec, "target_type", "") or "").strip().lower()
                if tt:
                    matched_target_types.add(tt)

        if not matched_specs:
            unknowns.append(
                {
                    "source": "action_spec",
                    "code": "no_matching_action_spec",
                    "action": action_clean,
                    "message": (
                        f"No active ActionSpec matches action '{action_clean}'; permission status is 'unknown' "
                        "(informational only, not a denial — forecasts and recommendations may still proceed)."
                    ),
                }
            )

        for spec in matched_specs:
            spec_name = str(
                _get_first(spec, ("name", "action", "action_name", "action_id"), default=action_clean)
            )
            evidence_ids.extend(_extract_evidence_ids(spec))

            # Role authorization: ActionSpec.authorized_roles (fallback allowed_roles only if absent)
            raw_roles = _get(spec, "authorized_roles", None)
            if raw_roles is None:
                raw_roles = _get(spec, "allowed_roles", None)
            authorized_roles = _as_str_list(raw_roles)
            if authorized_roles:
                allowed_upper = {r.upper() for r in authorized_roles}
                if "ALL" not in allowed_upper and "*" not in allowed_upper:
                    if effective_role.upper() not in allowed_upper:
                        violations.append(
                            {
                                "source": "action_spec",
                                "code": "unauthorized_role",
                                "action": spec_name,
                                "role": effective_role,
                                "authorized_roles": authorized_roles,
                                "message": f"Role '{effective_role}' is not authorized for action '{spec_name}'.",
                            }
                        )

            # Required tables visibility (fail closed if hidden_tables exist and spec lacks explicit visible tables)
            req_tables = _as_str_list(_get_first(spec, ("required_tables", "depends_on_tables", "tables")))
            if hidden_tables and not req_tables:
                unknowns.append(
                    {
                        "source": "action_spec",
                        "code": "unscoped_action_with_hidden_tables",
                        "action": spec_name,
                        "hidden_tables": hidden_tables,
                        "message": (
                            f"ActionSpec '{spec_name}' does not declare required_tables while hidden_tables exist; "
                            "cannot confirm all required data is visible."
                        ),
                    }
                )
            for tbl in req_tables:
                if self._is_table_hidden_or_missing(tbl):
                    unknowns.append(
                        {
                            "source": "action_spec",
                            "code": "hidden_or_missing_table",
                            "action": spec_name,
                            "table": tbl,
                            "message": f"Required table '{tbl}' is hidden or missing; cannot verify preconditions.",
                        }
                    )

            # Preconditions
            preconditions = _get(spec, "preconditions", None) or []
            for pre in preconditions:
                if isinstance(pre, Mapping):
                    pre_tbl = _get_first(pre, ("required_table", "table"))
                    if pre_tbl and self._is_table_hidden_or_missing(str(pre_tbl)):
                        unknowns.append(
                            {
                                "source": "action_spec",
                                "code": "precondition_hidden_table",
                                "action": spec_name,
                                "table": str(pre_tbl),
                                "message": f"Precondition depends on hidden/missing table '{pre_tbl}'.",
                            }
                        )
                        continue
                    field_name = _get_first(pre, ("field", "required_param", "param", "name"))
                    if not field_name:
                        unknowns.append(
                            {
                                "source": "action_spec",
                                "code": "unverifiable_precondition",
                                "action": spec_name,
                                "precondition": _to_plain(pre),
                                "message": "Precondition lacks a verifiable field specification.",
                            }
                        )
                        continue
                    found, actual = self._lookup_context(str(field_name), eval_context)
                    op = str(_get(pre, "op", "exists") or "exists")
                    expected = _get(pre, "value", _get(pre, "expected", None))
                    if not found:
                        unknowns.append(
                            {
                                "source": "action_spec",
                                "code": "missing_precondition_data",
                                "action": spec_name,
                                "field": str(field_name),
                                "message": f"Precondition field '{field_name}' is missing from visible records/params.",
                            }
                        )
                    else:
                        ok = _eval_comparison(actual, op, expected)
                        if ok is None:
                            unknowns.append(
                                {
                                    "source": "action_spec",
                                    "code": "unverifiable_precondition",
                                    "action": spec_name,
                                    "field": str(field_name),
                                    "message": f"Could not evaluate precondition '{field_name} {op} {expected}'.",
                                }
                            )
                        elif not ok:
                            violations.append(
                                {
                                    "source": "action_spec",
                                    "code": "precondition_failed",
                                    "action": spec_name,
                                    "field": str(field_name),
                                    "actual": _to_plain(actual),
                                    "op": op,
                                    "expected": _to_plain(expected),
                                    "message": (
                                        f"Precondition failed: {field_name} ({actual}) does not satisfy {op} {expected}."
                                    ),
                                }
                            )
                elif isinstance(pre, str) and pre.strip():
                    pre_s = pre.strip()
                    if any(_table_matches(h, pre_s) for h in hidden_tables):
                        unknowns.append(
                            {
                                "source": "action_spec",
                                "code": "precondition_hidden_table",
                                "action": spec_name,
                                "precondition": pre_s,
                                "message": f"Precondition '{pre_s}' references a hidden/empty table.",
                            }
                        )
                        continue
                    found, actual = self._lookup_context(pre_s, eval_context)
                    if not found or _is_unknown_token(actual):
                        unknowns.append(
                            {
                                "source": "action_spec",
                                "code": "unverified_precondition",
                                "action": spec_name,
                                "precondition": pre_s,
                                "message": f"Precondition '{pre_s}' could not be verified from visible data or params.",
                            }
                        )
                    elif _is_falsy_precondition(actual):
                        violations.append(
                            {
                                "source": "action_spec",
                                "code": "precondition_failed",
                                "action": spec_name,
                                "precondition": pre_s,
                                "actual": _to_plain(actual),
                                "message": f"Precondition '{pre_s}' failed (value={actual!r}).",
                            }
                        )

        # (b) Active non-retired rules (learned_at <= cutoff AND valid_from <= cutoff)
        for rule in self._active_rules_merged(artifact):
            rule_actions = [a.lower() for a in rule["actions"]]
            if (
                rule_actions
                and action_low not in rule_actions
                and "*" not in rule_actions
                and "all" not in rule_actions
            ):
                continue

            applicable_rules.append(
                {
                    "rule_id": rule["rule_id"],
                    "version": rule["version"],
                    "scope": rule["scope"],
                    "text": rule["text"],
                    "valid_from": rule["valid_from"],
                    "learned_at": rule["learned_at"],
                    "evidence_ids": rule["evidence_ids"],
                }
            )
            evidence_ids.extend(rule["evidence_ids"])

            if action_low in {a.lower() for a in rule["forbidden_actions"]}:
                violations.append(
                    {
                        "source": "rule",
                        "code": "forbidden_by_rule",
                        "rule_id": rule["rule_id"],
                        "action": action_clean,
                        "message": f"Rule '{rule['rule_id']}' forbids action '{action_clean}': {rule['text']}",
                    }
                )
            if rule["authorized_roles"]:
                allowed_upper = {r.upper() for r in rule["authorized_roles"]}
                if (
                    "ALL" not in allowed_upper
                    and "*" not in allowed_upper
                    and effective_role.upper() not in allowed_upper
                ):
                    violations.append(
                        {
                            "source": "rule",
                            "code": "rule_role_violation",
                            "rule_id": rule["rule_id"],
                            "role": effective_role,
                            "authorized_roles": rule["authorized_roles"],
                            "message": f"Rule '{rule['rule_id']}' restricts action to roles {rule['authorized_roles']}.",
                        }
                    )
            for tbl in rule["required_tables"]:
                if self._is_table_hidden_or_missing(tbl):
                    unknowns.append(
                        {
                            "source": "rule",
                            "code": "rule_hidden_table",
                            "rule_id": rule["rule_id"],
                            "table": tbl,
                            "message": f"Rule '{rule['rule_id']}' requires hidden/missing table '{tbl}'.",
                        }
                    )

        # (c) Hard Invariants via wm_artifact.evaluate_invariant (single canonical schema, fail closed)
        raw_invariants = _get_first(artifact, ("invariants", "hard_invariants"), default=[]) or []
        for raw_inv in raw_invariants:
            if _is_truthy_flag(_get(raw_inv, "retired", False)):
                continue
            if not _date_allowed(_get(raw_inv, "learned_at", ""), cutoff, require_date=False):
                continue
            if not _date_allowed(_get(raw_inv, "valid_from", ""), cutoff, require_date=False):
                continue

            inv = _coerce_invariant(raw_inv)
            if inv is None:
                inv_id = str(_get_first(raw_inv, ("invariant_id", "id", "name"), default="invariant"))
                unknowns.append(
                    {
                        "source": "invariant",
                        "code": "invalid_invariant_schema",
                        "invariant_id": inv_id,
                        "message": f"Invariant '{inv_id}' lacks predicate_kind/params; failing closed.",
                    }
                )
                continue

            # Scope filtering: match global/wildcard, action name, or matched ActionSpec target_type
            scope_low = inv.scope.strip().lower()
            inv_actions = [a.lower() for a in _as_str_list(inv.params.get("actions"))]
            if inv_actions:
                if action_low not in inv_actions and "*" not in inv_actions and "all" not in inv_actions:
                    continue
            elif scope_low and scope_low not in ("*", "all", "global"):
                if scope_low != action_low and scope_low not in matched_target_types:
                    continue

            evidence_ids.extend(inv.evidence_ids)

            source_table = inv.params.get("source_table")
            if source_table and self._is_table_hidden_or_missing(str(source_table)):
                unknowns.append(
                    {
                        "source": "invariant",
                        "code": "invariant_hidden_table",
                        "invariant_id": inv.invariant_id,
                        "table": str(source_table),
                        "message": f"Invariant '{inv.invariant_id}' requires hidden/missing table '{source_table}'.",
                    }
                )
                continue

            eval_res = evaluate_invariant(inv, eval_context)
            status = eval_res.get("status")
            if status == "fail":
                violations.append(
                    {
                        "source": "invariant",
                        "code": "invariant_violated",
                        "invariant_id": inv.invariant_id,
                        "message": eval_res.get("reason") or f"Invariant '{inv.invariant_id}' violated.",
                    }
                )
            elif status != "pass":
                unknowns.append(
                    {
                        "source": "invariant",
                        "code": "invariant_unknown",
                        "invariant_id": inv.invariant_id,
                        "message": eval_res.get("reason")
                        or f"Invariant '{inv.invariant_id}' returned unknown.",
                    }
                )

        if violations:
            allowed = "no"
        elif unknowns:
            allowed = "unknown"
        else:
            allowed = "yes"

        result: dict[str, Any] = {
            "action": action_clean,
            "entity_id": entity_id,
            "role": effective_role,
            "cutoff_date": self.wm.cutoff_date,
            "allowed": allowed,
            "violations": violations,
            "unknowns": unknowns,
            "applicable_rules": applicable_rules,
            "hidden_tables": hidden_tables,
            "evidence_ids": _dedupe_str_list(evidence_ids),
        }
        if artifact_warning:
            result["artifact_warning"] = artifact_warning
        return result

    # ------------------------------------------------------------------
    # Tool 6: wm_fork_simulate
    # ------------------------------------------------------------------

    def wm_fork_simulate(
        self,
        intervention: dict[str, Any],
        horizon_days: int = 7,
    ) -> dict[str, Any]:
        """Run a counterfactual simulation via fork_runner, or fail closed if unavailable."""
        if self.fork_runner is None:
            return {
                "mode": "unavailable",
                "cutoff_date": self.wm.cutoff_date,
                "reason": "No counterfactual simulator (EnterpriseEngine.fork) attached for this static workspace.",
            }
        result = self.fork_runner(intervention, int(horizon_days))
        return {
            "mode": "engine_fork",
            "cutoff_date": self.wm.cutoff_date,
            "horizon_days": int(horizon_days),
            "intervention": _to_plain(intervention),
            "result": _to_plain(result),
        }

    # ------------------------------------------------------------------
    # OpenAI / OpenRouter Tool Schemas & Safe Dispatcher
    # ------------------------------------------------------------------

    def tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI/OpenRouter-compatible function tool definitions for all 6 tools."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "wm_timeline",
                    "description": (
                        "Return observable events <= cutoff_date for an entity_id (newest first), "
                        "merged with any typed events from the world model artifact, plus hidden_tables."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "entity_id": {
                                "type": "string",
                                "description": "Entity or record identifier to inspect.",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Maximum number of most-recent events to return (default 30).",
                                "default": 30,
                            },
                        },
                        "required": ["entity_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wm_ledger",
                    "description": (
                        "Return exact signed-ledger balances and open/active linked order or line rows "
                        "(newest first) for an entity_id <= cutoff_date. Returns status='UNKNOWN' if balances are empty "
                        "and hidden_tables exist (never silently implies 0)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "entity_id": {
                                "type": "string",
                                "description": "Entity identifier to aggregate ledger balances for.",
                            },
                        },
                        "required": ["entity_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wm_joins",
                    "description": (
                        "Return auto-discovered cross-table joins and active entity links (score >= 0.9) "
                        "for an entity_id or table name. Set include_candidates=true to inspect unconfirmed "
                        "fuzzy candidate links (score < 0.9)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "entity_or_table": {
                                "type": "string",
                                "description": "Entity identifier or table name.",
                            },
                            "include_candidates": {
                                "type": "boolean",
                                "description": "Include unconfirmed candidate links (default false).",
                                "default": False,
                            },
                        },
                        "required": ["entity_or_table"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wm_predict_next",
                    "description": (
                        "Predict the next state for entity_id over horizon_days using empirical transitions "
                        "<= cutoff_date and 1-hop neighbor blocker signals. Abstains when evidence is thin (n < 3) "
                        "or current state is unknown."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "entity_id": {
                                "type": "string",
                                "description": "Entity identifier to forecast.",
                            },
                            "horizon_days": {
                                "type": "integer",
                                "description": "Forecast horizon in days (default 7).",
                                "default": 7,
                            },
                        },
                        "required": ["entity_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wm_check_action",
                    "description": (
                        "Check whether an action on entity_id is allowed ('yes', 'no', or 'unknown') "
                        "against non-retired ActionSpecs, active rules (<= cutoff_date), and hard Invariants. "
                        "Uses the toolkit's locked role and fails closed to 'unknown' if required data is missing "
                        "or in hidden_tables."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "description": "Name of the action to check.",
                            },
                            "entity_id": {
                                "type": "string",
                                "description": "Target entity identifier.",
                            },
                            "params": {
                                "type": "object",
                                "description": "Optional action parameters (cannot override observed entity fields).",
                            },
                        },
                        "required": ["action", "entity_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wm_fork_simulate",
                    "description": (
                        "Run a counterfactual intervention simulation over horizon_days if a fork runner "
                        "is attached; otherwise fails closed with mode='unavailable'."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "intervention": {
                                "type": "object",
                                "description": "Structured intervention payload to simulate.",
                            },
                            "horizon_days": {
                                "type": "integer",
                                "description": "Simulation horizon in days (default 7).",
                                "default": 7,
                            },
                        },
                        "required": ["intervention"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wm_read_record",
                    "description": (
                        "Read the full visible payload of a single record (email, ToDo, order, ticket) "
                        "by exact canonical_id or native_id strictly <= cutoff_date."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "record_id": {
                                "type": "string",
                                "description": "Exact canonical_id or primary/native ID to read.",
                            },
                            "max_chars": {
                                "type": "integer",
                                "description": "Maximum characters to return (default 4000).",
                                "default": 4000,
                            },
                        },
                        "required": ["record_id"],
                    },
                },
            },
        ]

    def wm_read_record(self, record_id: str, max_chars: int = 4000) -> dict[str, Any]:
        """Read-only lookup of one visible record <= cutoff_date by canonical_id or primary_id."""
        rid = str(record_id or "").strip()
        cap = max(200, min(int(max_chars), 16000))
        if not rid:
            return {"error": "empty_record_id", "found": False}
        for tname, rows in self.wm.tables.items():
            for row in rows:
                cid = str(row.get("_canonical_id") or "")
                pid = str(row.get("_primary_id") or "")
                if rid == cid or rid == pid or (cid.endswith(f"/{rid}")):
                    if not _date_allowed(row.get("_date"), self.wm.cutoff, require_date=False):
                        continue
                    clean = {k: v for k, v in row.items() if not k.startswith("_")}
                    # Also include nested child rows (e.g. PO line items, mail recipients) belonging to this record.
                    child_records: dict[str, list[dict[str, Any]]] = {}
                    for ctname in sorted(self.wm.child_tables):
                        matched_children = [
                            {ck: cv for ck, cv in cr.items() if not ck.startswith("_")}
                            for cr in self.wm.tables.get(ctname, [])
                            if str(cr.get("_parent_canonical_id") or "") == cid
                            or (pid and str(cr.get("_parent_id") or "") == pid)
                        ]
                        if matched_children:
                            child_records[ctname] = matched_children[:25]
                    if child_records:
                        clean["child_records"] = child_records
                    raw_txt = json.dumps(clean, default=str)
                    truncated = len(raw_txt) > cap
                    return {
                        "found": True,
                        "table": tname,
                        "canonical_id": cid,
                        "primary_id": pid,
                        "date": str(row.get("_date") or ""),
                        "record": clean if not truncated else raw_txt[:cap] + "... [truncated]",
                        "truncated": truncated,
                    }
        return {
            "found": False,
            "record_id": rid,
            "hidden_tables": sorted(self.wm.hidden_or_empty_tables),
        }

    def dispatch(self, tool_name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
        """Safely parse arguments and invoke one of the 6 toolkit methods."""
        if isinstance(arguments, str):
            raw = arguments.strip()
            if not raw:
                parsed: Any = {}
            else:
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    return {
                        "error": "invalid_json_arguments",
                        "tool": tool_name,
                        "detail": str(exc),
                    }
        else:
            parsed = arguments

        if not isinstance(parsed, dict):
            return {
                "error": "invalid_arguments_type",
                "tool": tool_name,
                "detail": "Tool arguments must be a JSON object.",
            }

        handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "wm_timeline": self.wm_timeline,
            "wm_ledger": self.wm_ledger,
            "wm_joins": self.wm_joins,
            "wm_predict_next": self.wm_predict_next,
            "wm_check_action": self.wm_check_action,
            "wm_fork_simulate": self.wm_fork_simulate,
            "wm_read_record": self.wm_read_record,
        }
        fn = handlers.get(tool_name)
        if fn is None:
            return {
                "error": "unknown_tool",
                "tool": tool_name,
                "available_tools": list(_TOOL_NAMES),
            }

        try:
            return fn(**parsed)
        except (TypeError, ValueError) as exc:
            return {
                "error": "invalid_arguments",
                "tool": tool_name,
                "detail": str(exc),
            }
        except Exception as exc:
            return {
                "error": "tool_execution_error",
                "tool": tool_name,
                "detail": str(exc),
            }
