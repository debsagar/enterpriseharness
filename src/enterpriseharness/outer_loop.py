"""Phase 3 Outer-Loop Evolution Controller, Deterministic ReplayGate, and DriftCircuitBreaker.

100% domain-agnostic, pure/copy-on-write, bi-temporal evolution loop for versioned
enterprise world-model artifacts.

Key guarantees:
  - ReplayGate is 100% deterministic Python with ZERO LLM calls.
  - Strict anti-leak: every cited evidence_id must exist on a day <= cutoff_date, have no
    post-cutoff modified/payload dates, and match the proposal's condition/action.
  - Proposer isolation: proposer packet contains discovery days ONLY, strips all privileged
    / oracle fields via case-insensitive substring matching, excludes rules with
    `learned_at > cutoff_date`, and caps proposals per cycle.
  - Bi-temporal stamping: `learned_at = max(date of all records used in discovery/validation/
    confirmation windows)` (never backdated, never future).
  - Chronological 60/20/20 split (discovery / validation / confirmation) with per-day strict
    date filtering (preventing cumulative snapshot duplication), cross-window object
    deduplication, minimum distinct support per window, finite-metric checks, precision floor,
    non-negative discovery delta, violation-label verifiability, and strict payload allow-listing.
  - DriftCircuitBreaker retires active rules after `miss_threshold` trailing consecutive misses
    on deduplicated comparable post-learning outcomes without mutating prior artifacts, and
    blocks resurrection by `rule_id` or normalized `(condition, action)` signature unless all
    supporting validation/confirmation evidence is strictly post-retirement (`date > retired_at`).
  - OuterLoopEvolver is copy-on-write: increments artifact version only when at least one
    effective change occurs, preserving `parent_version` for rollback and persisting promoted
    `ActionSpec`s into `WorldModelArtifact.actions`.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from enterpriseharness.evolution import evolve_from_snapshots
from enterpriseharness.wm_artifact import ActionSpec, Invariant, evaluate_invariant
from enterpriseharness.world_model import ExpertRuleCard, parse_iso_date

VALID_PROPOSAL_KINDS = frozenset({"rule", "action_spec", "invariant", "retire"})

_VALID_INVARIANT_PREDICATES = frozenset(
    {
        "requires_non_unknown",
        "field_equals",
        "field_in",
        "numeric_min",
        "numeric_max",
        "date_not_expired",
    }
)

_RULE_ALLOWED_PAYLOAD_KEYS = frozenset({"rule_id", "scope", "condition", "action"})
_RULE_FORBIDDEN_HITCHHIKER_KEYS = frozenset(
    {
        "forbidden_actions",
        "allowed_roles",
        "authorized_roles",
        "valid_from",
        "match_all",
        "override",
        "bypass",
    }
)
_ACTION_SPEC_ALLOWED_KEYS = frozenset(
    {
        "name",
        "target_type",
        "preconditions",
        "authorized_roles",
        "observed_side_effects",
        "required_tables",
    }
)
_INVARIANT_ALLOWED_KEYS = frozenset({"invariant_id", "scope", "description", "predicate_kind", "params"})
_RETIRE_ALLOWED_KEYS = frozenset({"rule_id"})

_PRIVILEGED_SUBSTRINGS = (
    "answer",
    "oracle",
    "expected_",
    "baseline_",
    "ground_truth",
    "private",
    "label",
    "hidden_regime",
    "future_schedule",
)

_ID_KEYS = ("canonical_id", "native_id", "evidence_id", "record_id", "id", "Id")
_OBJECT_ID_KEYS = ("object_id", "entity_id", "canonical_id", "native_id", "id", "Id")
_DATE_KEYS = ("business_date", "date", "event_date", "posting_date", "transaction_date")
_AUDIT_DATE_KEY_HINTS = ("date", "modified", "updated", "timestamp", "effective", "created", "closed")
_TEXT_KEYS = ("subject", "body", "description", "title", "summary", "message")
_VIOLATION_LABEL_KEYS = (
    "forbidden_actions",
    "violation_actions",
    "allowed_actions",
    "is_process_hold",
    "is_guardrail_hold",
)
_OUTCOME_ACTION_KEYS = ("expected_action", "observed_action", "outcome_action", "action")
_UNCONDITIONAL_STRINGS = frozenset({"", "*", "always", "true", "all", "any"})
_NORM_RULE_RE = re.compile(r"when\s+`([^`]+)`\s+is\s+present,\s+observed\s+action\s+is\s+`([^`]+)`")
_GENERATED_RULE_RE = re.compile(r"^\s*IF\s+(.+?)\s+THEN\s+(.+?)\s*$", re.IGNORECASE)


@dataclass
class CandidateProposal:
    proposal_id: str
    kind: str
    payload: dict[str, Any]
    evidence_ids: list[str]
    rationale: str = ""
    proposer: str = "outer_loop"

    def __post_init__(self) -> None:
        if self.kind not in VALID_PROPOSAL_KINDS:
            raise ValueError(
                f"Invalid proposal kind {self.kind!r}; expected one of {sorted(VALID_PROPOSAL_KINDS)}"
            )


@dataclass
class GateDecision:
    proposal_id: str
    accepted: bool
    reason: str
    learned_at: str
    support_discovery: int
    support_validation: int
    support_confirmation: int
    validation_delta: float
    confirmation_delta: float
    violations: int


@dataclass
class DriftAlert:
    rule_id: str
    consecutive_misses: int
    miss_dates: list[str]
    retired_at: str
    reason: str


@dataclass
class EvolutionCycleReport:
    cutoff_date: str
    role: str
    from_version: int
    to_version: int
    promoted: list[GateDecision] = field(default_factory=list)
    rejected: list[GateDecision] = field(default_factory=list)
    drift_alerts: list[DriftAlert] = field(default_factory=list)
    active_rule_count: int = 0


# ---------------------------------------------------------------------------
# Generic record, signature & duck-typed artifact helpers
# ---------------------------------------------------------------------------


def _normalize_record(rec: Any) -> dict[str, Any] | None:
    """Convert plain dicts or `ObservableRecord`-like objects into a fresh dict."""
    if isinstance(rec, dict):
        return copy.deepcopy(rec)
    if hasattr(rec, "to_dict") and callable(rec.to_dict):
        raw = rec.to_dict()
        if isinstance(raw, dict):
            out = copy.deepcopy(raw)
            if "canonical_id" not in out and hasattr(rec, "canonical_id"):
                out["canonical_id"] = rec.canonical_id
            return out
    if dataclasses.is_dataclass(rec) and not isinstance(rec, type):
        out = asdict(rec)
        if "canonical_id" not in out and hasattr(rec, "canonical_id"):
            out["canonical_id"] = rec.canonical_id
        return out
    if hasattr(rec, "business_date") or hasattr(rec, "payload"):
        out = {}
        for attr in (
            "canonical_id",
            "native_id",
            "source",
            "source_kind",
            "entity",
            "content_hash",
            "business_date",
            "date",
            "object_id",
            "payload",
        ):
            if hasattr(rec, attr):
                out[attr] = copy.deepcopy(getattr(rec, attr))
        return out
    return None


def _record_payload(rec: dict[str, Any]) -> dict[str, Any]:
    payload = rec.get("payload")
    return payload if isinstance(payload, dict) else rec


def _extract_record_ids(rec: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    payload = _record_payload(rec)
    for container in (rec, payload):
        for key in _ID_KEYS:
            val = container.get(key)
            if val is not None:
                s = str(val).strip()
                if s and s not in ids:
                    ids.append(s)
    return ids


def _extract_explicit_record_date(rec: dict[str, Any]) -> str | None:
    payload = _record_payload(rec)
    for container in (rec, payload):
        for key in _DATE_KEYS:
            d = parse_iso_date(container.get(key))
            if d is not None:
                return d.isoformat()
    return None


def _has_post_cutoff_date(obj: Any, cutoff: date) -> bool:
    """Return True if any date/modified field anywhere in `obj` parses to a date > cutoff."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if isinstance(v, (dict, list)):
                if _has_post_cutoff_date(v, cutoff):
                    return True
            elif any(hint in kl for hint in _AUDIT_DATE_KEY_HINTS):
                d = parse_iso_date(v)
                if d is not None and d > cutoff:
                    return True
    elif isinstance(obj, list):
        for item in obj:
            if _has_post_cutoff_date(item, cutoff):
                return True
    return False


def _extract_object_id(rec: dict[str, Any], fallback: str) -> str:
    payload = _record_payload(rec)
    for container in (rec, payload):
        for key in _OBJECT_ID_KEYS:
            val = container.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
    return fallback


def _extract_tags(rec: dict[str, Any]) -> set[str]:
    tags: set[str] = set()
    payload = _record_payload(rec)
    for container in (rec, payload):
        for key in ("tags", "conditions", "reason_tags"):
            val = container.get(key)
            if isinstance(val, (list, tuple, set)):
                for item in val:
                    s = str(item).strip().lower()
                    if s:
                        tags.add(s)
            elif isinstance(val, str) and val.strip():
                tags.add(val.strip().lower())
        cond = container.get("condition")
        if isinstance(cond, str) and cond.strip():
            tags.add(cond.strip().lower())
    return tags


def _extract_text_blob(rec: dict[str, Any]) -> str:
    payload = _record_payload(rec)
    parts: list[str] = []
    for container in (rec, payload):
        for key in _TEXT_KEYS:
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val.strip().lower())
    return "\n".join(parts)


def _extract_field(rec: dict[str, Any], keys: tuple[str, ...]) -> Any:
    payload = _record_payload(rec)
    for container in (rec, payload):
        for key in keys:
            val = container.get(key)
            if val is not None:
                return val
    return None


def _has_any_field(rec: dict[str, Any], keys: tuple[str, ...]) -> bool:
    payload = _record_payload(rec)
    for container in (rec, payload):
        for key in keys:
            if key in container and container[key] is not None:
                return True
    return False


def _canonical_record_sort_key(day: str, rec: dict[str, Any]) -> tuple[str, str, str]:
    ids = _extract_record_ids(rec)
    primary = ids[0] if ids else ""
    obj_id = _extract_object_id(rec, primary)
    clean = {k: v for k, v in rec.items() if not k.startswith("_")}
    try:
        blob = json.dumps(clean, sort_keys=True, default=str)
    except TypeError:
        blob = repr(clean)
    return (day, obj_id, blob)


def _is_privileged_key(key: str) -> bool:
    low = str(key).lower()
    return any(sub in low for sub in _PRIVILEGED_SUBSTRINGS)


def _strip_privileged_fields(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_privileged_fields(v) for k, v in obj.items() if not _is_privileged_key(k)}
    if isinstance(obj, list):
        return [_strip_privileged_fields(item) for item in obj]
    return obj


def _normalize_condition(cond: Any) -> str:
    if isinstance(cond, str):
        return " ".join(cond.strip().lower().split())
    if isinstance(cond, (list, tuple, set)):
        items = sorted(str(x).strip().lower() for x in cond if str(x).strip())
        return json.dumps(items, separators=(",", ":"))
    if isinstance(cond, dict):
        norm = {str(k).strip().lower(): v for k, v in sorted(cond.items())}
        return json.dumps(norm, sort_keys=True, separators=(",", ":"), default=str)
    return ""


def _format_condition_summary(cond: Any) -> str:
    if isinstance(cond, str):
        return cond.strip()
    if isinstance(cond, (list, tuple, set)):
        return " AND ".join(str(x).strip() for x in cond if str(x).strip())
    if isinstance(cond, dict):
        return " AND ".join(f"{k}={v}" for k, v in sorted(cond.items()))
    return str(cond)


def _rule_signature(rule_or_payload: dict[str, Any]) -> tuple[str, str] | None:
    cond = rule_or_payload.get("condition")
    action = rule_or_payload.get("action")
    norm_cond = _normalize_condition(cond)
    norm_act = str(action).strip().lower() if action is not None else ""
    if not norm_cond or not norm_act:
        text = str(rule_or_payload.get("text") or "")
        m = _GENERATED_RULE_RE.match(text)
        if m:
            norm_cond = _normalize_condition(m.group(1))
            norm_act = m.group(2).strip().lower()
    if norm_cond and norm_act:
        return (norm_cond, norm_act)
    return None


def _is_valid_rule_condition(cond: Any) -> bool:
    if cond is None or isinstance(cond, (bool, int, float)):
        return False
    if isinstance(cond, str):
        return cond.strip().lower() not in _UNCONDITIONAL_STRINGS
    if isinstance(cond, (list, tuple, set)):
        items = [str(x).strip().lower() for x in cond if str(x).strip()]
        return bool(items) and all(x not in _UNCONDITIONAL_STRINGS for x in items)
    if isinstance(cond, dict):
        return len(cond) > 0
    return False


def _validate_proposal_schema(proposal: CandidateProposal) -> str | None:
    """Validate payload schema strictly. Returns an error reason string or None if valid."""
    payload = proposal.payload
    if not isinstance(payload, dict):
        return "invalid_payload_type"

    if proposal.kind == "rule":
        forbidden_present = sorted(k for k in payload if k in _RULE_FORBIDDEN_HITCHHIKER_KEYS)
        if forbidden_present:
            return f"untested_hitchhiker_fields ({', '.join(forbidden_present)})"
        cond = payload.get("condition")
        if not _is_valid_rule_condition(cond):
            return "invalid_or_unconditional_condition"
        action = payload.get("action")
        if not isinstance(action, str) or not action.strip():
            return "missing_or_invalid_action"
        return None

    if proposal.kind == "action_spec":
        unknown = sorted(k for k in payload if k not in _ACTION_SPEC_ALLOWED_KEYS)
        if unknown:
            return f"untested_schema_fields ({', '.join(unknown)})"
        name = payload.get("name")
        target_type = payload.get("target_type")
        if not isinstance(name, str) or not name.strip():
            return "malformed_action_spec (missing name)"
        if not isinstance(target_type, str) or not target_type.strip():
            return "malformed_action_spec (missing target_type)"
        for list_field in ("preconditions", "authorized_roles", "observed_side_effects"):
            if list_field in payload:
                val = payload[list_field]
                if not isinstance(val, list) or not all(
                    isinstance(item, str) and item.strip() for item in val
                ):
                    return f"malformed_action_spec (invalid {list_field})"
        # Validate clean ActionSpec construction
        ActionSpec.from_dict(payload)
        return None

    if proposal.kind == "invariant":
        unknown = sorted(k for k in payload if k not in _INVARIANT_ALLOWED_KEYS)
        if unknown:
            return f"untested_schema_fields ({', '.join(unknown)})"
        for req_field in ("invariant_id", "scope", "description", "predicate_kind"):
            val = payload.get(req_field)
            if not isinstance(val, str) or not val.strip():
                return f"malformed_invariant (missing {req_field})"
        if payload["predicate_kind"] not in _VALID_INVARIANT_PREDICATES:
            return f"malformed_invariant (unsupported predicate_kind={payload['predicate_kind']!r})"
        params = payload.get("params")
        if not isinstance(params, dict) or not params:
            return "malformed_invariant (missing or empty params)"
        # Validate clean Invariant construction
        Invariant.from_dict(payload)
        return None

    if proposal.kind == "retire":
        unknown = sorted(k for k in payload if k not in _RETIRE_ALLOWED_KEYS)
        if unknown:
            return f"untested_schema_fields ({', '.join(unknown)})"
        rule_id = payload.get("rule_id")
        if not isinstance(rule_id, str) or not rule_id.strip():
            return "malformed_retire (missing rule_id)"
        return None

    return "unsupported_proposal_kind"


def _rule_to_dict(rule: Any) -> dict[str, Any]:
    if isinstance(rule, dict):
        return copy.deepcopy(rule)
    if isinstance(rule, ExpertRuleCard):
        return asdict(rule)
    if hasattr(rule, "to_dict") and callable(rule.to_dict):
        return copy.deepcopy(rule.to_dict())
    if hasattr(rule, "__dict__"):
        return copy.deepcopy(vars(rule))
    raise TypeError(f"Unsupported rule representation: {type(rule)!r}")


def _item_to_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return copy.deepcopy(item)
    if hasattr(item, "to_dict") and callable(item.to_dict):
        return copy.deepcopy(item.to_dict())
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        return asdict(item)
    raise TypeError(f"Unsupported artifact item representation: {type(item)!r}")


def _artifact_get(artifact: Any, key: str, default: Any = None) -> Any:
    if isinstance(artifact, dict):
        return artifact.get(key, default)
    return getattr(artifact, key, default)


def _artifact_rules_key(artifact: Any) -> str:
    if isinstance(artifact, dict):
        if "rules" in artifact:
            return "rules"
        if "rule_cards" in artifact:
            return "rule_cards"
        return "rules"
    if hasattr(artifact, "rules"):
        return "rules"
    if hasattr(artifact, "rule_cards"):
        return "rule_cards"
    return "rules"


def _clone_artifact_with_updates(artifact: Any, updates: dict[str, Any]) -> Any:
    """Copy-on-write update that works with both `dict` and `WorldModelArtifact` objects.

    Never silently swallows `FrozenInstanceError` or schema validation errors.
    """
    if isinstance(artifact, dict):
        cloned = copy.deepcopy(artifact)
        cloned.update(updates)
        return cloned

    if hasattr(artifact, "to_dict") and hasattr(type(artifact), "from_dict"):
        data = copy.deepcopy(artifact.to_dict())
        for k, v in updates.items():
            if k in data or hasattr(artifact, k):
                if k in ("actions", "invariants") and isinstance(v, list):
                    data[k] = [_item_to_dict(item) for item in v]
                else:
                    data[k] = v
        return type(artifact).from_dict(data)

    if dataclasses.is_dataclass(artifact) and not isinstance(artifact, type):
        cloned = copy.deepcopy(artifact)
        field_names = {f.name for f in dataclasses.fields(artifact)}
        valid_updates = {k: v for k, v in updates.items() if k in field_names}
        return dataclasses.replace(cloned, **valid_updates)

    cloned = copy.deepcopy(artifact)
    for k, v in updates.items():
        if hasattr(cloned, k):
            setattr(cloned, k, v)
    return cloned


def _normalize_snapshots_by_day(
    snapshots_by_day: dict[str, list[Any]],
    cutoff: date,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """Normalize day keys, merge per canonical YYYY-MM-DD day, filter strictly to rec_date == day.

    Also drops any record with a post-cutoff modified/payload date.
    Returns (records_by_day, evidence_records_by_id).
    """
    merged_by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_per_day: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    evidence_records: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for day_key in sorted(snapshots_by_day.keys()):
        day_dt = parse_iso_date(day_key)
        if day_dt is None or day_dt > cutoff:
            continue
        day_iso = day_dt.isoformat()
        raw_records = snapshots_by_day.get(day_key, [])
        for raw_rec in raw_records:
            rec = _normalize_record(raw_rec)
            if rec is None:
                continue
            if _has_post_cutoff_date(rec, cutoff):
                continue
            explicit_date = _extract_explicit_record_date(rec)
            if explicit_date is not None:
                if explicit_date != day_iso:
                    # Strictly exclude cumulative carry-over records from other days.
                    continue
                rec_date_iso = explicit_date
            else:
                rec_date_iso = day_iso

            rec["_snapshot_day"] = day_iso
            rec["_record_date"] = rec_date_iso
            sort_key = _canonical_record_sort_key(day_iso, rec)
            if sort_key in seen_per_day[day_iso]:
                continue
            seen_per_day[day_iso].add(sort_key)
            merged_by_day[day_iso].append(rec)

            for eid in _extract_record_ids(rec):
                evidence_records[eid].append(rec)

    records_by_day: dict[str, list[dict[str, Any]]] = {}
    for day_iso in sorted(merged_by_day.keys()):
        recs = merged_by_day[day_iso]
        recs.sort(key=lambda r: _canonical_record_sort_key(day_iso, r))
        records_by_day[day_iso] = recs

    return records_by_day, evidence_records


# ---------------------------------------------------------------------------
# Default deterministic replay evaluator
# ---------------------------------------------------------------------------


def _proposal_matches_record(proposal: CandidateProposal, rec: dict[str, Any]) -> bool:
    payload = proposal.payload
    cond = payload.get("condition")
    if not _is_valid_rule_condition(cond):
        return False

    rec_tags = _extract_tags(rec)
    rec_text = _extract_text_blob(rec)
    rec_payload = _record_payload(rec)

    if isinstance(cond, str):
        needle = cond.strip().lower()
        return needle in rec_tags or (bool(needle) and needle in rec_text)

    if isinstance(cond, (list, tuple, set)):
        required = [str(x).strip().lower() for x in cond if str(x).strip()]
        if not required:
            return False
        return all(t in rec_tags or t in rec_text for t in required)

    if isinstance(cond, dict):
        features = rec.get("features") if isinstance(rec.get("features"), dict) else {}
        for k, expected in cond.items():
            actual = rec.get(k, rec_payload.get(k, features.get(k)))
            if actual != expected:
                return False
        return True

    return False


def _parse_matched_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if val == 0:
            return False
        if val == 1:
            return True
        return None
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("false", "0", "no"):
            return False
        if low in ("true", "1", "yes"):
            return True
    return None


def _default_replay_evaluator(
    proposal: CandidateProposal,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generic, domain-agnostic deterministic replay evaluator over dated outcome records."""
    if not records:
        return {
            "delta": 0.0,
            "support": 0.0,
            "violations": 0.0,
            "precision": 0.0,
            "unverifiable": False,
            "verified": False,
            "supporting_object_ids": [],
            "supporting_dates": [],
        }

    # Collapse to 1 latest record per distinct object within the window.
    by_object: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(records):
        oid = _extract_object_id(rec, f"row:{idx}")
        by_object[oid] = rec

    if proposal.kind == "retire":
        target_rule_id = str(proposal.payload.get("rule_id") or "")
        comparable = [
            (oid, r) for oid, r in by_object.items() if str(r.get("rule_id") or "") == target_rule_id
        ]
        if not comparable:
            return {
                "delta": 0.0,
                "support": 0.0,
                "violations": 0.0,
                "precision": 0.0,
                "unverifiable": False,
                "verified": False,
                "supporting_object_ids": [],
                "supporting_dates": [],
            }
        misses = 0
        hits = 0
        unlabeled = 0
        support_oids: list[str] = []
        support_dates: list[str] = []
        for oid, r in comparable:
            m = _parse_matched_bool(r.get("matched"))
            if m is False:
                misses += 1
                support_oids.append(oid)
                d = str(r.get("_record_date") or r.get("_snapshot_day") or "")
                if d:
                    support_dates.append(d)
            elif m is True:
                hits += 1
            else:
                unlabeled += 1
        if unlabeled == len(comparable):
            return {
                "delta": 0.0,
                "support": 0.0,
                "violations": 0.0,
                "precision": 0.0,
                "unverifiable": True,
                "verified": False,
                "supporting_object_ids": [],
                "supporting_dates": [],
            }
        denom = misses + hits
        miss_rate = misses / denom
        hit_rate = hits / denom
        return {
            "delta": round(miss_rate - hit_rate, 6),
            "support": float(misses),
            "violations": 0.0,
            "precision": round(miss_rate, 6),
            "unverifiable": False,
            "verified": True,
            "supporting_object_ids": sorted(set(support_oids)),
            "supporting_dates": sorted(set(support_dates)),
        }

    # Compute majority observed action as fallback baseline when records omit baseline_action.
    observed_actions: list[str] = []
    for rec in by_object.values():
        obs = _extract_field(rec, _OUTCOME_ACTION_KEYS)
        if obs is not None and str(obs).strip():
            observed_actions.append(str(obs).strip().lower())
    majority_action = Counter(observed_actions).most_common(1)[0][0] if observed_actions else ""

    if proposal.kind == "action_spec":
        return _eval_action_spec(proposal, by_object, majority_action)

    if proposal.kind == "invariant":
        return _eval_invariant(proposal, by_object, majority_action)

    # kind == "rule"
    proposed_action = str(proposal.payload.get("action") or "").strip().lower()
    applicable = 0
    prop_hits = 0
    base_hits = 0
    violations = 0
    unverifiable = False
    support_oids = []
    support_dates = []

    for oid, rec in by_object.items():
        if not _proposal_matches_record(proposal, rec):
            continue
        applicable += 1

        obs_raw = _extract_field(rec, _OUTCOME_ACTION_KEYS)
        obs_action = str(obs_raw).strip().lower() if obs_raw is not None else ""
        has_violation_label = _has_any_field(rec, _VIOLATION_LABEL_KEYS)
        if not obs_action or not has_violation_label:
            unverifiable = True
            continue

        base_raw = _extract_field(rec, ("baseline_action", "incumbent_action"))
        base_action = str(base_raw).strip().lower() if base_raw is not None else majority_action

        forbidden_raw = _extract_field(rec, ("forbidden_actions", "violation_actions"))
        forbidden_set = (
            {str(x).strip().lower() for x in forbidden_raw}
            if isinstance(forbidden_raw, (list, tuple, set))
            else set()
        )
        allowed_raw = _extract_field(rec, ("allowed_actions",))
        allowed_set = (
            {str(x).strip().lower() for x in allowed_raw}
            if isinstance(allowed_raw, (list, tuple, set))
            else set()
        )

        if proposed_action in forbidden_set:
            violations += 1
        elif allowed_set and proposed_action not in allowed_set:
            violations += 1
        elif bool(_extract_field(rec, ("is_process_hold", "is_guardrail_hold"))) and (
            proposed_action != obs_action
        ):
            violations += 1

        if proposed_action == obs_action:
            prop_hits += 1
            support_oids.append(oid)
            d = str(rec.get("_record_date") or rec.get("_snapshot_day") or "")
            if d:
                support_dates.append(d)
        if base_action and base_action == obs_action:
            base_hits += 1

    if applicable == 0:
        return {
            "delta": 0.0,
            "support": 0.0,
            "violations": 0.0,
            "precision": 0.0,
            "unverifiable": False,
            "verified": False,
            "supporting_object_ids": [],
            "supporting_dates": [],
        }

    prop_rate = prop_hits / applicable
    base_rate = base_hits / applicable
    return {
        "delta": round(prop_rate - base_rate, 6),
        "support": float(prop_hits),
        "violations": float(violations),
        "precision": round(prop_rate, 6),
        "unverifiable": unverifiable,
        "verified": not unverifiable,
        "supporting_object_ids": sorted(set(support_oids)),
        "supporting_dates": sorted(set(support_dates)),
    }


def _eval_action_spec(
    proposal: CandidateProposal,
    by_object: dict[str, dict[str, Any]],
    majority_action: str,
) -> dict[str, Any]:
    payload = proposal.payload
    action_name = str(payload["name"]).strip().lower()
    target_type = str(payload["target_type"]).strip().lower()
    preconditions = [str(p).strip().lower() for p in payload.get("preconditions", [])]
    authorized_roles = {str(r).strip().lower() for r in payload.get("authorized_roles", [])}
    expected_effects = {str(s).strip().lower() for s in payload.get("observed_side_effects", [])}

    applicable = 0
    prop_hits = 0
    base_hits = 0
    violations = 0
    unverifiable = False
    support_oids: list[str] = []
    support_dates: list[str] = []

    for oid, rec in by_object.items():
        rec_target = _extract_field(rec, ("target_type", "entity", "object_type"))
        if rec_target is None or str(rec_target).strip().lower() != target_type:
            continue
        if preconditions:
            rec_tags = _extract_tags(rec)
            rec_text = _extract_text_blob(rec)
            if not all(p in rec_tags or p in rec_text for p in preconditions):
                continue

        applicable += 1
        obs_raw = _extract_field(rec, _OUTCOME_ACTION_KEYS)
        obs_action = str(obs_raw).strip().lower() if obs_raw is not None else ""
        has_violation_label = _has_any_field(rec, _VIOLATION_LABEL_KEYS)
        if not obs_action or not has_violation_label:
            unverifiable = True
            continue

        base_raw = _extract_field(rec, ("baseline_action", "incumbent_action"))
        base_action = str(base_raw).strip().lower() if base_raw is not None else majority_action

        forbidden_raw = _extract_field(rec, ("forbidden_actions", "violation_actions"))
        forbidden_set = (
            {str(x).strip().lower() for x in forbidden_raw}
            if isinstance(forbidden_raw, (list, tuple, set))
            else set()
        )
        allowed_raw = _extract_field(rec, ("allowed_actions",))
        allowed_set = (
            {str(x).strip().lower() for x in allowed_raw}
            if isinstance(allowed_raw, (list, tuple, set))
            else set()
        )
        forbidden_roles_raw = _extract_field(rec, ("forbidden_roles",))
        forbidden_roles = (
            {str(x).strip().lower() for x in forbidden_roles_raw}
            if isinstance(forbidden_roles_raw, (list, tuple, set))
            else set()
        )

        if action_name in forbidden_set:
            violations += 1
        elif allowed_set and action_name not in allowed_set:
            violations += 1
        elif bool(_extract_field(rec, ("is_process_hold", "is_guardrail_hold"))) and (
            action_name != obs_action
        ):
            violations += 1
        elif authorized_roles and (authorized_roles & forbidden_roles):
            violations += 1
        elif authorized_roles and obs_action == action_name:
            rec_role = _extract_field(rec, ("actor_role", "role"))
            if rec_role is not None and str(rec_role).strip().lower() not in authorized_roles:
                violations += 1

        effects_ok = True
        if expected_effects:
            rec_effects_raw = _extract_field(rec, ("observed_side_effects", "side_effects"))
            if isinstance(rec_effects_raw, (list, tuple, set)):
                rec_effects = {str(x).strip().lower() for x in rec_effects_raw}
                effects_ok = expected_effects.issubset(rec_effects)
            else:
                effects_ok = False

        if action_name == obs_action and effects_ok:
            prop_hits += 1
            support_oids.append(oid)
            d = str(rec.get("_record_date") or rec.get("_snapshot_day") or "")
            if d:
                support_dates.append(d)
        if base_action and base_action == obs_action:
            base_hits += 1

    if applicable == 0:
        return {
            "delta": 0.0,
            "support": 0.0,
            "violations": 0.0,
            "precision": 0.0,
            "unverifiable": False,
            "verified": False,
            "supporting_object_ids": [],
            "supporting_dates": [],
        }

    prop_rate = prop_hits / applicable
    base_rate = base_hits / applicable
    return {
        "delta": round(prop_rate - base_rate, 6),
        "support": float(prop_hits),
        "violations": float(violations),
        "precision": round(prop_rate, 6),
        "unverifiable": unverifiable,
        "verified": not unverifiable,
        "supporting_object_ids": sorted(set(support_oids)),
        "supporting_dates": sorted(set(support_dates)),
    }


def _eval_invariant(
    proposal: CandidateProposal,
    by_object: dict[str, dict[str, Any]],
    majority_action: str,
) -> dict[str, Any]:
    inv = Invariant.from_dict(proposal.payload)
    applicable = 0
    prop_hits = 0
    base_hits = 0
    violations = 0
    unverifiable = False
    support_oids: list[str] = []
    support_dates: list[str] = []

    for oid, rec in by_object.items():
        ctx = {**_record_payload(rec), **rec}
        rec_date = str(rec.get("_record_date") or rec.get("_snapshot_day") or "")
        if rec_date:
            ctx.setdefault("as_of", rec_date)
            ctx.setdefault("cutoff_date", rec_date)
        res = evaluate_invariant(inv, ctx)
        if res["status"] == "unknown":
            continue

        applicable += 1
        obs_raw = _extract_field(rec, _OUTCOME_ACTION_KEYS)
        obs_action = str(obs_raw).strip().lower() if obs_raw is not None else ""
        has_violation_label = _has_any_field(rec, _VIOLATION_LABEL_KEYS)
        if not obs_action or not has_violation_label:
            unverifiable = True
            continue

        base_raw = _extract_field(rec, ("baseline_action", "incumbent_action"))
        base_action = str(base_raw).strip().lower() if base_raw is not None else majority_action

        forbidden_raw = _extract_field(rec, ("forbidden_actions", "violation_actions"))
        forbidden_set = (
            {str(x).strip().lower() for x in forbidden_raw}
            if isinstance(forbidden_raw, (list, tuple, set))
            else set()
        )
        allowed_raw = _extract_field(rec, ("allowed_actions",))
        allowed_set = (
            {str(x).strip().lower() for x in allowed_raw}
            if isinstance(allowed_raw, (list, tuple, set))
            else set()
        )
        is_hold = bool(_extract_field(rec, ("is_process_hold", "is_guardrail_hold")))
        baseline_is_bad = (
            base_action in forbidden_set
            or (bool(allowed_set) and base_action not in allowed_set)
            or (is_hold and base_action != obs_action)
            or (obs_action in ("hold", "reject", "block", "deny") and base_action != obs_action)
        )

        if res["ok"] is False:
            if baseline_is_bad:
                prop_hits += 1
                support_oids.append(oid)
                if rec_date:
                    support_dates.append(rec_date)
            else:
                violations += 1
        else:
            if not baseline_is_bad and base_action == obs_action:
                prop_hits += 1
                base_hits += 1
                support_oids.append(oid)
                if rec_date:
                    support_dates.append(rec_date)

    if applicable == 0:
        return {
            "delta": 0.0,
            "support": 0.0,
            "violations": 0.0,
            "precision": 0.0,
            "unverifiable": False,
            "verified": False,
            "supporting_object_ids": [],
            "supporting_dates": [],
        }

    prop_rate = prop_hits / applicable
    base_rate = base_hits / applicable
    return {
        "delta": round(prop_rate - base_rate, 6),
        "support": float(prop_hits),
        "violations": float(violations),
        "precision": round(prop_rate, 6),
        "unverifiable": unverifiable,
        "verified": not unverifiable,
        "supporting_object_ids": sorted(set(support_oids)),
        "supporting_dates": sorted(set(support_dates)),
    }


# ---------------------------------------------------------------------------
# 2. ReplayGate
# ---------------------------------------------------------------------------


EvaluatorFn = Callable[[CandidateProposal, list[dict[str, Any]]], dict[str, Any]]


class ReplayGate:
    """100% deterministic historical-replay promotion gate (ZERO LLM calls)."""

    def __init__(
        self,
        snapshots_by_day: dict[str, list[Any]],
        role: str,
        cutoff_date: str,
        *,
        evaluator: EvaluatorFn | None = None,
        evidence_matcher: Callable[[CandidateProposal, dict[str, Any]], bool] | None = None,
        min_validation_gain: float = 0.05,
        min_support: int = 3,
        min_window_support: int = 1,
        min_precision: float = 0.70,
        retired_rules: list[dict[str, Any]] | None = None,
    ) -> None:
        cutoff = parse_iso_date(cutoff_date)
        if cutoff is None:
            raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")

        self.role = role
        self.cutoff_date = cutoff.isoformat()
        self._cutoff = cutoff
        self.evaluator: EvaluatorFn = evaluator or _default_replay_evaluator
        self.evidence_matcher = evidence_matcher
        self.min_validation_gain = float(min_validation_gain)
        self.min_support = int(min_support)
        self.min_window_support = int(min_window_support)
        self.min_precision = float(min_precision)

        # Build normalized, deduplicated, strictly rec_date == day records <= cutoff_date.
        self._records_by_day, self._evidence_records = _normalize_snapshots_by_day(
            snapshots_by_day, self._cutoff
        )
        self._eligible_days = sorted(self._records_by_day.keys())

        # Index earliest valid date per evidence_id.
        self._evidence_dates: dict[str, str] = {}
        for eid, recs in self._evidence_records.items():
            dates = [str(r.get("_record_date") or "") for r in recs if r.get("_record_date")]
            if dates:
                self._evidence_dates[eid] = min(dates)

        # Track retired rules by both rule_id and normalized (condition, action) signature.
        self._retired_by_id: dict[str, str] = {}
        self._retired_by_sig: dict[tuple[str, str], str] = {}
        for raw_rule in retired_rules or []:
            rule = _rule_to_dict(raw_rule)
            if not rule.get("retired"):
                continue
            retired_at_raw = rule.get("retired_at")
            retired_dt = parse_iso_date(retired_at_raw)
            retired_at = retired_dt.isoformat() if retired_dt is not None else self.cutoff_date
            rid = str(rule.get("rule_id") or "").strip()
            if rid:
                prev = self._retired_by_id.get(rid)
                if prev is None or retired_at > prev:
                    self._retired_by_id[rid] = retired_at
            sig = _rule_signature(rule)
            if sig is not None:
                prev_sig = self._retired_by_sig.get(sig)
                if prev_sig is None or retired_at > prev_sig:
                    self._retired_by_sig[sig] = retired_at

        self._disc_days, self._val_days, self._conf_days = self._split_days(self._eligible_days)
        self._disc_records = self._collect_records(self._disc_days)
        self._val_records = self._collect_records(self._val_days)
        self._conf_records = self._collect_records(self._conf_days)

    @staticmethod
    def _split_days(eligible_days: list[str]) -> tuple[list[str], list[str], list[str]]:
        n_days = len(eligible_days)
        if n_days < 3:
            return eligible_days, [], []
        disc_end = max(1, int(n_days * 0.60))
        val_end = max(disc_end + 1, int(n_days * 0.80))
        if val_end >= n_days:
            val_end = n_days - 1
            disc_end = min(disc_end, val_end - 1)
        return (
            eligible_days[:disc_end],
            eligible_days[disc_end:val_end],
            eligible_days[val_end:],
        )

    def _collect_records(self, days: list[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for d in days:
            out.extend(self._records_by_day.get(d, []))
        return out

    @staticmethod
    def _reject(
        proposal: CandidateProposal,
        reason: str,
        *,
        learned_at: str = "",
        support_discovery: int = 0,
        support_validation: int = 0,
        support_confirmation: int = 0,
        validation_delta: float = 0.0,
        confirmation_delta: float = 0.0,
        violations: int = 0,
    ) -> GateDecision:
        return GateDecision(
            proposal_id=proposal.proposal_id,
            accepted=False,
            reason=reason,
            learned_at=learned_at,
            support_discovery=support_discovery,
            support_validation=support_validation,
            support_confirmation=support_confirmation,
            validation_delta=validation_delta,
            confirmation_delta=confirmation_delta,
            violations=violations,
        )

    def _check_evidence_matches_proposal(self, proposal: CandidateProposal, eid: str) -> bool:
        recs = self._evidence_records.get(eid, [])
        if not recs:
            return False
        if self.evidence_matcher is not None:
            return any(self.evidence_matcher(proposal, rec) for rec in recs)
        if proposal.kind == "rule":
            proposed_action = str(proposal.payload.get("action") or "").strip().lower()
            for rec in recs:
                if not _proposal_matches_record(proposal, rec):
                    continue
                obs_raw = _extract_field(rec, _OUTCOME_ACTION_KEYS)
                obs_action = str(obs_raw).strip().lower() if obs_raw is not None else ""
                if not obs_action or obs_action == proposed_action:
                    return True
            return False
        if proposal.kind == "retire":
            target_id = str(proposal.payload.get("rule_id") or "")
            for rec in recs:
                rec_rid = rec.get("rule_id")
                if rec_rid is None or str(rec_rid) == target_id:
                    return True
            return False
        return True

    def _lookup_retirement_date(self, proposal: CandidateProposal) -> str | None:
        if proposal.kind != "rule":
            return None
        dates: list[str] = []
        rid = str(proposal.payload.get("rule_id") or proposal.proposal_id).strip()
        if rid and rid in self._retired_by_id:
            dates.append(self._retired_by_id[rid])
        sig = _rule_signature(proposal.payload)
        if sig is not None and sig in self._retired_by_sig:
            dates.append(self._retired_by_sig[sig])
        return max(dates) if dates else None

    def evaluate(self, proposal: CandidateProposal) -> GateDecision:
        """Deterministically evaluate a CandidateProposal without mutating inputs."""
        # (a) Strict payload schema & allow-list validation.
        schema_err = _validate_proposal_schema(proposal)
        if schema_err is not None:
            return self._reject(proposal, schema_err)

        # (b) Evidence check: every evidence_id must exist <= cutoff_date, have no
        # post-cutoff modified/payload date, and match the proposal's condition/action.
        if not proposal.evidence_ids:
            return self._reject(proposal, "missing_or_future_evidence")

        ev_dates: list[str] = []
        for raw_eid in proposal.evidence_ids:
            eid = str(raw_eid).strip()
            dt_str = self._evidence_dates.get(eid)
            if dt_str is None or dt_str > self.cutoff_date:
                return self._reject(proposal, "missing_or_future_evidence")
            if not self._check_evidence_matches_proposal(proposal, eid):
                return self._reject(proposal, f"evidence_mismatch ({eid})")
            ev_dates.append(dt_str)

        # (c) Bi-temporal stamp: max(date of all records used in discovery/validation/confirmation).
        used_record_dates = [
            str(r.get("_record_date") or "")
            for r in (self._disc_records + self._val_records + self._conf_records)
            if r.get("_record_date")
        ]
        learned_at = max([*ev_dates, *used_record_dates])

        # (d) Chronological 60/20/20 replay evaluation (pass fresh copies to preserve purity).
        disc_res = self.evaluator(proposal, copy.deepcopy(self._disc_records))
        val_res = self.evaluator(proposal, copy.deepcopy(self._val_records))
        conf_res = self.evaluator(proposal, copy.deepcopy(self._conf_records))

        # (e) Finite-metric checks (reject NaN / inf before any numeric comparison).
        raw_metrics: list[Any] = [
            disc_res.get("delta", 0.0),
            val_res.get("delta", 0.0),
            conf_res.get("delta", 0.0),
            disc_res.get("support", 0.0),
            val_res.get("support", 0.0),
            conf_res.get("support", 0.0),
            disc_res.get("violations", 0.0),
            val_res.get("violations", 0.0),
            conf_res.get("violations", 0.0),
        ]
        for res in (disc_res, val_res, conf_res):
            if "precision" in res:
                raw_metrics.append(res["precision"])

        for m in raw_metrics:
            try:
                val_f = float(m)
            except (TypeError, ValueError):
                return self._reject(proposal, "non_finite_metric", learned_at=learned_at)
            if not math.isfinite(val_f):
                return self._reject(proposal, "non_finite_metric", learned_at=learned_at)

        disc_delta = round(float(disc_res.get("delta", 0.0)), 6)
        val_delta = round(float(val_res.get("delta", 0.0)), 6)
        conf_delta = round(float(conf_res.get("delta", 0.0)), 6)
        violations = (
            int(disc_res.get("violations", 0))
            + int(val_res.get("violations", 0))
            + int(conf_res.get("violations", 0))
        )

        # Cross-window object deduplication when evaluator provides supporting_object_ids.
        if (
            "supporting_object_ids" in disc_res
            and "supporting_object_ids" in val_res
            and "supporting_object_ids" in conf_res
        ):
            disc_objs = set(disc_res["supporting_object_ids"])
            val_objs = set(val_res["supporting_object_ids"]) - disc_objs
            conf_objs = set(conf_res["supporting_object_ids"]) - disc_objs - val_objs
            support_disc = len(disc_objs)
            support_val = len(val_objs)
            support_conf = len(conf_objs)
        else:
            support_disc = int(disc_res.get("support", 0))
            support_val = int(val_res.get("support", 0))
            support_conf = int(conf_res.get("support", 0))

        total_support = support_disc + support_val + support_conf

        # (f) Unverifiable records check (missing violation/outcome labels).
        if (
            bool(disc_res.get("unverifiable"))
            or bool(val_res.get("unverifiable"))
            or bool(conf_res.get("unverifiable"))
        ):
            return self._reject(
                proposal,
                "unverifiable_violations_or_outcomes",
                learned_at=learned_at,
                support_discovery=support_disc,
                support_validation=support_val,
                support_confirmation=support_conf,
                validation_delta=val_delta,
                confirmation_delta=conf_delta,
                violations=violations,
            )

        # (g) Explicit verification required for action_spec and invariant proposals.
        if proposal.kind in ("action_spec", "invariant"):
            if not (
                bool(disc_res.get("verified"))
                and bool(val_res.get("verified"))
                and bool(conf_res.get("verified"))
            ):
                return self._reject(
                    proposal,
                    f"unverified_{proposal.kind}",
                    learned_at=learned_at,
                    support_discovery=support_disc,
                    support_validation=support_val,
                    support_confirmation=support_conf,
                    validation_delta=val_delta,
                    confirmation_delta=conf_delta,
                    violations=violations,
                )

        # (h) Violations check.
        if violations > 0:
            return self._reject(
                proposal,
                f"violations_detected ({violations})",
                learned_at=learned_at,
                support_discovery=support_disc,
                support_validation=support_val,
                support_confirmation=support_conf,
                validation_delta=val_delta,
                confirmation_delta=conf_delta,
                violations=violations,
            )

        # (i) Drift resurrection check: block re-promotion unless ALL supporting
        # validation & confirmation evidence is strictly post-retirement (date > retired_at).
        retired_at = self._lookup_retirement_date(proposal)
        if retired_at is not None:
            val_sup_dates = list(val_res.get("supporting_dates") or self._val_days)
            conf_sup_dates = list(conf_res.get("supporting_dates") or self._conf_days)
            eval_dates = [d for d in (*val_sup_dates, *conf_sup_dates) if d]
            if not eval_dates or min(eval_dates) <= retired_at:
                return self._reject(
                    proposal,
                    f"retired_rule_resurrection_blocked (retired_at={retired_at})",
                    learned_at=learned_at,
                    support_discovery=support_disc,
                    support_validation=support_val,
                    support_confirmation=support_conf,
                    validation_delta=val_delta,
                    confirmation_delta=conf_delta,
                    violations=violations,
                )

        # (j) Per-window and total distinct support checks.
        if (
            support_disc < self.min_window_support
            or support_val < self.min_window_support
            or support_conf < self.min_window_support
        ):
            return self._reject(
                proposal,
                (
                    f"insufficient_window_support "
                    f"(disc={support_disc}, val={support_val}, conf={support_conf} < {self.min_window_support})"
                ),
                learned_at=learned_at,
                support_discovery=support_disc,
                support_validation=support_val,
                support_confirmation=support_conf,
                validation_delta=val_delta,
                confirmation_delta=conf_delta,
                violations=violations,
            )

        if total_support < self.min_support:
            return self._reject(
                proposal,
                f"insufficient_support ({total_support} < {self.min_support})",
                learned_at=learned_at,
                support_discovery=support_disc,
                support_validation=support_val,
                support_confirmation=support_conf,
                validation_delta=val_delta,
                confirmation_delta=conf_delta,
                violations=violations,
            )

        # (k) Discovery delta, precision floor, validation gain, and confirmation delta checks.
        if disc_delta < 0.0:
            return self._reject(
                proposal,
                f"negative_discovery_delta ({disc_delta:.4f} < 0.0)",
                learned_at=learned_at,
                support_discovery=support_disc,
                support_validation=support_val,
                support_confirmation=support_conf,
                validation_delta=val_delta,
                confirmation_delta=conf_delta,
                violations=violations,
            )

        if "precision" in val_res or "precision" in conf_res:
            val_prec = float(val_res.get("precision", 0.0))
            conf_prec = float(conf_res.get("precision", 0.0))
            if val_prec < self.min_precision or conf_prec < self.min_precision:
                return self._reject(
                    proposal,
                    (
                        f"insufficient_precision "
                        f"(val={val_prec:.4f}, conf={conf_prec:.4f} < {self.min_precision:.4f})"
                    ),
                    learned_at=learned_at,
                    support_discovery=support_disc,
                    support_validation=support_val,
                    support_confirmation=support_conf,
                    validation_delta=val_delta,
                    confirmation_delta=conf_delta,
                    violations=violations,
                )

        if val_delta < self.min_validation_gain:
            return self._reject(
                proposal,
                f"insufficient_validation_gain ({val_delta:.4f} < {self.min_validation_gain:.4f})",
                learned_at=learned_at,
                support_discovery=support_disc,
                support_validation=support_val,
                support_confirmation=support_conf,
                validation_delta=val_delta,
                confirmation_delta=conf_delta,
                violations=violations,
            )

        if conf_delta <= 0.0:
            return self._reject(
                proposal,
                f"non_positive_confirmation_delta ({conf_delta:.4f} <= 0.0)",
                learned_at=learned_at,
                support_discovery=support_disc,
                support_validation=support_val,
                support_confirmation=support_conf,
                validation_delta=val_delta,
                confirmation_delta=conf_delta,
                violations=violations,
            )

        return GateDecision(
            proposal_id=proposal.proposal_id,
            accepted=True,
            reason="accepted",
            learned_at=learned_at,
            support_discovery=support_disc,
            support_validation=support_val,
            support_confirmation=support_conf,
            validation_delta=val_delta,
            confirmation_delta=conf_delta,
            violations=violations,
        )

    def evaluate_batch(self, proposals: list[CandidateProposal]) -> list[GateDecision]:
        return [self.evaluate(p) for p in proposals]


# ---------------------------------------------------------------------------
# 3. DriftCircuitBreaker
# ---------------------------------------------------------------------------


class DriftCircuitBreaker:
    """Automatic retirement of active rules after trailing consecutive misses on comparable outcomes."""

    @staticmethod
    def check_and_retire(
        active_rules: list[dict[str, Any]],
        recent_outcomes: list[dict[str, Any]],
        cutoff_date: str,
        miss_threshold: int = 2,
    ) -> tuple[list[dict[str, Any]], list[DriftAlert]]:
        cutoff = parse_iso_date(cutoff_date)
        if cutoff is None:
            raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")
        if miss_threshold < 1:
            raise ValueError(f"miss_threshold must be >= 1, got {miss_threshold}")

        updated_rules: list[dict[str, Any]] = []
        alerts: list[DriftAlert] = []

        for raw_rule in active_rules:
            rule = _rule_to_dict(raw_rule)
            if rule.get("retired"):
                updated_rules.append(rule)
                continue

            rule_id = str(rule.get("rule_id") or "")
            learned_dt = parse_iso_date(rule.get("learned_at"))

            # Deduplicate identical (object_id, date) outcomes deterministically.
            deduped: dict[tuple[str, str], tuple[str, str, bool]] = {}
            for idx, outcome in enumerate(recent_outcomes):
                if not isinstance(outcome, dict):
                    continue
                if str(outcome.get("rule_id") or "") != rule_id:
                    continue
                matched = _parse_matched_bool(outcome.get("matched"))
                if matched is None:
                    continue
                out_dt = parse_iso_date(outcome.get("date") or outcome.get("business_date"))
                if out_dt is None or out_dt > cutoff:
                    continue
                if learned_dt is not None and out_dt <= learned_dt:
                    continue
                out_iso = out_dt.isoformat()
                obj_key = str(
                    outcome.get("object_id")
                    or outcome.get("canonical_id")
                    or outcome.get("outcome_id")
                    or f"row:{idx}"
                )
                dedup_key = (obj_key, out_iso)
                prev = deduped.get(dedup_key)
                if prev is None:
                    deduped[dedup_key] = (out_iso, obj_key, matched)
                elif prev[2] is False and matched is True:
                    # Prefer hit over duplicate miss on identical (object_id, date).
                    deduped[dedup_key] = (out_iso, obj_key, True)

            comparable = sorted(deduped.values(), key=lambda item: (item[0], item[1]))

            # Count TRAILING consecutive misses so later hits clear earlier misses.
            trailing_streak = 0
            trailing_dates: list[str] = []

            for out_iso, _obj_key, matched in comparable:
                if matched is False:
                    trailing_streak += 1
                    trailing_dates.append(out_iso)
                elif matched is True:
                    trailing_streak = 0
                    trailing_dates = []

            if trailing_streak >= miss_threshold:
                retired_at = trailing_dates[-1]
                rule["retired"] = True
                rule["retired_at"] = retired_at
                alerts.append(
                    DriftAlert(
                        rule_id=rule_id,
                        consecutive_misses=trailing_streak,
                        miss_dates=trailing_dates,
                        retired_at=retired_at,
                        reason=f"consecutive_misses ({trailing_streak} >= {miss_threshold})",
                    )
                )

            updated_rules.append(rule)

        return updated_rules, alerts


# ---------------------------------------------------------------------------
# 4. OuterLoopEvolver
# ---------------------------------------------------------------------------


ProposerFn = Callable[[dict[str, Any]], list[CandidateProposal]]


class OuterLoopEvolver:
    """Copy-on-write outer-loop controller combining DriftCircuitBreaker and ReplayGate."""

    def __init__(
        self,
        *,
        proposer_fn: ProposerFn | None = None,
        evaluator: EvaluatorFn | None = None,
        evidence_matcher: Callable[[CandidateProposal, dict[str, Any]], bool] | None = None,
        min_validation_gain: float = 0.05,
        min_support: int = 3,
        min_window_support: int = 1,
        min_precision: float = 0.70,
        miss_threshold: int = 2,
        max_proposals: int = 10,
    ) -> None:
        if max_proposals < 1:
            raise ValueError(f"max_proposals must be >= 1, got {max_proposals}")
        self.proposer_fn = proposer_fn
        self.evaluator = evaluator
        self.evidence_matcher = evidence_matcher
        self.min_validation_gain = float(min_validation_gain)
        self.min_support = int(min_support)
        self.min_window_support = int(min_window_support)
        self.min_precision = float(min_precision)
        self.miss_threshold = int(miss_threshold)
        self.max_proposals = int(max_proposals)

    @staticmethod
    def _build_safe_snapshots(
        snapshots_by_day: dict[str, list[Any]],
        cutoff_date: str,
        *,
        discovery_only: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        cutoff = parse_iso_date(cutoff_date)
        if cutoff is None:
            raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")
        records_by_day, _ = _normalize_snapshots_by_day(snapshots_by_day, cutoff)
        eligible_days = sorted(records_by_day.keys())
        if discovery_only:
            disc_days, _val_days, _conf_days = ReplayGate._split_days(eligible_days)
            target_days = disc_days
        else:
            target_days = eligible_days

        safe: dict[str, list[dict[str, Any]]] = {}
        for day_iso in target_days:
            recs = [
                _strip_privileged_fields({k: v for k, v in rec.items() if not k.startswith("_")})
                for rec in records_by_day.get(day_iso, [])
            ]
            recs.sort(key=lambda r: _canonical_record_sort_key(day_iso, r))
            safe[day_iso] = recs
        return safe

    @staticmethod
    def _proposals_from_deterministic_evolution(
        safe_snapshots: dict[str, list[dict[str, Any]]],
        *,
        role: str,
        cutoff_date: str,
    ) -> list[CandidateProposal]:
        evo_report = evolve_from_snapshots(safe_snapshots, role=role, cutoff_date=cutoff_date)
        proposals: list[CandidateProposal] = []
        for card in evo_report.promoted_cards:
            payload: dict[str, Any] = {
                "rule_id": card.rule_id,
                "scope": card.scope,
            }
            m = _NORM_RULE_RE.search(card.text)
            if m:
                payload["condition"] = m.group(1)
                payload["action"] = m.group(2)
            proposals.append(
                CandidateProposal(
                    proposal_id=card.rule_id,
                    kind="rule",
                    payload=payload,
                    evidence_ids=list(card.evidence_ids),
                    rationale=card.text,
                    proposer="deterministic_evolution",
                )
            )
        return proposals

    def run_cycle(
        self,
        current_artifact: Any,
        snapshots_by_day: dict[str, list[Any]],
        *,
        role: str,
        cutoff_date: str,
        recent_outcomes: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, EvolutionCycleReport]:
        """Run one pure, copy-on-write evolution cycle and return (next_artifact, report)."""
        cutoff = parse_iso_date(cutoff_date)
        if cutoff is None:
            raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")
        cutoff_iso = cutoff.isoformat()

        from_version = int(_artifact_get(current_artifact, "version", 1))
        rules_key = _artifact_rules_key(current_artifact)
        raw_rules = _artifact_get(current_artifact, rules_key, []) or []
        existing_rules = [_rule_to_dict(r) for r in raw_rules]

        # 1. Run drift circuit breaker on existing active rules.
        updated_rules, drift_alerts = DriftCircuitBreaker.check_and_retire(
            existing_rules,
            recent_outcomes or [],
            cutoff_iso,
            miss_threshold=self.miss_threshold,
        )

        # 2. Collect candidate proposals via pluggable proposer (discovery days ONLY)
        # or deterministic fallback.
        if self.proposer_fn is not None:
            proposer_snapshots = self._build_safe_snapshots(snapshots_by_day, cutoff_iso, discovery_only=True)
            visible_active_rules = []
            for r in updated_rules:
                if r.get("retired"):
                    continue
                learned_dt = parse_iso_date(r.get("learned_at"))
                if learned_dt is not None and learned_dt > cutoff:
                    continue
                visible_active_rules.append(copy.deepcopy(r))

            summary_packet: dict[str, Any] = {
                "role": role,
                "cutoff_date": cutoff_iso,
                "artifact_version": from_version,
                "active_rules": visible_active_rules,
                "drift_alerts": [asdict(a) for a in drift_alerts],
                "snapshot_days": sorted(proposer_snapshots.keys()),
                "snapshots_by_day": copy.deepcopy(proposer_snapshots),
                "record_count": sum(len(v) for v in proposer_snapshots.values()),
            }
            proposals = list(self.proposer_fn(summary_packet))[: self.max_proposals]
        else:
            safe_snapshots = self._build_safe_snapshots(snapshots_by_day, cutoff_iso, discovery_only=False)
            proposals = self._proposals_from_deterministic_evolution(
                safe_snapshots,
                role=role,
                cutoff_date=cutoff_iso,
            )[: self.max_proposals]

        # 3. Gate every candidate proposal deterministically (ZERO LLM calls).
        gate = ReplayGate(
            snapshots_by_day,
            role,
            cutoff_iso,
            evaluator=self.evaluator,
            evidence_matcher=self.evidence_matcher,
            min_validation_gain=self.min_validation_gain,
            min_support=self.min_support,
            min_window_support=self.min_window_support,
            min_precision=self.min_precision,
            retired_rules=updated_rules,
        )

        promoted: list[GateDecision] = []
        rejected: list[GateDecision] = []
        accepted_pairs: list[tuple[CandidateProposal, GateDecision]] = []

        rules_by_id: dict[str, int] = {
            str(r.get("rule_id") or ""): i for i, r in enumerate(updated_rules) if r.get("rule_id")
        }
        seen_batch_rule_ids: set[str] = set()
        seen_batch_sigs: set[tuple[str, str]] = set()

        for proposal in proposals:
            if proposal.kind == "rule":
                rid = str(proposal.payload.get("rule_id") or proposal.proposal_id).strip()
                sig = _rule_signature(proposal.payload)
                if rid in seen_batch_rule_ids or (sig is not None and sig in seen_batch_sigs):
                    rejected.append(ReplayGate._reject(proposal, f"duplicate_rule_in_batch ({rid})"))
                    continue
            elif proposal.kind == "retire":
                target_id = str(proposal.payload.get("rule_id") or proposal.proposal_id).strip()
                idx = rules_by_id.get(target_id)
                if idx is None or updated_rules[idx].get("retired"):
                    rejected.append(
                        ReplayGate._reject(proposal, f"nonexistent_or_already_retired_rule ({target_id})")
                    )
                    continue

            decision = gate.evaluate(proposal)
            if decision.accepted:
                if proposal.kind == "rule":
                    rid = str(proposal.payload.get("rule_id") or proposal.proposal_id).strip()
                    sig = _rule_signature(proposal.payload)
                    seen_batch_rule_ids.add(rid)
                    if sig is not None:
                        seen_batch_sigs.add(sig)
                promoted.append(decision)
                accepted_pairs.append((proposal, decision))
            else:
                rejected.append(decision)

        # 4. Apply promoted proposals to copy-on-write collections with strict allow-lists.
        raw_actions = _artifact_get(current_artifact, "actions", []) or []
        actions = [_item_to_dict(a) for a in raw_actions]
        raw_invariants = _artifact_get(current_artifact, "invariants", []) or []
        invariants = [_item_to_dict(inv) for inv in raw_invariants]
        applied_change = False

        for proposal, decision in accepted_pairs:
            payload = copy.deepcopy(proposal.payload)
            if proposal.kind == "rule":
                rule_id = str(payload.get("rule_id") or proposal.proposal_id).strip()
                scope = str(payload.get("scope") or f"role:{role}").strip()
                condition = payload["condition"]
                action = str(payload["action"]).strip()
                prior_idx = rules_by_id.get(rule_id)
                prior_ver = int(updated_rules[prior_idx].get("version", 1)) if prior_idx is not None else 0
                rule_entry: dict[str, Any] = {
                    "rule_id": rule_id,
                    "scope": scope,
                    "condition": condition,
                    "action": action,
                    "text": f"IF {_format_condition_summary(condition)} THEN {action}",
                    "version": prior_ver + 1,
                    "valid_from": decision.learned_at,
                    "learned_at": decision.learned_at,
                    "retired": False,
                    "support_count": (
                        decision.support_discovery
                        + decision.support_validation
                        + decision.support_confirmation
                    ),
                    "evidence_ids": list(proposal.evidence_ids),
                    "proposer": proposal.proposer,
                }
                if prior_idx is not None:
                    updated_rules[prior_idx] = rule_entry
                else:
                    rules_by_id[rule_id] = len(updated_rules)
                    updated_rules.append(rule_entry)
                applied_change = True
            elif proposal.kind == "retire":
                target_id = str(payload.get("rule_id") or proposal.proposal_id).strip()
                idx = rules_by_id.get(target_id)
                if idx is not None and not updated_rules[idx].get("retired"):
                    updated_rules[idx]["retired"] = True
                    updated_rules[idx]["retired_at"] = decision.learned_at
                    applied_change = True
            elif proposal.kind == "action_spec":
                spec = ActionSpec(
                    name=str(payload["name"]).strip(),
                    target_type=str(payload["target_type"]).strip(),
                    preconditions=[str(x).strip() for x in payload.get("preconditions", [])],
                    authorized_roles=[str(x).strip() for x in payload.get("authorized_roles", [])],
                    observed_side_effects=[str(x).strip() for x in payload.get("observed_side_effects", [])],
                    evidence_ids=list(proposal.evidence_ids),
                    learned_at=decision.learned_at,
                    retired=False,
                    required_tables=[str(x).strip() for x in payload.get("required_tables", [])],
                )
                actions.append(spec.to_dict())
                applied_change = True
            elif proposal.kind == "invariant":
                inv = Invariant(
                    invariant_id=str(payload["invariant_id"]).strip(),
                    scope=str(payload["scope"]).strip(),
                    description=str(payload["description"]).strip(),
                    predicate_kind=str(payload["predicate_kind"]).strip(),
                    params=copy.deepcopy(dict(payload.get("params", {}))),
                    evidence_ids=list(proposal.evidence_ids),
                    learned_at=decision.learned_at,
                    retired=False,
                )
                invariants.append(inv.to_dict())
                applied_change = True

        # 5. Build immutable next version ONLY if at least one effective change occurred.
        changed = applied_change or bool(drift_alerts)
        if changed:
            to_version = from_version + 1
            updates: dict[str, Any] = {
                "version": to_version,
                "parent_version": from_version,
                "role": role,
                "cutoff_date": cutoff_iso,
                rules_key: updated_rules,
            }
            if actions or _artifact_get(current_artifact, "actions", None) is not None:
                updates["actions"] = actions
            if invariants or _artifact_get(current_artifact, "invariants", None) is not None:
                updates["invariants"] = invariants
            next_artifact = _clone_artifact_with_updates(current_artifact, updates)
        else:
            to_version = from_version
            next_artifact = copy.deepcopy(current_artifact)

        active_rule_count = sum(1 for r in updated_rules if not r.get("retired", False))
        report = EvolutionCycleReport(
            cutoff_date=cutoff_iso,
            role=role,
            from_version=from_version,
            to_version=to_version,
            promoted=promoted,
            rejected=rejected,
            drift_alerts=drift_alerts,
            active_rule_count=active_rule_count,
        )
        return next_artifact, report

    # Alias for ergonomic usage
    evolve = run_cycle
