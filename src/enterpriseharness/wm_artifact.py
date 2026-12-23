"""Immutable, versioned Enterprise World Model Artifact (Phase 1).

Domain-agnostic persistence, unified entity link resolution, generic typed
text-event extraction, and fail-closed invariant evaluation built directly on
top of :class:`enterpriseharness.world_model.MinimalWorldModel`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from enterpriseharness.world_model import (
    _STATUS_NOISE,
    _TEXT_FIELD_HINTS,
    MinimalWorldModel,
    parse_iso_date,
)

_ARTIFACT_FILE_RE = re.compile(r"^wm_v(\d+)\.json$")
_PURE_NUMERIC_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")

_ACTOR_FIELD_CANDIDATES = (
    "actor",
    "author",
    "sender",
    "from",
    "from_address",
    "FromAddress",
    "email_from",
    "owner",
    "OwnerId",
    "created_by",
    "CreatedById",
    "user",
    "assignee",
)

_EXTRA_TEXT_HINTS = _TEXT_FIELD_HINTS + ("note", "notes", "content", "reason", "detail")

# Generic enterprise event cues ordered from most specific to most general.
_EVENT_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "override",
        re.compile(
            r"\b(?:overrid(?:e|es|den|ing)|exception\s+granted|bypass(?:ed|ing)?|waiv(?:e|ed|er))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "policy_update",
        re.compile(
            r"\b(?:policy\s+(?:update|updated|change|changed|revision|revised|amended|effective)"
            r"|updated\s+policy|new\s+policy|guideline\s+update"
            r"|threshold\s+(?:changed|updated|revised))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "escalation",
        re.compile(
            r"\b(?:escalat(?:e|ed|ing|ion)|urgent\s+review|flagged\s+for\s+review"
            r"|raised\s+to\s+management)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hold",
        re.compile(
            r"\b(?:on\s+hold|place(?:d)?\s+on\s+hold|hold\s+placed"
            r"|credit\s+hold|shipping\s+hold|suspended|frozen)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "rejection",
        re.compile(
            r"\b(?:reject(?:ed|ing|ion)?|declin(?:ed|ing)|denied|refus(?:ed|ing)"
            r"|(?:not|never|not\s+yet|cannot\s+be|can't\s+be|could\s+not\s+be|couldn't\s+be|unable\s+to\s+be)\s+approved"
            r"|without\s+approval|no\s+approval|lacks?\s+approval)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "approval",
        re.compile(
            r"\b(?:approv(?:ed|al|ing)|signed\s+off|authorized|cleared\s+to\s+proceed)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "decision",
        re.compile(
            r"\b(?:decid(?:ed|ing)|decision|concluded|resolved\s+to|determined\s+that|final\s+ruling)\b",
            re.IGNORECASE,
        ),
    ),
)

_APPROVAL_NEGATION_RE = re.compile(
    r"\b(?:not|never|no|without|cannot|can't|couldn't|could\s+not|won't|will\s+not"
    r"|did\s+not|didn't|does\s+not|doesn't|has\s+not|hasn't|have\s+not|haven't"
    r"|was\s+not|wasn't|were\s+not|weren't|is\s+not|isn't|are\s+not|aren't"
    r"|unable\s+to|failed\s+to|lack(?:s|ing)?|pending|awaiting)\b(?:\s+\w+){0,3}\s*$",
    re.IGNORECASE,
)

_SKIP_LINK_COLS = frozenset({"source", "entity", "status", "Status", "docstatus", "is_cancelled"})

_GENERIC_TEXT_COLS = frozenset(
    {
        "city",
        "country",
        "town",
        "state",
        "region",
        "province",
        "status",
        "stage",
        "type",
        "category",
        "priority",
        "currency",
        "language",
        "industry",
        "channel",
        "origin",
        "department",
        "role",
        "unit",
        "uom",
        "gender",
    }
)

_SF_CHECKSUM_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"


@dataclass(frozen=True)
class EntityLink:
    source_table: str
    source_col: str
    source_id: str
    target_table: str
    target_col: str
    target_id: str
    score: float
    match_kind: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntityLink:
        score = float(data["score"])
        status = str(data.get("status") or ("active" if score >= 0.9 else "candidate"))
        return cls(
            source_table=str(data["source_table"]),
            source_col=str(data["source_col"]),
            source_id=str(data["source_id"]),
            target_table=str(data["target_table"]),
            target_col=str(data["target_col"]),
            target_id=str(data["target_id"]),
            score=score,
            match_kind=str(data["match_kind"]),
            status=status,
        )


@dataclass(frozen=True)
class TypedTextEvent:
    event_id: str
    source_id: str
    date: str
    event_type: str
    actor: str
    target_entities: list[str] = field(default_factory=list)
    summary: str = ""
    raw_excerpt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TypedTextEvent:
        return cls(
            event_id=str(data["event_id"]),
            source_id=str(data["source_id"]),
            date=str(data["date"]),
            event_type=str(data["event_type"]),
            actor=str(data.get("actor", "")),
            target_entities=[str(x) for x in data.get("target_entities", [])],
            summary=str(data.get("summary", "")),
            raw_excerpt=str(data.get("raw_excerpt", "")),
        )


@dataclass(frozen=True)
class ActionSpec:
    name: str
    target_type: str
    preconditions: list[str] = field(default_factory=list)
    authorized_roles: list[str] = field(default_factory=list)
    observed_side_effects: list[str] = field(default_factory=list)
    evidence_ids: list[str] = field(default_factory=list)
    learned_at: str = ""
    retired: bool = False
    required_tables: list[str] = field(default_factory=list)
    valid_from: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActionSpec:
        return cls(
            name=str(data["name"]),
            target_type=str(data["target_type"]),
            preconditions=[str(x) for x in data.get("preconditions", [])],
            authorized_roles=[str(x) for x in data.get("authorized_roles", [])],
            observed_side_effects=[str(x) for x in data.get("observed_side_effects", [])],
            evidence_ids=[str(x) for x in data.get("evidence_ids", [])],
            learned_at=str(data.get("learned_at", "")),
            retired=bool(data.get("retired", False)),
            valid_from=str(data.get("valid_from") or ""),
            required_tables=[str(x) for x in data.get("required_tables", [])],
        )


@dataclass(frozen=True)
class Invariant:
    invariant_id: str
    scope: str
    description: str
    predicate_kind: str
    params: dict[str, Any] = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)
    learned_at: str = ""
    retired: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Invariant:
        return cls(
            invariant_id=str(data["invariant_id"]),
            scope=str(data["scope"]),
            description=str(data["description"]),
            predicate_kind=str(data["predicate_kind"]),
            params=dict(data.get("params", {})),
            evidence_ids=[str(x) for x in data.get("evidence_ids", [])],
            learned_at=str(data.get("learned_at", "")),
            retired=bool(data.get("retired", False)),
        )


@dataclass(frozen=True)
class WorldModelArtifact:
    version: int
    parent_version: int | None
    cutoff_date: str
    role: str
    source_hash: str
    created_at: str
    hidden_tables: list[str] = field(default_factory=list)
    entity_links: list[EntityLink] = field(default_factory=list)
    typed_events: list[TypedTextEvent] = field(default_factory=list)
    actions: list[ActionSpec] = field(default_factory=list)
    invariants: list[Invariant] = field(default_factory=list)
    rules: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "parent_version": self.parent_version,
            "cutoff_date": self.cutoff_date,
            "role": self.role,
            "source_hash": self.source_hash,
            "created_at": self.created_at,
            "hidden_tables": list(self.hidden_tables),
            "entity_links": [link.to_dict() for link in self.entity_links],
            "typed_events": [ev.to_dict() for ev in self.typed_events],
            "actions": [act.to_dict() for act in self.actions],
            "invariants": [inv.to_dict() for inv in self.invariants],
            "rules": [dict(r) for r in self.rules],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldModelArtifact:
        return cls(
            version=int(data["version"]),
            parent_version=int(data["parent_version"]) if data.get("parent_version") is not None else None,
            cutoff_date=str(data.get("cutoff_date", "")),
            role=str(data.get("role", "ALL")),
            source_hash=str(data.get("source_hash", "")),
            created_at=str(data.get("created_at", "")),
            hidden_tables=[str(t) for t in data.get("hidden_tables", [])],
            entity_links=[EntityLink.from_dict(x) for x in data.get("entity_links", [])],
            typed_events=[TypedTextEvent.from_dict(x) for x in data.get("typed_events", [])],
            actions=[ActionSpec.from_dict(x) for x in data.get("actions", [])],
            invariants=[Invariant.from_dict(x) for x in data.get("invariants", [])],
            rules=[dict(r) for r in data.get("rules", [])],
            metadata=dict(data.get("metadata", {})),
        )

    def save(self, directory: Path) -> Path:
        """Persist this artifact immutably as ``wm_v{version}.json`` using atomic rename.

        Refuses to overwrite an existing version file if its content differs.
        """
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"wm_v{self.version}.json"
        serialized = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

        if target.exists():
            existing = target.read_text(encoding="utf-8")
            if existing == serialized:
                return target
            raise FileExistsError(
                f"Refusing to overwrite immutable artifact version {self.version} at {target}"
            )

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=out_dir,
                prefix=f".wm_v{self.version}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
                tmp_path = Path(fh.name)
            os.replace(tmp_path, target)
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
        return target

    @classmethod
    def load(cls, path: Path) -> WorldModelArtifact:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def load_latest(cls, directory: Path) -> WorldModelArtifact | None:
        out_dir = Path(directory)
        if not out_dir.exists():
            return None
        best_version = -1
        best_path: Path | None = None
        for candidate in out_dir.iterdir():
            if not candidate.is_file():
                continue
            m = _ARTIFACT_FILE_RE.match(candidate.name)
            if not m:
                continue
            ver = int(m.group(1))
            if ver > best_version:
                best_version = ver
                best_path = candidate
        if best_path is None:
            return None
        return cls.load(best_path)

    @classmethod
    def rollback(cls, directory: Path, target_version: int) -> WorldModelArtifact:
        """Roll back to ``target_version`` by appending a new immutable version."""
        out_dir = Path(directory)
        target_path = out_dir / f"wm_v{target_version}.json"
        if not target_path.exists():
            raise FileNotFoundError(f"Artifact version {target_version} not found in {out_dir}")
        target = cls.load(target_path)
        latest = cls.load_latest(out_dir)
        next_version = (latest.version + 1) if latest is not None else (target_version + 1)
        meta = dict(target.metadata)
        meta["rollback_target_version"] = target_version
        if latest is not None:
            meta["rollback_from_version"] = latest.version
        restored = cls(
            version=next_version,
            parent_version=target_version,
            cutoff_date=target.cutoff_date,
            role=target.role,
            source_hash=target.source_hash,
            created_at=datetime.now(UTC).isoformat(),
            hidden_tables=list(target.hidden_tables),
            entity_links=list(target.entity_links),
            typed_events=list(target.typed_events),
            actions=list(target.actions),
            invariants=list(target.invariants),
            rules=[dict(r) for r in target.rules],
            metadata=meta,
        )
        restored.save(out_dir)
        return restored

    def diff(self, other: WorldModelArtifact) -> dict[str, Any]:
        """Return a structured diff from ``self`` to ``other``."""
        self_hidden = set(self.hidden_tables)
        other_hidden = set(other.hidden_tables)

        self_links = {
            (
                x.source_table,
                x.source_col,
                x.source_id,
                x.target_table,
                x.target_col,
                x.target_id,
                x.match_kind,
                x.status,
            ): x.to_dict()
            for x in self.entity_links
        }
        other_links = {
            (
                x.source_table,
                x.source_col,
                x.source_id,
                x.target_table,
                x.target_col,
                x.target_id,
                x.match_kind,
                x.status,
            ): x.to_dict()
            for x in other.entity_links
        }

        self_events = {e.event_id: e.to_dict() for e in self.typed_events}
        other_events = {e.event_id: e.to_dict() for e in other.typed_events}

        self_actions = {a.name: a.to_dict() for a in self.actions}
        other_actions = {a.name: a.to_dict() for a in other.actions}

        self_invs = {i.invariant_id: i.to_dict() for i in self.invariants}
        other_invs = {i.invariant_id: i.to_dict() for i in other.invariants}

        self_rules = {str(r.get("rule_id", "")): dict(r) for r in self.rules}
        other_rules = {str(r.get("rule_id", "")): dict(r) for r in other.rules}

        def _map_diff(left: dict[Any, Any], right: dict[Any, Any]) -> dict[str, list[Any]]:
            added = [right[k] for k in sorted(right.keys() - left.keys())]
            removed = [left[k] for k in sorted(left.keys() - right.keys())]
            changed = [
                {"before": left[k], "after": right[k]}
                for k in sorted(left.keys() & right.keys())
                if left[k] != right[k]
            ]
            return {"added": added, "removed": removed, "changed": changed}

        hidden_diff = {
            "added": sorted(other_hidden - self_hidden),
            "removed": sorted(self_hidden - other_hidden),
        }
        links_diff = _map_diff(self_links, other_links)
        events_diff = _map_diff(self_events, other_events)
        actions_diff = _map_diff(self_actions, other_actions)
        invs_diff = _map_diff(self_invs, other_invs)
        rules_diff = _map_diff(self_rules, other_rules)

        has_changes = bool(
            self.cutoff_date != other.cutoff_date
            or self.role != other.role
            or hidden_diff["added"]
            or hidden_diff["removed"]
            or any(
                d["added"] or d["removed"] or d["changed"]
                for d in (links_diff, events_diff, actions_diff, invs_diff, rules_diff)
            )
        )
        return {
            "from_version": self.version,
            "to_version": other.version,
            "cutoff_date_changed": self.cutoff_date != other.cutoff_date,
            "role_changed": self.role != other.role,
            "hidden_tables": hidden_diff,
            "entity_links": links_diff,
            "typed_events": events_diff,
            "actions": actions_diff,
            "invariants": invs_diff,
            "rules": rules_diff,
            "has_changes": has_changes,
        }


# ----------------------------------------------------------------------
# Unified Entity Link Resolution
# ----------------------------------------------------------------------


def _normalize_alnum(value: str) -> str:
    return _NON_ALNUM_RE.sub("-", value.lower()).strip("-")


def _is_pure_numeric(value: str) -> bool:
    return bool(_PURE_NUMERIC_RE.fullmatch(value))


def _is_prefix15_candidate(value: str) -> bool:
    if len(value) not in (15, 18) or not value.isalnum():
        return False
    has_digit = any(ch.isdigit() for ch in value)
    has_alpha = any(ch.isalpha() for ch in value)
    return has_digit and has_alpha


def _salesforce_id18_checksum(prefix15: str) -> str:
    suffix_chars: list[str] = []
    for chunk_idx in range(3):
        chunk = prefix15[chunk_idx * 5 : (chunk_idx + 1) * 5]
        flags = 0
        for bit_idx, ch in enumerate(chunk):
            if "A" <= ch <= "Z":
                flags |= 1 << bit_idx
        suffix_chars.append(_SF_CHECKSUM_ALPHABET[flags])
    return "".join(suffix_chars)


def _is_valid_salesforce_id18(value: str) -> bool:
    if len(value) != 18 or not value.isalnum():
        return False
    return value[15:18] == _salesforce_id18_checksum(value[:15])


def _is_strict_id_value(value: str) -> bool:
    if _is_pure_numeric(value) or parse_iso_date(value) is not None:
        return False
    return any(ch.isdigit() for ch in value)


def _is_identifier_column(col: str, vals: list[str], non_empty_count: int) -> bool:
    if not vals:
        return False
    id_val_ratio = sum(1 for v in vals if _is_strict_id_value(v)) / len(vals)
    base = col.lower()
    if base.endswith("__c"):
        base = base[:-3]
    if base in _GENERIC_TEXT_COLS:
        return id_val_ratio >= 0.5
    if id_val_ratio >= 0.5:
        return True
    if base in ("id", "code", "key", "ref", "num", "number", "no", "sku") or base.endswith(
        ("_id", "id", "_code", "code", "_key", "key", "_ref", "ref", "_num", "num", "_number", "number")
    ):
        return True
    if base == "name" or base.endswith(("_name", "name")):
        uniqueness = len(vals) / max(1, non_empty_count)
        return uniqueness >= 0.5
    return False


def _is_fuzzy_name_candidate(value: str) -> bool:
    if len(value) < 5 or len(value) > 80:
        return False
    if _is_pure_numeric(value) or parse_iso_date(value) is not None:
        return False
    if value.lower() in _STATUS_NOISE:
        return False
    # Exclude structured IDs/codes containing digits or separators like underscores/slashes.
    if any(ch.isdigit() for ch in value):
        return False
    if any(ch in "_/@:" for ch in value):
        return False
    alpha_count = sum(1 for ch in value if ch.isalpha())
    return alpha_count >= 4


def _fuzzy_name_score(a: str, b: str, threshold: float) -> float | None:
    a_low = _WHITESPACE_RE.sub(" ", a.lower()).strip()
    b_low = _WHITESPACE_RE.sub(" ", b.lower()).strip()
    if not a_low or not b_low or a_low == b_low:
        return None
    ratio = SequenceMatcher(None, a_low, b_low).ratio()
    if ratio >= threshold:
        return min(0.89, round(ratio, 4))
    # Generic token-prefix check for abbreviated vs expanded multi-word names
    # (e.g., "acme corp" vs "acme corporation"), always kept as < 0.9 candidate.
    ta = re.findall(r"[a-z]+", a_low)
    tb = re.findall(r"[a-z]+", b_low)
    if len(ta) == len(tb) and len(ta) >= 2 and ratio >= 0.65:
        has_exact = False
        all_prefix = True
        for x, y in zip(ta, tb, strict=True):
            if x == y:
                has_exact = True
            elif min(len(x), len(y)) >= 3 and (x.startswith(y) or y.startswith(x)):
                continue
            else:
                all_prefix = False
                break
        if has_exact and all_prefix:
            score = min(0.89, round(max(threshold, 0.85 + 0.04 * ratio), 4))
            return score
    return None


def _canonical_pair(
    left: tuple[str, str, str],
    right: tuple[str, str, str],
) -> tuple[tuple[str, str, str], tuple[str, str, str]]:
    return (left, right) if left <= right else (right, left)


def resolve_entity_links(
    wm: MinimalWorldModel,
    fuzzy_threshold: float = 0.85,
    max_fuzzy_per_table: int = 200,
    *,
    max_links_per_col_pair: int = 500,
) -> list[EntityLink]:
    """Unified entity link resolver across all visible tables in ``wm``.

    - Exact match on identifier-like columns: score 1.0 (``"active"``)
    - Checksum-verified Salesforce 15-vs-18-char ID prefix match: score 0.95 (``"active"``)
    - Separator-preserving normalized lowercase match: score 0.88 (``"candidate"``)
    - Fuzzy ``SequenceMatcher`` match on non-numeric names (len >= 5): score < 0.9 (``"candidate"``)
    """
    col_vals: dict[tuple[str, str], set[str]] = defaultdict(set)
    col_non_empty_counts: dict[tuple[str, str], int] = defaultdict(int)
    fuzzy_by_table: dict[str, set[tuple[str, str]]] = defaultdict(set)

    for tname in sorted(wm.tables.keys()):
        rows = wm.tables[tname]
        for row in rows:
            for col, raw in row.items():
                if col.startswith("_") or col in _SKIP_LINK_COLS:
                    continue
                if not isinstance(raw, str):
                    continue
                s = raw.strip()
                if len(s) < 3 or len(s) > 80:
                    continue
                if _is_pure_numeric(s) or parse_iso_date(s) is not None:
                    continue
                if s.lower() in _STATUS_NOISE:
                    continue
                if len(s.split()) <= 6:
                    col_vals[(tname, col)].add(s)
                    col_non_empty_counts[(tname, col)] += 1
                if _is_fuzzy_name_candidate(s):
                    fuzzy_by_table[tname].add((col, s))

    # Filter ultra-dense columns to keep resolution O(N).
    eligible_cols: dict[tuple[str, str], list[str]] = {
        tc: sorted(vals) for tc, vals in sorted(col_vals.items()) if vals and len(vals) <= 25000
    }

    exact_index: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    norm_index: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    prefix15_index: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    for (tname, col), vals in eligible_cols.items():
        is_id_col = _is_identifier_column(col, vals, col_non_empty_counts[(tname, col)])
        for val in vals:
            if is_id_col:
                exact_index[val].append((tname, col, val))
            if _is_prefix15_candidate(val):
                prefix15_index[val[:15]].append((tname, col, val))
            else:
                norm = _normalize_alnum(val)
                if len(norm) >= 4 and not norm.replace("-", "").isdigit():
                    norm_index[norm].append((tname, col, val))

    links_by_key: dict[tuple[str, str, str, str, str, str], EntityLink] = {}
    pair_counts: dict[tuple[str, str, str, str], int] = defaultdict(int)

    def _record_link(
        left: tuple[str, str, str],
        right: tuple[str, str, str],
        score: float,
        match_kind: str,
    ) -> None:
        if left[0] == right[0]:
            return
        a, b = _canonical_pair(left, right)
        key = (a[0], a[1], a[2], b[0], b[1], b[2])
        if key in links_by_key:
            return
        cp_key = (a[0], a[1], b[0], b[1])
        if pair_counts[cp_key] >= max_links_per_col_pair:
            return
        pair_counts[cp_key] += 1
        status = "active" if score >= 0.9 else "candidate"
        links_by_key[key] = EntityLink(
            source_table=a[0],
            source_col=a[1],
            source_id=a[2],
            target_table=b[0],
            target_col=b[1],
            target_id=b[2],
            score=score,
            match_kind=match_kind,
            status=status,
        )

    # 1. Exact matches (1.0 -> active)
    for val in sorted(exact_index.keys()):
        occs = exact_index[val]
        if len(occs) < 2 or len(occs) > 20:
            continue
        for i in range(len(occs)):
            for j in range(i + 1, len(occs)):
                _record_link(occs[i], occs[j], 1.0, "exact")

    # 2. Checksum-verified 15-vs-18-char Salesforce ID prefix matches (0.95 -> active)
    for p15 in sorted(prefix15_index.keys()):
        occs = prefix15_index[p15]
        if len(occs) < 2 or len(occs) > 20:
            continue
        for i in range(len(occs)):
            for j in range(i + 1, len(occs)):
                v1 = occs[i][2]
                v2 = occs[j][2]
                if len(v1) == len(v2):
                    continue
                id18 = v1 if len(v1) == 18 else v2
                if not _is_valid_salesforce_id18(id18):
                    continue
                _record_link(occs[i], occs[j], 0.95, "prefix_15")

    # 3. Separator-preserving normalized lowercase matches (0.88 -> candidate)
    for norm in sorted(norm_index.keys()):
        occs = norm_index[norm]
        if len(occs) < 2 or len(occs) > 20:
            continue
        for i in range(len(occs)):
            for j in range(i + 1, len(occs)):
                if occs[i][2] == occs[j][2]:
                    continue
                _record_link(occs[i], occs[j], 0.88, "normalized")

    # 4. Bounded fuzzy matches on non-numeric name/label strings (< 0.9 -> candidate)
    # Block by lowercased 3-char prefix to keep cross-table comparison fast.
    fuzzy_blocks: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for tname in sorted(fuzzy_by_table.keys()):
        capped = sorted(fuzzy_by_table[tname])[:max_fuzzy_per_table]
        for col, val in capped:
            block_key = _normalize_alnum(val)[:3]
            if len(block_key) >= 3:
                fuzzy_blocks[block_key].append((tname, col, val))

    for block_key in sorted(fuzzy_blocks.keys()):
        items = fuzzy_blocks[block_key]
        if len(items) < 2 or len(items) > 400:
            continue
        for i in range(len(items)):
            t1, c1, v1 = items[i]
            n1 = _normalize_alnum(v1)
            for j in range(i + 1, len(items)):
                t2, c2, v2 = items[j]
                if t1 == t2:
                    continue
                if v1 == v2 or n1 == _normalize_alnum(v2):
                    continue
                score = _fuzzy_name_score(v1, v2, fuzzy_threshold)
                if score is not None:
                    _record_link((t1, c1, v1), (t2, c2, v2), score, "fuzzy")

    result = list(links_by_key.values())
    result.sort(
        key=lambda x: (
            -x.score,
            x.match_kind,
            x.source_table,
            x.source_col,
            x.source_id,
            x.target_table,
            x.target_col,
            x.target_id,
        )
    )
    return result


# ----------------------------------------------------------------------
# Generic Typed Text-Event Extractor
# ----------------------------------------------------------------------


def _is_text_column(col_name: str, value: str) -> bool:
    if len(value) >= 24:
        return True
    cl = col_name.lower()
    return any(hint in cl for hint in _EXTRA_TEXT_HINTS) and len(value) >= 6


def _extract_actor(row: dict[str, Any]) -> str:
    for key in _ACTOR_FIELD_CANDIDATES:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _make_excerpt(text: str, match_start: int, match_end: int, max_len: int = 220) -> str:
    clean = _WHITESPACE_RE.sub(" ", text).strip()
    if len(clean) <= max_len:
        return clean
    half = max_len // 2
    start = max(0, match_start - half)
    end = min(len(clean), max(match_end + half, start + max_len))
    return clean[start:end].strip()


def extract_typed_text_events(wm: MinimalWorldModel) -> list[TypedTextEvent]:
    """Extract generic typed enterprise events from visible non-child text records <= cutoff."""
    events_by_id: dict[str, TypedTextEvent] = {}

    for tname in sorted(wm.tables.keys()):
        if tname in wm.child_tables:
            continue
        for row in wm.tables[tname]:
            date_str = str(row.get("_date") or "").strip()
            rec_d = parse_iso_date(date_str)
            if wm.cutoff is not None:
                if rec_d is None or rec_d > wm.cutoff:
                    continue
            norm_date = rec_d.isoformat() if rec_d is not None else date_str

            source_id = str(row.get("_canonical_id") or row.get("_primary_id") or "").strip()
            if not source_id or not wm.verify_citations([source_id])["ok"]:
                continue

            text_parts: list[str] = []
            for col in sorted(row.keys()):
                if col.startswith("_"):
                    continue
                val = row[col]
                if isinstance(val, str):
                    s = val.strip()
                    if s and _is_text_column(col, s):
                        text_parts.append(s)
            if not text_parts:
                continue

            combined = " | ".join(text_parts)
            matched_type: str | None = None
            matched_span: tuple[int, int] = (0, 0)
            for ev_type, pat in _EVENT_TYPE_PATTERNS:
                if ev_type == "approval":
                    for m in pat.finditer(combined):
                        prefix = combined[max(0, m.start() - 40) : m.start()]
                        if _APPROVAL_NEGATION_RE.search(prefix):
                            continue
                        matched_type = ev_type
                        matched_span = (m.start(), m.end())
                        break
                else:
                    m = pat.search(combined)
                    if m is not None:
                        matched_type = ev_type
                        matched_span = (m.start(), m.end())
                if matched_type is not None:
                    break
            if matched_type is None:
                continue

            actor = _extract_actor(row)
            targets = sorted(set(wm.find_mentioned_entities(combined, max_entities=12)))
            summary = _WHITESPACE_RE.sub(" ", text_parts[0]).strip()[:160]
            excerpt = _make_excerpt(combined, matched_span[0], matched_span[1])
            digest = hashlib.sha256(f"{source_id}|{norm_date}|{matched_type}".encode()).hexdigest()[:12]
            event_id = f"evt:{digest}"

            events_by_id[event_id] = TypedTextEvent(
                event_id=event_id,
                source_id=source_id,
                date=norm_date,
                event_type=matched_type,
                actor=actor,
                target_entities=targets,
                summary=summary,
                raw_excerpt=excerpt,
            )

    events = list(events_by_id.values())
    events.sort(key=lambda e: (e.date, e.event_type, e.source_id, e.event_id))
    return events


# ----------------------------------------------------------------------
# Deterministic Fail-Closed Invariant Evaluator
# ----------------------------------------------------------------------


def _is_unknown_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip().upper() in ("", "UNKNOWN"):
        return True
    return False


def _to_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip()
        if not s or s.upper() == "UNKNOWN":
            return None
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _normalize_table_name(name: str) -> str:
    s = str(name).strip().replace("\\", "/")
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    if s.lower().endswith(".jsonl"):
        s = s[:-6]
    if "." in s:
        s = s.rsplit(".", 1)[-1]
    return s.lower()


def evaluate_invariant(inv: Invariant, context: dict[str, Any]) -> dict[str, Any]:
    """Deterministically evaluate ``inv`` against ``context`` (fail-closed on UNKNOWN/missing)."""
    raw_hidden = context.get("hidden_tables") or ()
    hidden_raw = {str(t) for t in raw_hidden}
    hidden_norm = {_normalize_table_name(str(t)) for t in raw_hidden}
    source_table = inv.params.get("source_table")
    if source_table and (
        str(source_table) in hidden_raw or _normalize_table_name(str(source_table)) in hidden_norm
    ):
        return {
            "ok": None,
            "status": "unknown",
            "invariant_id": inv.invariant_id,
            "reason": f"Required source table '{source_table}' is hidden/unavailable",
        }

    kind = inv.predicate_kind
    params = inv.params

    if kind == "requires_non_unknown":
        fields_to_check: list[str] = []
        if "fields" in params and isinstance(params["fields"], list):
            fields_to_check = [str(f) for f in params["fields"]]
        elif "field" in params:
            fields_to_check = [str(params["field"])]
        if not fields_to_check:
            return {
                "ok": None,
                "status": "unknown",
                "invariant_id": inv.invariant_id,
                "reason": "No target field configured for requires_non_unknown",
            }
        missing = [f for f in fields_to_check if f not in context or _is_unknown_value(context.get(f))]
        if missing:
            return {
                "ok": None,
                "status": "unknown",
                "invariant_id": inv.invariant_id,
                "reason": f"Missing or UNKNOWN required field(s): {', '.join(missing)}",
            }
        return {
            "ok": True,
            "status": "pass",
            "invariant_id": inv.invariant_id,
            "reason": "All required fields are present and non-UNKNOWN",
        }

    field_name = str(params.get("field") or "")
    if not field_name or field_name not in context or _is_unknown_value(context.get(field_name)):
        return {
            "ok": None,
            "status": "unknown",
            "invariant_id": inv.invariant_id,
            "reason": f"Field '{field_name}' is missing or UNKNOWN",
        }
    val = context[field_name]

    if kind == "field_equals":
        if "expected" not in params:
            return {
                "ok": None,
                "status": "unknown",
                "invariant_id": inv.invariant_id,
                "reason": "Missing 'expected' parameter for field_equals",
            }
        expected = params["expected"]
        passed = val == expected
        return {
            "ok": passed,
            "status": "pass" if passed else "fail",
            "invariant_id": inv.invariant_id,
            "reason": f"{field_name} == {expected!r}" if passed else f"{field_name}={val!r} != {expected!r}",
        }

    if kind == "field_in":
        allowed = params.get("allowed")
        if not isinstance(allowed, (list, tuple, set)):
            return {
                "ok": None,
                "status": "unknown",
                "invariant_id": inv.invariant_id,
                "reason": "Missing or invalid 'allowed' list for field_in",
            }
        passed = val in allowed
        return {
            "ok": passed,
            "status": "pass" if passed else "fail",
            "invariant_id": inv.invariant_id,
            "reason": (
                f"{field_name}={val!r} in allowed set"
                if passed
                else f"{field_name}={val!r} not in {list(allowed)!r}"
            ),
        }

    if kind == "numeric_min":
        bound = _to_number(params.get("min", params.get("min_value")))
        num = _to_number(val)
        if bound is None or num is None:
            return {
                "ok": None,
                "status": "unknown",
                "invariant_id": inv.invariant_id,
                "reason": f"Non-numeric value or bound for numeric_min on '{field_name}'",
            }
        passed = num >= bound
        return {
            "ok": passed,
            "status": "pass" if passed else "fail",
            "invariant_id": inv.invariant_id,
            "reason": f"{field_name}={num} >= {bound}" if passed else f"{field_name}={num} < {bound}",
        }

    if kind == "numeric_max":
        bound = _to_number(params.get("max", params.get("max_value")))
        num = _to_number(val)
        if bound is None or num is None:
            return {
                "ok": None,
                "status": "unknown",
                "invariant_id": inv.invariant_id,
                "reason": f"Non-numeric value or bound for numeric_max on '{field_name}'",
            }
        passed = num <= bound
        return {
            "ok": passed,
            "status": "pass" if passed else "fail",
            "invariant_id": inv.invariant_id,
            "reason": f"{field_name}={num} <= {bound}" if passed else f"{field_name}={num} > {bound}",
        }

    if kind == "date_not_expired":
        as_of_raw = params.get("as_of", context.get("as_of", context.get("cutoff_date")))
        as_of_d = parse_iso_date(as_of_raw)
        field_d = parse_iso_date(val)
        if as_of_d is None or field_d is None:
            return {
                "ok": None,
                "status": "unknown",
                "invariant_id": inv.invariant_id,
                "reason": f"Missing or unparseable date for date_not_expired on '{field_name}'",
            }
        passed = field_d >= as_of_d
        return {
            "ok": passed,
            "status": "pass" if passed else "fail",
            "invariant_id": inv.invariant_id,
            "reason": (
                f"{field_name}={field_d.isoformat()} >= {as_of_d.isoformat()}"
                if passed
                else f"{field_name}={field_d.isoformat()} < {as_of_d.isoformat()} (expired)"
            ),
        }

    return {
        "ok": None,
        "status": "unknown",
        "invariant_id": inv.invariant_id,
        "reason": f"Unsupported predicate_kind '{kind}'",
    }


# ----------------------------------------------------------------------
# Artifact Builder
# ----------------------------------------------------------------------


def _compute_source_hash(wm: MinimalWorldModel) -> str:
    """Compute a deterministic, shuffle-invariant SHA-256 hash of observable records <= cutoff."""
    h = hashlib.sha256()
    h.update((wm.cutoff_date or "").encode("utf-8"))
    for hidden_tbl in sorted(wm.hidden_or_empty_tables):
        h.update(b"\x00H:")
        h.update(hidden_tbl.encode("utf-8"))
    for tname in sorted(wm.tables.keys()):
        h.update(b"\x00T:")
        h.update(tname.encode("utf-8"))
        row_digests: list[str] = []
        keep_internal = {"_date", "_parent_id"} if tname in wm.child_tables else {"_date"}
        for row in wm.tables[tname]:
            # Exclude internal synthetic index-dependent keys so row shuffling is invariant.
            clean_row = {k: v for k, v in row.items() if not k.startswith("_") or k in keep_internal}
            blob = json.dumps(clean_row, sort_keys=True, default=str)
            row_digests.append(hashlib.sha256(blob.encode("utf-8")).hexdigest())
        row_digests.sort()
        for d in row_digests:
            h.update(d.encode("ascii"))
    return h.hexdigest()


def build_artifact(
    wm: MinimalWorldModel,
    role: str = "ALL",
    version: int = 1,
    parent_version: int | None = None,
    *,
    actions: list[ActionSpec] | None = None,
    invariants: list[Invariant] | None = None,
) -> WorldModelArtifact:
    """Build an immutable :class:`WorldModelArtifact` from a loaded :class:`MinimalWorldModel`."""
    entity_links = resolve_entity_links(wm)
    typed_events = extract_typed_text_events(wm)
    active_cards = wm.active_rule_cards(max_cards=1000)
    rules = [
        {
            "rule_id": c.rule_id,
            "version": c.version,
            "scope": c.scope,
            "text": c.text,
            "learned_at": c.learned_at,
            "valid_from": c.valid_from,
            "retired": c.retired,
            "evidence_ids": list(c.evidence_ids),
            "support_count": c.support_count,
        }
        for c in sorted(active_cards, key=lambda card: card.rule_id)
    ]
    hidden_tables = sorted(wm.hidden_or_empty_tables)
    return WorldModelArtifact(
        version=version,
        parent_version=parent_version,
        cutoff_date=wm.cutoff_date or "",
        role=role,
        source_hash=_compute_source_hash(wm),
        created_at=datetime.now(UTC).isoformat(),
        hidden_tables=hidden_tables,
        entity_links=entity_links,
        typed_events=typed_events,
        actions=list(actions or []),
        invariants=list(invariants or []),
        rules=rules,
        metadata={
            "visible_tables": len(wm.tables),
            "total_rows": sum(len(rows) for rows in wm.tables.values()),
            "entity_link_count": len(entity_links),
            "typed_event_count": len(typed_events),
        },
    )
