"""Persistent, versioned KnowledgeStore for EnterpriseHarness.

Stores induced operational rules (from observable enterprise records) alongside
versioned expert corrections (`v1 -> v2 -> ...`) without requiring code edits.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class LearnedRule:
    """An operational rule induced purely from observable records <= cutoff_date."""

    rule_id: str
    scope: str
    rule_text: str
    confidence: float = 1.0
    evidence_ids: list[str] = field(default_factory=list)
    version: int = 1
    created_at: str = field(default_factory=_utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LearnedRule:
        return cls(
            rule_id=str(data["rule_id"]),
            scope=str(data.get("scope", "general")),
            rule_text=str(data.get("rule_text", "")),
            confidence=float(data.get("confidence", 1.0)),
            evidence_ids=[str(x) for x in data.get("evidence_ids", [])],
            version=int(data.get("version", 1)),
            created_at=str(data.get("created_at", "")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class CorrectionEntry:
    """A versioned expert correction ingested without code changes."""

    correction_id: str
    scope: str
    rule_text: str
    source_evidence: list[str] = field(default_factory=list)
    version: int = 1
    valid_from: str = ""
    ingested_at: str = field(default_factory=_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CorrectionEntry:
        raw_ev = data.get("source_evidence", [])
        if isinstance(raw_ev, str):
            ev_list = [raw_ev] if raw_ev.strip() else []
        else:
            ev_list = [str(x) for x in raw_ev]
        return cls(
            correction_id=str(data["correction_id"]),
            scope=str(data.get("scope", "general")),
            rule_text=str(data.get("rule_text", "")),
            source_evidence=ev_list,
            version=int(data.get("version", 1)),
            valid_from=str(data.get("valid_from", "")),
            ingested_at=str(data.get("ingested_at", "")),
        )


@dataclass
class KnowledgeStore:
    """Versioned store of induced rules, expert corrections, and world-model state."""

    version: int = 1
    cutoff_date: str = ""
    rules: list[LearnedRule] = field(default_factory=list)
    corrections: list[CorrectionEntry] = field(default_factory=list)
    world_model: dict[str, Any] = field(default_factory=dict)

    def add_rule(self, rule: LearnedRule) -> LearnedRule:
        """Insert or update a learned rule by ``rule_id``, bumping its version on update."""
        for idx, existing in enumerate(self.rules):
            if existing.rule_id == rule.rule_id:
                updated = LearnedRule(
                    rule_id=rule.rule_id,
                    scope=rule.scope,
                    rule_text=rule.rule_text,
                    confidence=rule.confidence,
                    evidence_ids=list(rule.evidence_ids),
                    version=existing.version + 1,
                    created_at=rule.created_at or _utc_now_iso(),
                    metadata=dict(rule.metadata),
                )
                self.rules[idx] = updated
                return updated
        self.rules.append(rule)
        return rule

    def ingest_correction(
        self,
        correction_id: str,
        scope: str,
        rule_text: str,
        source_evidence: list[str] | str | None = None,
        valid_from: str = "",
    ) -> CorrectionEntry:
        """Append a versioned expert correction (``v1 -> v2``) without code edits."""
        if source_evidence is None:
            ev_list: list[str] = []
        elif isinstance(source_evidence, str):
            ev_list = [source_evidence.strip()] if source_evidence.strip() else []
        else:
            ev_list = [str(x).strip() for x in source_evidence if str(x).strip()]

        prior_versions = [c.version for c in self.corrections if c.correction_id == correction_id]
        next_entry_version = (max(prior_versions) + 1) if prior_versions else 1
        entry = CorrectionEntry(
            correction_id=correction_id,
            scope=scope,
            rule_text=rule_text.strip(),
            source_evidence=ev_list,
            version=next_entry_version,
            valid_from=valid_from.strip(),
            ingested_at=_utc_now_iso(),
        )
        self.corrections.append(entry)
        self.version += 1
        return entry

    def latest_corrections(
        self,
        *,
        as_of: str | None = None,
        scopes: set[str] | None = None,
    ) -> list[CorrectionEntry]:
        """Return the highest-version eligible entry per ``correction_id`` (respecting ``valid_from <= as_of``)."""
        latest: dict[str, CorrectionEntry] = {}
        for entry in self.corrections:
            if as_of and entry.valid_from and entry.valid_from > as_of:
                continue
            if scopes and entry.scope not in scopes and entry.scope != "general":
                continue
            prev = latest.get(entry.correction_id)
            if prev is None or entry.version >= prev.version:
                latest[entry.correction_id] = entry
        return list(latest.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "cutoff_date": self.cutoff_date,
            "rules": [r.to_dict() for r in self.rules],
            "corrections": [c.to_dict() for c in self.corrections],
            "world_model": self.world_model,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KnowledgeStore:
        return cls(
            version=int(data.get("version", 1)),
            cutoff_date=str(data.get("cutoff_date", "")),
            rules=[LearnedRule.from_dict(r) for r in data.get("rules", [])],
            corrections=[CorrectionEntry.from_dict(c) for c in data.get("corrections", [])],
            world_model=dict(data.get("world_model", {})),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> KnowledgeStore:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in KnowledgeStore file: {path}")
        return cls.from_dict(data)

    def render_brief(self, max_chars: int = 4000) -> str:
        """Render a crisp, evidence-cited operational brief within ``max_chars``."""
        lines: list[str] = [
            f"=== Operational Knowledge Brief (store v{self.version}, cutoff={self.cutoff_date or 'unknown'}) ==="
        ]

        active_corrections = self.latest_corrections()
        if active_corrections:
            lines.append("")
            lines.append("[Expert Corrections (Highest Precedence)]")
            for c in active_corrections:
                ev = f" [evidence: {', '.join(c.source_evidence[:4])}]" if c.source_evidence else ""
                lines.append(f"- ({c.correction_id} v{c.version} | {c.scope}) {c.rule_text}{ev}")

        if self.rules:
            lines.append("")
            lines.append("[Induced Operational Rules (Observable Records <= Cutoff)]")
            sorted_rules = sorted(self.rules, key=lambda r: (-r.confidence, r.scope, r.rule_id))
            for r in sorted_rules:
                ev = f" [evidence: {', '.join(r.evidence_ids[:4])}]" if r.evidence_ids else ""
                lines.append(f"- ({r.scope} | conf={r.confidence:.2f}) {r.rule_text}{ev}")

        text = "\n".join(lines).strip()
        if len(text) <= max_chars:
            return text
        suffix = "\n... [brief truncated to budget]"
        return text[: max(0, max_chars - len(suffix))].rstrip() + suffix
