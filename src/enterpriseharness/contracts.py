"""Core data contracts and JSON serialization helpers for EnterpriseHarness."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_FAMILIES = (
    "t3_flip_triage",
    "t3_uncertainty_policy",
    "t3_fulfilment_cohort",
    "t3_next_review_loop",
)
VALID_TRUTH_TYPES = ("A", "B", "C")


def load_schema(family: str, schema_dir: Path | str) -> dict[str, Any]:
    """Load the strict JSON schema for a benchmark family from ``schema_dir``."""
    schema_path = Path(schema_dir) / f"{family}.json"
    if not schema_path.exists():
        raise FileNotFoundError(f"Unknown benchmark schema family {family!r}: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


@dataclass
class TaskPacket:
    """Harness-facing task specification (zero ground-truth or polarity leakage)."""

    task_id: str
    family: str
    truth_type: str
    as_of: str
    role: str
    prompt: str
    schema_name: str
    sandbox_relpath: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskPacket:
        return cls(
            task_id=str(data["task_id"]),
            family=str(data["family"]),
            truth_type=str(data["truth_type"]),
            as_of=str(data["as_of"]),
            role=str(data["role"]),
            prompt=str(data["prompt"]),
            schema_name=str(data["schema_name"]),
            sandbox_relpath=str(data["sandbox_relpath"]),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, raw: str) -> TaskPacket:
        return cls.from_dict(json.loads(raw))


@dataclass
class AnswerKey:
    """Private grading key paired with a TaskPacket via opaque task_id."""

    task_id: str
    family: str
    truth_type: str
    expected: dict[str, Any]
    derivation_card: dict[str, Any] = field(default_factory=dict)
    uncertainty_set: dict[str, Any] = field(default_factory=dict)
    required_citations: list[str] = field(default_factory=list)
    pair_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnswerKey:
        return cls(
            task_id=str(data["task_id"]),
            family=str(data["family"]),
            truth_type=str(data["truth_type"]),
            expected=dict(data["expected"]),
            derivation_card=dict(data.get("derivation_card", {})),
            uncertainty_set=dict(data.get("uncertainty_set", {})),
            required_citations=list(data.get("required_citations", [])),
            pair_id=data.get("pair_id"),
        )

    @classmethod
    def from_json(cls, raw: str) -> AnswerKey:
        return cls.from_dict(json.loads(raw))


@dataclass
class RunResult:
    """Structured output and full tool transcript from a single harness run."""

    task_id: str
    harness_name: str
    model_name: str
    prediction: dict[str, Any]
    tool_transcript: list[dict[str, Any]] = field(default_factory=list)
    wall_time_seconds: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    exit_code: int = 0
    error: str | None = None
    correction_round: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunResult:
        return cls(
            task_id=str(data["task_id"]),
            harness_name=str(data["harness_name"]),
            model_name=str(data["model_name"]),
            prediction=dict(data.get("prediction", {})),
            tool_transcript=list(data.get("tool_transcript", [])),
            wall_time_seconds=float(data.get("wall_time_seconds", 0.0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            exit_code=int(data.get("exit_code", 0)),
            error=data.get("error"),
            correction_round=int(data.get("correction_round", 0)),
        )

    @classmethod
    def from_json(cls, raw: str) -> RunResult:
        return cls.from_dict(json.loads(raw))


@dataclass
class GradeResult:
    """Deterministic grading outcome for a RunResult against an AnswerKey."""

    task_id: str
    family: str
    harness_name: str
    model_name: str
    passed: bool
    primary_score: float
    metrics: dict[str, Any] = field(default_factory=dict)
    citation_report: dict[str, Any] = field(default_factory=dict)
    schema_errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GradeResult:
        return cls(
            task_id=str(data["task_id"]),
            family=str(data["family"]),
            harness_name=str(data["harness_name"]),
            model_name=str(data["model_name"]),
            passed=bool(data["passed"]),
            primary_score=float(data["primary_score"]),
            metrics=dict(data.get("metrics", {})),
            citation_report=dict(data.get("citation_report", {})),
            schema_errors=list(data.get("schema_errors", [])),
            notes=list(data.get("notes", [])),
        )

    @classmethod
    def from_json(cls, raw: str) -> GradeResult:
        return cls.from_dict(json.loads(raw))


@dataclass
class CorrectionCard:
    """Single-turn factual or policy clarification for the 1-Correction Protocol."""

    task_id: str
    correction_id: str
    kind: str
    message: str
    target_fields: list[str] = field(default_factory=list)
    supporting_citations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CorrectionCard:
        return cls(
            task_id=str(data["task_id"]),
            correction_id=str(data["correction_id"]),
            kind=str(data["kind"]),
            message=str(data["message"]),
            target_fields=list(data.get("target_fields", [])),
            supporting_citations=list(data.get("supporting_citations", [])),
        )

    @classmethod
    def from_json(cls, raw: str) -> CorrectionCard:
        return cls.from_dict(json.loads(raw))
