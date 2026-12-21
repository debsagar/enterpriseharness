"""Base HarnessAdapter protocol for EnterpriseHarness runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class HarnessAdapter(Protocol):
    """Unified interface for both stock baselines and Event-Clock harnesses."""

    name: str
    model: str

    def fit(self, sandbox_dir: Path, cutoff_date: str) -> Any:
        """Induce operational state from observable records <= cutoff_date."""
        ...

    def solve(self, sandbox_dir: Path, task: dict[str, Any], out_dir: Path) -> dict[str, Any]:
        """Solve a single task inside its isolated sandbox and write trace artifacts."""
        ...

    def ingest_correction(
        self,
        correction_id: str,
        scope: str,
        rule_text: str,
        source_evidence: list[str] | str | None = None,
    ) -> Any:
        """Ingest a versioned expert correction without code edits."""
        ...
