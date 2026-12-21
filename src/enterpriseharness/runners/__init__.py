"""Runner adapters for stock Codex CLI and EnterpriseHarness."""

from __future__ import annotations

from typing import Any

from enterpriseharness.runners.base import HarnessAdapter
from enterpriseharness.runners.codex_cli import CodexRunner

__all__ = ["HarnessAdapter", "CodexRunner", "HarnessCodexRunner"]


def __getattr__(name: str) -> Any:
    if name == "HarnessCodexRunner":
        from enterpriseharness.runners.harness_codex import HarnessCodexRunner

        return HarnessCodexRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
