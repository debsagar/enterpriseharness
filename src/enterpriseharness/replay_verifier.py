"""Evidence-grounded deterministic replay verifier for real-world text & event logs.

Bridges high-agency ``CompanyExpertProposer`` candidates (rules & ActionSpecs over
unstructured emails, ToDos, tickets, and process logs) with ``ReplayGate``'s strict
60/20/20 chronological split — with zero LLM calls and zero hardcoded company names.
"""

from __future__ import annotations

import re
from typing import Any

from .outer_loop import CandidateProposal

_TOKEN_RE = re.compile(r"[a-z0-9_@.-]{3,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "when",
        "then",
        "into",
        "over",
        "have",
        "has",
        "had",
        "are",
        "was",
        "were",
        "been",
        "being",
        "will",
        "would",
        "should",
        "could",
        "must",
        "may",
        "can",
        "not",
        "all",
        "any",
        "each",
        "other",
        "same",
        "only",
        "more",
        "most",
        "than",
        "also",
        "such",
        "their",
        "there",
        "where",
        "which",
        "while",
        "before",
        "after",
        "under",
        "above",
        "below",
        "true",
        "false",
        "none",
        "null",
        "item",
        "order",
        "record",
        "records",
        "status",
        "decision",
        "action",
        "review",
        "request",
        "open",
        "line",
        "lines",
        "date",
        "day",
        "days",
        "already",
        "existing",
        "separate",
        "explicitly",
        "explicit",
    }
)

# Generic enterprise outcome polarity cues (domain-agnostic).
_OUTCOME_POLARITIES: dict[str, tuple[str, ...]] = {
    "approve": ("approved", "approve", "authorization granted", "authorized"),
    "reject": ("rejected", "reject", "declined", "decline", "denied", "deny"),
    "request_info": (
        "request_info",
        "request info",
        "request information",
        "clarification",
        "missing flag",
        "omitted flag",
        "withhold approval",
        "hold",
    ),
    "defer": ("deferred", "defer", "escalate to cfo", "cfo@"),
    "escalate": ("escalate", "escalated", "escalation", "reorder-level", "reorder level"),
    "chase": ("chase", "follow up", "follow-up", "overdue", "supplier status", "supplier-status"),
    "buy_now": ("buy now", "buy_now", "place order", "initiate purchase", "direct purchasing"),
    "await_delivery": ("await delivery", "await_delivery", "wait for delivery"),
    "design_change": ("design change", "design-change", "non-conformance", "nonconformance"),
    "handoff_it": ("it_admin", "it admin", "approved_item", "reorder_level"),
}

_OPPOSING_POLARITIES: dict[str, set[str]] = {
    "approve": {"reject", "request_info", "defer"},
    "reject": {"approve"},
    "request_info": {"approve"},
    "defer": {"approve"},
}

_NEGATED_APPROVE_RE = re.compile(
    r"\b(?:never|not|cannot|can't|without|withhold|withheld|no)\s+(?:\w+\s+){0,2}approv\w*\b",
    re.IGNORECASE,
)
_NEGATED_DEFER_RE = re.compile(
    r"\b(?:never|do\s+not|don't|avoid)\s+(?:\w+\s+){0,2}defer\w*\b",
    re.IGNORECASE,
)


def _flatten_text(obj: Any) -> str:
    """Recursively flatten a record or payload dict into a lowercase searchable string."""
    parts: list[str] = []

    def _walk(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, str):
            s = val.strip()
            if s:
                parts.append(s)
        elif isinstance(val, (int, float, bool)):
            parts.append(str(val))
        elif isinstance(val, dict):
            for k, v in val.items():
                if not str(k).startswith("_"):
                    _walk(v)
        elif isinstance(val, (list, tuple, set)):
            for item in val:
                _walk(item)

    _walk(obj)
    return " ".join(parts).lower()


def _content_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _TOKEN_RE.findall(text.lower()):
        cleaned = tok.strip("._-")
        if len(cleaned) >= 3 and cleaned not in _STOPWORDS and not cleaned.isdigit():
            out.add(cleaned)
    return out


def _detect_polarities(text: str) -> set[str]:
    low = text.lower()
    # Mask negated approval / deferral phrases before polarity matching.
    has_neg_approve = bool(_NEGATED_APPROVE_RE.search(low))
    has_neg_defer = bool(_NEGATED_DEFER_RE.search(low))
    masked = _NEGATED_APPROVE_RE.sub(" ", low)
    masked = _NEGATED_DEFER_RE.sub(" ", masked)

    found: set[str] = set()
    for polarity, cues in _OUTCOME_POLARITIES.items():
        if any(cue in masked for cue in cues):
            found.add(polarity)
    if has_neg_approve:
        found.discard("approve")
        found.add("request_info")
    if has_neg_defer:
        found.discard("defer")
    return found


def _extract_proposal_signature(proposal: CandidateProposal) -> tuple[set[str], set[str], bool]:
    """Return ``(trigger_tokens, expected_polarities, is_negated_prohibition)``."""
    payload = proposal.payload or {}
    if proposal.kind == "rule":
        cond_text = _flatten_text(payload.get("condition")) + " " + str(payload.get("scope") or "")
        act_text = str(payload.get("action") or "")
    elif proposal.kind == "action_spec":
        cond_text = (
            str(payload.get("name") or "")
            + " "
            + str(payload.get("target_type") or "")
            + " "
            + _flatten_text(payload.get("preconditions"))
        )
        act_text = _flatten_text(payload.get("observed_side_effects"))
    else:
        cond_text = _flatten_text(payload)
        act_text = cond_text

    trigger_tokens = _content_tokens(cond_text)
    if not trigger_tokens:
        trigger_tokens = _content_tokens(act_text)
    expected_polarities = _detect_polarities(act_text)
    is_negated = bool(_NEGATED_DEFER_RE.search(act_text)) or ("never " in act_text.lower())
    return trigger_tokens, expected_polarities, is_negated


class TextEventReplayVerifier:
    """Deterministic verifier for real-world text & event-log snapshots.

    Plugs into ``OuterLoopEvolver(evaluator=verifier, evidence_matcher=verifier.match_evidence)``.
    """

    def __init__(self, *, min_trigger_overlap: int = 1, baseline_rate: float = 0.50) -> None:
        self.min_trigger_overlap = max(1, int(min_trigger_overlap))
        self.baseline_rate = float(baseline_rate)

    def match_evidence(self, proposal: CandidateProposal, record: dict[str, Any]) -> bool:
        """Verify that a cited discovery record actually grounds the proposal."""
        rec_text = _flatten_text(record)
        rec_tokens = _content_tokens(rec_text)
        trigger_tokens, expected_pols, _ = _extract_proposal_signature(proposal)
        prop_tokens = trigger_tokens | _content_tokens(_flatten_text(proposal.payload))
        if not prop_tokens:
            return False
        overlap = len(rec_tokens & prop_tokens)
        if overlap >= 2:
            return True
        if overlap >= 1 and expected_pols and (expected_pols & _detect_polarities(rec_text)):
            return True
        return False

    def __call__(self, proposal: CandidateProposal, window_rows: list[dict[str, Any]]) -> dict[str, Any]:
        """Score a proposal across a chronological window (discovery / validation / confirmation)."""
        if proposal.kind not in ("rule", "action_spec"):
            return {
                "delta": 0.0,
                "precision": 0.0,
                "violations": 0,
                "support": 0,
                "verified": False,
                "unverifiable": True,
            }

        trigger_tokens, expected_pols, is_negated = _extract_proposal_signature(proposal)
        if not trigger_tokens or (not expected_pols and not is_negated):
            return {
                "delta": 0.0,
                "precision": 0.0,
                "violations": 0,
                "support": 0,
                "verified": False,
                "unverifiable": True,
            }

        # Group by distinct object_id / canonical_id so repeated rows don't inflate support.
        confirmed_objs: set[str] = set()
        contradicted_objs: set[str] = set()

        act_text_low = str(proposal.payload.get("action") or "").lower()
        for idx, rec in enumerate(window_rows):
            rec_text = _flatten_text(rec)
            rec_tokens = _content_tokens(rec_text)
            overlap = len(rec_tokens & trigger_tokens)
            # Require at least min_trigger_overlap (or >=2 when trigger has >=4 tokens) for specificity.
            needed = 2 if len(trigger_tokens) >= 4 else self.min_trigger_overlap
            if overlap < needed:
                continue

            obj_id = str(
                rec.get("object_id")
                or rec.get("case_id")
                or rec.get("canonical_id")
                or rec.get("native_id")
                or idx
            )
            obs_pols = _detect_polarities(rec_text)
            if not obs_pols:
                continue

            # Explicit prohibition check (e.g. "never defer to CFO" contradicted by real deferrals)
            if is_negated and "defer" in act_text_low and "defer" in obs_pols:
                contradicted_objs.add(obj_id)
                continue

            # Direct confirmation vs opposing polarity contradiction
            if expected_pols & obs_pols:
                # Check if proposal says "always approve" while record also shows hold/reject
                if expected_pols == {"approve"} and (obs_pols & _OPPOSING_POLARITIES["approve"]):
                    contradicted_objs.add(obj_id)
                else:
                    confirmed_objs.add(obj_id)
            else:
                # Check if observed polarity directly opposes every expected polarity
                opposing: set[str] = set()
                for ep in expected_pols:
                    opposing |= _OPPOSING_POLARITIES.get(ep, set())
                if obs_pols & opposing:
                    contradicted_objs.add(obj_id)

        # If an object was both confirmed and contradicted, count it conservatively as contradicted.
        confirmed_objs -= contradicted_objs
        total = len(confirmed_objs) + len(contradicted_objs)
        if total == 0:
            return {
                "delta": 0.0,
                "precision": 0.0,
                "violations": 0,
                "support": 0,
                "verified": False,
                "unverifiable": True,
            }

        precision = len(confirmed_objs) / total
        violations = len(contradicted_objs)
        delta = precision - self.baseline_rate
        return {
            "delta": delta,
            "precision": precision,
            "violations": violations,
            "support": total,
            "verified": violations == 0 and len(confirmed_objs) > 0,
            "unverifiable": False,
        }
