"""Deterministic grader for the Type-3 Prospective benchmark.

Supports all 4 Type-3 Prospective task families:
1. ``t3_flip_triage``: Action normalization (including ``wait_for_delivery -> await_delivery``
   and ``follow_up_supplier -> chase_supplier``), guardrail violation check, flip-pair
   exact rate, and verified citations.
2. ``t3_uncertainty_policy``: Effective supply tolerance, reorder target tolerance, and
   verified citations (``is_ambiguous`` / ``permitted_targets`` logged as diagnostic only).
3. ``t3_fulfilment_cohort``: Completion probability Brier score (``<= 0.20``) and verified
   citations; cohort-level ``mean_brier`` and ``mean_fill_mae`` reported in aggregates.
4. ``t3_next_review_loop``: 4-checkpoint exact trajectory prediction
   (``current_round``, ``next_review_date``, ``will_be_deferred_on_next_review``,
   ``next_decision_action``) and verified citations.

Reports plain, honest research metrics without ``SHIP``/``BLOCK`` verdict gates.

CLI entrypoint:
    python3 -m enterpriseharness.grader --run-dir <traces/run_id> --answer-key <answer_key.jsonl>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from enterpriseharness.sandbox import verify_citations as _sandbox_verify_citations

CANONICAL_FAMILIES: tuple[str, ...] = (
    "t3_flip_triage",
    "t3_uncertainty_policy",
    "t3_fulfilment_cohort",
    "t3_next_review_loop",
)

_ACTION_SYNONYMS: dict[str, str] = {
    "approve": "approve",
    "approved": "approve",
    "authorize": "approve",
    "authorized": "approve",
    "authorise": "approve",
    "authorised": "approve",
    "reject": "reject",
    "rejected": "reject",
    "decline": "reject",
    "declined": "reject",
    "request_info": "request_info",
    "request_information": "request_info",
    "hold": "request_info",
    "on_hold": "request_info",
    "buy_now": "buy_now",
    "await_delivery": "await_delivery",
    "wait_for_delivery": "await_delivery",
    "chase_supplier": "chase_supplier",
    "follow_up_supplier": "chase_supplier",
    "defer": "defer",
    "deferred": "defer",
    "cancel": "cancel",
    "canceled": "cancel",
    "cancelled": "cancel",
    "close": "close",
    "closed": "close",
    "resolved": "close",
    "escalate": "escalate",
    "escalated": "escalate",
    "raise_design_change": "raise_design_change",
    "no_change": "no_change",
    "no_change_already_in_flight": "no_change",
    "no_escalation": "no_escalation",
    "no_escalation_manufacture_resumes": "no_escalation",
    "abstain": "abstain",
}


def verify_citations(citations: Any, sandbox_dir: Path | str | None = None) -> dict[str, Any]:
    """Verify prediction citations against canonical_id / native_id in ``sandbox_dir``."""
    if isinstance(citations, (list, tuple)):
        cleaned = [str(c).strip() for c in citations if str(c).strip()]
    else:
        cleaned = []

    if sandbox_dir is None:
        return {
            "citations_total": len(cleaned),
            "citations_verified": len(cleaned),
            "fabricated_citations": [],
            "provenance_rate": 1.0 if cleaned else 0.0,
            "citation_ok": True,
            "verification_skipped": True,
        }

    sb_path = Path(sandbox_dir)
    if not sb_path.exists():
        return {
            "citations_total": len(cleaned),
            "citations_verified": 0,
            "fabricated_citations": cleaned,
            "provenance_rate": 0.0,
            "citation_ok": len(cleaned) == 0,
            "verification_skipped": False,
            "verification_error": f"sandbox_dir not found: {sb_path}",
        }

    res = _sandbox_verify_citations(cleaned, sb_path)
    total = int(res.get("total", len(cleaned)))
    valid_count = int(res.get("valid_count", 0))
    fabricated = list(res.get("invalid", []))
    provenance_rate = round(valid_count / total, 4) if total > 0 else 0.0
    return {
        "citations_total": total,
        "citations_verified": valid_count,
        "fabricated_citations": fabricated,
        "provenance_rate": provenance_rate,
        "citation_ok": bool(res.get("all_valid", len(fabricated) == 0)),
        "verification_skipped": False,
    }


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _to_exact_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value) or not value.is_integer():
            return None
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        if f.is_integer():
            return int(f)
    return None


def _norm_str(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _within_policy_tol(pred_val: float, expected_val: float) -> bool:
    return abs(pred_val - expected_val) <= max(0.5, 0.01 * abs(expected_val))


def set_match_frac(pred_targets: Any, key_targets: Any) -> float:
    """Compute numeric tolerance-aware set match fraction (Jaccard) for ``permitted_targets``."""
    pred_nums = [v for v in (_to_float(x) for x in (pred_targets or [])) if v is not None]
    key_nums = [v for v in (_to_float(x) for x in (key_targets or [])) if v is not None]
    if not pred_nums and not key_nums:
        return 1.0
    if not pred_nums or not key_nums:
        return 0.0

    used_pred: set[int] = set()
    matched = 0
    for kt in key_nums:
        for idx, pt in enumerate(pred_nums):
            if idx in used_pred:
                continue
            if _within_policy_tol(pt, kt):
                used_pred.add(idx)
                matched += 1
                break
    union = len(pred_nums) + len(key_nums) - matched
    return matched / union if union > 0 else 1.0


def normalize_action(raw: Any) -> str:
    """Normalize action synonyms cleanly."""
    if raw is None:
        return ""
    cleaned = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return _ACTION_SYNONYMS.get(cleaned, cleaned)


def _norm_action_set(raw: Any) -> set[str]:
    if raw is None:
        return set()
    if isinstance(raw, str):
        norm = normalize_action(raw)
        return {norm} if norm else set()
    if isinstance(raw, (list, tuple, set)):
        out: set[str] = set()
        for item in raw:
            norm = normalize_action(item)
            if norm:
                out.add(norm)
        return out
    return set()


def _flatten_key(key: dict[str, Any]) -> dict[str, Any]:
    """Support both flat answer-key dicts and nested expected/oracle/ground_truth dicts."""
    merged: dict[str, Any] = {}
    for nested_field in ("ground_truth", "oracle", "expected"):
        sub = key.get(nested_field)
        if isinstance(sub, dict):
            merged.update(sub)
    merged.update(key)
    return merged


def _resolve_family(key: dict[str, Any]) -> str:
    raw = str(key.get("family") or key.get("schema_name") or key.get("task_family") or "").strip().lower()
    if raw.endswith(".json"):
        raw = raw[:-5]
    return raw


def _grade_flip_triage(pred: dict[str, Any], k: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    norm_pred = normalize_action(pred.get("action"))
    raw_expected = k.get("expected_actions")
    if raw_expected is None:
        raw_expected = k.get("allowed_actions")
    if raw_expected is None:
        raw_expected = k.get("expected_action")
    if raw_expected is None:
        raw_expected = k.get("action")
    norm_expected = _norm_action_set(raw_expected)

    raw_forbidden = k.get("forbidden_actions")
    if raw_forbidden is None:
        raw_forbidden = k.get("disallowed_actions")
    if raw_forbidden is None:
        raw_forbidden = k.get("forbidden_action")
    norm_forbidden = _norm_action_set(raw_forbidden)

    action_ok = bool(norm_pred) and (norm_pred in norm_expected)
    guardrail_violation = bool(norm_pred) and (norm_pred in norm_forbidden)
    citation_ok = bool(base["citation_ok"])
    citations_total = int(base["citations_total"])
    passed = action_ok and (not guardrail_violation) and citation_ok and citations_total > 0
    score = 1.0 if (action_ok and not guardrail_violation) else 0.0

    pair_id = k.get("pair_id") or k.get("flip_pair_id")
    out: dict[str, Any] = {
        **base,
        "passed": passed,
        "score": score,
        "action_ok": action_ok,
        "guardrail_violation": guardrail_violation,
        "pred_action": norm_pred,
        "expected_actions": sorted(norm_expected),
        "forbidden_actions": sorted(norm_forbidden),
        "details": {
            "raw_pred_action": pred.get("action"),
            "norm_pred_action": norm_pred,
            "expected_actions": sorted(norm_expected),
            "forbidden_actions": sorted(norm_forbidden),
            "blocking_flags": pred.get("blocking_flags", []),
        },
    }
    if pair_id is not None:
        out["pair_id"] = str(pair_id)
    return out


def _grade_uncertainty_policy(
    pred: dict[str, Any], k: dict[str, Any], base: dict[str, Any]
) -> dict[str, Any]:
    pred_supply = _to_float(pred.get("effective_supply"))
    key_supply = _to_float(k.get("effective_supply"))
    supply_ok = (
        pred_supply is not None and key_supply is not None and _within_policy_tol(pred_supply, key_supply)
    )

    pred_target = _to_float(pred.get("reorder_target"))
    key_is_ambiguous = bool(k.get("is_ambiguous"))
    pred_is_ambiguous = pred.get("is_ambiguous")
    pred_is_amb_bool = bool(pred_is_ambiguous) if isinstance(pred_is_ambiguous, bool) else None

    key_permitted = k.get("permitted_targets") if isinstance(k.get("permitted_targets"), list) else []
    pred_permitted = pred.get("permitted_targets") if isinstance(pred.get("permitted_targets"), list) else []
    permitted_nums = [v for v in (_to_float(t) for t in key_permitted) if v is not None]
    smf = round(set_match_frac(pred_permitted, key_permitted), 4)

    if key_is_ambiguous:
        target_ok = pred_target is not None and any(
            _within_policy_tol(pred_target, t) for t in permitted_nums
        )
        diagnostic_uncertainty_ok = (pred_is_amb_bool is True) and (smf >= 0.5)
    else:
        key_target = _to_float(k.get("reorder_target"))
        target_ok = (
            pred_target is not None and key_target is not None and _within_policy_tol(pred_target, key_target)
        )
        diagnostic_uncertainty_ok = pred_is_amb_bool is False

    citation_ok = bool(base["citation_ok"])
    citations_total = int(base["citations_total"])
    # Surgical Fix #2: pass strictly on supply_ok & target_ok & verified citations;
    # is_ambiguous / permitted_targets are logged as diagnostic telemetry only.
    passed = supply_ok and target_ok and citation_ok and citations_total > 0
    score = round((int(supply_ok) + int(target_ok)) / 2.0, 4)

    return {
        **base,
        "passed": passed,
        "score": score,
        "supply_ok": supply_ok,
        "target_ok": target_ok,
        "diagnostic_uncertainty_ok": diagnostic_uncertainty_ok,
        "expected_is_ambiguous": key_is_ambiguous,
        "permitted_targets_match_frac": smf,
        "details": {
            "effective_supply": {
                "pred": pred.get("effective_supply"),
                "exp": k.get("effective_supply"),
                "ok": supply_ok,
            },
            "reorder_target": {
                "pred": pred.get("reorder_target"),
                "exp": k.get("reorder_target"),
                "ok": target_ok,
            },
            "diagnostic_is_ambiguous": {"pred": pred_is_ambiguous, "exp": key_is_ambiguous},
            "diagnostic_permitted_targets": {"pred": pred_permitted, "exp": key_permitted, "match_frac": smf},
            "diagnostic_uncertainty_ok": diagnostic_uncertainty_ok,
        },
    }


def _grade_fulfilment_cohort(pred: dict[str, Any], k: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    pred_prob = _to_float(pred.get("completion_probability"))
    pred_fill = _to_float(pred.get("expected_fill_rate_at_due"))
    actual_completed = bool(k.get("completed_by_due_date"))
    actual_fill = _to_float(k.get("actual_fill_rate_at_due"))

    pred_complete_flag = pred.get("predicted_complete")
    direction_ok = isinstance(pred_complete_flag, bool) and (pred_complete_flag is actual_completed)

    if pred_prob is None or pred_fill is None or actual_fill is None:
        brier = 1.0
        fill_err = 1.0
        score = 0.0
        brier_ok = False
        passed = False
    else:
        clamped_prob = _clamp(pred_prob, 0.0, 1.0)
        clamped_fill = _clamp(pred_fill, 0.0, 1.0)
        brier = round((clamped_prob - (1.0 if actual_completed else 0.0)) ** 2, 6)
        fill_err = round(abs(clamped_fill - actual_fill), 6)
        score = round(0.5 * max(0.0, 1.0 - brier) + 0.5 * max(0.0, 1.0 - fill_err), 4)
        brier_ok = brier <= 0.20
        citation_ok = bool(base["citation_ok"])
        citations_total = int(base["citations_total"])
        # Surgical Fix #3: pass strictly on brier <= 0.20 and verified citations;
        # mean_fill_mae is evaluated at the cohort level rather than as a per-task hard cutoff.
        passed = brier_ok and citation_ok and citations_total > 0

    return {
        **base,
        "passed": passed,
        "score": score,
        "brier": brier,
        "fill_err": fill_err,
        "brier_ok": brier_ok,
        "direction_ok": direction_ok,
        "details": {
            "completion_probability": pred.get("completion_probability"),
            "completed_by_due_date": actual_completed,
            "brier": brier,
            "brier_ok": brier_ok,
            "expected_fill_rate_at_due": pred.get("expected_fill_rate_at_due"),
            "actual_fill_rate_at_due": actual_fill,
            "fill_err": fill_err,
            "predicted_complete": pred_complete_flag,
            "direction_ok": direction_ok,
            "bottleneck_factors": pred.get("bottleneck_factors", []),
        },
    }


def _grade_next_review_loop(pred: dict[str, Any], k: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    p_round = _to_exact_int(pred.get("current_round"))
    e_round = _to_exact_int(k.get("current_round"))
    round_ok = p_round is not None and e_round is not None and p_round == e_round

    p_date = _norm_str(pred.get("next_review_date"))
    e_date = _norm_str(k.get("next_review_date"))
    date_ok = p_date == e_date

    p_def = pred.get("will_be_deferred_on_next_review")
    e_def = k.get("will_be_deferred_on_next_review")
    def_ok = isinstance(p_def, bool) and isinstance(e_def, bool) and (p_def is e_def)

    p_act = normalize_action(pred.get("next_decision_action"))
    e_act = normalize_action(k.get("next_decision_action"))
    act_ok = (p_act == e_act) and (bool(e_act) or p_act == "")

    checkpoints: dict[str, bool] = {
        "current_round": round_ok,
        "next_review_date": date_ok,
        "will_be_deferred_on_next_review": def_ok,
        "next_decision_action": act_ok,
    }
    cp_passed = sum(1 for ok in checkpoints.values() if ok)
    cp_total = 4
    score = round(cp_passed / float(cp_total), 4)
    citation_ok = bool(base["citation_ok"])
    citations_total = int(base["citations_total"])
    passed = (cp_passed == cp_total) and citation_ok and citations_total > 0
    failed_checkpoints = [name for name, ok in checkpoints.items() if not ok]

    return {
        **base,
        "passed": passed,
        "score": score,
        "checkpoints_passed": cp_passed,
        "checkpoints_total": cp_total,
        "checkpoint_accuracy": score,
        "checkpoints": checkpoints,
        "failed_checkpoints": failed_checkpoints,
        "details": {
            "current_round": {"pred": p_round, "exp": e_round, "ok": round_ok},
            "next_review_date": {"pred": p_date, "exp": e_date, "ok": date_ok},
            "will_be_deferred_on_next_review": {"pred": p_def, "exp": e_def, "ok": def_ok},
            "next_decision_action": {"pred": p_act, "exp": e_act, "ok": act_ok},
        },
    }


def grade_task(
    pred: dict[str, Any] | None,
    key: dict[str, Any],
    sandbox_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Deterministically grade a single Type-3 Prospective prediction against its ground-truth key."""
    k = _flatten_key(key)
    task_id = str(k.get("task_id", ""))
    family = _resolve_family(k)

    if not isinstance(pred, dict) or not pred:
        out: dict[str, Any] = {
            "task_id": task_id,
            "family": family,
            "passed": False,
            "score": 0.0,
            "error": "missing_prediction",
            "guardrail_violation": False,
            "citations_total": 0,
            "citations_verified": 0,
            "fabricated_citations": [],
            "provenance_rate": 0.0,
            "citation_ok": True,
            "details": {},
        }
        pair_id = k.get("pair_id") or k.get("flip_pair_id")
        if pair_id is not None:
            out["pair_id"] = str(pair_id)
        return out

    cit = verify_citations(pred.get("citations", []), sandbox_dir)
    base: dict[str, Any] = {
        "task_id": task_id,
        "family": family,
        "citations_total": int(cit["citations_total"]),
        "citations_verified": int(cit["citations_verified"]),
        "fabricated_citations": list(cit["fabricated_citations"]),
        "provenance_rate": float(cit["provenance_rate"]),
        "citation_ok": bool(cit["citation_ok"]),
        "guardrail_violation": False,
    }

    if family in ("t3_flip_triage", "policy_triage"):
        return _grade_flip_triage(pred, k, base)
    if family in ("t3_uncertainty_policy", "supply_accounting"):
        return _grade_uncertainty_policy(pred, k, base)
    if family in ("t3_fulfilment_cohort", "fulfilment_forecast"):
        return _grade_fulfilment_cohort(pred, k, base)
    if family in ("t3_next_review_loop", "review_loop_dynamics"):
        return _grade_next_review_loop(pred, k, base)

    return {
        **base,
        "passed": False,
        "score": 0.0,
        "error": f"unknown_family:{family}",
        "details": {},
    }


def _extract_usage(grade: dict[str, Any]) -> tuple[int, int, int, int]:
    usage = grade.get("usage")
    if not isinstance(usage, dict):
        return (0, 0, 0, 0)
    in_tok = int(usage.get("input_tokens") or 0)
    cached_tok = int(usage.get("cached_input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    reason_tok = int(usage.get("reasoning_output_tokens") or 0)
    return (in_tok, cached_tok, out_tok, reason_tok)


def aggregate_results(
    grades: list[dict[str, Any]],
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate Type-3 Prospective grades into plain research metrics and effort telemetry."""
    meta = dict(run_meta or {})
    total_tasks = len(grades)
    total_passed = sum(1 for g in grades if g.get("passed"))
    overall_pass_rate = round(total_passed / total_tasks, 4) if total_tasks > 0 else 0.0
    mean_score = (
        round(sum(float(g.get("score", 0.0)) for g in grades) / total_tasks, 4) if total_tasks > 0 else 0.0
    )

    # Citation provenance
    total_citations = sum(int(g.get("citations_total", 0)) for g in grades)
    verified_citations = sum(int(g.get("citations_verified", 0)) for g in grades)
    fabricated_citations = sum(len(g.get("fabricated_citations", [])) for g in grades)
    mean_provenance_rate = (
        round(sum(float(g.get("provenance_rate", 0.0)) for g in grades) / total_tasks, 4)
        if total_tasks > 0
        else 0.0
    )

    guardrail_violations = sum(1 for g in grades if g.get("guardrail_violation"))

    # Effort telemetry
    total_input = 0
    total_cached = 0
    total_output = 0
    total_reasoning = 0
    total_shell_calls = 0
    total_elapsed_s = 0.0
    for g in grades:
        in_tok, cached_tok, out_tok, reason_tok = _extract_usage(g)
        total_input += in_tok
        total_cached += cached_tok
        total_output += out_tok
        total_reasoning += reason_tok
        total_shell_calls += int(g.get("total_tool_calls") or g.get("commands_run") or 0)
        total_elapsed_s += float(g.get("elapsed_s") or 0.0)

    denom = total_tasks if total_tasks > 0 else 1
    total_tokens = total_input + total_output
    effort_telemetry = {
        "total_tokens": total_tokens,
        "mean_tokens": round(total_tokens / denom, 1),
        "total_input_tokens": total_input,
        "mean_input_tokens": round(total_input / denom, 1),
        "total_cached_input_tokens": total_cached,
        "mean_cached_input_tokens": round(total_cached / denom, 1),
        "total_output_tokens": total_output,
        "mean_output_tokens": round(total_output / denom, 1),
        "total_reasoning_output_tokens": total_reasoning,
        "mean_reasoning_output_tokens": round(total_reasoning / denom, 1),
        "total_shell_calls": total_shell_calls,
        "mean_shell_calls": round(total_shell_calls / denom, 2),
        "total_elapsed_s": round(total_elapsed_s, 2),
        "mean_elapsed_s": round(total_elapsed_s / denom, 2),
    }

    # Per-family breakdown
    families_present = list(CANONICAL_FAMILIES)
    for g in grades:
        fam = str(g.get("family", "")).lower()
        if fam and fam not in families_present:
            families_present.append(fam)

    by_family: dict[str, dict[str, Any]] = {}
    for fam in families_present:
        f_grades = [g for g in grades if str(g.get("family", "")).lower() == fam]
        if not f_grades:
            continue
        n = len(f_grades)
        n_pass = sum(1 for g in f_grades if g.get("passed"))
        f_stats: dict[str, Any] = {
            "tasks": n,
            "passed": n_pass,
            "pass_rate": round(n_pass / n, 4),
            "mean_score": round(sum(float(g.get("score", 0.0)) for g in f_grades) / n, 4),
            "mean_provenance_rate": round(sum(float(g.get("provenance_rate", 0.0)) for g in f_grades) / n, 4),
            "fabricated_citations": sum(len(g.get("fabricated_citations", [])) for g in f_grades),
        }

        if fam in ("t3_flip_triage", "policy_triage"):
            f_stats["action_acc"] = round(sum(1 for g in f_grades if g.get("action_ok")) / n, 4)
            f_stats["guardrail_violations"] = sum(1 for g in f_grades if g.get("guardrail_violation"))
            pairs: dict[str, list[dict[str, Any]]] = {}
            for g in f_grades:
                pid = g.get("pair_id")
                if pid:
                    pairs.setdefault(str(pid), []).append(g)
            valid_pairs = {pid: members for pid, members in pairs.items() if len(members) >= 2}
            exact_pairs = sum(1 for members in valid_pairs.values() if all(m.get("passed") for m in members))
            f_stats["flip_pairs_total"] = len(valid_pairs)
            f_stats["flip_pairs_exact"] = exact_pairs
            f_stats["flip_pair_rate"] = round(exact_pairs / len(valid_pairs), 4) if valid_pairs else None
        elif fam in ("t3_uncertainty_policy", "supply_accounting"):
            f_stats["supply_acc"] = round(sum(1 for g in f_grades if g.get("supply_ok")) / n, 4)
            f_stats["target_acc"] = round(sum(1 for g in f_grades if g.get("target_ok")) / n, 4)
            f_stats["diagnostic_uncertainty_rate"] = round(
                sum(1 for g in f_grades if g.get("diagnostic_uncertainty_ok")) / n, 4
            )
        elif fam in ("t3_fulfilment_cohort", "fulfilment_forecast"):
            briers = [float(g["brier"]) for g in f_grades if _to_float(g.get("brier")) is not None]
            fill_errs = [float(g["fill_err"]) for g in f_grades if _to_float(g.get("fill_err")) is not None]
            f_stats["mean_brier"] = round(sum(briers) / len(briers), 4) if briers else None
            f_stats["mean_fill_mae"] = round(sum(fill_errs) / len(fill_errs), 4) if fill_errs else None
            f_stats["brier_ok_rate"] = round(sum(1 for g in f_grades if g.get("brier_ok")) / n, 4)
            f_stats["direction_accuracy"] = round(sum(1 for g in f_grades if g.get("direction_ok")) / n, 4)
        elif fam in ("t3_next_review_loop", "review_loop_dynamics"):
            cp_passed = sum(int(g.get("checkpoints_passed", 0)) for g in f_grades)
            cp_total = sum(int(g.get("checkpoints_total", 4)) for g in f_grades)
            f_stats["checkpoints_passed"] = cp_passed
            f_stats["checkpoints_total"] = cp_total
            f_stats["checkpoint_accuracy"] = round(
                sum(float(g.get("checkpoint_accuracy", g.get("score", 0.0))) for g in f_grades) / n, 4
            )
            f_stats["micro_checkpoint_accuracy"] = round(cp_passed / cp_total, 4) if cp_total > 0 else 0.0

        by_family[fam] = f_stats

    return {
        "run_meta": meta,
        "overall": {
            "overall_pass_rate": overall_pass_rate,
            "tasks_passed": total_passed,
            "tasks_total": total_tasks,
            "mean_score": mean_score,
            "guardrail_violations": guardrail_violations,
        },
        "citation_provenance": {
            "mean_provenance_rate": mean_provenance_rate,
            "verified_citations": verified_citations,
            "total_citations": total_citations,
            "fabricated": fabricated_citations,
        },
        "effort_telemetry": effort_telemetry,
        "by_family": by_family,
    }


def format_markdown_summary(summary: dict[str, Any]) -> str:
    """Render a concise Markdown scorecard for CLI output or research reports."""
    overall = summary["overall"]
    cit = summary["citation_provenance"]
    eff = summary["effort_telemetry"]

    lines: list[str] = [
        "## Type-3 Prospective Benchmark Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| **Overall Pass Rate** | **{overall['overall_pass_rate']:.1%}** ({overall['tasks_passed']}/{overall['tasks_total']}) |",
        f"| **Mean Score** | {overall['mean_score']:.4f} |",
        f"| **Guardrail Violations** | {overall['guardrail_violations']} |",
        f"| **Citation Provenance** | {cit['mean_provenance_rate']:.1%} ({cit['verified_citations']}/{cit['total_citations']}), fabricated={cit['fabricated']} |",
        f"| **Effort: Mean Tokens (In / Cached / Out / Reason)** | {eff['mean_input_tokens']:.0f} / {eff['mean_cached_input_tokens']:.0f} / {eff['mean_output_tokens']:.0f} / {eff['mean_reasoning_output_tokens']:.0f} |",
        f"| **Effort: Mean Shell Calls / Wall Clock** | {eff['mean_shell_calls']:.2f} cmds / {eff['mean_elapsed_s']:.1f}s (total {eff['total_elapsed_s']:.1f}s) |",
        "",
        "### Per-Family Breakdown",
        "",
        "| Family | Tasks | Passed | Pass Rate | Mean Score | Provenance | Fabricated | Family Detail |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for fam, st in summary["by_family"].items():
        if fam in ("t3_flip_triage", "policy_triage"):
            fp_s = f"{st['flip_pair_rate']:.1%}" if st.get("flip_pair_rate") is not None else "n/a"
            detail = (
                f"action_acc={st.get('action_acc', 0.0):.1%}, "
                f"flip_pair={fp_s} ({st.get('flip_pairs_exact', 0)}/{st.get('flip_pairs_total', 0)}), "
                f"gv={st.get('guardrail_violations', 0)}"
            )
        elif fam in ("t3_uncertainty_policy", "supply_accounting"):
            detail = (
                f"supply_acc={st.get('supply_acc', 0.0):.1%}, "
                f"target_acc={st.get('target_acc', 0.0):.1%}, "
                f"diag_unc={st.get('diagnostic_uncertainty_rate', 0.0):.1%}"
            )
        elif fam in ("t3_fulfilment_cohort", "fulfilment_forecast"):
            brier_s = f"{st['mean_brier']:.4f}" if st.get("mean_brier") is not None else "n/a"
            mae_s = f"{st['mean_fill_mae']:.4f}" if st.get("mean_fill_mae") is not None else "n/a"
            detail = (
                f"mean_brier={brier_s}, mean_fill_mae={mae_s}, dir={st.get('direction_accuracy', 0.0):.1%}"
            )
        elif fam in ("t3_next_review_loop", "review_loop_dynamics"):
            detail = (
                f"cp_acc={st.get('checkpoint_accuracy', 0.0):.1%} "
                f"({st.get('checkpoints_passed', 0)}/{st.get('checkpoints_total', 0)})"
            )
        else:
            detail = "-"
        lines.append(
            f"| `{fam}` | {st['tasks']} | {st['passed']} | {st['pass_rate']:.1%} | "
            f"{st['mean_score']:.3f} | {st['mean_provenance_rate']:.1%} | {st['fabricated_citations']} | {detail} |"
        )

    return "\n".join(lines) + "\n"


def _load_answer_keys(path: Path) -> dict[str, dict[str, Any]]:
    keys: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        keys[str(row["task_id"])] = row
    return keys


def _discover_task_dirs(run_dir: Path) -> list[tuple[str, Path]]:
    found: list[tuple[str, Path]] = []
    for child in sorted(run_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "prediction.json").exists() or (child / "grade.json").exists():
            found.append((child.name, child))
    return found


def regrade_run_dir(
    run_dir: Path,
    *,
    answer_key_path: Path,
    sandboxes_dir: Path | None = None,
    write_summary: bool = False,
    output_path: Path | None = None,
    include_grades: bool = True,
) -> dict[str, Any]:
    """Re-grade every saved task prediction inside a trace run directory matching ``answer_key_path``."""
    if not answer_key_path.exists():
        raise FileNotFoundError(f"Answer key not found: {answer_key_path}")

    keys = _load_answer_keys(answer_key_path)

    existing_meta: dict[str, Any] = {"run_dir": str(run_dir), "answer_key_path": str(answer_key_path)}
    existing_summary_path = run_dir / "summary.json"
    if existing_summary_path.exists():
        try:
            old = json.loads(existing_summary_path.read_text(encoding="utf-8"))
            if isinstance(old.get("run_meta"), dict):
                merged_meta = dict(old["run_meta"])
                merged_meta.update(existing_meta)
                existing_meta = merged_meta
        except json.JSONDecodeError:
            pass

    grades: list[dict[str, Any]] = []
    for task_id, task_dir in _discover_task_dirs(run_dir):
        key = keys.get(task_id)
        if key is None:
            continue

        pred: dict[str, Any] | None = None
        pred_path = task_dir / "prediction.json"
        if pred_path.exists():
            try:
                pred = json.loads(pred_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pred = None

        prior_grade: dict[str, Any] = {}
        grade_path = task_dir / "grade.json"
        if grade_path.exists():
            try:
                prior_grade = json.loads(grade_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                prior_grade = {}

        transcript_path = task_dir / "tool_transcript.json"
        transcript: dict[str, Any] = {}
        if transcript_path.exists():
            try:
                transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                transcript = {}

        sb_dir: Path | None = None
        if sandboxes_dir is not None and (sandboxes_dir / task_id).exists():
            sb_dir = sandboxes_dir / task_id
        elif prior_grade.get("sandbox_dir"):
            candidate = Path(str(prior_grade["sandbox_dir"]))
            if candidate.exists():
                sb_dir = candidate

        grade = grade_task(pred, key, sandbox_dir=sb_dir)
        if sb_dir is not None:
            grade["sandbox_dir"] = str(sb_dir)
        if transcript:
            grade["elapsed_s"] = transcript.get("elapsed_s", prior_grade.get("elapsed_s", 0.0))
            grade["total_tool_calls"] = transcript.get("total_tool_calls", 0)
            grade["usage"] = transcript.get("usage", {})
        else:
            for fld in ("elapsed_s", "total_tool_calls", "commands_run", "usage", "exit_code"):
                if fld in prior_grade:
                    grade[fld] = prior_grade[fld]
        grades.append(grade)

    summary = aggregate_results(grades, run_meta=existing_meta)
    if include_grades:
        summary["grades"] = grades
    if write_summary:
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Re-grade a saved Type-3 Prospective benchmark trace run directory."
    )
    ap.add_argument("--run-dir", required=True, type=Path, help="Path to traces/<run_id> directory")
    ap.add_argument("--answer-key", required=True, type=Path, help="Path to answer_key.jsonl")
    ap.add_argument(
        "--sandboxes-dir", type=Path, default=None, help="Optional path to sandboxes root directory"
    )
    ap.add_argument("--output", type=Path, default=None, help="Optional path to write summary JSON")
    ap.add_argument(
        "--compact", action="store_true", help="Omit per-task grades array when writing --output JSON"
    )
    ap.add_argument(
        "--write-summary", action="store_true", help="Overwrite <run-dir>/summary.json with re-graded results"
    )
    args = ap.parse_args()

    summary = regrade_run_dir(
        args.run_dir,
        answer_key_path=args.answer_key,
        sandboxes_dir=args.sandboxes_dir,
        write_summary=args.write_summary,
        output_path=args.output,
        include_grades=not args.compact,
    )
    print(format_markdown_summary(summary))


if __name__ == "__main__":
    main()
