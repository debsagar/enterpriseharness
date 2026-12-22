"""AutoHarness-style executable post-prediction invariant verifier.

Inspired by DeepMind's AutoHarness (arXiv:2603.03329), this module runs
deterministic Python invariant checks over a candidate model prediction using
ONLY observable workspace records <= cutoff_date, validated strictly against
the real JSON schema field names. When an invariant fails, it returns concrete
counterexamples and a targeted repair prompt for bounded retry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from enterpriseharness.grader import normalize_action
from enterpriseharness.ocel_kg import TemporalOCELGraph, parse_iso_date
from enterpriseharness.sandbox import verify_citations

_VALID_TRIAGE_ACTIONS: frozenset[str] = frozenset(
    {
        "approve",
        "reject",
        "request_info",
        "buy_now",
        "await_delivery",
        "chase_supplier",
        "defer",
        "cancel",
        "close",
        "escalate",
        "raise_design_change",
        "no_change",
        "no_escalation",
        "abstain",
    }
)

_VALID_REVIEW_ACTIONS: frozenset[str] = frozenset({"approve", "reject", "request_info", "defer", "cancel"})


@dataclass
class VerificationResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)
    repair_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": list(self.violations),
            "checks_run": list(self.checks_run),
        }


def verify_prediction(
    prediction: dict[str, Any] | None,
    task: dict[str, Any],
    sandbox_dir: Path,
    world_model: dict[str, Any],
    ocel_kg: TemporalOCELGraph | None = None,
) -> VerificationResult:
    """Run executable accounting, temporal, probabilistic, and citation invariants."""
    checks_run: list[str] = []
    violations: list[str] = []

    if not isinstance(prediction, dict):
        return VerificationResult(
            passed=False,
            violations=["Prediction is missing or not a valid JSON object matching the output schema."],
            checks_run=["schema_non_null"],
            repair_prompt=(
                "Your previous attempt did not produce a valid JSON object. "
                "Return valid JSON strictly matching the required schema."
            ),
        )

    family_raw = str(task.get("family") or task.get("schema_name") or "").strip().lower()
    family_aliases = {
        "policy_triage": "t3_flip_triage",
        "supply_accounting": "t3_uncertainty_policy",
        "fulfilment_forecast": "t3_fulfilment_cohort",
        "review_loop_dynamics": "t3_next_review_loop",
    }
    family = family_aliases.get(family_raw, family_raw)
    cutoff_date = str(task.get("as_of") or task.get("cutoff_date") or "")
    cutoff_d = parse_iso_date(cutoff_date)

    # 1. Citation existence & workspace provenance (zero tolerance for fabricated/truncated IDs)
    checks_run.append("citation_provenance")
    cits = prediction.get("citations")
    if not isinstance(cits, list) or not cits:
        violations.append(
            "Citation provenance violation: `citations` must be a non-empty list of workspace record IDs."
        )
    else:
        cit_check = verify_citations([str(c) for c in cits], sandbox_dir)
        invalid = cit_check.get("invalid") or cit_check.get("fabricated_citations") or []
        if invalid:
            violations.append(
                f"Citation provenance violation: {len(invalid)} citation(s) do not exist in this workspace: "
                f"{invalid[:5]}. Replace them with exact `canonical_id` or `native_id` values present in the JSONL files."
            )

    # 2. Family-specific executable invariants (strictly aligned with actual JSON schemas)
    if family == "t3_fulfilment_cohort":
        checks_run.append("probabilistic_fill_bounds")
        p_comp = prediction.get("completion_probability")
        e_fill = prediction.get("expected_fill_rate_at_due")
        pred_comp = prediction.get("predicted_complete")
        if not isinstance(p_comp, (int, float)) or isinstance(p_comp, bool):
            violations.append("Missing or non-numeric `completion_probability` (expected float in [0, 1]).")
        if not isinstance(e_fill, (int, float)) or isinstance(e_fill, bool):
            violations.append(
                "Missing or non-numeric `expected_fill_rate_at_due` (expected float in [0, 1])."
            )
        if (
            isinstance(p_comp, (int, float))
            and not isinstance(p_comp, bool)
            and isinstance(e_fill, (int, float))
            and not isinstance(e_fill, bool)
        ):
            p_f = float(p_comp)
            e_f = float(e_fill)
            if not (0.0 <= p_f <= 1.0):
                violations.append(f"Probability out of bounds: completion_probability={p_f} not in [0, 1].")
            if not (0.0 <= e_f <= 1.0):
                violations.append(
                    f"Expected fill rate out of bounds: expected_fill_rate_at_due={e_f} not in [0, 1]."
                )
            # Mathematical identity: for any fill fraction F in [0, 1], P(F = 1) <= E[F]
            if p_f > e_f + 0.02:
                violations.append(
                    f"Mathematical probability contradiction: completion_probability ({p_f:.3f}) > "
                    f"expected_fill_rate_at_due ({e_f:.3f}). For any bounded fill fraction F in [0, 1], P(F=1) <= E[F] must hold."
                )
            if isinstance(pred_comp, bool):
                if pred_comp and p_f < 0.45:
                    violations.append(
                        f"Direction inconsistency: predicted_complete=true but completion_probability={p_f:.3f} < 0.45."
                    )
                if (not pred_comp) and p_f > 0.55:
                    violations.append(
                        f"Direction inconsistency: predicted_complete=false but completion_probability={p_f:.3f} > 0.55."
                    )

    elif family == "t3_next_review_loop":
        checks_run.append("review_loop_invariants")
        raw_action = prediction.get("next_decision_action")
        next_action = normalize_action(raw_action)
        will_defer = prediction.get("will_be_deferred_on_next_review")
        next_date = parse_iso_date(prediction.get("next_review_date"))
        curr_round = prediction.get("current_round")

        if not next_action or next_action not in _VALID_REVIEW_ACTIONS:
            violations.append(
                f"Invalid `next_decision_action` ({raw_action!r}); expected one of {sorted(_VALID_REVIEW_ACTIONS)}."
            )
        if not isinstance(will_defer, bool):
            violations.append("Missing or non-boolean `will_be_deferred_on_next_review`.")
        if not isinstance(curr_round, int) or isinstance(curr_round, bool) or curr_round < 0:
            violations.append(f"Invalid `current_round` ({curr_round!r}); expected non-negative integer.")
        if next_action == "approve" and will_defer is True:
            violations.append(
                "Logical contradiction: `next_decision_action` is `approve` while "
                "`will_be_deferred_on_next_review` is `true`. An approved order cannot be deferred on the same review."
            )
        if next_date is None:
            violations.append(
                f"Missing or unparseable `next_review_date` ({prediction.get('next_review_date')!r}); expected YYYY-MM-DD."
            )
        elif cutoff_d is not None and next_date < cutoff_d:
            violations.append(
                f"Temporal violation: `next_review_date` ({next_date.isoformat()}) is earlier than cutoff_date ({cutoff_date})."
            )

    elif family == "t3_uncertainty_policy":
        checks_run.append("focal_po_supply_exclusion")
        eff_supply = prediction.get("effective_supply")
        reorder_target = prediction.get("reorder_target")
        if not isinstance(eff_supply, (int, float)) or isinstance(eff_supply, bool) or float(eff_supply) < 0:
            violations.append(f"Invalid `effective_supply` ({eff_supply!r}); expected non-negative number.")
        if (
            not isinstance(reorder_target, (int, float))
            or isinstance(reorder_target, bool)
            or float(reorder_target) < 0
        ):
            violations.append(f"Invalid `reorder_target` ({reorder_target!r}); expected non-negative number.")
        focus_pos = world_model.get("_focus_po_ids") or []
        supply_items = (world_model.get("supply_snapshot") or {}).get("items") or {}
        if isinstance(eff_supply, (int, float)) and not isinstance(eff_supply, bool) and focus_pos:
            eff_val = float(eff_supply)
            for item_info in supply_items.values():
                for po in item_info.get("active_competing_pos") or []:
                    if po.get("po_id") in focus_pos:
                        focal_qty = float(po.get("remaining_qty") or 0.0)
                        rel = float(item_info.get("released_stock") or 0.0)
                        all_active = float(item_info.get("active_competing_po_qty") or 0.0)
                        with_self = rel + all_active
                        without_self = rel + max(0.0, all_active - focal_qty)
                        if (
                            focal_qty > 0
                            and abs(eff_val - with_self) <= 0.5
                            and abs(with_self - without_self) > 1.0
                        ):
                            violations.append(
                                f"Supply accounting violation: effective_supply={eff_val} appears to include the focal PO "
                                f"{po['po_id']} (qty={focal_qty}) as its own competing supply. Excluding the focal PO yields "
                                f"released ({rel}) + other active open POs ({all_active - focal_qty}) = {without_self}."
                            )

    elif family == "t3_flip_triage":
        checks_run.append("triage_action_legality")
        raw_action = prediction.get("action")
        action = normalize_action(raw_action)
        if not action or action not in _VALID_TRIAGE_ACTIONS:
            violations.append(
                f"Invalid `action` ({raw_action!r}); expected a valid operational action from {sorted(_VALID_TRIAGE_ACTIONS)}."
            )
        if action == "chase_supplier" and ocel_kg is not None:
            if not ocel_kg.is_table_visible("erp/Purchase_Order.jsonl"):
                violations.append(
                    "Action legality violation: recommended `chase_supplier` when no Purchase_Order records are visible to this role."
                )

    repair_prompt = ""
    if violations:
        bullet_list = "\n".join(f"- {v}" for v in violations)
        repair_prompt = (
            "=== AutoHarness Verifier Counterexample Feedback ===\n"
            "Your previous JSON answer failed deterministic workspace verification checks:\n"
            f"{bullet_list}\n\n"
            "Re-verify directly against the workspace JSONL files (records <= cutoff_date), fix every "
            "violation above, and return a corrected JSON response matching the exact output schema.\n"
        )

    return VerificationResult(
        passed=len(violations) == 0,
        violations=violations,
        checks_run=checks_run,
        repair_prompt=repair_prompt,
    )
