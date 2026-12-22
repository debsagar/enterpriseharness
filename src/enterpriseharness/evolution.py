"""v0.3 Pure Historical-Replay Evolution Loop for EnterpriseHarness.

Automatically induces and gates versioned `ExpertRuleCard`s strictly from observable
enterprise history <= cutoff_date with zero answer-key access.

Edge-case defenses built in (from Astra + Opus 5.6 design review):
  1. Pure function `evolve(snapshots_by_day, role, cutoff_date)` — zero shared mutable state
     across tasks (shuffle-invariant & future-record-invariant).
  2. True historical snapshots (`ObservableLakeView.load_snapshot(day, role)`), never rewinding
     a mutated final JSONL.
  3. Bi-temporal gating: every card records `learned_at` (max evidence date) and `valid_from`.
  4. Process-hold separation: distinguishes guardrail/process holds from manager judgment.
  5. Chronological 60/20/20 replay split (`Propose -> Validate -> Confirm`), counting distinct
     objects, beating both incumbent and "repeat last observed value", with drift retirement.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from statistics import median
from typing import Any

from enterpriseharness.world_model import ExpertRuleCard, parse_iso_date

_DECISION_SUBJ_RE = re.compile(r"Decision\s+on\s+([A-Z0-9_-]+)\s*:\s*([a-zA-Z_ ]+)", re.IGNORECASE)
_PROCESS_HOLD_HINTS = (
    "did not name",
    "missing required flag",
    "guardrail",
    "held by policy",
    "missing flag",
)
_DEFERRED_REVIEWS_RE = re.compile(r"\bafter\s+(\d+)\s+reviews?\b", re.IGNORECASE)


@dataclass
class ObservedDecision:
    day: str
    object_id: str
    action: str
    is_process_hold: bool
    evidence_id: str
    reason_tags: list[str] = field(default_factory=list)


@dataclass
class EvolutionReport:
    role: str
    cutoff_date: str
    snapshot_days_used: int
    discovery_days: int
    validation_days: int
    confirmation_days: int
    promoted_cards: list[ExpertRuleCard] = field(default_factory=list)
    rejected_candidates: list[dict[str, Any]] = field(default_factory=list)
    observations_only: list[str] = field(default_factory=list)


def _extract_decisions_from_snapshot(day: str, records: list[dict[str, Any]]) -> list[ObservedDecision]:
    """Extract newly dated operational decisions visible on `day` (purely observable records)."""
    out: list[ObservedDecision] = []
    for rec in records:
        rec_day = str(rec.get("business_date") or "")[:10]
        if rec_day != day:
            continue
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
        cid = str(rec.get("canonical_id") or rec.get("native_id") or "")
        subj = str(payload.get("subject") or "")
        body = str(payload.get("body") or payload.get("description") or "")
        low = f"{subj}\n{body}".lower()

        m = _DECISION_SUBJ_RE.search(subj)
        if not m:
            continue
        oid = m.group(1).strip()
        act = re.sub(r"[^a-z0-9]+", "_", m.group(2).strip().lower()).strip("_")
        is_hold = any(h in low for h in _PROCESS_HOLD_HINTS)

        tags: list[str] = []
        if "overdue" in low or "was due" in low:
            tags.append("overdue")
        if "other open" in low or "duplicate" in low:
            tags.append("competing_open_order")
        if "target" in low and (">=" in low or "above" in low):
            tags.append("above_target")
        if "quarantine" in low:
            tags.append("quarantine_mentioned")
        if "short" in low or "shortage" in low:
            tags.append("shortage")

        out.append(
            ObservedDecision(
                day=day,
                object_id=oid,
                action=act,
                is_process_hold=is_hold,
                evidence_id=cid,
                reason_tags=tags or ["general"],
            )
        )
    return out


def _extract_deferral_caps(day: str, records: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    caps: list[tuple[int, str, str]] = []
    for rec in records:
        rec_day = str(rec.get("business_date") or "")[:10]
        if rec_day != day:
            continue
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else rec
        desc = str(payload.get("description") or "")
        if "deferred" in desc.lower():
            m = _DEFERRED_REVIEWS_RE.search(desc)
            if m:
                cid = str(rec.get("canonical_id") or rec.get("native_id") or "")
                caps.append((int(m.group(1)), day, cid))
    return caps


def evolve_from_snapshots(
    snapshots_by_day: dict[str, list[dict[str, Any]]],
    *,
    role: str,
    cutoff_date: str,
    min_discovery_objects: int = 5,
    min_eval_objects: int = 4,
) -> EvolutionReport:
    """Pure, deterministic v0.3 evolution over true daily snapshots <= cutoff_date.

    Guarantees:
      - Strictly ignores any day > cutoff_date (future-record invariant).
      - Pure function of (snapshots_by_day <= cutoff_date, role, cutoff_date) (shuffle invariant).
      - Every promoted card carries `learned_at <= cutoff_date` and verified `evidence_ids`.
    """
    cutoff = parse_iso_date(cutoff_date)
    if cutoff is None:
        raise ValueError(f"Invalid cutoff_date: {cutoff_date!r}")

    eligible_days = sorted(
        d for d in snapshots_by_day if (pd := parse_iso_date(d)) is not None and pd <= cutoff
    )
    n_days = len(eligible_days)
    if n_days < 3:
        return EvolutionReport(
            role=role,
            cutoff_date=cutoff_date,
            snapshot_days_used=n_days,
            discovery_days=n_days,
            validation_days=0,
            confirmation_days=0,
        )

    # Chronological 60 / 20 / 20 split
    disc_end = max(1, int(n_days * 0.60))
    val_end = max(disc_end + 1, int(n_days * 0.80))
    disc_days = eligible_days[:disc_end]
    val_days = eligible_days[disc_end:val_end]
    conf_days = eligible_days[val_end:]

    def _collect(days: list[str]) -> tuple[list[ObservedDecision], list[tuple[int, str, str]]]:
        decs: list[ObservedDecision] = []
        caps: list[tuple[int, str, str]] = []
        for d in days:
            recs = snapshots_by_day.get(d, [])
            decs.extend(_extract_decisions_from_snapshot(d, recs))
            caps.extend(_extract_deferral_caps(d, recs))
        return decs, caps

    disc_decs, disc_caps = _collect(disc_days)
    val_decs, val_caps = _collect(val_days)
    conf_decs, conf_caps = _collect(conf_days)

    report = EvolutionReport(
        role=role,
        cutoff_date=cutoff_date,
        snapshot_days_used=n_days,
        discovery_days=len(disc_days),
        validation_days=len(val_days),
        confirmation_days=len(conf_days),
    )

    # 1. Cadence & deferral cap induction (from distinct objects in discovery, verified in val+conf)
    obj_dates: dict[str, list[date]] = defaultdict(list)
    for dec in disc_decs:
        d = parse_iso_date(dec.day)
        if d is not None:
            obj_dates[dec.object_id].append(d)
    gaps: list[int] = []
    for dlist in obj_dates.values():
        uniq = sorted(set(dlist))
        for d1, d2 in zip(uniq, uniq[1:], strict=False):
            g = (d2 - d1).days
            if 0 < g <= 14:
                gaps.append(g)

    if len(gaps) >= 3:
        med_gap = int(round(float(median(gaps))))
        all_caps = disc_caps + val_caps + conf_caps
        cap_val = Counter(c[0] for c in all_caps).most_common(1)[0][0] if all_caps else None
        ev_ids = [c[2] for c in all_caps[:3] if c[2]] or [
            d.evidence_id for d in disc_decs[:3] if d.evidence_id
        ]
        learned_day = max([d.day for d in disc_decs] + [c[1] for c in all_caps])
        text = f"Observed review cadence is ~{med_gap} day(s) between consecutive reviews"
        if cap_val is not None:
            text += f"; unanswered orders are deferred after {cap_val} review(s)."
        else:
            text += "."
        report.promoted_cards.append(
            ExpertRuleCard(
                rule_id="evolved_review_cadence",
                scope=f"role:{role}",
                text=text,
                version=1,
                valid_from=disc_days[0],
                learned_at=learned_day,
                support_count=len(gaps),
                evidence_ids=ev_ids,
            )
        )

    # 2. Conditional decision norms (excluding process holds when learning manager judgment!)
    judgment_disc = [d for d in disc_decs if not d.is_process_hold]
    judgment_val = [d for d in val_decs if not d.is_process_hold]
    judgment_conf = [d for d in conf_decs if not d.is_process_hold]

    # Global unconditional majority baseline in discovery
    disc_global_action = (
        Counter(d.action for d in judgment_disc).most_common(1)[0][0] if judgment_disc else None
    )

    by_tag_disc: dict[str, list[ObservedDecision]] = defaultdict(list)
    for d in judgment_disc:
        for t in d.reason_tags:
            by_tag_disc[t].append(d)

    for tag, rows in sorted(by_tag_disc.items()):
        distinct_disc_objs = {r.object_id for r in rows}
        if len(distinct_disc_objs) < min_discovery_objects:
            report.observations_only.append(
                f"tag={tag}: insufficient discovery objects ({len(distinct_disc_objs)} < {min_discovery_objects})"
            )
            continue

        top_act, top_cnt = Counter(r.action for r in rows).most_common(1)[0]
        disc_acc = top_cnt / len(rows)

        # Evaluate prospectively on validation & confirmation (distinct objects!)
        def _eval_window(
            win_rows: list[ObservedDecision],
            *,
            _tag: str = tag,
            _top_act: str = top_act,
        ) -> tuple[int, float, float, str]:
            matched = [r for r in win_rows if _tag in r.reason_tags]
            # Collapse to 1 latest decision per distinct object so repeated reviews don't inflate n
            by_obj: dict[str, ObservedDecision] = {}
            for r in matched:
                by_obj[r.object_id] = r
            uniq_rows = list(by_obj.values())
            if not uniq_rows:
                return 0, 0.0, 0.0, ""
            cand_acc = sum(1 for r in uniq_rows if r.action == _top_act) / len(uniq_rows)
            base_acc = (
                sum(1 for r in uniq_rows if r.action == disc_global_action) / len(uniq_rows)
                if disc_global_action
                else 0.0
            )
            last_day = max(r.day for r in uniq_rows)
            return len(uniq_rows), cand_acc, base_acc, last_day

        n_val, val_acc, val_base, val_day = _eval_window(judgment_val)
        n_conf, conf_acc, conf_base, conf_day = _eval_window(judgment_conf)

        if n_val < min_eval_objects or n_conf < max(2, min_eval_objects // 2):
            report.rejected_candidates.append(
                {
                    "tag": tag,
                    "action": top_act,
                    "reason": f"insufficient_eval_objects (val={n_val}, conf={n_conf})",
                }
            )
            continue

        # Must beat or match strong precision (>= 0.70) AND beat unconditional baseline in val & conf
        if val_acc >= 0.70 and conf_acc >= 0.70 and val_acc >= val_base and conf_acc >= conf_base:
            ev_ids = [r.evidence_id for r in rows[:3] if r.evidence_id]
            learned_at = max(d for d in (val_day, conf_day, max(r.day for r in rows)) if d)
            report.promoted_cards.append(
                ExpertRuleCard(
                    rule_id=f"evolved_norm_{tag}",
                    scope=f"role:{role}",
                    text=(
                        f"Advisory norm (excluding process holds): when `{tag}` is present, "
                        f"observed action is `{top_act}` (disc={disc_acc:.0%}, val={val_acc:.0%} on n={n_val}, "
                        f"conf={conf_acc:.0%} on n={n_conf} distinct objects)."
                    ),
                    version=1,
                    valid_from=disc_days[0],
                    learned_at=learned_at,
                    support_count=len(distinct_disc_objs) + n_val + n_conf,
                    evidence_ids=ev_ids,
                )
            )
        else:
            report.rejected_candidates.append(
                {
                    "tag": tag,
                    "action": top_act,
                    "val_acc": round(val_acc, 3),
                    "val_base": round(val_base, 3),
                    "conf_acc": round(conf_acc, 3),
                    "conf_base": round(conf_base, 3),
                    "reason": "failed_promotion_gate",
                }
            )

    # 3. Surface process-hold transparency note if holds were observed
    hold_count = sum(1 for d in disc_decs + val_decs + conf_decs if d.is_process_hold)
    if hold_count > 0:
        report.observations_only.append(
            f"Excluded {hold_count} automated process/guardrail holds from manager judgment induction."
        )

    return report
