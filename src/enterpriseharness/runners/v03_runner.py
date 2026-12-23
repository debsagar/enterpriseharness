"""Live world-model executor with mandatory evidence, schema, budget, and authority checks."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import asdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..outer_loop import OuterLoopEvolver
from ..replay_verifier import TextEventReplayVerifier
from ..wm_artifact import WorldModelArtifact, build_artifact
from ..wm_tools import WorldModelToolkit, _date_allowed
from .openrouter import (
    _build_tools_spec,
    _default_openrouter_call,
    _exec_tool,
    prompt_cache_options,
    resolve_openrouter_api_key,
)


def _safe_slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip())
    return cleaned[:48] or "default"


def _snapshot_hash(snapshots_by_day: dict[str, list[Any]], cutoff_date: str) -> str:
    eligible = {d: snapshots_by_day[d] for d in sorted(snapshots_by_day.keys()) if str(d)[:10] <= cutoff_date}
    blob = json.dumps(eligible, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_or_load_evolved_artifact(
    wm,
    snapshots_by_day,
    role: str,
    cutoff_date: str,
    cache_dir: str | Path,
    proposer_fn=None,
    *,
    proposer_id: str = "default",
    min_window_support: int = 1,
) -> tuple[WorldModelArtifact, dict[str, Any]]:
    """Pure, isolated cache keyed by (role, cutoff, source_hash, snapshot_hash, proposer_id)."""
    if not role.strip() or Path(role).name != role or not wm.cutoff or wm.cutoff.isoformat() != cutoff_date:
        raise ValueError("Invalid role or mismatched workspace cutoff")

    base_v1 = build_artifact(wm, role=role, version=1)
    src_hash = base_v1.source_hash
    snap_hash = _snapshot_hash(snapshots_by_day or {}, cutoff_date)
    pid = _safe_slug(
        proposer_id if proposer_id != "default" else ("det" if proposer_fn is None else "custom")
    )

    root = Path(cache_dir)
    dest = root / f"{role}__{cutoff_date}__{src_hash[:12]}__{snap_hash[:12]}__{pid}"
    if not dest.exists():
        verifier = TextEventReplayVerifier()
        evolver = OuterLoopEvolver(
            proposer_fn=proposer_fn,
            evaluator=verifier,
            evidence_matcher=verifier.match_evidence,
            min_window_support=min_window_support,
        )
        artifact, report = evolver.run_cycle(base_v1, snapshots_by_day, role=role, cutoff_date=cutoff_date)
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            artifact.save(stage)
            meta_payload = asdict(report)
            meta_payload["source_hash"] = src_hash
            meta_payload["snapshot_hash"] = snap_hash
            meta_payload["proposer_id"] = pid
            (stage / "cycle.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    meta = json.loads((dest / "cycle.json").read_text(encoding="utf-8"))
    artifact = WorldModelArtifact.load(dest / f"wm_v{int(meta['to_version'])}.json")
    if (artifact.role, artifact.cutoff_date, artifact.source_hash) != (role, cutoff_date, src_hash):
        raise ValueError("Cache scope or source_hash mismatch")
    return artifact, meta


def _index(tk: WorldModelToolkit) -> str:
    def compact(items: list[str], limit: int) -> str:
        value = ", ".join(items) or "none"
        raw = value.encode()
        return value if len(raw) <= limit else raw[:limit].decode(errors="ignore") + "…"

    rules = tk._active_rules_merged(tk.artifact)[:16]
    rule_lines: list[str] = []
    used = 0
    for r in rules:
        line = f"- [{r['rule_id']}] {r['text']}"
        if used + len(line) + 1 > 4000:
            break
        rule_lines.append(line)
        used += len(line) + 1
    rules_block = "\n".join(rule_lines) if rule_lines else "none"

    actions = [
        a.name
        for a in tk.artifact.actions
        if not a.retired
        and _date_allowed(a.learned_at, tk.wm.cutoff, require_date=False)
        and _date_allowed(a.valid_from, tk.wm.cutoff, require_date=False)
    ]
    hidden = sorted(tk.wm.hidden_or_empty_tables | set(tk.artifact.hidden_tables))
    lines = [
        "Learned Rules (observational & partial — advisory only; absence of a rule means unknown, "
        "and direct workspace case evidence always takes precedence):",
        rules_block,
    ]
    if actions:
        lines.append("Known Actions: " + compact(actions, 500))
    lines.append("UNKNOWN (hidden) tables: " + compact(hidden, 350))
    return "\n".join(lines)


def _validate_required_schema(candidate: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    required = schema.get("required") or []
    return [k for k in required if k not in candidate or candidate[k] is None]


def _gate(
    tk: WorldModelToolkit,
    answer: dict[str, Any],
    schema: dict[str, Any],
    *,
    action_field: str | None = None,
    target_entity_id: str | None = None,
    prior_denied_actions: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    missing = _validate_required_schema(answer, schema)
    if missing:
        return {"error": "schema_missing_fields", "missing_fields": missing}

    required_keys = set(schema.get("required") or [])
    requires_citations = bool(required_keys & {"citations", "cited_ids", "evidence_ids"})
    ids = answer.get("citations", answer.get("cited_ids", answer.get("evidence_ids", [])))
    check: dict[str, Any] = {}
    if requires_citations or ids:
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i.strip() for i in ids):
            return {"error": "invalid_citations", "message": "Provide non-empty real workspace record IDs."}
        check["citations"] = tk.wm.verify_citations(ids)
        if not check["citations"]["ok"]:
            return {**check, "error": "invalid_citations", "message": "Cite real workspace record IDs."}

    # Determine whether an action check is required.
    eff_action_field = action_field if action_field else ("action" if "action" in answer else None)
    eff_entity = target_entity_id or (
        str(answer.get("entity_id")).strip() if isinstance(answer.get("entity_id"), str) else None
    )

    if action_field is not None or (eff_action_field and eff_entity):
        raw_action = answer.get(eff_action_field) if eff_action_field else None
        if not isinstance(raw_action, str) or not raw_action.strip():
            return {**check, "error": "missing_action", "message": f"Field '{eff_action_field}' is required."}
        action = raw_action.strip()
        if not eff_entity:
            return {
                **check,
                "error": "missing_entity_id",
                "message": "Target entity_id required for action check.",
            }
        result = tk.wm_check_action(action, eff_entity)
        check["action"] = result
        check["action_allowed"] = result.get("allowed", "unknown")
        deny_key = (action.lower(), eff_entity.lower())
        if prior_denied_actions and deny_key in prior_denied_actions:
            return {
                **check,
                "error": "action_denied",
                "previously_denied": True,
                "violations": result.get("violations", []),
            }
        if result.get("allowed") == "no":
            if prior_denied_actions is not None:
                prior_denied_actions.add(deny_key)
            return {**check, "error": "action_denied", "violations": result.get("violations", [])}

    return check


def _truncate_json(obj: Any, max_chars: int) -> str:
    text = json.dumps(obj, default=str)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"... [truncated {len(text) - max_chars} chars]"


def _append_jsonl(path: Path | None, row: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def _extract_json_object(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def run_v03_task(
    task_prompt: str,
    wm,
    artifact: WorldModelArtifact,
    role: str,
    model: str,
    output_schema: dict[str, Any] | None = None,
    max_turns: int = 16,
    temperature: float | None = None,
    chat_fn=None,
    fork_runner=None,
    *,
    action_field: str | None = None,
    target_entity_id: str | None = None,
    brief_query: str | None = None,
    include_brief: bool = True,
    max_cost_usd: float = 1.0,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    timeout_s: int = 120,
    max_wall_s: float = 900.0,
    max_tool_chars: int = 12000,
    max_submit_retries: int = 2,
    transcript_path: Path | None = None,
    workspace_dir: Path | None = None,
    require_workspace: bool = False,
) -> dict[str, Any]:
    """Run one task using live WorldModelToolkit tools + optional workspace tools + mandatory gate."""
    if not role.strip() or not wm.cutoff:
        raise ValueError("Role and workspace cutoff_date are required")
    if artifact.role != role or date.fromisoformat(artifact.cutoff_date) > wm.cutoff:
        raise ValueError("Artifact outside executor scope")
    if artifact.cutoff_date == wm.cutoff.isoformat():
        expected_hash = build_artifact(wm, role=role, version=1).source_hash
        if artifact.source_hash and artifact.source_hash != expected_hash:
            raise ValueError("Artifact source_hash does not match workspace")

    tk = WorldModelToolkit(wm, role=role, artifact=artifact, fork_runner=fork_runner)
    schema = output_schema or {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "action": {"type": "string"},
            "entity_id": {"type": "string"},
        },
        "required": ["answer", "citations"],
    }
    has_action_controls = bool(artifact.actions or artifact.invariants)
    wm_tools = [
        t
        for t in tk.tool_schemas()
        if not (t["function"]["name"] == "wm_fork_simulate" and fork_runner is None)
        and not (t["function"]["name"] == "wm_check_action" and not has_action_controls)
    ]
    ws_tools = (
        [t for t in _build_tools_spec(schema) if t["function"]["name"] != "submit_answer"]
        if workspace_dir is not None
        else []
    )
    tools = (
        wm_tools
        + ws_tools
        + [
            {
                "type": "function",
                "function": {
                    "name": "submit_answer",
                    "description": "Submit the final structured answer with verified workspace citations.",
                    "parameters": schema,
                },
            }
        ]
    )
    if require_workspace:
        if workspace_dir is None or not workspace_dir.is_dir():
            raise ValueError("Required workspace unavailable")
        missing = {"list_files", "read_file", "run_python", "submit_answer"} - {
            tool["function"]["name"] for tool in tools
        }
        if missing:
            raise ValueError(f"Missing required workspace tools: {sorted(missing)}")
    ws_hint = (
        " You also have list_files, read_file, and run_python to inspect raw workspace files and run exact arithmetic."
        if workspace_dir is not None
        else ""
    )
    user_content = task_prompt
    if include_brief and hasattr(wm, "build_brief"):
        brief = wm.build_brief(brief_query or task_prompt, max_chars=3800)
        if brief:
            user_content = (
                f"{brief}\n\nNote: Brief auto-generated strictly from workspace records <= cutoff_date. "
                f"Verify details with wm_* or workspace tools and cite exact record IDs.\n\n---\n\n{task_prompt}"
            )
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": _index(tk)
            + f"\n\nAct as role={role}. Query the wm_* tools (wm_timeline, wm_ledger, wm_joins, "
            "wm_predict_next, wm_read_record) to verify facts, ledgers, and timelines."
            + ws_hint
            + f" You have at most {max_turns} turns total; always call submit_answer before turns run out, "
            "with real workspace record IDs in citations.",
        },
        {"role": "user", "content": user_content},
    ]
    key = resolve_openrouter_api_key() if chat_fn is None else ""
    chat = chat_fn or _default_openrouter_call
    options = prompt_cache_options(model)
    if reasoning_effort:
        options["reasoning"] = {"effort": reasoning_effort}
        options["provider"] = {"require_parameters": True}

    counts: Counter[str] = Counter()
    usage: Counter[str] = Counter()
    checks: list[dict[str, Any]] = []
    denied_actions: set[tuple[str, str]] = set()
    cost = 0.0
    answer = None
    status = "max_turns"
    error_detail: str | None = None
    t0 = time.monotonic()

    for turn in range(max_turns):
        if cost >= max_cost_usd:
            status = "budget_exceeded"
            break
        if (time.monotonic() - t0) >= max_wall_s:
            status = "timeout"
            break

        if turn and turn == max_turns - 1:
            messages.append(
                {
                    "role": "user",
                    "content": "Final turn next. Call submit_answer now with your best grounded answer and exact citations.",
                }
            )

        try:
            payload: dict[str, Any] = dict(
                model=model,
                messages=messages.copy(),
                tools=tools,
                **options,
            )
            if temperature is not None:
                payload["temperature"] = temperature
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            response = chat(payload, key, timeout_s)
            if not isinstance(response, dict) or response.get("error"):
                raise RuntimeError(f"API error response: {response}")
            stats = response.get("usage") or {}
            cost += float(stats.get("cost") or 0)
            for field, detail in (
                ("cached_tokens", "prompt_tokens_details"),
                ("reasoning_tokens", "completion_tokens_details"),
            ):
                usage[field] += int(stats.get(field) or (stats.get(detail) or {}).get(field) or 0)
            for field in ("prompt_tokens", "completion_tokens"):
                usage[field] += int(stats.get(field) or 0)
            message = response["choices"][0]["message"]
            if not isinstance(message, dict):
                raise ValueError("Malformed assistant message")
            calls = message.get("tool_calls") or []
            if not isinstance(calls, list) or any(
                not isinstance(c, dict) or not isinstance(c.get("function"), dict) for c in calls
            ):
                raise ValueError("Malformed tool calls")
        except Exception as exc:
            status = "error"
            error_detail = str(exc)
            _append_jsonl(transcript_path, {"turn": turn, "error": error_detail})
            break

        messages.append(message)
        _append_jsonl(transcript_path, {"turn": turn, "assistant": message, "cost_usd": round(cost, 8)})

        if not calls:
            plain = _extract_json_object(message.get("content") or "")
            if plain is not None:
                result = _gate(
                    tk,
                    plain,
                    schema,
                    action_field=action_field,
                    target_entity_id=target_entity_id,
                    prior_denied_actions=denied_actions,
                )
                checks.append(result)
                if "error" not in result:
                    answer = plain
                    status = "submitted"
                    break
                if len(checks) >= max_submit_retries:
                    status = "gate_rejected"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your JSON answer failed verification: {json.dumps(result, default=str)}. "
                            "Fix the issues and call submit_answer."
                        ),
                    }
                )
                continue
            messages.append({"role": "user", "content": "Call submit_answer with real citations to finish."})
            continue

        submitted = False
        for call in calls:
            fn = call.get("function") or {}
            name = str(fn.get("name") or "")
            args = fn.get("arguments", {})
            counts[name] += 1
            raw_ws_text: str | None = None
            if name in ("list_files", "read_file", "run_python") and workspace_dir is not None:
                try:
                    parsed_ws = json.loads(args) if isinstance(args, str) else (args or {})
                except json.JSONDecodeError as exc:
                    parsed_ws = None
                    result = {"error": "invalid_json_arguments", "detail": str(exc)}
                if parsed_ws is not None:
                    try:
                        raw_ws_text = str(
                            _exec_tool(name, parsed_ws if isinstance(parsed_ws, dict) else {}, workspace_dir)
                        )
                    except Exception as exc:
                        result = {"error": "tool_execution_error", "tool": name, "detail": str(exc)}
            elif name != "submit_answer":
                result = tk.dispatch(name, args)
            elif submitted:
                result = {"error": "Only one submission per turn."}
            else:
                submitted = True
                parse_err = None
                try:
                    candidate = json.loads(args) if isinstance(args, str) else args
                except json.JSONDecodeError as exc:
                    candidate = None
                    parse_err = str(exc)
                if parse_err is not None or not isinstance(candidate, dict):
                    result = {
                        "error": "invalid_json_arguments",
                        "message": f"submit_answer arguments must be a valid JSON object ({parse_err or 'not an object'}).",
                    }
                    cand_dict = {}
                else:
                    cand_dict = candidate
                    result = _gate(
                        tk,
                        cand_dict,
                        schema,
                        action_field=action_field,
                        target_entity_id=target_entity_id,
                        prior_denied_actions=denied_actions,
                    )
                checks.append(result)
                if "error" not in result:
                    answer = cand_dict
                    status = "submitted"
                elif len(checks) >= max_submit_retries:
                    status = "gate_rejected"
                else:
                    result["retry"] = "Fix the errors above and retry submit_answer."
            if raw_ws_text is not None:
                content = (
                    raw_ws_text
                    if len(raw_ws_text) <= max_tool_chars
                    else raw_ws_text[:max_tool_chars]
                    + f"... [truncated {len(raw_ws_text) - max_tool_chars} chars]"
                )
            else:
                content = _truncate_json(result, max_tool_chars)
            tool_msg = {
                "role": "tool",
                "tool_call_id": call.get("id", f"call_{turn}"),
                "content": content,
            }
            messages.append(tool_msg)
            _append_jsonl(
                transcript_path, {"turn": turn, "tool": name, "result_preview": tool_msg["content"][:500]}
            )

        if status != "max_turns":
            break
    usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return {
        "answer": answer,
        "status": status,
        "error": error_detail,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "role": role,
        "artifact_version": artifact.version,
        "artifact_source_hash": artifact.source_hash,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "transcript": messages,
        "tool_counts": dict(counts),
        "usage": dict(usage),
        "cost_usd": round(cost, 8),
        "gate_checks": checks,
    }
