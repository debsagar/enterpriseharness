"""Direct OpenRouter bare-LLM + EnterpriseHarness runner (zero Codex CLI confounding).

Provides ONE shared OpenAI-compatible tool-calling loop over OpenRouter so:
- Arm 1 (``bare``): Bare LLM + minimal workspace tools (``list_files``, ``read_file``, ``run_python``, ``submit_answer``)
- Arm 2 (``harness``): Identical loop, tools, and cumulative turn/token/USD budget +
  OCEL 2.0 Temporal KG + Event-Clock World Model brief + AutoHarness ``verify_prediction()``
  counterexample feedback inside the same budget.
- Arm 2b (``harness_generic``): Same as Arm 2 with ``enable_domain_analyzers=False``.

CLI entrypoint:
    PYTHONPATH=src python3 -m enterpriseharness.runners.openrouter \
      --model openai/gpt-6.3-astra --arm harness ...
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from enterpriseharness.ocel_kg import TemporalOCELGraph
from enterpriseharness.runners.codex_cli import build_base_prompt, execute_benchmark_run, resolve_schema_path

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
_KEY_RE = re.compile(r"sk-or-v1-[A-Za-z0-9_-]{20,}")
_MAX_TOOL_CHARS = 8000


def resolve_openrouter_api_key() -> str:
    """Resolve OpenRouter API key from env or local config without printing it."""
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key
    candidates = [
        Path.home() / ".env",
        Path.home() / ".bashrc",
        Path.home() / ".profile",
        Path.home() / ".codex" / "config.toml",
        Path.home() / ".config" / "openrouter" / "api_key",
        Path("/data/enterprise/enterpriseengine/.env"),
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            m = _KEY_RE.search(p.read_text(encoding="utf-8", errors="ignore"))
            if m:
                return m.group(0)
    return ""


def _safe_resolve_under(sandbox_dir: Path, rel_path: str) -> Path | None:
    """Resolve ``rel_path`` strictly inside ``sandbox_dir`` (blocks ``../`` traversal)."""
    root = sandbox_dir.resolve()
    try:
        target = (root / rel_path).resolve()
    except OSError:
        return None
    if target == root or root in target.parents:
        return target
    return None


def _exec_tool(
    name: str,
    args: dict[str, Any],
    sandbox_dir: Path,
) -> str:
    """Execute one workspace tool strictly scoped to ``sandbox_dir``."""
    if name == "list_files":
        rows: list[str] = []
        for p in sorted(sandbox_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(sandbox_dir).as_posix()
                rows.append(f"{rel} ({p.stat().st_size} bytes)")
        out = "\n".join(rows) if rows else "(empty workspace)"
        return out[:_MAX_TOOL_CHARS]

    if name == "read_file":
        rel = str(args.get("path") or "").strip()
        start_line = max(1, int(args.get("start_line") or 1))
        max_lines = max(1, min(250, int(args.get("max_lines") or 120)))
        target = _safe_resolve_under(sandbox_dir, rel)
        if target is None or not target.is_file():
            return f"ERROR: file not found or outside workspace: {rel!r}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        chunk = lines[start_line - 1 : start_line - 1 + max_lines]
        header = f"# {rel} lines {start_line}-{start_line + len(chunk) - 1} of {len(lines)}\n"
        return (header + "\n".join(chunk))[:_MAX_TOOL_CHARS]

    if name == "run_python":
        code = str(args.get("code") or "")
        # Only the selected task is visible. Never fall back to host Python.
        try:
            proc = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "--network=none",
                    "--read-only",
                    "--user=65534:65534",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--pids-limit=32",
                    "--memory=512m",
                    "--cpus=1",
                    "--log-driver=none",
                    "--mount",
                    f"type=bind,src={sandbox_dir.resolve()},dst=/workspace,readonly",
                    "--workdir=/workspace",
                    "python:3.12-slim",
                    "timeout",
                    "-k",
                    "1",
                    "20",
                    "python",
                    "-IB",
                    "-c",
                    code,
                ],
                capture_output=True,
                text=True,
                timeout=30,
                errors="replace",
                check=False,
            )
            if proc.returncode in (124, 137):
                return "ERROR: isolated Python timed out or exceeded memory"
            if proc.returncode:
                return f"ERROR: isolated Python exited {proc.returncode}: {proc.stderr}"[:_MAX_TOOL_CHARS]
            combined = (proc.stdout or "") + (f"\nSTDERR:\n{proc.stderr}" if proc.stderr else "")
            return (combined.strip() or "(no output)")[:_MAX_TOOL_CHARS]
        except subprocess.TimeoutExpired:
            return "ERROR: isolated Python timed out"
        except OSError as exc:
            return f"ERROR: isolated Python unavailable: {exc}"

    return f"ERROR: unknown tool {name!r}"


def _build_tools_spec(schema: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List all files and byte sizes inside the current role-scoped workspace.",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a slice of lines from a file inside the current workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative path inside workspace"},
                        "start_line": {"type": "integer", "minimum": 1, "default": 1},
                        "max_lines": {"type": "integer", "minimum": 1, "maximum": 250, "default": 120},
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Run a read-only Python 3 snippet with cwd set to the current workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_answer",
                "description": "Submit the final structured JSON answer strictly conforming to the task schema.",
                "parameters": schema,
            },
        },
    ]


def prompt_cache_options(model: str) -> dict[str, Any]:
    """One sticky route per conversation. Never reuse a generated answer."""
    options: dict[str, Any] = {"session_id": uuid4().hex}
    if model.removeprefix("~").startswith("anthropic/claude-"):
        options["cache_control"] = {"type": "ephemeral"}
    return options


def _default_openrouter_call(payload: dict[str, Any], api_key: str, timeout_s: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    last_exc: Exception | None = None
    for attempt in range(4):
        req = urllib.request.Request(
            OPENROUTER_CHAT_URL,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/debsagar/enterpriseharness",
                "X-Title": "EnterpriseHarness",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
            last_exc = RuntimeError(f"OpenRouter HTTP {exc.code}: {err_body}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(min(15.0, 2.0 * (2**attempt)))
                continue
            raise last_exc from exc
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt < 3:
                time.sleep(min(10.0, 1.5 * (2**attempt)))
                continue
            raise
    assert last_exc is not None
    raise last_exc


class OpenRouterRunner:
    """Shared direct OpenRouter runner supporting ``bare``, ``harness``, and ``harness_generic`` arms."""

    def __init__(
        self,
        *,
        model: str,
        arm: str = "bare",
        schemas_dir: Path | None = None,
        api_key: str | None = None,
        max_turns: int = 16,
        max_input_tokens: int = 200_000,
        max_output_tokens: int = 16_000,
        max_cost_usd: float = 2.0,
        timeout_s: int = 300,
        reasoning_effort: str | None = None,
        provider_only: list[str] | None = None,
        brief_max_chars: int = 4500,
        dry_run: bool = False,
        chat_fn: Callable[[dict[str, Any], str, int], dict[str, Any]] | None = None,
    ) -> None:
        if arm not in ("bare", "harness", "harness_generic"):
            raise ValueError(f"Unknown arm: {arm!r}")
        self.model = model
        self.arm = arm
        self.name = f"openrouter-{arm}"
        self.schemas_dir = schemas_dir or Path("schemas")
        self.api_key = api_key if api_key is not None else resolve_openrouter_api_key()
        self.max_turns = max_turns
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.max_cost_usd = max_cost_usd
        self.timeout_s = timeout_s
        self.reasoning_effort = reasoning_effort
        self.provider_only = provider_only
        self.brief_max_chars = brief_max_chars
        self.dry_run = dry_run
        self.chat_fn = chat_fn or _default_openrouter_call

    def solve(self, sandbox_dir: Path, task: dict[str, Any], out_dir: Path) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_path = out_dir / "prediction.json"
        if pred_path.exists():
            pred_path.unlink()

        if not sandbox_dir.exists():
            raise FileNotFoundError(f"Sandbox directory missing: {sandbox_dir}")

        schema_path = resolve_schema_path(task, self.schemas_dir)
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        base_prompt = build_base_prompt(task)

        cutoff_date = str(task.get("as_of") or task.get("cutoff_date") or "")
        ocel_kg: TemporalOCELGraph | None = None
        world_model: dict[str, Any] = {}
        user_prompt = base_prompt

        if self.arm in ("harness", "harness_generic"):
            from enterpriseharness.harness import EnterpriseHarness
            from enterpriseharness.verifier import verify_prediction

            harness = EnterpriseHarness(
                model=self.model,
                schemas_dir=self.schemas_dir,
                brief_max_chars=self.brief_max_chars,
                enable_domain_analyzers=(self.arm == "harness"),
            )
            store = harness.fit(sandbox_dir, cutoff_date)
            ocel_kg = store.world_model.get("_ocel_kg")
            world_model = store.world_model
            brief = harness.build_world_model_brief(task, store=store, max_chars=self.brief_max_chars)
            user_prompt = harness.build_augmented_prompt(task, brief)
            (out_dir / "event_clock_brief.txt").write_text(brief + "\n", encoding="utf-8")
            serializable_wm = {k: v for k, v in world_model.items() if not k.startswith("_")}
            (out_dir / "world_model.json").write_text(
                json.dumps(serializable_wm, indent=2) + "\n", encoding="utf-8"
            )

        (out_dir / "prompt.txt").write_text(user_prompt, encoding="utf-8")

        if self.dry_run:
            transcript = {
                "total_tool_calls": 0,
                "elapsed_s": 0.0,
                "usage": {
                    "input_tokens": 0,
                    "cached_input_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_output_tokens": 0,
                },
                "cost_usd": 0.0,
                "dry_run": True,
                "tool_calls": [],
            }
            (out_dir / "tool_transcript.json").write_text(
                json.dumps(transcript, indent=2) + "\n", encoding="utf-8"
            )
            return {
                "task_id": str(task["task_id"]),
                "prediction": None,
                "tool_transcript": transcript,
                "elapsed_s": 0.0,
                "exit_code": 0,
                "dry_run": True,
            }

        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY not found in environment or local config.")

        tools = _build_tools_spec(schema)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an enterprise analyst operating inside a role-scoped, cutoff-enforced workspace. "
                    "Inspect the files with list_files, read_file, or run_python, then call submit_answer with "
                    "a strict JSON object matching the required schema and citing exact workspace record IDs. "
                    f"You have at most {self.max_turns} turns total; keep Python inspections concise and "
                    "always call submit_answer before your turns run out."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        t0 = time.monotonic()
        total_in = 0
        total_cached = 0
        total_out = 0
        total_reason = 0
        total_cost = 0.0
        tool_calls_log: list[dict[str, Any]] = []
        verifier_history: list[dict[str, Any]] = []
        prediction: dict[str, Any] | None = None
        provider_used: str | None = None
        error_msg: str | None = None
        repairs_used = 0
        max_repairs = 1 if self.arm in ("harness", "harness_generic") else 0

        cache = prompt_cache_options(self.model)
        for turn in range(1, self.max_turns + 1):
            if (time.monotonic() - t0) >= self.timeout_s:
                error_msg = f"timeout_after_{self.timeout_s}s"
                break
            if (
                total_in >= self.max_input_tokens
                or total_out >= self.max_output_tokens
                or total_cost >= self.max_cost_usd
            ):
                error_msg = "budget_exhausted"
                break

            req_payload: dict[str, Any] = {
                **cache,
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
            }
            if self.reasoning_effort:
                req_payload["reasoning"] = {"effort": self.reasoning_effort}
            if self.provider_only:
                req_payload["provider"] = {
                    "only": list(self.provider_only),
                    "allow_fallbacks": False,
                    "require_parameters": True,
                }

            try:
                resp = self.chat_fn(req_payload, self.api_key, min(120, self.timeout_s))
            except Exception as exc:
                error_msg = str(exc)
                break

            provider_used = str(resp.get("provider") or provider_used or "")
            usage = resp.get("usage") or {}
            total_in += int(usage.get("prompt_tokens") or 0)
            total_out += int(usage.get("completion_tokens") or 0)
            p_det = usage.get("prompt_tokens_details") or {}
            c_det = usage.get("completion_tokens_details") or {}
            total_cached += int(p_det.get("cached_tokens") or 0)
            total_reason += int(c_det.get("reasoning_tokens") or 0)
            total_cost += float(usage.get("cost") or 0.0)

            choices = resp.get("choices") or []
            if not choices:
                error_msg = "empty_choices"
                break
            msg = choices[0].get("message") or {}
            messages.append(msg)

            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                # Try parsing final JSON directly from assistant text if model skipped submit_answer
                content = str(msg.get("content") or "").strip()
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict):
                        prediction = parsed
                        break
                except json.JSONDecodeError:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Please call the `submit_answer` tool with your final JSON answer.",
                        }
                    )
                    continue

            submitted = False
            for tc in tcalls:
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}

                if fn_name == "submit_answer":
                    if self.arm in ("harness", "harness_generic"):
                        ver = verify_prediction(parsed_args, task, sandbox_dir, world_model, ocel_kg=ocel_kg)
                        verifier_history.append({"turn": turn, **ver.to_dict()})
                        if not ver.passed and repairs_used < max_repairs:
                            repairs_used += 1
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.get("id", f"tc_{turn}"),
                                    "content": ver.repair_prompt,
                                }
                            )
                            continue
                    prediction = parsed_args
                    submitted = True
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id", f"tc_{turn}"),
                            "content": "Answer accepted.",
                        }
                    )
                    break

                result_txt = _exec_tool(fn_name, parsed_args, sandbox_dir)
                tool_calls_log.append(
                    {"turn": turn, "tool": fn_name, "args": parsed_args, "output_len": len(result_txt)}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"tc_{turn}"),
                        "content": result_txt,
                    }
                )

            if submitted:
                break

            if turn == self.max_turns - 1:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "FINAL TURN WARNING: You have 1 turn remaining. "
                            "You MUST call `submit_answer` now with your complete JSON answer."
                        ),
                    }
                )

        elapsed = round(time.monotonic() - t0, 2)
        if prediction is not None:
            pred_path.write_text(json.dumps(prediction, indent=2) + "\n", encoding="utf-8")

        transcript = {
            "total_tool_calls": len(tool_calls_log),
            "elapsed_s": elapsed,
            "provider": provider_used,
            "cost_usd": round(total_cost, 6),
            "error": error_msg,
            "usage": {
                "input_tokens": total_in,
                "cached_input_tokens": total_cached,
                "output_tokens": total_out,
                "reasoning_output_tokens": total_reason,
            },
            "tool_calls": tool_calls_log,
            "verifier_history": verifier_history,
        }
        (out_dir / "tool_transcript.json").write_text(
            json.dumps(transcript, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "verifier_log.json").write_text(
            json.dumps(verifier_history, indent=2) + "\n", encoding="utf-8"
        )

        return {
            "task_id": str(task["task_id"]),
            "prediction": prediction,
            "tool_transcript": transcript,
            "elapsed_s": elapsed,
            "exit_code": 0 if prediction is not None else 1,
            "error": error_msg,
            "dry_run": False,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run OpenRouter bare-LLM or EnterpriseHarness benchmark.")
    ap.add_argument("--model", required=True, help="OpenRouter model slug, e.g. openai/gpt-6.3-astra")
    ap.add_argument("--arm", choices=["bare", "harness", "harness_generic"], default="bare")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--max-cost-usd", type=float, default=2.0)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--provider-only", nargs="*", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--tasks-file", type=Path, required=True)
    ap.add_argument("--answer-key", type=Path, required=True)
    ap.add_argument("--sandboxes-dir", type=Path, required=True)
    ap.add_argument("--schemas-dir", type=Path, required=True)
    ap.add_argument("--traces-dir", type=Path, required=True)
    args = ap.parse_args()

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_model = args.model.replace("/", "_").replace(":", "_")
    run_id = args.run_id or f"openrouter-{args.arm}-{safe_model}-{ts}"

    runner = OpenRouterRunner(
        model=args.model,
        arm=args.arm,
        schemas_dir=args.schemas_dir,
        max_turns=args.max_turns,
        max_cost_usd=args.max_cost_usd,
        timeout_s=args.timeout,
        reasoning_effort=args.reasoning_effort,
        provider_only=args.provider_only,
        dry_run=args.dry_run,
    )
    execute_benchmark_run(
        runner=runner,
        tasks_file=args.tasks_file,
        answer_key=args.answer_key,
        sandboxes_dir=args.sandboxes_dir,
        traces_dir=args.traces_dir,
        run_id=run_id,
        task_filter=args.tasks,
        workers=args.workers,
        timeout_s=args.timeout,
        dry_run=args.dry_run,
        extra_meta={
            "arm": args.arm,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "provider_only": args.provider_only,
        },
    )


if __name__ == "__main__":
    main()
