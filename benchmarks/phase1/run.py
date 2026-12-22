"""One checkpointed trial. A CLI bridge is a distinct condition from native stock Codex."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from benchmarks.phase1 import memory, tau
from enterpriseharness.runners.openrouter import (
    OpenRouterRunner,
    _default_openrouter_call,
    prompt_cache_options,
    resolve_openrouter_api_key,
)


class BridgeError(ValueError):
    """The CLI did not return a usable action for the external executor."""


def cli_message(engine, model, messages, tools, timeout):
    names = [tool["function"]["name"] for tool in tools]
    dispatch = "submit_answer" in names
    schema = {
        "type": "object",
        "properties": {"content": {"type": "string"}},
        "additionalProperties": False,
    }
    if names:
        schema["properties"].update(name={"type": "string", "enum": names}, arguments={"type": "object"})
    if dispatch:
        del schema["properties"]["content"]
        schema["required"] = ["name", "arguments"]
    elif not names:
        schema["required"] = ["content"]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "answer"
        if engine == "codex":
            cmd = [
                "codex",
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "--ignore-user-config",
                "--sandbox",
                "read-only",
                "-c",
                'web_search="disabled"',
                "-m",
                model,
                "-o",
                str(out),
            ]
            for flag in ("shell_tool", "apps", "plugins", "memories", "multi_agent"):
                cmd.extend(["--disable", flag])
            if dispatch:
                schema["properties"]["arguments"] = {
                    "type": "string",
                    "description": "JSON-encoded object of action arguments",
                }
                schema_path = Path(tmp) / "action.json"
                schema_path.write_text(json.dumps(schema))
                cmd.extend(["--output-schema", str(schema_path)])
            cmd.append("-")
        elif engine == "claude":
            cmd = [
                "claude",
                "-p",
                "--model",
                model,
                "--tools",
                "",
                "--strict-mcp-config",
                "--no-session-persistence",
                "--output-format",
                "json",
                "--json-schema",
                json.dumps(schema),
                "--setting-sources",
                "",
            ]
        else:
            raise ValueError(engine)
        prompt = (
            'Return just one JSON object: {"content":"reply"} or {"name":"tool","arguments":{...}}. Use only listed tools.\n'
            + json.dumps(dict(messages=messages, tools=tools))
        )
        if dispatch or engine == "claude":
            instructions = (
                "You emit ONE JSON action for an external benchmark executor. "
                "The executor, not your CLI, runs the named actions and returns observations in messages. "
                "These actions are available by emitting JSON even though they are not installed locally. "
                "Do not attempt local execution. Return the fields directly, never JSON inside content. "
            )
            if names:
                instructions += 'Request an action with {"name":"action_name","arguments":{...}}. '
            if dispatch:
                if engine == "codex":
                    instructions += "Encode the arguments object as a JSON string in the arguments field. "
                instructions += "Finish only via submit_answer."
            else:
                instructions += 'For a direct reply return {"content":"plain text"}.'
            prompt = instructions + "\n" + json.dumps(dict(messages=messages, actions=tools))
        result = subprocess.run(
            cmd, cwd=tmp, input=prompt, text=True, capture_output=True, timeout=timeout, check=True
        )
        if engine == "codex":
            obj = json.loads(out.read_text())
            if dispatch and isinstance(obj, dict) and isinstance(obj.get("arguments"), str):
                obj["arguments"] = json.loads(obj["arguments"])
        else:
            envelope = json.loads(result.stdout)
            obj = envelope.get("structured_output")
            if not isinstance(obj, dict):
                raise BridgeError("Claude Code did not return a structured action")
        if not isinstance(obj, dict) or (dispatch and "name" not in obj):
            raise BridgeError("Expected an external action")
        if "name" in obj:
            if obj["name"] not in {t["function"]["name"] for t in tools} or not isinstance(
                obj.get("arguments"), dict
            ):
                raise BridgeError("unknown tool or malformed arguments")
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{len(messages)}",
                        "type": "function",
                        "function": {"name": obj["name"], "arguments": json.dumps(obj["arguments"])},
                    }
                ],
            }
        if not isinstance(obj.get("content"), str):
            raise BridgeError("Expected a plain text reply")
        return {"role": "assistant", "content": obj["content"]}


class Client:
    def __init__(self, model, engine, log):
        self.model, self.engine, self.log = model, engine, log
        self.bridge_error = None
        self.multi_turn = False
        self.cache = prompt_cache_options(model) if model and engine == "api" else {}
        self.cost = 0 if engine == "api" else None

    def chat(self, payload, key, timeout):
        if self.engine == "api":
            response = _default_openrouter_call(payload, resolve_openrouter_api_key(), timeout)
            self.cost += float(response["usage"]["cost"])
        else:
            try:
                message = cli_message(
                    self.engine, self.model, payload["messages"], payload.get("tools", []), timeout
                )
            except (ValueError, subprocess.SubprocessError) as exc:
                # Some benchmark adapters catch provider errors and emit a failing grade.
                self.bridge_error = exc
                raise
            response = {"choices": [{"message": message}], "provider": self.engine}
        with self.log.open("a") as f:
            print(json.dumps({"engine": self.engine, "model": self.model, "response": response}), file=f)
        return response

    def __call__(self, messages, tools):
        payload = dict(model=self.model, messages=messages, temperature=0)
        # Single-shot memory questions and judges have no growing prefix to reuse.
        if self.multi_turn:
            payload.update(self.cache)
        if tools:
            payload["tools"] = tools
        return self.chat(payload, None, 120)["choices"][0]["message"]


def trial(root, b, index, arm, agent, aux, out, rep):
    if b == "memory":
        row = json.loads((root / "longmemeval/longmemeval_s.json").read_text())[index]
        prediction = memory.answer(row, arm, agent)
        (out / "answer.json").write_text(json.dumps(prediction))
        return memory.grade(row, prediction, aux)
    if b in ("airline", "retail"):
        agent.multi_turn = aux.multi_turn = True
        return tau.solve(b, index, arm, agent, aux)
    if b == "crm":
        from benchmarks.crmarena_pro import eval_crmarena as crm

        snapshot = root / "crmarena_pro/snapshot"
        env = crm.CRMSQLiteEnv(snapshot / "crmarena_b2b.sqlite")
        graph = (
            crm.TemporalOCELGraph.build_from_sandbox(snapshot / "crm", "2099-12-31")
            if arm == "harness"
            else None
        )
        result = crm.run_one_trial(
            task=json.loads(crm.DEFAULT_TASKS_FILE.read_text())[index],
            trial=rep,
            model=agent.model,
            arm=arm,
            env=env,
            ocel_kg=graph,
            api_key="injected",
            out_file=out / "grade.json",
            chat_fn=agent.chat,
        )
    elif b == "norvale":
        from enterpriseharness.runners.codex_cli import load_jsonl, run_and_grade_one

        base = root.parent / "benchmarks/type3_prospective"
        task = load_jsonl(base / "tasks/tasks.jsonl")[index]
        keys = {r["task_id"]: r for r in load_jsonl(base / "tasks/answer_key.jsonl")}
        runner = OpenRouterRunner(
            model=agent.model, arm=arm, schemas_dir=base / "schemas", api_key="injected", chat_fn=agent.chat
        )
        result = run_and_grade_one(runner, task, keys[task["task_id"]], base / "sandboxes", out)
    else:
        raise ValueError(b)
    if agent.bridge_error is not None:
        raise BridgeError("CLI action failed before grading") from agent.bridge_error
    return result["passed"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("benchmark", choices=["memory", "retail", "airline", "crm", "norvale"])
    p.add_argument("index", type=int)
    p.add_argument("arm", choices=["bare", "harness"])
    p.add_argument("model")
    p.add_argument("--engine", choices=["api", "codex", "claude"], default="api")
    p.add_argument("--aux", help="Separate API judge or simulated customer")
    p.add_argument("--rep", type=int, choices=range(4), default=0)
    p.add_argument("--live", action="store_true")
    a = p.parse_args()
    if not a.live or a.index < 0:
        p.error("requires --live and nonnegative index")
    if a.benchmark in ("memory", "retail", "airline") and not a.aux:
        p.error("requires --aux")
    if a.engine != "api" and a.arm != "bare":
        p.error("CLI bridges use the baseline observation interface")
    import hashlib

    config = {k: v for k, v in vars(a).items() if k not in ("root", "live")}
    out = a.root / "phase1/trials" / hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config))
    agent = Client(a.model, a.engine, out / "agent.jsonl")
    aux = Client(a.aux, "api", out / "aux.jsonl")
    passed = trial(a.root, a.benchmark, a.index, a.arm, agent, aux, out, a.rep)
    record = dict(**config, passed=passed, agent_usd=agent.cost, aux_usd=aux.cost)
    (out / "result.json").write_text(json.dumps(record))
    print(record)


if __name__ == "__main__":
    main()
