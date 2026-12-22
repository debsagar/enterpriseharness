import json
from types import SimpleNamespace

import pytest

from benchmarks.phase1 import memory, run, scorecard, tau


@pytest.mark.parametrize("arm", ["bare", "harness"])
def test_no_grade_metadata(arm):
    row = dict(
        answer="SECRET",
        answer_session_ids=["SECRET"],
        question_id="SECRET",
        haystack_session_ids=["SECRET"],
        question="colour?",
        question_date="2026",
        haystack_dates=["2025"],
        haystack_sessions=[[dict(content="blue", role="user", has_answer="SECRET")]],
    )

    def model(msgs, tools):
        assert "SECRET" not in str(msgs) and "blue" in str(msgs)
        return {"content": "blue"}

    assert memory.answer(row, arm, model) == "blue"


def test_brief():
    brief = tau.brief(
        [
            {"role": "user", "content": "#12345"},
            {"role": "assistant", "content": "#99000"},
            {"role": "tool", "name": "lookup", "content": "#12345"},
        ]
    )
    assert "#12345" in brief and "lookup" in brief and "#99000" not in brief


@pytest.mark.parametrize("engine", ["codex", "claude"])
def test_bridge(engine, monkeypatch):
    def call(cmd, **kwargs):
        text = json.dumps({"name": "lookup", "arguments": {"id": 1}})
        if engine == "codex":
            run.Path(cmd[cmd.index("-o") + 1]).write_text(text)
        else:
            assert "--json-schema" in cmd
            text = json.dumps({"structured_output": json.loads(text)})
        return SimpleNamespace(stdout=text)

    monkeypatch.setattr(run.subprocess, "run", call)
    result = run.cli_message(engine, "test", [], [{"function": {"name": "lookup"}}], 1)
    assert json.loads(result["tool_calls"][0]["function"]["arguments"]) == {"id": 1}


def test_complete_only_and_all_four(tmp_path):
    for i in range(25):
        for j in range(4):
            out = tmp_path / "phase1/trials" / f"{i}-{j}"
            out.mkdir(parents=True)
            (out / "result.json").write_text(
                json.dumps(
                    dict(
                        benchmark="norvale",
                        index=i,
                        rep=j,
                        agent_usd=0.01,
                        aux_usd=0.02,
                        passed=j != 0,
                        engine="api",
                        model="test",
                        arm="bare",
                        aux=None,
                    )
                )
            )
    assert list(scorecard.live_rows(tmp_path))[0][5:8] == [0.75, 0, 0.03]
    (out / "result.json").unlink()
    assert list(scorecard.live_rows(tmp_path))[0][5:8] == [None] * 3


def test_prompt_cache_is_per_conversation(tmp_path, monkeypatch):
    calls = []

    def fake(payload, key, timeout):
        calls.append(payload)
        return {"choices": [{"message": {"content": str(len(calls))}}], "usage": {"cost": 0}}

    monkeypatch.setattr(run, "_default_openrouter_call", fake)
    monkeypatch.setattr(run, "resolve_openrouter_api_key", lambda: "offline")
    messages = [{"role": "user", "content": "same input"}]
    for model in ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "qwen/qwen4-35b-a3b"):
        client = run.Client(model, "api", tmp_path / "calls")
        client.multi_turn = True
        assert client(messages, []) != client(messages, [])
        assert calls[-1]["session_id"] == calls[-2]["session_id"]
        assert ("cache_control" in calls[-1]) == model.startswith("anthropic/")
        assert calls[-1]["messages"] == messages
    assert len({p["session_id"] for p in calls}) == 3
    run.Client("anthropic/claude-haiku-5.5", "api", tmp_path / "judge")(messages, [])
    assert "cache_control" not in calls[-1]


def test_review_pairs(tmp_path):
    from benchmarks.phase1.review import pairs

    for arm, passed in (("bare", True), ("harness", False)):
        folder = tmp_path / arm
        folder.mkdir()
        cfg = dict(benchmark="crm", model="m", index=1, rep=0, aux=None, engine="api", arm=arm)
        (folder / "config.json").write_text(json.dumps(cfg))
        (folder / "result.json").write_text(json.dumps(dict(cfg, passed=passed)))
    assert list(pairs(tmp_path))[0][5] == "regression"
    (folder / "result.json").unlink()
    assert list(pairs(tmp_path))[0][5] == "incomplete"
    (folder / "error.txt").touch()
    assert list(pairs(tmp_path))[0][5] == "error"


def test_dashboard_reliability():
    from benchmarks.phase1.dashboard import metrics

    trials = {1: {0: True, 1: False, 2: True, 3: True}, 2: {0: True}}
    assert metrics(trials, 2) == [100, ""]
    trials[2] = dict.fromkeys(range(4), True)
    assert metrics(trials, 2) == [100, 50]


@pytest.mark.parametrize("engine", ["codex", "claude"])
def test_external_action_required(engine, monkeypatch):
    def call(cmd, **kwargs):
        assert "external benchmark executor" in kwargs["input"]
        reply = {"content": "No local tools available"}
        if engine == "codex":
            run.Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps(reply))
        else:
            schema = json.loads(cmd[cmd.index("--json-schema") + 1])
            assert schema["required"] == ["name", "arguments"]
            assert "content" not in schema["properties"]
        return SimpleNamespace(stdout=json.dumps({"structured_output": reply}))

    monkeypatch.setattr(run.subprocess, "run", call)
    with pytest.raises(run.BridgeError):
        run.cli_message(engine, "test", [], [{"function": {"name": "submit_answer"}}], 1)


def test_bridge_error_survives_adapter_catch(tmp_path, monkeypatch):
    def broken(*args):
        raise run.BridgeError("missing action")

    monkeypatch.setattr(run, "cli_message", broken)
    agent = run.Client("test", "claude", tmp_path / "agent.jsonl")
    with pytest.raises(run.BridgeError):
        agent.chat({"messages": []}, None, 1)
    assert isinstance(agent.bridge_error, run.BridgeError)


def test_codex_external_schema(tmp_path, monkeypatch):
    def call(cmd, **kwargs):
        schema = json.loads(run.Path(cmd[cmd.index("--output-schema") + 1]).read_text())
        assert schema["properties"]["arguments"]["type"] == "string"
        run.Path(cmd[cmd.index("-o") + 1]).write_text(
            json.dumps({"name": "submit_answer", "arguments": json.dumps({"answers": ["A"]})})
        )

    monkeypatch.setattr(run.subprocess, "run", call)
    msg = run.cli_message("codex", "test", [], [{"function": {"name": "submit_answer"}}], 1)
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"answers": ["A"]}
