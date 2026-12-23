"""Offline checks for the actual CLI runner. No model traffic or persistent results."""

import json
import os
from pathlib import Path

import pytest

from enterpriseharness.runners import openrouter, v03_runner


@pytest.fixture
def runner(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_v03_benchmarks as cli

    monkeypatch.setattr(cli, "OUT_ROOT", tmp_path)
    monkeypatch.setattr(cli, "resolve_openrouter_api_key", lambda: "")
    monkeypatch.setattr(v03_runner, "resolve_openrouter_api_key", lambda: "")
    return cli


def reply(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}}], "usage": {"cost": 0.01}}


def test_proposer_retry_budget_and_failure(runner, monkeypatch):
    monkeypatch.setattr(runner, "_default_openrouter_call", lambda *_: reply("{}"))
    spend = {"proposer": 0}
    with pytest.raises(runner.BudgetExceeded):
        runner._propose([], "offline", spend, 0.01)
    assert spend["proposer"] == 0.01
    with pytest.raises(ValueError, match="after retry"):
        runner._propose([], "offline", spend, 1)
    assert spend["proposer"] == pytest.approx(0.03)


@pytest.mark.skipif(not Path("/var/run/docker.sock").exists(), reason="Local Docker unavailable")
def test_python_workspace_isolation(tmp_path, monkeypatch):
    workspace = tmp_path / "task"
    workspace.mkdir(mode=0o755)
    (workspace / "visible").write_text("264")
    private = tmp_path / "private"
    private.write_text("host-only")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    code = f"""
import os, pathlib
assert 'OPENROUTER_API_KEY' not in os.environ
assert not pathlib.Path({str(private)!r}).exists()
assert os.listdir('/sys/class/net') == ['lo']
try:
    pathlib.Path('write').touch()
except OSError:
    pass
else:
    raise AssertionError('workspace writable')
print(int(open('visible').read()) + 324)
"""
    assert openrouter._exec_tool("run_python", {"code": code}, workspace) == "588"


@pytest.mark.skipif(
    not Path("/data/enterprise/enterpriseharness/benchmarks/type3_prospective/sandboxes").exists(),
    reason="External Norvale workspaces unavailable",
)
@pytest.mark.skipif(os.getenv("NORVALE_REHEARSAL") != "1", reason="Opt-in full snapshot rehearsal")
def test_norvale_offline_rehearsal(runner, monkeypatch):
    calls = 0

    def propose(*_):
        nonlocal calls
        calls += 1
        return reply("{" if calls == 1 else '{"proposals": []}')

    def execute(payload, *_):
        schema = payload["tools"][-1]["function"]["parameters"]
        defaults = {"number": 0, "integer": 1, "boolean": False, "array": [], "string": "offline"}
        answer = {}
        for name in schema["required"]:
            field = schema["properties"][name]
            answer[name] = field.get("enum", [defaults.get(field.get("type"), "offline")])[0]
        answer["citations"] = [citation]
        return reply(json.dumps(answer))

    def task(prompt, wm, artifact, **kwargs):
        nonlocal citation
        citation = next(
            row["_canonical_id"] for rows in wm.tables.values() for row in rows if row.get("_canonical_id")
        )
        return v03_runner.run_v03_task(prompt, wm, artifact, **kwargs)

    citation = None
    monkeypatch.setattr(runner, "_default_openrouter_call", propose)
    monkeypatch.setattr(v03_runner, "_default_openrouter_call", execute)
    monkeypatch.setattr(runner, "run_v03_task", task)
    results = runner.run_norvale(["offline"], proposer_model="offline", max_usd=5, limit=None, workers=1)
    events = (runner.OUT_ROOT / "norvale_parity_r2/offline/live_status.jsonl").read_text().splitlines()
    assert len(events) == 25 and all(json.loads(e)["status"] == "submitted" for e in events), events[-1]
    assert calls == len(results["offline"]["artifact_versions"]) + 1


def test_norvale_default_proposer(runner, monkeypatch):
    monkeypatch.setattr("sys.argv", ["runner", "--benchmark", "norvale"])
    monkeypatch.setattr(runner, "preflight", lambda _: {"ok": True})
    options = {}
    monkeypatch.setattr(runner, "run_norvale", lambda models, **kwargs: options.update(kwargs) or {})
    runner.main()
    assert options["proposer_model"] == "openai/gpt-6.3-astra"
