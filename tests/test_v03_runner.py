import json
import sqlite3
import subprocess
import sys
from dataclasses import replace

import pytest

from enterpriseharness.runners.v03_runner import build_or_load_evolved_artifact, run_v03_task
from enterpriseharness.wm_artifact import ActionSpec, build_artifact
from enterpriseharness.wm_mcp import handle_request
from enterpriseharness.wm_tools import WorldModelToolkit
from enterpriseharness.world_model import MinimalWorldModel

DAY = "2026-01-02"


@pytest.fixture
def wm(tmp_path):
    row = {
        "native_id": "REC-1",
        "canonical_id": "Ledger/REC-1",
        "business_date": "2026-01-01",
        "payload": {"item_code": "ITEM-100", "bucket": "MAIN", "qty_delta": 10},
    }
    (tmp_path / "Ledger.jsonl").write_text(json.dumps(row) + "\n")
    return MinimalWorldModel.from_jsonl_dir(tmp_path, DAY)


def test_cache(wm, tmp_path):
    cache = tmp_path / "cache"

    def load(model, role):
        return build_or_load_evolved_artifact(model, {}, role, model.cutoff_date, cache)

    first, meta = load(wm, "INTERN")
    first.rules.append({"rule_id": "mutation"})
    second, again = load(wm, "INTERN")
    assert again == meta and not second.rules and second.created_at == first.created_at
    assert load(wm, "MANAGER")[0].role == "MANAGER"
    later = MinimalWorldModel.from_jsonl_dir(tmp_path, "2026-01-03")
    assert load(later, "INTERN")[0].cutoff_date == "2026-01-03"
    assert len(list(cache.glob("*/wm_v*.json"))) == 3


def scripted(*steps):
    calls = iter(enumerate(steps))

    def chat(payload, key, timeout):
        i, (name, args) = next(calls)
        tool_names = {t["function"]["name"] for t in payload["tools"]}
        assert "wm_ledger" in tool_names and "submit_answer" in tool_names and not key
        call = {"id": str(i), "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return {
            "choices": [{"message": {"role": "assistant", "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.001},
        }

    return chat


def test_retry(wm):
    entity = {"entity_id": "ITEM-100"}
    good = {"answer": "10", "citations": ["REC-1"]}
    chat = scripted(
        ("wm_ledger", entity),
        ("wm_timeline", entity),
        ("submit_answer", {**good, "citations": ["fake"]}),
        ("submit_answer", good),
    )
    result = run_v03_task("Balance?", wm, build_artifact(wm, "INTERN"), "INTERN", "mock", chat_fn=chat)
    assert result["answer"] == good
    assert result["gate_checks"][0]["error"] == "invalid_citations"
    assert result["gate_checks"][1]["citations"]["ok"]
    assert result["tool_counts"] == {"wm_ledger": 1, "wm_timeline": 1, "submit_answer": 2}
    assert result["usage"]["total_tokens"] == 28 and result["cost_usd"] == 0.004
    assert "retry" in json.loads(result["transcript"][-3]["content"])


def test_authority(wm):
    artifact = build_artifact(
        wm, "INTERN", actions=[ActionSpec("approve", "item", authorized_roles=["MANAGER"])]
    )
    step = (
        "submit_answer",
        {
            "answer": "yes",
            "action": "APPROVE",
            "entity_id": "ITEM-100",
            "role": "MANAGER",
            "citations": ["REC-1"],
        },
    )
    result = run_v03_task("Approve?", wm, artifact, "INTERN", "mock", chat_fn=scripted(step, step))
    assert result["status"] == "gate_rejected" and result["answer"] is None
    for gate in result["gate_checks"]:
        assert gate["error"] == "action_denied"
        assert gate["violations"] == gate["action"]["violations"] != []


def test_mcp(wm):
    tk = WorldModelToolkit(wm, role="INTERN")

    def rpc(method, **params):
        return handle_request({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, tk)["result"]

    assert "tools" in rpc("initialize")["capabilities"]
    assert {t["name"] for t in rpc("tools/list")["tools"]} == {
        "wm_ledger",
        "wm_timeline",
        "wm_joins",
        "wm_predict_next",
        "wm_check_action",
        "wm_fork_simulate",
        "wm_read_record",
    }
    result = rpc("tools/call", name="wm_ledger", arguments={"entity_id": "ITEM-100"})
    assert not result["isError"]
    assert json.loads(result["content"][0]["text"]) == tk.wm_ledger("ITEM-100")


@pytest.mark.parametrize("kind", ["jsonl", "db", "sqlite"])
def test_stdio(wm, tmp_path, kind):
    path = tmp_path
    if kind != "jsonl":
        path = tmp_path / f"records.{kind}"
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE ledger (id TEXT, business_date TEXT, item_code TEXT)")
            db.execute("INSERT INTO ledger VALUES ('REC-1','2026-01-01','ITEM-100')")
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "wm_ledger", "arguments": {"entity_id": "ITEM-100"}},
        },
    ]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "enterpriseharness.wm_mcp",
            "--workspace",
            str(path),
            "--cutoff",
            DAY,
            "--role",
            "INTERN",
        ],
        input="".join(json.dumps(r) + "\n" for r in requests),
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    init, ledger = map(json.loads, proc.stdout.splitlines())
    assert init["id"] == 1 and ledger["id"] == 2
    assert json.loads(ledger["result"]["content"][0]["text"])["entity_id"] == "ITEM-100"


def test_cache_isolates_proposer_id_and_workspace(wm, tmp_path):
    cache = tmp_path / "cache"
    calls = []

    def p1(_pkt):
        calls.append("p1")
        return []

    def p2(_pkt):
        calls.append("p2")
        return []

    build_or_load_evolved_artifact(wm, {}, "INTERN", DAY, cache, proposer_fn=p1, proposer_id="p1")
    build_or_load_evolved_artifact(wm, {}, "INTERN", DAY, cache, proposer_fn=p2, proposer_id="p2")
    assert calls == ["p1", "p2"]


def test_budget_cap_and_bad_tool_arg_preserve_transcript(wm, tmp_path):
    art = build_artifact(wm, role="INTERN", version=1)
    turns = iter(
        [
            {
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.6},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "wm_timeline",
                                        "arguments": json.dumps({"entity_id": "ITEM-100", "limit": "ten"}),
                                    },
                                }
                            ],
                        }
                    }
                ],
            },
            {
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.6},
                "choices": [{"message": {"role": "assistant", "content": "never reached"}}],
            },
        ]
    )
    tpath = tmp_path / "transcript.jsonl"
    res = run_v03_task(
        "Check ITEM-100",
        wm,
        art,
        "INTERN",
        "mock-model",
        chat_fn=lambda payload, key, timeout: next(turns),
        max_cost_usd=0.5,
        transcript_path=tpath,
    )
    assert res["status"] == "budget_exceeded"
    assert res["cost_usd"] == 0.6
    assert tpath.exists()
    assert any("invalid_arguments" in str(m.get("content", "")) for m in res["transcript"])


def test_action_field_gate_blocks_bypass_and_missing_schema_fields(wm):
    art = replace(
        build_artifact(wm, role="INTERN", version=1),
        actions=[
            ActionSpec(
                name="approve",
                target_type="ledger",
                preconditions=[],
                authorized_roles=["MANAGER"],
                observed_side_effects=[],
                evidence_ids=["REC-1"],
                learned_at=DAY,
            )
        ],
    )
    schema = {
        "type": "object",
        "properties": {"action": {"type": "string"}, "citations": {"type": "array"}},
        "required": ["action", "citations"],
    }
    turns = iter(
        [
            # Try unauthorized action
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "s1",
                                    "function": {
                                        "name": "submit_answer",
                                        "arguments": json.dumps(
                                            {"action": "approve", "citations": ["REC-1"]}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            # Try bypassing by dropping action field
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "s2",
                                    "function": {
                                        "name": "submit_answer",
                                        "arguments": json.dumps({"citations": ["REC-1"]}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ]
    )
    res = run_v03_task(
        "Decide on ITEM-100",
        wm,
        art,
        "INTERN",
        "mock-model",
        output_schema=schema,
        action_field="action",
        target_entity_id="ITEM-100",
        chat_fn=lambda payload, key, timeout: next(turns),
    )
    assert res["status"] == "gate_rejected"
    assert res["answer"] is None
    assert res["gate_checks"][0]["error"] == "action_denied"
    assert res["gate_checks"][1]["error"] == "schema_missing_fields"


def test_api_error_returns_partial_transcript_instead_of_crashing(wm):
    art = build_artifact(wm, role="INTERN", version=1)
    res = run_v03_task(
        "Check ITEM-100",
        wm,
        art,
        "INTERN",
        "mock-model",
        chat_fn=lambda payload, key, timeout: {"error": {"message": "rate_limited"}},
    )
    assert res["status"] == "error"
    assert "rate_limited" in (res["error"] or "")
    assert len(res["transcript"]) == 2


def test_action_effective_date_survives_loading_and_limits_prompt(wm):
    from enterpriseharness.runners.v03_runner import _index

    def action(name, effective):
        return ActionSpec.from_dict(
            dict(name=name, target_type="item", learned_at="2026-01-01", valid_from=effective)
        )

    artifact = build_artifact(wm, "INTERN", actions=[action("today", DAY), action("later", "2026-01-03")])
    tk = WorldModelToolkit(wm, role="INTERN", artifact=artifact)
    assert "Known Actions: today" in _index(tk).splitlines()
    assert artifact.actions[1].to_dict()["valid_from"] == "2026-01-03"


@pytest.mark.parametrize("missing", ["workspace", "list_files", "read_file", "run_python"])
def test_required_workspace_fails_before_transport(wm, tmp_path, monkeypatch, missing):
    from enterpriseharness.runners import v03_runner

    build = v03_runner._build_tools_spec
    monkeypatch.setattr(
        v03_runner,
        "_build_tools_spec",
        lambda schema: [t for t in build(schema) if t["function"]["name"] != missing],
    )
    with pytest.raises(ValueError, match="workspace" if missing == "workspace" else missing):
        run_v03_task(
            "Balance?",
            wm,
            build_artifact(wm, "INTERN"),
            "INTERN",
            "mock",
            workspace_dir=None if missing == "workspace" else tmp_path,
            require_workspace=True,
            chat_fn=lambda *_: pytest.fail("Unexpected model call"),
        )
