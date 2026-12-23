import json
import sqlite3

from enterpriseharness.rule_miner import mine_rules, mine_rules_cached
from enterpriseharness.world_model import MinimalWorldModel

CUTOFF = "2025-01-10"


def rule(*ids):
    return {"rule_id": ids[-1], "scope": "review", "text": "Require review.", "evidence_ids": list(ids)}


def workspace(root, cutoff=CUTOFF):
    rows = [
        {
            "canonical_id": f"record-{i}",
            "business_date": f"2025-01-{i:02}",
            "payload": {"notes": f"Require review {i}"},
        }
        for i in (2, 5, 11)
    ]
    (root / "a.jsonl").write_text("\n".join(map(json.dumps, rows)))
    return MinimalWorldModel.from_jsonl_dir(root, cutoff)


def test_jsonl_exact_evidence_and_dates(tmp_path):
    wm = workspace(tmp_path)

    def chat(messages):
        data = json.loads(messages[-1]["content"])
        assert data["scope_hint"] == "review"
        assert {r["_canonical_id"]: r["_date"] for r in data["records"]} == {
            "record-2": "2025-01-02",
            "record-5": "2025-01-05",
        }
        return json.dumps(
            {
                "rules": [
                    rule("record-2", "missing"),
                    rule("record-11"),
                    rule("alias/record-2"),
                    rule("record-5", "record-2"),
                ]
            }
        )

    (card,) = mine_rules(wm, "review", chat)
    assert card.learned_at == card.valid_from == "2025-01-05"
    assert card.support_count == 2
    assert not wm.rule_cards
    wm.valid_ids.clear()
    assert mine_rules(wm, "review", chat) == []


def test_sqlite_length_discovery_and_diversity(tmp_path):
    path = tmp_path / "data.db"
    with sqlite3.connect(path) as db:
        db.execute("create table a (Id text, prose text, date text)")
        db.executemany(
            "insert into a values (?,?,?)",
            [(str(i), f"This is a long narrative with a distinct number {i}", CUTOFF) for i in range(40)],
        )
        db.execute(
            "insert into a values ('x','All changes must undergo independent review before use.',?)",
            (CUTOFF,),
        )
        db.execute("create table b (Id text, title text, date text)")
        db.execute("insert into b values ('y','Require review',?)", (CUTOFF,))
    wm = MinimalWorldModel.from_sqlite(path, CUTOFF)

    def chat(messages):
        records = json.loads(messages[-1]["content"])["records"]
        assert len(records) == 25
        assert {"a/x", "b/y"} <= {r["_canonical_id"] for r in records}
        return json.dumps([rule("a/x"), rule("a/39")])

    (card,) = mine_rules(wm, chat_fn=chat)
    assert card.learned_at == CUTOFF


def test_cache_isolates_views_and_rechecks_ids(tmp_path):
    wm = workspace(tmp_path)
    path = tmp_path / "cache.json"
    calls = []

    def chat(messages):
        calls.append(messages)
        return json.dumps([rule("record-2")])

    def run(model, role="one"):
        return mine_rules_cached(model, path, role, chat)

    first = run(wm)
    assert first and run(wm, "two") == first
    assert run(workspace(tmp_path, "2025-01-09")) == first
    other = workspace(tmp_path)
    other.source_name = "other"
    assert run(other) == run(wm) == first
    wm.valid_ids.clear()
    assert run(wm) == []
    assert len(calls) == 4
