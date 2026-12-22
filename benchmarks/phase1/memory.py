"""LongMemEval-S. Only the evaluator accesses labels or upstream session IDs."""

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from enterpriseharness.ocel_kg import OCELEvent, OCELObject, TemporalOCELGraph


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def retrieve(row, arm, k=10):
    if arm not in ("bare", "harness"):
        raise ValueError(arm)
    sessions = []
    graph = TemporalOCELGraph(row["question_date"])
    for i, (date, turns) in enumerate(zip(row["haystack_dates"], row["haystack_sessions"], strict=True)):
        oid = str(i)
        clean = [(t["role"], t["content"]) for t in turns]
        sessions.append((date, clean))
        if arm == "harness":
            graph.objects[oid] = OCELObject(oid, "session", "chat")
            for j, (role, text) in enumerate(clean):
                eid = f"{i}.{j:06}"
                graph.events[eid] = OCELEvent(eid, role, "chat", date, text, [(oid, "in")])
                graph.e2o[oid].append((eid, "in"))
    docs = []
    for i, (_, turns) in enumerate(sessions):
        if arm == "bare":
            docs.append((i, Counter(tokens(" ".join(t for _, t in turns)))))
        else:
            docs.extend(
                (i, Counter(tokens(e["summary"])))
                for e in graph.query_object_timeline(str(i), limit=len(turns))
            )
    df = Counter(word for _, doc in docs for word in doc)
    avg = sum(doc.total() for _, doc in docs) / len(docs)
    query = set(tokens(row["question"]))
    scores = dict.fromkeys(range(len(sessions)), 0.0)
    for i, doc in docs:
        norm = 1.2 * (0.25 + 0.75 * doc.total() / max(avg, 1))
        score = sum(
            math.log((len(docs) + 1) / (df[w] + 0.5)) * doc[w] * 2.2 / (doc[w] + norm)
            for w in query
            if w in doc
        )
        scores[i] = max(scores[i], score)
    chosen = sorted(scores, key=scores.get, reverse=True)[:k]
    return chosen, [sessions[i] for i in sorted(chosen, key=lambda i: sessions[i][0])]


def answer(row, arm, agent):
    _, context = retrieve(row, arm)
    prompt = json.dumps(dict(history=context, date=row["question_date"], question=row["question"]))
    return agent(
        [
            {
                "role": "system",
                "content": "Answer from the dated chat history. Say if evidence is insufficient.",
            },
            {"role": "user", "content": prompt},
        ],
        [],
    )["content"]


def grade(row, response, judge):
    from evaluate_qa import get_anscheck_prompt

    prompt = get_anscheck_prompt(
        row["question_type"],
        row["question"],
        row["answer"],
        response,
        abstention="_abs" in row["question_id"],
    )
    verdict = judge([{"role": "user", "content": prompt}], [])["content"].strip().lower().rstrip(".")
    if verdict not in ("yes", "no"):
        raise ValueError("Invalid judge response")
    return verdict == "yes"


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text())
    with Path(sys.argv[2]).open("w") as out:
        for row in rows:
            for arm in ("bare", "harness"):
                chosen, _ = retrieve(row, arm)
                ids = {row["haystack_session_ids"][i] for i in chosen}
                gold = set(row["answer_session_ids"])
                found = None if "_abs" in row["question_id"] or not gold else gold <= ids
                print(json.dumps(dict(id=row["question_id"], arm=arm, all_at_10=found)), file=out, flush=True)
