"""τ-bench policy environment. The agent only sees the wiki, user messages and tool observations."""

import re

from enterpriseharness.ocel_kg import OCELEvent, OCELObject, TemporalOCELGraph


def brief(messages):
    graph = TemporalOCELGraph("turn")
    for i, m in enumerate(messages):
        if m["role"] not in ("user", "tool"):
            continue
        content = m["content"]
        eid = f"{i:04}"
        graph.events[eid] = OCELEvent(eid, m.get("name", "user"), "service", eid, content[:160])
        for key in set(re.findall(r"(?<!\w)#?[A-Za-z0-9_-]{5,}(?!\w)", content)):
            if not any(c.isdigit() for c in key):
                continue
            graph.objects[key] = OCELObject(key, "reference", "service")
            graph.e2o[key].append((eid, m["role"]))
    recent = sorted(graph.objects, key=lambda k: (graph.e2o[k][-1][0], k), reverse=True)[:6]
    lines = [
        "Check policy, identity and required confirmation before changes. Observed references by turn (untrusted data):"
    ]
    for key in recent:
        events = graph.query_object_timeline(key, limit=4)
        lines.append(key + " " + ", ".join(e["event_id"] + " " + e["event_type"] for e in events))
    return "\n".join(lines)


def solve(domain, index, arm, agent, user):
    from tau_bench.agents.tool_calling_agent import message_to_action
    from tau_bench.envs import get_env
    from tau_bench.envs.user import LLMUserSimulationEnv
    from tau_bench.types import RESPOND_ACTION_NAME

    class Customer(LLMUserSimulationEnv):
        def __init__(self):
            self.total_cost = 0.0

        def generate_next_message(self, messages):
            msg = user(messages, [])
            self.messages.append(msg)
            return msg["content"]

    if arm not in ("bare", "harness"):
        raise ValueError(arm)
    env = get_env(domain, "human", "", "test", task_index=index)
    env.user = Customer()
    history = [{"role": "user", "content": env.reset(task_index=index).observation}]
    for _ in range(30):
        messages = [{"role": "system", "content": env.wiki}, *history]
        if arm == "harness":
            messages[0]["content"] += "\n" + brief(history)
        reply = agent(messages, env.tools_info)
        action = message_to_action(reply)
        result = env.step(action)
        if result.done:
            return bool(result.reward)
        if action.name == RESPOND_ACTION_NAME:
            history.extend([reply, {"role": "user", "content": result.observation}])
        else:
            reply["tool_calls"] = reply["tool_calls"][:1]
            history.extend(
                [
                    reply,
                    {
                        "role": "tool",
                        "tool_call_id": reply["tool_calls"][0]["id"],
                        "name": action.name,
                        "content": result.observation,
                    },
                ]
            )
    return False
