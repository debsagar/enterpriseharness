"""Offline upstream grader check only. Never import this module into a model runner."""

import json
import sys
from pathlib import Path

from tau_bench.envs import get_env
from tau_bench.types import RESPOND_ACTION_NAME, Action


class ReplayUser:
    def reset(self, instruction):
        return ""

    def step(self, content):
        return "###STOP###"

    def get_total_cost(self):
        return 0.0


def replay(out):
    for domain in ("retail", "airline"):
        env = get_env(domain, "human", "", "test", task_index=0)
        env.user = ReplayUser()
        for i, task in enumerate(env.tasks):
            env.reset(task_index=i)
            result = None
            for action in task.actions:
                result = env.step(action)
                if result.done:
                    break
            if not result or not result.done:
                result = env.step(
                    Action(name=RESPOND_ACTION_NAME, kwargs={"content": " ".join(task.outputs)})
                )
            print(
                json.dumps(dict(domain=domain, index=i, reference_reward=result.reward)), file=out, flush=True
            )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("w") as out:
        replay(out)
