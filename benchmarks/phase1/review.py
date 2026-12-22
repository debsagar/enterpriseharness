"""Pair API traces offline. Emit CSV to stdout without modifying the run."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path


def pairs(root):
    groups = {}
    for path in root.glob("*/config.json"):
        cfg = json.loads(path.read_text())
        if cfg["engine"] != "api":
            continue
        key = tuple(cfg[k] for k in ("benchmark", "model", "index", "rep", "aux"))
        group = groups.setdefault(key, {})
        arm = cfg["arm"]
        if arm in group or arm not in ("bare", "harness"):
            raise ValueError(path)
        result = path.with_name("result.json")
        status = "error" if path.with_name("error.txt").exists() else "pending"
        if result.exists():
            record = json.loads(result.read_text())
            if any(record[k] != v for k, v in cfg.items()) or type(record["passed"]) is not bool:
                raise ValueError(result)
            status = "pass" if record["passed"] else "fail"
        group[arm] = (status, path.parent.name)
    for key, group in sorted(groups.items()):
        a, left = group.get("bare", ("missing", ""))
        b, right = group.get("harness", ("missing", ""))
        outcome = {
            ("pass", "fail"): "regression",
            ("fail", "pass"): "gain",
            ("fail", "fail"): "shared_failure",
            ("pass", "pass"): "shared_pass",
        }.get((a, b), "error" if "error" in (a, b) else "incomplete")
        yield (*key, outcome, a, b, left, right)


if __name__ == "__main__":
    rows = list(pairs(Path(sys.argv[1])))
    print(Counter(row[5] for row in rows), file=sys.stderr)
    writer = csv.writer(sys.stdout)
    writer.writerow("domain model index rep aux outcome bare ours bare_dir ours_dir".split())
    writer.writerows(rows)
