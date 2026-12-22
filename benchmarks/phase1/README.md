# Phase 1 evaluation

The unit is a fixed task, model, harness and trial. Pass^1 averages successful attempts. Pass^4 counts tasks with four successes out of four. An incomplete cohort has no score. Cost is observed USD per task attempt, including the simulated customer or judge for new API trials. Subscription cost is unknown. The CSV retains historical conditions separately.

| Benchmark | Cases | Bare | EnterpriseHarness | Evaluation |
|---|---:|---|---|---|
| Norvale prospective | 25 | Workspace tools | Existing world model and verifier | Deterministic prediction grader |
| CRMArena-Pro B2B | 44 | SQLite and knowledge tools | Graph brief and one verifier repair | Local snapshot and task-specific graders. Excludes the earlier serialization pilot |
| LongMemEval-S | 500 | BM25 over sessions | BM25 over dated turns, maximum per session | Same ten-session limit, upstream answer-check prompt with a separate judge |
| τ-bench | 115 retail + 50 airline | Policy and native tools | Adds observed reference history and confirmation reminder | Upstream state and output reward, separate simulated customer |

The two new adapters are experimental. No generality claim follows from comparing different enhancements across benchmarks. LongMemEval preserves the supplied haystack, including same-day timestamp inconsistencies. The retrieval diagnostic counts all supporting sessions in the top ten for 470 answerable questions. It omits 30 abstentions only from that diagnostic. The agent never receives annotated IDs or answer labels. The τ-bench reference replay deliberately uses the key and tests the grader only.

Stock Codex is a prior Norvale reference with 25 graded of 30 selected. New Codex and Claude Code bridge conditions translate one JSON action per CLI invocation and disable native tools. They are distinct from stock CLI runs. Antigravity is unavailable here. Norvale's existing Python tool runs in a working directory, which alone provides no OS isolation. Use an isolated worker before executing generated Python.

## First-trial snapshot

[first-trial.csv](first-trial.csv) freezes repetition zero for the API comparison. Each of 734 tasks has one graded outcome per arm and model. The CRM sample contains two cases per task type in the local B2B export. The adapters use Haiku 5.5 as the memory judge and simulated τ-bench customer, including for Haiku itself. This can affect model comparisons. A leading explicit yes or no was recovered from verbose judge replies where possible.

Three Haiku Bare τ-bench attempts produced no grade after two empty customer responses and one connection error. The replacements passed twice, bringing the total to 103/165. Counting those errors as failures gives 101/165. Costs include billed calls from the failed attempts and their replacements. No graded failure was retried for this table. The dashboard keeps the first trial fixed and reports pass⁴ separately when all four trials are graded. The standalone CRM runner also reports pass@4, which measures at least one success and is excluded here.

## Offline reproduction in the prepared worktree

The dataset, snapshots, sandboxes and detailed traces are external. The [snapshot builder](../crmarena_pro/snapshot_b2b.py) writes a local, ignored CRM task file with labels. It requires Salesforce access. Keep it outside the agent workspace. The commands below assume the upstream checkouts and evaluation environment already exist. Set E to the directory containing them.

```bash
export E="${E:-$PWD/external_benchmarks}"
export LITELLM_LOCAL_MODEL_COST_MAP=True
export PYTHONPATH="$PWD:$PWD/src:$E/tau-bench/upstream:$E/longmemeval/upstream/src/evaluation"
py="$E/.phase1-env/bin/python"
"$py" -B -m benchmarks.phase1.memory "$E/longmemeval/longmemeval_s.json" "$E/phase1/retrieval.jsonl"
"$py" -B -m benchmarks.phase1.replay_tau "$E/phase1/reference.jsonl"
"$py" -B -m benchmarks.phase1.scorecard "$E"
"$py" -B -m benchmarks.phase1.run --help
```

LongMemEval upstream revision 9e0b455f4ef0e2ab8f2e582289761153549043fc, S JSON SHA-256 08d8dad4be43ee2049a22ff5674eb86725d0ce5ff434cde2627e5e8e7e117894. Sierra τ-bench revision 59a200c6d575d595120f1cb70fea53cef0632f6b.

The runner requires explicit live mode and creates one exclusive directory per configuration, task and repetition under external_benchmarks/phase1/trials. It refuses duplicate launches. Check interrupted directories before retrying. The runner has no shared spend guard. Keep paid launches paused until a budget is approved and enforced.

Follow the [harness improvement protocol](HILL_CLIMB.md) for trace review and every subsequent round.

## CLI bridge validity

The first CRM and Norvale CLI runs included responses claiming the external tools were unavailable. We withdrew both complete Codex cohorts and the entire partial Claude Code cohort, including successes. The API snapshot is unaffected. Keep withdrawn traces outside the dashboard input directories.

For tasks with a submission tool, the CLI emits a named action and arguments. The benchmark executor runs the action and passes the observation back. Text-only replies are protocol errors on those tasks. Verify an actual read, follow-up and submission on a pilot before scaling. Memory questions require a text answer and τ-bench allows conversation. A CLI bridge result measures the restricted interface only.
