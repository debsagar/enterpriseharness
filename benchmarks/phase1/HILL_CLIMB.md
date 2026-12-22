# Harness improvement protocol

Use this loop for every proposed change. Phase 1 is a development baseline. Cases inspected during diagnosis cannot establish independent generalization.

## 1. Freeze and pair

Keep each run immutable. Save the code revision and dirty diff, task IDs, data hashes, model, prompts, tools, judge or customer, budgets, cache settings, repetitions and grader version. Store traces and keys outside git. From the worktree root, generate a fresh CSV in a new run directory.

```sh
python3 benchmarks/phase1/review.py "$PANEL/trials" > "$PANEL/api-pairs.csv"
```

The two directory columns resolve under trials/. Match domain, model, task index, repetition and auxiliary model within one fixed panel. Check expected coverage against the manifest first, since a task missing from both arms produces no row. Keep Codex bridge separate. Phase 1 compares Bare with Ours. Subsequent rounds compare the frozen incumbent with one candidate on identical inputs, retaining Bare as a reference.

## 2. Find the earliest supported failure

Review regressions first, then shared failures. Inspect gains and shared passes as controls. Read the user request, visible evidence, tool calls and outputs, answer and grade in order. Record the earliest observable divergence that could explain failure. If a tool output is missing, mark uncertainty. Keep runner errors, ambiguous questions and grader defects separate from agent mistakes.

Use one primary label per attempt. Choose retrieval, entity linking, temporal state, policy interpretation, planning, execution, answer consistency, confidentiality, infrastructure, grader or unknown. Group by mechanism across benchmarks. Count affected tasks and show denominators. Never infer a capability deficit from an aggregate score alone.

Example — CRM-0634. Both arms cited the same policy and quote lines. The candidate explained that 15 was within the limit of 15, submitted the article ID and passed verification. Bare submitted None. Label answer consistency. Test whether a final check separates supporting citations from requested answers, including valid violations and valid empty answers. This is one hypothesis, not a demonstrated fix.

### 2a. Learn from other harnesses

For each available comparator (Codex, Claude Code, Antigravity), pair the same model, task and repetition against Ours. Review comparator-only wins, our wins and shared misses. Use Bare as a third control. Record unpaired cases separately. A missing run says nothing about capability.

1. **Audit the interface first.** Record native versus CLI bridge, model version and reasoning settings, tools enabled and disabled, input evidence, context limits, persistent state, allowed turns, and termination rules. Separate tools offered, calls requested, successful executions and observations returned. Mark missing telemetry unknown.
2. **Replay the first useful difference.** Record the step, arguments, observation and next decision. Was the advantage access to a tool, choosing it, interpreting its output, recovering from an error, or knowing when to stop? For zero-tool tasks compare the exact retrieved evidence, its order and the final answer. Check bridge parsing and grading before attributing a model failure.
3. **Isolate a mechanism.** Replay with identical evidence before changing retrieval. Hold tools fixed to test orchestration, then add or remove one capability. Record provider and prompt differences that cannot be controlled. Prefer a shared capability with benchmark-specific adapters. Validate it on a second task family and check reverse wins for regressions.

Add to each experiment card the comparator, matched wins and losses, trace references, first useful difference, competing explanation and controlled test. Never label a restricted bridge as native. Evaluate full native environments separately with equivalent data access and no access to private keys or graders.

Phase 1 example — LongMemEval-S supplies ten sessions in a single call with no tools. Codex uses Bare's session ranking and Ours uses turn ranking. First compare the same ordered sessions across runners, then swap only the ranking method within one runner. If both retrieved the support, test evidence selection and synthesis before building another search tool.

## 3. Run one experiment

Select a recurring, consequential failure. Before editing, copy the card below into the external experiment directory. Set aside unseen task groups before reading their traces. Keep related entities and variants together. When no fresh holdout exists, label results exploratory. Never expose answer keys or encode case IDs in tools.

- Round, parent run, revision, split manifest and trace references
- Failure label, affected count, first divergence and alternative explanation
- One proposed mechanism, expected effect and what would disprove it
- Primary metric, minimum useful gain, allowable regressions, cost and latency limits
- Offline reproducer, positive and negative controls, authorized run budget
- Paired gains, losses, ties, errors, uncertainty, cost per attempt and decision

Test the reproducer and controls offline. Then run a matched development sample. If promising, evaluate the frozen candidate across all four benchmarks within approved spend. Change only the intervention. If the baseline must change, version it and rerun both arms.

## 4. Decide and checkpoint

Report per benchmark and model. Include paired gains and losses, coverage, errors, pass¹, cost per attempted task including auxiliary calls, and latency. Report pass⁴ only for four actual successes required across four trials per task. Keep subscription costs unknown. Report incomplete cohorts separately and show the effect of counting errors as failures. Use paired task-level uncertainty estimates and flag small samples.

Promote only when the predeclared gain and regression limits hold, with no new confidentiality violations or evidence leakage. Otherwise revert or mark inconclusive. Claim transfer only when the same change improves an independent benchmark. Archive the card, hashes, results and decision before the next round.
