# EnterpriseHarness

**Should we order more bottles tomorrow?** A buyer sees a shortage. The warehouse has just received a shipment. Quality control has yet to release it. All three records can be accurate, and the decision depends on when you ask.

EnterpriseHarness helps an AI agent reconstruct what a business knew at decision time. It connects orders, stock movements, approvals and messages, then checks the agent’s answer against the evidence it could see. We test whether that helps the **same model** make better decisions.

## Walk through one decision

At the end of February 12, Norvale’s supply manager is preparing for tomorrow’s review of order `PUR-ORD-2027-00058`. How much supply should count toward the replenishment target for `BOT400`?

| Evidence at the cutoff | What it means for the review |
|---|---|
| 264 bottles released by quality control | Available to use now |
| 324 bottles on another order | Count toward the review, but cannot be used on the line yet |
| 478 bottles in the current replenishment setting | The target to compare against |

The review counts **588 bottles**, 110 above target. Production can use **264**. Confusing those numbers could lead a buyer to place a duplicate order or a planner to promise stock the factory cannot use.

There’s a second question. Can the manager tell which rule drove previous decisions? Two targets fit the earlier evidence. The agent gets credit for preserving that uncertainty. [Read the task](benchmarks/type3_prospective/tasks/tasks.jsonl#L1) or [inspect the grading rationale](benchmarks/type3_prospective/tasks/answer_key.jsonl#L1).

## Does it help?

On the 25 Norvale decisions, Haiku went from **7 to 14 correct** and Luna from **11 to 14**. Results elsewhere were mixed. On LongMemEval-S, Luna answered eight fewer questions correctly with the harness.

First trial, December 22, 2026. Each row compares the same model and tasks. Bold marks the higher pass rate. Bare has the baseline tools or retrieval for that benchmark.

| Benchmark | Model | Bare | EnterpriseHarness |
|---|---|---:|---:|
| Norvale (25) | Luna | 44% | **56%** |
| | Haiku | 28% | **56%** |
| CRMArena-Pro B2B (44) | Luna | **56.82%** | 52.27% |
| | Haiku | 54.55% | **61.36%** |
| LongMemEval-S (500) | Luna | **67.8%** | 66.2% |
| | Haiku | 81.4% | **81.6%** |
| τ-bench (165) | Luna | 53.94% | 53.94% |
| | Haiku | 62.42% | **63.03%** |

Cost matters. On τ-bench, Luna passed 89 tasks either way. The harness raised cost per task from $0.0027 to $0.0081. These are development results from benchmark-specific adapters. Four-trial reliability and full native-agent comparisons remain open.

[Counts, model IDs and cost per task](benchmarks/phase1/first-trial.csv) · [Evaluation and retries](benchmarks/phase1/README.md) · [Earlier Norvale runs](benchmarks/type3_prospective/results/)

## How it works

1. **Set the cutoff.** [EnterpriseEngine](https://github.com/debsagar/enterpriseengine) generated 73 days of Norvale activity. Each task gives the agent a role and a dated workspace. The evaluator keeps the answer key separate.
2. **Reconstruct the history.** The [temporal graph](src/enterpriseharness/ocel_kg.py) links events to the objects they affect. A receipt and a quality release are separate events even if both happen on the same day.
3. **Check the decision.** The agent submits an answer with supporting records. The verifier can flag inconsistencies before grading. The grader scores the submitted decision against the task criteria.

The research question is which parts transfer to other work. We [compare paired traces](benchmarks/phase1/HILL_CLIMB.md), find the first consequential difference and test one change at a time.

## Run the offline tests

With Python 3.11+ and uv, run these commands from the repository root. No model credentials are required.

```sh
uv sync --extra dev
uv run pytest tests -q
```

[Architecture](docs/ARCHITECTURE.md) · [Norvale benchmark specification](BENCHMARK_SPEC.md) · [Research references](docs/LITERATURE_SURVEY.md)
