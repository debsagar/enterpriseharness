# EnterpriseHarness

## Abstract

Enterprise agents fail along a specific boundary between two time regimes:

- **State Clock** (*What is true right now?*): Static lookups and joins over the latest snapshot at time $t$ (e.g., recalls, open balances, role visibility). Frontier coding agents with bash/Python already solve this (~100%).
- **Event Clock** (*How operational state evolves over time*):
  - *Retrospective Event Clock* reconstructs overwritten past states from append-only logs (stock ledgers, emails, payment entries) — also ~100% solved on clean logs.
  - *Prospective Event Clock* stands at decision time $t$ **before $t+1$ exists** under partial observability — inferring implicit operating rules, separating released vs. quarantined supply, projecting multi-round approval loops, and forecasting fulfilment risk across independent apps (`ERP`, `MES`, `QMS`, `PLM`, `Mail`, `Matrix`, `Gitea`, `Calendar`, `Directory`).

`EnterpriseHarness` is a general, schema-agnostic harness (`Agent = Model + Harness`) that builds an **OCEL 2.0 Temporal Knowledge Graph** and **Event-Clock World Model** over any role-scoped, cutoff-enforced enterprise workspace, paired with an executable post-prediction invariant verifier (`AutoHarness` pattern).

### Positioning in the Enterprise AI Landscape

| System / Paradigm | Primary Unit | Temporal Model | Closed-Loop Verification | Target Evaluation |
|---|---|---|---|---|
| **Static RAG / GraphRAG** | Document chunks / clusters | Stateless snapshot | None | Document QA |
| **Zep / Graphiti** (arXiv:2501.13956) | Bi-temporal entity edges | Valid time + system time | None | Conversational memory (DMR, LongMemEval) |
| **Palantir Foundry / AIP** | Strongly typed enterprise ontology | Versioned object timelines | Pipeline-coupled rules | Proprietary operational digital twin |
| **AutoHarness / Harness²** (arXiv:2603.03329, 2610.14224) | Synthesized code verifiers & recursive harness edits | Episode / trace history | Executable invariant checks + Propose–Probe–Compose | Games, coding & open-world workflows |
| **EnterpriseHarness (ours)** | **OCEL 2.0 Temporal KG + Event-Clock World Model** | **Cutoff-enforced multi-app Event Clock ($t \to t+1$)** | **Executable post-prediction verifier + bounded retry** | **Prospective multi-app enterprise decisions (40 tasks)** |

## Architecture

![EnterpriseHarness Architecture](docs/architecture.svg)

## Scores

### Evaluation Setup (Zero-Context Reference)
- **Environment:** 73-day multi-application enterprise run across 9 real apps (`ERP`, `MES`, `QMS`, `PLM`, `Mail`, `Matrix`, `Gitea`, `Calendar`, `Directory`; 43 entity tables, 10,321 records). Every task exports an isolated, role-scoped workspace strictly filtered to `business_date <= t` (role-hidden tables are 0-byte stubs; zero future records).
- **Controlled Comparison:** Stock Codex CLI vs. `EnterpriseHarness` wrapping the **exact same locked LLM** (`gpt-6.3-astra`), identical bash/Python workspace access, and identical strict JSON output schemas.
- **Task Families** (25-task audited core split; expanded 40-task suite in `benchmarks/event_clock_prospective/`):
  - **`policy_triage` (7 tasks):** Induce implicit operating rules from historical precedents and flip actions when underlying conditions change. *Scored by:* exact normalized action match, zero guardrail violations, flip-pair consistency, and verified citations.
  - **`review_loop_dynamics` (5 tasks):** Project multi-round approval workflows forward across cadences and deferral caps. *Scored by:* 4 exact checkpoints (current round, next review date, deferral vs. approval, next action) and verified citations.
  - **`supply_accounting` (7 tasks):** Reconcile released vs. quarantined stock and active vs. deferred/rejected draft orders under partial visibility. *Scored by:* numeric accuracy on effective supply and reorder target plus verified citations.
  - **`fulfilment_forecast` (6 tasks):** Forecast on-time completion probability and expected fill rate for open customer orders before their due date. *Scored by:* Brier score (`<= 0.20` pass threshold), cohort fill-rate MAE, and verified citations.
- **Aggregate Metrics:**
  - **Overall Pass Rate:** Share of tasks passing all family criteria with 0 fabricated citations.
  - **Mean Score (`0.0–1.0`):** Continuous average across all tasks (partial credit on checkpoints and Brier).
  - **Citation Provenance:** Share of cited IDs verified to exist verbatim in the agent's role-scoped workspace `<= t`.
  - **Mean Effort (Cmds / Wall Clock):** Average shell/Python tool calls and seconds per task.

### Head-to-Head Results (25 Audited Core Tasks)

| Metric | Stock Codex (`gpt-6.2-sol`) | Stock Codex (`gpt-6.3-astra`) | `EnterpriseHarness v0.1` (`gpt-6.3-astra`) | **`EnterpriseHarness v0.2` (`gpt-6.3-astra`)** |
|---|---:|---:|---:|---:|
| **Overall Pass Rate** | 80.0% (20/25) | 80.0% (20/25) | 84.0% (21/25) | **88.0% (22/25)** |
| **Mean Score (0–1)** | 0.8690 | 0.8832 | 0.9445 | **0.9469** |
| `policy_triage` (7) | 57.1% (4/7) | 85.7% (6/7) | **100.0% (7/7)** | **100.0% (7/7)** |
| `review_loop_dynamics` (5) | 80.0% (4/5) | 60.0% (3/5) | 60.0% (3/5) | **100.0% (5/5)** |
| `supply_accounting` (7) | 85.7% (6/7) | 85.7% (6/7) | **100.0% (7/7)** | 85.7% (6/7) |
| `fulfilment_forecast` (6) | 100.0% (6/6) | 83.3% (5/6) | 66.7% (4/6) | 66.7% (4/6) |
| **Citation Provenance** | 99.4% | 100.0% | 100.0% | **100.0%** |
| **Mean Effort (Cmds / Wall Clock)** | 6.24 / 37.8s | 6.12 / 35.9s | 7.48 / 42.0s | **5.92 / 34.6s** |
