# EnterpriseHarness

## Abstract

Enterprise agents operate under two distinct time regimes:

- **State Clock** (*What is true right now?*): Static relational lookups and joins over the latest snapshot at time $t$ (e.g., recalls, open balances, role visibility). Frontier coding agents with bash/Python already solve this (~100%).
- **Event Clock** (*How state evolves over time*):
  - *Retrospective Event Clock* reconstructs overwritten past states from append-only logs (ledgers, emails, tickets) — also ~100% solved on clean logs.
  - *Prospective Event Clock* stands at decision time $t$ **before $t+1$ exists** under partial observability — inferring implicit operating policies, competing supply, multi-round review transitions, and forward fulfilment risk across independent apps (`ERP`, `MES`, `QMS`, `PLM`, `Mail`, `Matrix`, `Gitea`, `Calendar`, `Directory`).

`EnterpriseHarness` is a general, schema-agnostic harness that builds an **OCEL 2.0 Temporal Knowledge Graph** and **Event-Clock World Model** over any role-scoped, cutoff-enforced enterprise workspace, paired with an executable post-prediction invariant verifier (`AutoHarness` pattern) and optional domain plugins. The expanded **Event-Clock Prospective Benchmark** contains **40 tasks** across 4 families (`policy_triage`, `supply_accounting`, `fulfilment_forecast`, `review_loop_dynamics`).

## Architecture

![EnterpriseHarness Architecture](docs/architecture.svg)

## Scores

Evaluated head-to-head on the 25-task audited core split using the exact same locked model (`gpt-6.3-astra`), strict JSON schemas, and cutoff-enforced workspaces:

| Metric | Stock Codex (`gpt-6.2-sol`) | Stock Codex (`gpt-6.3-astra`) | `EnterpriseHarness v0.1` (`gpt-6.3-astra`) | **`EnterpriseHarness v0.2` (`gpt-6.3-astra`)** |
|---|---:|---:|---:|---:|
| **Overall Pass Rate** | 80.0% (20/25) | 80.0% (20/25) | 84.0% (21/25) | **88.0% (22/25)** |
| **Mean Score** | 0.8690 | 0.8832 | 0.9445 | **0.9469** |
| `policy_triage` (7) | 57.1% (4/7) | 85.7% (6/7) | **100.0% (7/7)** | **100.0% (7/7)** |
| `review_loop_dynamics` (5) | 80.0% (4/5) | 60.0% (3/5) | 60.0% (3/5) | **100.0% (5/5)** |
| `supply_accounting` (7) | 85.7% (6/7) | 85.7% (6/7) | **100.0% (7/7)** | 85.7% (6/7) |
| `fulfilment_forecast` (6) | 100.0% (6/6) | 83.3% (5/6) | 66.7% (4/6) | 66.7% (4/6) |
| **Citation Provenance** | 99.4% | 100.0% | 100.0% | **100.0%** |
| **Mean Effort (Cmds / Wall Clock)** | 6.24 / 37.8s | 6.12 / 35.9s | 7.48 / 42.0s | **5.92 / 34.6s** |
