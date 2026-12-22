# EnterpriseHarness

## Abstract

Enterprise agents fail along a specific boundary between two time regimes:

- **State Clock** (*What is true right now?*): Static lookups and joins over the latest snapshot at time $t$ (e.g., recalls, open balances, role visibility). Frontier coding agents with bash/Python already solve this (~100%).
- **Event Clock** (*How operational state evolves over time*):
  - *Retrospective Event Clock* reconstructs overwritten past states from append-only logs (stock ledgers, emails, payment entries) — also ~100% solved on clean logs.
  - *Prospective Event Clock* stands at decision time $t$ **before $t+1$ exists** under partial observability — inferring implicit operating rules, separating released vs. quarantined supply, projecting multi-round approval loops, and forecasting fulfilment risk across 9 independent apps (`ERP`, `MES`, `QMS`, `PLM`, `Mail`, `Matrix`, `Gitea`, `Calendar`, `Directory`).

`EnterpriseHarness` is a general, schema-agnostic harness (`Agent = Model + Harness`) that builds an **OCEL 2.0 Temporal Knowledge Graph** and **Event-Clock World Model** over any role-scoped, cutoff-enforced enterprise workspace, paired with an executable post-prediction invariant verifier (`AutoHarness` pattern). See [`docs/LITERATURE_SURVEY.md`](docs/LITERATURE_SURVEY.md) for the empirical comparison against `Harness²`, `AutoHarness`, `Zep/Graphiti`, `τ-bench`, `TheAgentCompany`, `CRMArena-Pro`, and `Era by Eon`.

## Architecture

![EnterpriseHarness Architecture](docs/architecture.svg)

## Scores

### Evaluation Setup (Zero-Context Reference)
- **Environment:** 73-day multi-application enterprise run across 9 real apps (43 entity tables, 10,321 records). Each task exports an isolated, role-scoped workspace strictly filtered to `business_date <= t` (role-hidden tables are 0-byte stubs; zero future records).
- **Controlled Comparison:** Direct OpenRouter bare-LLM tool-calling loop (`bare`) vs. `EnterpriseHarness` (`harness`) using the **exact same locked model, tools, and budget**, plus Stock Codex CLI as an external coding-agent reference.
- **Metrics:**
  - **Pass Rate:** Share of tasks passing all family criteria (`policy_triage`, `review_loop_dynamics`, `supply_accounting`, `fulfilment_forecast`) with 0 fabricated citations.
  - **Mean Score (0–1):** Continuous per-task score (partial credit on review checkpoints and Brier).
  - **Citation Accuracy:** Share of cited IDs verified verbatim inside the role-scoped workspace `<= t`.
  - **Cost / Task & Tool Calls:** Measured OpenRouter USD cost and workspace tool calls per task.

### Head-to-Head Results (25 Audited Core Tasks, Direct OpenRouter API + Codex Reference)

| Model | Harness / Arm | Pass Rate | Mean Score | Citation Accuracy | Cost / Task | Tool Calls |
|---|---|---:|---:|---:|---:|---:|
| `qwen/qwen3.6-35b-a3b` | Bare LLM (OpenRouter) | 8.0% (2/25) | 0.2000 | 44.0% | $0.0105 | 9.60 |
| `qwen/qwen3.6-35b-a3b` | **`EnterpriseHarness`** | **36.0% (9/25)** (`+28.0 pp`) | **0.4573** | **56.0%** | $0.0138 | 10.24 |
| `openai/gpt-6.2-sol` | Bare LLM (OpenRouter) | 76.0% (19/25) | 0.8683 | 100.0% | $0.0980 | 10.68 |
| `openai/gpt-6.2-sol` | **`EnterpriseHarness`** | **92.0% (23/25)** (`+16.0 pp`) | **0.9685** | **100.0%** | $0.1017 | 10.36 |
| `openai/gpt-6.3-astra` | Bare LLM (OpenRouter) | 80.0% (20/25) | 0.8988 | 100.0% | $0.2100 | 7.84 |
| `openai/gpt-6.3-astra` | **`EnterpriseHarness`** | **96.0% (24/25)** (`+16.0 pp`) | **0.9743** | **100.0%** | **$0.1920** (`-8.5%`) | **6.76** |
| `gpt-6.3-astra` *(ref)* | Stock Codex CLI | 80.0% (20/25) | 0.8832 | 100.0% | — | 6.12 |
| `gpt-6.3-astra` *(ref)* | Codex CLI + `EnterpriseHarness` | 88.0% (22/25) | 0.9469 | 100.0% | — | 5.92 |

**Headline result:** Mid-tier `gpt-6.2-sol` + `EnterpriseHarness` (**92.0%**, `$0.10/task`) beats frontier `gpt-6.3-astra` Bare (**80.0%**, `$0.21/task`) by **+12.0 pp at half the cost**, while frontier `gpt-6.3-astra` + `EnterpriseHarness` reaches **96.0% (24/25)** at lower cost and fewer tool calls than bare.
