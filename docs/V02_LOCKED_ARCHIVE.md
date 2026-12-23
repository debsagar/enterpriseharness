# EnterpriseHarness `v0.2-turn0-baseline` — Locked Archive & Failure Analysis

**Locked:** `2026-12-23`  
**Git Tag:** `v0.2-turn0-baseline`  
**Immutable Machine Registry (outside git):** `/data/enterprise/enterpriseharness/external_benchmarks/v0.2_locked_registry.json`

This archive freezes all benchmark runs completed under the `v0.2` Turn-0 brief architecture (`MinimalWorldModel` + prototype `evolution.py` / `rule_miner.py`) before moving to `v0.3` (Unified Event-Clock Benchmarks + Live Executable World Model Core + Outer/Inner Loop Evolution). **No raw traces or historical runs were deleted.**

---

## 1. Indexed Run Sets (All Preserved on Disk)

| Run Set | Location on Disk | What It Contains |
|---|---|---|
| **Phase 1 Frozen Baselines** | `/data/enterprise/enterpriseharness/external_benchmarks/phase1` + [`benchmarks/phase1/first-trial.csv`](../benchmarks/phase1/first-trial.csv) | 734-task frozen Bare & legacy adapter trials (Norvale, CRMArena, LongMemEval, τ-bench) |
| **MinimalWM v1 & v2 Live Eval** | `/data/enterprise/minimal-world-model-poc/{live_results,live_results_v2}` | `gpt-6-luna` ablations (Bare, WM 0-cards, Bare + 4 Cards, WM + 4 Cards) |
| **Fast Codex Luna** | `/data/enterprise/minimal-world-model-poc/codex_luna_results` | `codex exec` fast Luna (`12/25 → 18/25`) |
| **Extra Benchmarks (Luna)** | `/data/enterprise/minimal-world-model-poc/extra_bench_results` | BPI Challenge 2019 (60 POs, 2.8× cheaper), Norvale `dev30` C2 (`6/12 → 9/12`) |
| **Symmetric 4-Model Matrix** | `/data/enterprise/enterpriseharness/external_benchmarks/matrix_4model` | Luna, Haiku, Terra, Hydrogen across Norvale (25) & CRMArena-Pro (44) |
| **High-Effort CLI Ablations** | `/data/enterprise/enterpriseharness/external_benchmarks/high_effort_ablations` | Real `codex exec` (Luna high) & `claude -p` (Sonnet high) with pure auto-evolved cards |
| **Diversified 84 (`ontology-bench`)** | `/data/enterprise/enterpriseharness/external_benchmarks/diversified_84` | 57 `norvale_dev30` + 27 `bpi2019` (`70/84` tie: `+2` on 47-table, `-2` on 2-table) |
| **Universal LLM Rule Miner Eval** | `/data/enterprise/enterpriseharness/external_benchmarks/mined_rules_eval` | `rule_miner.py` baseline on Norvale (`15/25`) & CRMArena (`24/44`) |

---

## 2. Per-Family Failure Breakdown (Already-Saved Norvale Runs)

| Run | Total | `flip_triage` (7) | `uncertainty_policy` (7) | `fulfilment_cohort` (6) | `next_review_loop` (5) |
|---|---:|---:|---:|---:|---:|
| `haiku` Bare → WM+Evolved | 9 → **14** | 2 → **4** | 1 → **3** | 4 → 4 | 2 → **3** |
| `luna` Bare → WM+Evolved | 15 → 15 | 6 → 5 | 2 → 2 | 4 → **5** | 3 → 3 |
| `terra` Bare → WM+Evolved | 18 → **20** | 5 → **6** | 7 → 7 | 3 → **4** | 3 → 3 |
| `hydrogen` WM+Evolved | **20** | 5 | 6 | **5** | **4** |
| `codex_luna_high` Bare → WM+Evolved | 15 → **16** *(2 timeouts)* | 5 → 5 | 3 → 3 *(4 on 0-card)* | 5 → 5 | 2 → **3** |
| `claude_code_high` WM 0-card → WM+Evolved | 14 → **17** | 2 → **5** (+3) | 5 → 5 | 4 → 4 | 3 → 3 |

### What the Saved Data Proves (Why `v0.3` Must Build #3 Next)
1. **Pure auto-evolved norms already move `flip_triage`** (`Claude Code 2/7 → 5/7`, `Haiku 2/7 → 4/7`, `Terra 5/7 → 6/7`) because triage depends on company action norms.
2. **Every model stalls on `next_review_loop` (3/5) and `fulfilment_cohort` (4/6)** under a static Turn-0 text brief — because multi-step review trajectories and 7-day FIFO queue contention cannot be solved by a static text summary; they require **live executable World Model tools, multi-object dynamics, and simulation (`Engine.fork()`)**.
3. **Weaker models still miss `uncertainty_policy` (`2/7`–`3/7`)** because computing effective supply + latest approved reorder target requires **live ledger + text-event tools** rather than hoping the agent writes correct ad-hoc scripts over raw JSONLs.
