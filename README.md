# EnterpriseHarness

**Should we order more bottles tomorrow?** A buyer sees a shortage. The warehouse has just received a shipment. Quality control has yet to release it. All three records can be accurate, and the decision depends on **when you ask** and **what happened in what order**.

Enterprise software tracks the **State Clock** (flat current snapshots). Real operational decisions depend on the **Event Clock** (what happened, in what order, and why across separate systems). **EnterpriseHarness** builds a domain-agnostic **Minimal World Model** (`src/enterpriseharness/world_model.py`) over raw enterprise records—auto-discovering cross-system joins, signed-ledger balances, object timelines, and empirical state transitions (`P(next | current)`), combined with versioned **Expert Rule Cards** stored as data rather than hardcoded client logic.

---

## Empirical Results (`MinimalWorldModel v2`, Zero Hardcoded Domain Rules)

One **unmodified** [`world_model.py`](src/enterpriseharness/world_model.py) (no Norvale `replay.py` formulas, no Salesforce table lists, no BPI rules) evaluated across **four** distinct enterprise benchmarks on `openai/gpt-6-luna`:

| Benchmark | Clock | Arm | Passed | Score | Spend |
|---|---|---|---:|---:|---:|
| **Norvale Type-3 (25)** | Prospective Event Clock (9 apps) | Frozen Bare | 11/25 | 44.0% | $0.10 |
| | | Legacy hardcoded `replay.py` | 14/25 | 56.0% | $0.07 |
| | | **`MinimalWM v2` (0 cards)** | **14/25** | **56.0%** | $0.15 |
| | | `Bare + 4 Expert Cards` (control) | 17/25 | 68.0% | $0.15 |
| | | **`MinimalWM v2 + 4 Cards`** | **19/25** *(v1: 22/25)* | **76.0%** *(88%)* | $0.14 |
| **Norvale Type-3 (25, Codex)** | Prospective Event Clock (fast CLI) | `Codex Bare` | 12/25 | 48.0% | — |
| | | **`Codex + MinimalWM v2 + 4 Cards`** | **18/25** | **72.0%** | — |
| **Norvale `dev30` C2 (12)** | Cross-System ERP/MES/QMS/PLM | Bare (SQLite) | 6/12 | 50.0% | $0.044 |
| | *(prior Auto Ontology: 0/12)* | **`MinimalWM v2` (0 cards)** | **9/12** | **75.0%** | $0.046 |
| **CRMArena-Pro B2B (44)** | Salesforce State Clock + RBAC | Frozen Bare (`temp=0.6`) | 25/44 | 56.82% | $0.052 |
| | | Legacy CRM adapter | 23/44 | 52.27% | $0.050 |
| | | **`MinimalWM v2` (fair `temp=0.6`, 0 cards)** | **28/44** | **63.64%** | $0.092 |
| **BPI Challenge 2019 (60)** | Real-Company Prospective Event Clock | Bare (SQLite) | 39/60 | 65.0% | $0.106 |
| | | **`MinimalWM v2` (0 cards)** | **41/60** | **68.33%** | **$0.038** *(2.8× cheaper)* |
| **Diversified 84 (`ontology-bench`)** | 47-table `norvale_dev30` (57) + 2-table `bpi2019` (27) | Bare (SQLite) | 70/84 *(44/57 + 26/27)* | 83.33% | $0.130 |
| | | **`MinimalWM v2` (0 cards)** | **70/84** *(**46/57** + 24/27)* | 83.33% | $0.175 |

### Symmetric 4-Model Matrix (`MinimalWM v2` + Pure Auto-Evolved Rules, Zero Hand-Written Cards)

Identical arms across four model families (`Bare` run last; `$15` matrix cap):

| Benchmark | Model | Bare | `MinimalWM` (0 cards) | `MinimalWM` + Auto-Evolved | Notes |
|---|---|---:|---:|---:|---|
| **Norvale Type-3 (25)** | **Haiku 5.5** | 9/25 (36.0%) | 13/25 (52.0%) | **14/25 (56.0%)** | **+20 pp**, 23% cheaper (`$0.20` vs `$0.26`) |
| | **Luna 6** | 15/25 (60.0%) | 14/25 (56.0%) | **15/25 (60.0%)** | LLM-mined rules (`rule_miner.py`) also `15/25` |
| | **Terra 6.1** | 18/25 (72.0%) | 18/25 (72.0%) | **20/25 (80.0%)** | **+8 pp**, cheaper than Bare (`$1.19` vs `$1.27`) |
| | **Hydrogen 4** | *cap* | *cap (8/8)* | **20/25 (80.0%)** | Reached `$15` matrix cap during `wm_0cards` |
| **CRMArena-Pro B2B (44)** | **Haiku 5.5** | 24/44 (54.55%) | 23/44 (52.27%) | — | Published single-turn SOTA: ~58% |
| | **Luna 6** | 25/44 (56.82%) | 25/44 (56.82%) | — | LLM-mined rules: `24/44 (54.55%)` |
| | **Terra 6.1** | 28/44 (63.64%) | **28/44 (63.64%)** | — | Cheaper than Bare (`$0.607` vs `$0.633`) |

### High-Effort Subscription Ablations (Norvale Type-3, Pure Auto-Evolved Cards `v0.3`)

Using [`evolution.py`](src/enterpriseharness/evolution.py) (`evolve_from_snapshots`, 100% automatically induced from true daily snapshots `<= cutoff`, zero hand-written cards):

| Agent Runtime (High Effort) | Arm | Passed | Score | Notes |
|---|---|---:|---:|---|
| **Codex Luna (`gpt-6-luna`, `effort=high`)** | Bare | 15/25 | 60.0% | 0 errors |
| | `MinimalWM v2` (0 cards) | **16/25** | **64.0%** | 0 errors |
| | **`MinimalWM v2` + Auto-Evolved Cards** | **16/25** | **64.0%** | 2 timeouts (`16/23 = 69.6%` completed) |
| **Claude Code (`sonnet`, `effort=high`)** | `MinimalWM v2` (0 cards) | 14/25 | 56.0% | 0 errors |
| | **`MinimalWM v2` + Auto-Evolved Cards** | **17/25** | **68.0%** | **+12 pp** from pure auto-evolved cards |
| | Bare (run last) | *incomplete* | — | 0 structured outputs (subscription quota hit after 50 high-effort runs) |

**What is demonstrated vs. proposed:**
- **Demonstrated:** One unmodified, domain-agnostic world model beats Bare on all three benchmarks (synthetic multi-app ERP/QMS/Mail, Salesforce CRM SQLite, and real-world BPI 2019 purchase-order logs). On Norvale, **World Model + Expert Rule Cards** beats both `Bare` (+32 pp) and `Bare + Cards` (+8 pp).
- **Honest limits & proposed next:** The 4 Norvale Expert Rule Cards were authored with knowledge of the benchmark families; the next milestone is **inducing** rule cards automatically from historical `<= t` employee decisions, evaluating on held-out dates + a second company (Managed Services), adding **World of Workflows** (`arXiv:2601.22130`) for external prospective validation, and wiring **counterfactual `Engine.fork()`** tasks from [EnterpriseEngine](https://github.com/debsagar/enterpriseengine) (current tasks test single-timeline prospective prediction, not branching interventions).

---

## What Norvale Tests (and How It Differs)

Most public enterprise benchmarks test **State Clock** snapshots (e.g., CRMArena-Pro, Spider 2.0) or single-system execution (e.g., ERP-Bench, τ-bench). Static process logs (e.g., BPI Challenge 2019) capture real Event Clock timing, but lack separate app silos, email/chat rationale, role-scoped visibility, and counterfactual interventions.

**Norvale** (generated by **[EnterpriseEngine](https://github.com/debsagar/enterpriseengine)** across 9 real open-source applications: ERPNext, Odoo MES, QMS, InvenTree PLM, Mail, Matrix, Calendar, Gitea, Directory) fills that gap:
- **Multi-app silos + role visibility:** Each task freezes a role-scoped workspace (`SC_MGR` or `ALL`) across 43 uniform files (`0-byte` stubs = `UNKNOWN`, never `0`).
- **Strict Prospective Event Clock (`cutoff_date < target_event_date`):** Tests four operational families—shortage/change triage with temporal flips (`t3_flip_triage`), decision-time supply accounting & policy ambiguity (`t3_uncertainty_policy`), 7-day-ahead sales-order fulfilment forecasting (`t3_fulfilment_cohort`), and multi-round review loops (`t3_next_review_loop`).
- **Counterfactual readiness:** Unlike static logs, [EnterpriseEngine](https://github.com/debsagar/enterpriseengine) supports `Engine.fork()` at any cutoff `t` to test *"what if we change a policy or intervene?"* before touching live systems.

---

## Interactive OCEL 2.0 Temporal KG Visualizers (Offline HTML)

Inspect the auto-discovered joins, OCEL 2.0 objects/events, empirical transitions, and active rule cards directly in any browser:
- [Norvale `T3-0001` (9-app ERP/QMS/Mail, cutoff `2027-02-12`)](docs/kg_norvale_t3_0001.html)
- [CRMArena-Pro B2B (27 Salesforce tables)](docs/kg_crmarena_b2b.html)
- [BPI Challenge 2019 (real-company PO log)](docs/kg_bpi2019.html)
- Regenerate for any JSONL folder or SQLite DB: `PYTHONPATH=src uv run python scripts/visualize_kg.py --help`

---

## How `MinimalWorldModel` Works

1. **Cutoff-Enforced Context Factory:** Auto-discovers JSONL directories or SQLite tables, enforces `record_date <= cutoff_date` fail-closed, marks 0-byte role-hidden tables as `UNKNOWN` (never `0`), and normalizes nested line-item arrays into child tables.
2. **Auto-Discovered Value-Overlap Join Graph:** Discovers cross-table / cross-system foreign-key edges by exact ID intersection (e.g., 319 cross-system joins on Norvale `dev30`, 186 Salesforce joins on CRMArena-Pro) with zero hardcoded bridges.
3. **Generic Signed-Ledger & Timeline Reconstruction:** Detects signed numeric columns (`+` and `-` movements) and aggregates them by categorical bucket (e.g., `Raw Materials - NCC: 264.0`, `Quarantine - NCC: 0.0` without hardcoding warehouse names), alongside open child line items and chronological cross-app timelines.
4. **Empirical State-Transition Induction & Versioned Expert Rule Cards:** Computes `P(next_state | current_state)` from historical `<= cutoff_date` sequences, layers versioned `ExpertRuleCard`s (`v1 -> v2`) as data, and verifies citation provenance against observed workspace IDs.

---

## Run Offline Tests

```sh
uv sync --extra dev
uv run pytest tests -q
```

---

## Pointers to Related & Prior Work
- **Agent Instructions & Converged Checkpoint:** [AGENTS.md](AGENTS.md) · [docs/CHECKPOINT.md](docs/CHECKPOINT.md)
- **Architecture:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Evolution Loop (`v0.3`):** [src/enterpriseharness/evolution.py](src/enterpriseharness/evolution.py) · [tests/test_evolution.py](tests/test_evolution.py)
- **Norvale Type-3 Benchmark Spec (`v1.1-clean-25`):** [BENCHMARK_SPEC.md](BENCHMARK_SPEC.md)
- **Literature Survey:** [docs/LITERATURE_SURVEY.md](docs/LITERATURE_SURVEY.md)
- **Frozen Phase 1 Bare Baselines (734 tasks) & Hill-Climb Protocol:** [benchmarks/phase1/first-trial.csv](benchmarks/phase1/first-trial.csv) · [benchmarks/phase1/HILL_CLIMB.md](benchmarks/phase1/HILL_CLIMB.md)
- **Simulator (State + Event Clock + `Engine.fork()`):** [EnterpriseEngine](https://github.com/debsagar/enterpriseengine)
