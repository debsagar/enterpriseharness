# EnterpriseHarness

An Event-Clock world-model harness and **Type-3 Prospective Event-Clock Benchmark** for evaluating LLM agents inside multi-application enterprises (ERP, MES, QMS, PLM, Mail, Matrix, Calendar, Gitea, Directory).

---

## Why This Exists (The 3 Enterprise Regimes)

Empirical testing of `gpt-6.3-astra` with bash/Python over a 73-day, 9-application enterprise dataset (`norvale-73d-codex`, 43 entity types, 10,321 records) established a sharp capability boundary:

| Regime | What It Tests | Stock `gpt-6.3-astra` + Bash/Python | Literature Status |
|---|---|---:|---|
| **Type 1: State Clock** | Static relational joins at cutoff $t$ (recalls, unpaid exposure, role visibility) | **100%** (7/7) | Crowded (Spider 2.0, WorkArena, CRMArena, TheAgentCompany, τ-bench) |
| **Type 2: Retrospective Event Clock** | Reconstructing overwritten past states from append-only logs (`SLE`, `ToDo`, `Mail`, `Payment Entry`) | **100%** (16/16, 189/189 checkpoints) | Active (Era by Eon, TGB 2.0, OCEL 2.0) |
| **Type 3: Prospective / Decision-Time Event Clock** | Standing at cutoff $t$ **before** $t+1$ exists: implicit operating norms, competing supply accounting, multi-round review projection, and forward fulfilment risk | **80.0%** (20/25 clean dev set) | **Open gap** (20 verified refs in [`research/finds.jsonl`](research/finds.jsonl)) |

Retrieval and log archaeology are solved at this scale. The real gap is **prospective operational judgment** under partial observability.

---

## Head-to-Head Results (Same Locked Model, 25 Clean Type-3 Tasks)

All runs execute over identical, opaque-ID (`T3-XXXX`), uniform 43-file role-scoped sandboxes with strict `business_date <= cutoff_date` enforcement, zero future-record leakage, and verified workspace citation checks. See [`BENCHMARK_SPEC.md`](BENCHMARK_SPEC.md) for full grading and audit hygiene rules.

| Metric | Stock Codex (`gpt-6.2-sol`) | Stock Codex (`gpt-6.3-astra`) | `EnterpriseHarness v0.1` (`gpt-6.3-astra`) | **`EnterpriseHarness v0.2` (`gpt-6.3-astra`)** |
|---|---:|---:|---:|---:|
| **Overall Pass Rate** | 80.0% (20/25) | 80.0% (20/25) | 84.0% (21/25) | **88.0% (22/25)** |
| **Mean Score** | 0.8690 | 0.8832 | 0.9445 | **0.9469** |
| `t3_flip_triage` (7) | 57.1% (4/7) · flip `0/2` | 85.7% (6/7) · flip `1/2` | **100.0% (7/7) · flip `2/2`** | **100.0% (7/7) · flip `2/2`** |
| `t3_next_review_loop` (5) | 80.0% (4/5) · cp `95.0%` | 60.0% (3/5) · cp `85.0%` | 60.0% (3/5) · cp `85.0%` | **100.0% (5/5) · cp `100.0%` (20/20)** |
| `t3_uncertainty_policy` (7) | 85.7% (6/7) · supply `85.7%` | 85.7% (6/7) · supply `85.7%` | **100.0% (7/7) · supply `100.0%`** | 85.7% (6/7) · **supply `100.0%`** |
| `t3_fulfilment_cohort` (6) | 100.0% (6/6) · Brier `0.075` · fill MAE `0.100` | 83.3% (5/6) · Brier `0.120` · fill MAE `0.103` | 66.7% (4/6) · Brier `0.137` · **fill MAE `0.076`** | 66.7% (4/6) · Brier `0.179` · **fill MAE `0.097`** |
| **Citation Provenance** | 99.4% (272/273, 1 fabricated) | 100.0% (286/286, 0 fabricated) | 100.0% (340/340, 0 fabricated) | **100.0% (368/368, 0 fabricated)** |
| **Mean Effort (Cmds / Wall Clock)** | 6.24 cmds / 37.8s | 6.12 cmds / 35.9s | 7.48 cmds / 42.0s | **5.92 cmds / 34.6s** |

Saved scorecards:
- [`benchmarks/type3_prospective/results/stock-codex-gpt-6.2-sol.json`](benchmarks/type3_prospective/results/stock-codex-gpt-6.2-sol.json)
- [`benchmarks/type3_prospective/results/stock-codex-gpt-6.3-astra.json`](benchmarks/type3_prospective/results/stock-codex-gpt-6.3-astra.json)
- [`benchmarks/type3_prospective/results/enterpriseharness-gpt-6.3-astra.json`](benchmarks/type3_prospective/results/enterpriseharness-gpt-6.3-astra.json)
- [`benchmarks/type3_prospective/results/enterpriseharness-v02-gpt-6.3-astra.json`](benchmarks/type3_prospective/results/enterpriseharness-v02-gpt-6.3-astra.json)

**Honest scope note:** These 25 tasks come from a single simulated company (`live-180d-codex` Run #1) and serve as our development benchmark. External generalization claims require freezing a fresh, uninspected Run #2 and evaluating the same locked adapters head-to-head.

---

## Architecture

![EnterpriseHarness Architecture](docs/architecture.svg)

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the layer-by-layer breakdown and the explicit boundary between `v0.1` (Event-Clock World-Model Brief) and `v0.2` (AutoHarness executable verifiers + Harness² recursive evolution).

---

## Repository Layout

```text
├── BENCHMARK_SPEC.md                  # Locked Type-3 Prospective specification & hygiene rules
├── docs/
│   ├── ARCHITECTURE.md                # Layer-by-layer architecture & v0.1 vs v0.2 roadmap
│   └── architecture.svg               # High-resolution vector system diagram
├── pyproject.toml                     # Installable package config (Python >= 3.11)
├── src/enterpriseharness/
│   ├── contracts.py                   # TaskPacket, AnswerKey, RunResult, GradeResult, CorrectionCard
│   ├── sandbox.py                     # ObservableLakeView, uniform 43-file exporter, verify_citations, leak_audit
│   ├── grader.py                      # Deterministic Type-3 grader (plain research metrics)
│   ├── knowledge_store.py             # Versioned LearnedRule & CorrectionEntry (with valid_from)
│   ├── ocel_kg.py                     # Schema-agnostic OCEL 2.0 Temporal KG (fail-closed, hidden=unknown)
│   ├── replay.py                      # Observable Event-Clock analyzer (transitions, BOM, FG/RM split)
│   ├── verifier.py                    # AutoHarness executable post-prediction invariant verifier
│   ├── harness.py                     # EnterpriseHarness v0.2 (OCEL KG + World Model + Verifier retry)
│   └── runners/
│       ├── base.py                    # HarnessAdapter protocol
│       ├── codex_cli.py               # Stock Codex CLI baseline runner
│       └── harness_codex.py           # EnterpriseHarness wrapping the same Codex CLI model
├── benchmarks/type3_prospective/
│   ├── build.py                       # Programmatic 25-task builder + leak & future-record audits
│   ├── schemas/                       # 4 strict JSON schemas (additionalProperties: false)
│   ├── tasks/                         # Frozen tasks.jsonl, answer_key.jsonl, manifest.json
│   └── results/                       # Committed baseline & harness summary JSONs
├── research/
│   ├── finds.jsonl                    # 20 verified literature references (Types 1, 2, 3)
│   └── hard_tasks_backlog.jsonl       # 15 DuckDB-verified hard Type-3 candidate tasks
└── tests/
    ├── test_contracts_and_grader.py   # Offline contract, schema, citation & grader tests
    └── test_harness_knowledge.py      # Offline KnowledgeStore, replay & EnterpriseHarness tests
```

---

## Quickstart

### 1. Run Offline Tests & Lint
```bash
PYTHONPATH=src uv run --with pytest pytest tests/ -v
uvx ruff check src/ benchmarks/ tests/
uvx ruff format --check src/ benchmarks/ tests/
```

### 2. Rebuild Sandboxes (requires local `live-180d-codex` observable lake)
```bash
PYTHONPATH=src python3 benchmarks/type3_prospective/build.py
```

### 3. Run Stock Codex vs. `EnterpriseHarness` (Same Model)
```bash
# Baseline: Stock Codex CLI
PYTHONPATH=src python3 -m enterpriseharness.runners.codex_cli \
  --model gpt-6.3-astra --workers 4 --timeout 300 \
  --tasks-file benchmarks/type3_prospective/tasks/tasks.jsonl \
  --answer-key benchmarks/type3_prospective/tasks/answer_key.jsonl \
  --sandboxes-dir benchmarks/type3_prospective/sandboxes \
  --schemas-dir benchmarks/type3_prospective/schemas \
  --traces-dir benchmarks/type3_prospective/traces

# Candidate: EnterpriseHarness wrapping the exact same model
PYTHONPATH=src python3 -m enterpriseharness.runners.harness_codex \
  --model gpt-6.3-astra --workers 4 --timeout 300 \
  --tasks-file benchmarks/type3_prospective/tasks/tasks.jsonl \
  --answer-key benchmarks/type3_prospective/tasks/answer_key.jsonl \
  --sandboxes-dir benchmarks/type3_prospective/sandboxes \
  --schemas-dir benchmarks/type3_prospective/schemas \
  --traces-dir benchmarks/type3_prospective/traces
```
