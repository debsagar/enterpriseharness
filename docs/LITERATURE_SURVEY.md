# EnterpriseHarness — Empirical Literature Survey & SOTA Map

## 1. Published SOTA Comparison (Enterprise Agents & World Models)

| Benchmark / System | arXiv / Source | Clock Regime | Published SOTA / Baseline | Key Gap / What Fails |
|---|---|---|---|---|
| **CRMArena-Pro** (Salesforce AI) | `arXiv:2505.18878` (TMLR) | **State Clock** + RBAC | **~58%** single-turn (Gemini 2.5 Pro); **~35%** multi-turn; near-0% unprompted confidentiality | Multi-object B2B joins, policy/confidentiality compliance, multi-turn info gathering |
| **World of Workflows (WoW)** | `arXiv:2601.22130` | **Prospective Event Clock** (1-step audit) & **Retrospective** (action) | **~28%** full action prediction (234 tasks, 6,000+ ServiceNow tables, 93 workflows) | "Dynamics blindness" — agents fail to predict cascading workflow side effects |
| **Era by Eon** | `arXiv:2609.09853` / `2609.30055` | **Retrospective Event Clock** (multi-app) | **~89%** explicit rules → **~36%** hidden/implicit facts; **22–40%** guardrail breach rate | Reconciling contradictions across CRM, Slack, Zendesk, Gong; hidden knowledge |
| **TheAgentCompany** | `arXiv:2412.14161` | **State Clock** + long-horizon execution | **~42.9%** full completion (TTE-MatrixAgent / frontier scaffolds, 175 tasks) | Multi-step corporate tool orchestration (GitLab, Plane, RocketChat, OwnCloud) |
| **Spider 2.0-Lite** | `arXiv:2411.07763` | **State Clock** (warehouse SQL) | **~52.9%** (Interfaze-1 / specialized SQL reasoners) | Messy warehouse schemas, 100+ line SQL, dbt transformations |
| **ERP-Bench (Anchor, Odoo 19)** | `arXiv:2605.26321` | **State Clock** + constrained planning | 300 CP-SAT-verified procurement & manufacturing tasks | Long-horizon ERP state mutations under hard margin/capacity constraints |
| **ERPBench (Market Sim)** | `arXiv:2609.04667` | **Prospective** (6-round closed loop) | Strategic multi-round ERP simulation | Rewards business strategy more than learning implicit company rules |
| **BPI Challenge 2019** | TU/e real enterprise log | **Prospective Event Clock** (when cut off) | Real Dutch multinational PO event log (251k cases, 1.6M events) | Single log (no email/roles); strong real-world external-validity check |
| **AssetOpsBench** (IBM) | `arXiv:2506.xxxx` / Codabench | **State + Telemetry** (OT/IT) | Multi-agent blueprints (MetaAgent, AgentHive) over IoT + maintenance + ERP | Industrial predictive maintenance & work-order execution |
| **Zep / Graphiti** | `arXiv:2501.13956` | **Retrospective Memory** | **71.2%** LongMemEval-S (`gpt-4o`, +11 pp); **94.8%** DMR | Bi-temporal chat memory; no SQL join discovery, ledgers, or process transitions |
| **AutoHarness** (DeepMind) | `arXiv:2603.03329` | **Executable Verifier** | **100%** legal action rate across 145 TextArena games | Games/rules; not yet multi-app enterprise databases |
| **Harness²** (Google Cloud) | `arXiv:2610.14224` | **Recursive Harness RSI** | **+4.0 to +11.8 pp** across WorkBuddy-Bench, JobBench, LAB | Office/legal tasks; no multi-app ERP/CRM Event Clock replay |

---

## 2. What Makes a Top-Venue Reviewer Say "Strong Accept"

To stand out at NeurIPS / ICML / ICLR / KDD (and drive real enterprise adoption), a world-model paper must pass **five reviewer gates**:

1. **Zero Benchmark-Specific Hardcoding:** One unmodified algorithm (`world_model.py` + `evolution.py`) runs across **both** synthetic multi-app enterprises (Norvale) and **independent external benchmarks** (CRMArena-Pro, BPI 2019, ERP-Bench / World of Workflows).
2. **Symmetric Multi-Model Matrix:** Same exact arms (`Bare`, `WM 0-cards`, `WM + Auto-Evolved Cards`) evaluated across **multiple model families & sizes** (OpenAI Luna & Terra, Anthropic Haiku, Google Gemini Hydrogen) + coding-agent runtimes (Codex CLI, Claude Code) to prove the gain is model-agnostic and runtime-agnostic.
3. **Clear State Clock vs. Event Clock Ablation:** Show empirically *where* a World Model helps (47-table cross-system joins, prospective Event Clock decisions, real-company PO transitions) vs. *where* it is unnecessary (2-table static SQL already saturated at 96% Bare).
4. **Honest Evolution & Leakage Proof:** Pure `evolve(role, cutoff)` over true daily snapshots (`ObservableLakeView`), with shuffle-invariance, future-record-invariance, bi-temporal `learned_at <= cutoff`, and a sealed held-out seed/company test.
5. **Counterfactual Intervention (`Engine.fork()`):** Demonstrate at least one controlled counterfactual policy test where static logs cannot answer the question, proving why `EnterpriseEngine` is needed alongside `EnterpriseHarness`.
