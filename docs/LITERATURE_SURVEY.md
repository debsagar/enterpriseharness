# EnterpriseHarness — Empirical Literature Survey

## 1. Empirical Harness & Benchmark Comparison

| System | Benchmark | Metric | Published Baseline | Published Harness Score | Key Mechanism |
|---|---|---|---|---|---|
| **Harness²** (Google Cloud AI Research, `arXiv:2610.14224`) | WorkBuddy-Bench (Code / Web / Office) | Macro-avg score | `64.2` (GLM-5 / OpenCode)<br>`72.4` (Gemini 3.5 Flash / OpenCode) | **`75.7`** (+11.5)<br>**`77.5`** (+5.1) | Single-step ($k=1$) recursive harness self-improvement without weight updates |
| **Harness²** (`arXiv:2610.14224`) | JobBench | Weighted rubric score | `31.5` (Gemini 3.5 Flash / OpenCode)<br>`20.6` (GLM-5 / OpenCode) | **`36.0`** (+4.5)<br>**`24.2`** (+3.6) | Recursive harness edits (Propose–Probe–Compose) |
| **Harness²** (`arXiv:2610.14224`) | LAB (Harvey Legal Agent Benchmark) | Partial per-criterion pass rate | `59.6%` (GLM-5 / OpenCode)<br>`71.6%` (Gemini 3.5 Flash / Codex) | **`71.4%`** (+11.8 pp)<br>**`75.6%`** (+4.0 pp) | Task-level recursive harness refinement |
| **AutoHarness** (Google DeepMind, `arXiv:2603.03329`) | TextArena (145 1P/2P games; 16 1P reward suite) | Legal action rate / Avg reward | 78% of Gemini-2.5-Flash Kaggle Chess losses from illegal moves; unharnessed Gemini-2.5-Pro & GPT-5.2-High | **`100%` legal action rate** across 145 games; code-policy **beats Gemini-2.5-Pro & GPT-5.2-High** avg reward on 16 1P games | Environment-feedback synthesis of executable code verifier / code-as-policy |
| **Zep / Graphiti** (`arXiv:2501.13956`) | DMR (Deep Memory Retrieval) | Accuracy | `93.4%` (MemGPT) | **`94.8%`** (+1.4 pp) | Bi-temporal knowledge graph (valid time + system time) |
| **Zep / Graphiti** (`arXiv:2501.13956`) | LongMemEval-s | Accuracy (p50 latency / ctx tokens) | `60.2%` (`gpt-4o` full-ctx, 28.9s, ~115k tok)<br>`55.4%` (`gpt-4o-mini` full-ctx, 31.3s, ~115k tok) | **`71.2%`** (+11.0 pp; 2.58s, ~1.6k tok)<br>**`63.8%`** (+8.4 pp; 3.20s, ~1.6k tok) | Bi-temporal KG retrieval (up to +18.5% relative lift, ~90% latency reduction) |
| **τ-bench** (Sierra / Princeton, `arXiv:2406.12045`) | τ-retail & τ-airline | pass^1 / pass^8 | `~60.4%` pass^1 (`gpt-4o`, Retail)<br>`~42.0%` pass^1 (`gpt-4o`, Airline)<br>`<25%` pass^8 (`gpt-4o`, Retail) | *Benchmark only* (<50% overall pass^1 for `gpt-4o`) | Multi-turn tool-agent-user eval with explicit policy & pass^k consistency |
| **TheAgentCompany** (`arXiv:2412.14161`) | 175 corporate tasks (GitLab, Plane, RocketChat, OwnCloud) | Full pass rate / Partial progress | `24.0%` full / `34.4%` partial (Claude 3.5 Sonnet + OpenHands) | *Benchmark only* | Simulated software org with LLM NPCs & programmatic state evaluators |
| **CRMArena** (`arXiv:2411.02305`) | Salesforce CRM workflows | Overall success rate | `<40%` (ReAct) / `<55%` (Function Calling) | *Benchmark only* | Single-silo CRM tool-use & database querying |
| **CRMArena-Pro** (`arXiv:2505.18878`) | B2B/B2C CRM + CPQ + Confidentiality | Single-turn / Multi-turn success | `~58%` single-turn / `~35%` multi-turn (`35.1%` Gemini 2.5 Pro B2B; near-0% unprompted confidentiality) | *Benchmark only* | Persona-guided multi-turn CRM + role-based confidentiality probes |
| **Era by Eon** (`arXiv:2609.30055`) | Multi-system hidden knowledge (Salesforce, Slack, Zendesk, Jira, Gong) | Pass rate | `<=25%` (4/6 base models); `75.0%` best of 12 frameworks; `1.2%` on doc-version tier | *Benchmark only* | Cross-system hidden-knowledge synthesis over frozen corporate estate |
| **EnterpriseHarness** *(ours, direct OpenRouter)* | Event-Clock Prospective (25 audited core tasks, 9 apps) | Pass rate / Mean score | `8.0%` (`qwen3.6-35b`)<br>`76.0%` (`gpt-6.2-sol`)<br>`80.0%` (`gpt-6.3-astra`) | **`36.0%`** (+28.0 pp)<br>**`92.0%`** (+16.0 pp)<br>**`96.0%`** (+16.0 pp, -8.5% cost) | Schema-agnostic OCEL 2.0 Temporal KG + Event-Clock World Model + executable post-prediction verifier |

---

## 2. Three-Regime Map (20 Verified References)

1. **State Clock (*"What is true right now?"*)**: Spider 2.0 (`arXiv:2411.07763`), WorkArena (`arXiv:2403.07718`), CRMArena / CRMArena-Pro (`arXiv:2411.02305`, `arXiv:2505.18878`), τ-bench (`arXiv:2406.12045`), TheAgentCompany (`arXiv:2412.14161`), EnterpriseSim (`arXiv:2612.01881`), Beyond the All-in-One Agent (`arXiv:2605.08761`), Agent-C (`arXiv:2512.23738`), WoW-bench (`arXiv:2601.22130`).
2. **Retrospective Event Clock (*"What happened in the past?"*)**: Era by Eon (`arXiv:2609.30055`), TGB 2.0 (`arXiv:2406.09639`), OCEL 2.0 (`ocel-standard.org`), Zep / Graphiti (`arXiv:2501.13956`).
3. **Prospective Event Clock (*"What should we decide at $t$ before $t+1$ exists?"*)**: ForecastBench (`arXiv:2409.19839`), MIRAI (`arXiv:2407.01231`), FutureSim (`arXiv:2605.15188`), TemporalBench (`arXiv:2602.13272`), ERPBench (`arXiv:2609.04667`), EnterpriseBench (`arXiv:2609.37658`). None combine multi-app operational databases, role ACLs, implicit policy induction, and prospective decision-time cutoffs.

---

## 3. Stage 2 External Benchmark Shortlist (Smallest Adapter Diff)

1. **Era by Eon (`arXiv:2609.30055`)** — Multi-system corporate estate (Salesforce, Slack, Zendesk, Jira, Gong); maps directly to `ocel_kg.py` + `verifier.py` with zero live UI. Published baselines to beat: `75.0%` best framework (`<=25%` for 4/6 base models), `1.2%` on doc-version tier.
2. **CRMArena-Pro (`arXiv:2505.18878`)** — Single-turn + confidentiality split; structured CRM tables + role confidentiality rules. Published baselines to beat: `~58%` single-turn average, near-0% unprompted confidentiality compliance.
