# EnterpriseHarness — Project Ontology, Gaps & Hillclimb Map

**Machine-readable ontology:** [`docs/project_ontology.json`](project_ontology.json)  
**Target Event-Clock Benchmark Trio:** **Norvale (Unified)** · **BPI Challenge 2019** · **World of Workflows (ServiceNow)**

---

## 1. Core Architectural Shift: High-Agency Discovery + Deterministic Safety Wall

Previously, `WM_v1` was built only by rigid deterministic Python (`world_model.py` + regex text cues). Frontier models are far stronger than regexes:

- **High Agency (Company-Expert Onboarding & Evolution Agent):** Give a frontier agent full read-only investigation tools (SQL, Python, file search, timeline inspection) over discovery history `<= t` so it **proactively becomes a domain + company expert** — uncovering hidden workflow rules, quarantine semantics, review cadences, and cascading side effects *even when the task prompt never mentions them*.
- **Deterministic Safety Wall (`WM_v(k)` + `ReplayGate` + `DriftCircuitBreaker`):** Every rule, action permission, or invariant the Company-Expert Agent proposes must pass deterministic historical replay (`<= t`, zero future leaks, zero regressions) before entering immutable `WM_v(k+1)`.

---

## 2. Project Component Ontology & Swappable Backends

| Component | File / Function | Current Backend | Status | Biggest Gap | Hillclimb Upgrade (Swappable Backend) | Priority |
|---|---|---|---|---|---|---|
| **Company-Expert Onboarder** | `outer_loop.py` *(new)* | None (mechanical Python only) | **Missing** | No autonomous deep investigation of company records/workflows before tasks arrive | Frontier agent with read-only SQL/Python tools authoring `WM_v1` hypotheses → verified by `ReplayGate` | **P0 (Highest)** |
| **Live Tools + Auto Gate Wiring** | `wm_tools.py` + `runners/` | 6 tools tested offline; runners still on v0.2 Turn-0 brief | **Not wired** | Live benchmarks aren't calling the 6 live tools or enforcing `wm_check_action` at submit | Wire `WorldModelToolkit` + auto `wm_check_action` gate into OpenRouter runner + local MCP server for Codex/Claude | **P0** |
| **Outer-Loop Replay Evaluators** | `outer_loop.py` | Built & audited (14 tests); fallback proposer only | **Partial** | Needs real LLM proposer + native replay evaluators for BPI 2019 & WoW | Wire real LLM `proposer_fn` + generic next-event Brier/accuracy replay evaluator | **P0** |
| **Next-State & Dynamics Engine** | `wm_tools.py` (`wm_predict_next`) | 1st-order same-table Markov counts; `horizon_days` echoed | **Basic** | Stalls on `next_review_loop (3/5)`, `fulfilment_cohort (4/6)`, and WoW cascading workflows | Horizon-conditioned survival/hazard + neighbor-conditioned transitions (or NVIDIA Kumo Relational) | **P0** |
| **Text → Typed Events** | `wm_artifact.py` (`extract_typed_text_events`) | Regex cues + negation guards | **Basic** | Misses subtle conditional approvals, overrides, and policy shifts in emails/tickets | LLM / fine-tuned structured event extractor verified by exact `source_id` & `date <= t` | **P1** |
| **Counterfactual Fork Hook** | `wm_tools.py` (`wm_fork_simulate`) | Thin callback (`unavailable` by default) | **Hook only** | Not wired to `EnterpriseEngine.fork()`; untyped `intervention` dict | Wire `EnterpriseEngine.fork()` with strict typed intervention schema (Norvale `counterfactual_fork` subset) | **P1** |
| **Ingestion & Connectors** | `world_model.py` | Fail-closed JSONL + SQLite (`<= t`, 0-byte → `UNKNOWN`) | **Built** | Needs ServiceNow connector for WoW & unstructured doc ingestion | Add pluggable connector interface (ServiceNow REST for WoW) | **P2** |
| **Unified Entity Links** | `wm_artifact.py` (`resolve_entity_links`) | Exact + checksum-verified 15/18-char active; fuzzy candidate | **Built** | Integer FKs & semantic company aliases | Schema-aware FK discovery + agent-proposed alias verification | **P2** |

---

## 3. Exact Hillclimbing Order (Across Norvale + BPI 2019 + World of Workflows)

1. **Step 1 (Unblock `v0.3` live eval):** Wire **Live `WorldModelToolkit` + Auto `wm_check_action` Gate** into the runner + wire the **High-Agency Company-Expert Onboarding / Outer-Loop Agent** (`proposer_fn`) through `ReplayGate`.
2. **Step 2 (Unify Norvale + BPI 2019 eval with Evolution ON):** Consolidate Norvale into ONE benchmark (`norvale/{cross_system, prospective_t3, counterfactual_fork}`) and run `v0.3` on **Norvale + BPI 2019** against locked `v0.2` baselines.
3. **Step 3 (Attack the #1 failure mode):** Upgrade `wm_predict_next` (horizon-conditioned + neighbor-conditioned dynamics) and `extract_typed_text_events` (LLM-backed), re-running paired on Norvale + BPI 2019.
4. **Step 4 (External Generalization + Counterfactuals):** Connect **World of Workflows** (ServiceNow dev instance) + wire `EnterpriseEngine.fork()` for Norvale counterfactuals.
