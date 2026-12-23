# EnterpriseHarness Architecture

Enterprise software records the **State Clock** (current database snapshots). Operational decisions depend on the **Event Clock** (what happened, in what order, and why across separate systems). EnterpriseHarness reconstructs both clocks strictly from observable records up to a decision cutoff (`record_date <= cutoff_date`), without hardcoding company-specific formulas.

---

## 1. Core Module: Domain-Agnostic `MinimalWorldModel` (`src/enterpriseharness/world_model.py`)

Replaces earlier Norvale-specific `replay.py` heuristics and per-benchmark adapters with one unified, zero-hardcoding pipeline that ingests **either** multi-app JSONL workspaces (e.g., Norvale 9-app exports) **or** arbitrary SQLite databases (e.g., CRMArena-Pro Salesforce, BPI Challenge 2019, Norvale `dev30`):

1. **Cutoff-Enforced Context Factory (`from_jsonl_dir`, `from_sqlite`):**
   - Auto-discovers all tables/JSONLs, drops records observed or edited after the cutoff, quarantines undated JSONL rows (fail-closed), and records 0-byte role-hidden tables as `UNKNOWN` (never `0`).
   - For JSONL exports with both `business_date` and `creation`, a bare `date` may be a deadline. Explicit event and modification timestamps still govern visibility.
   - Generically normalizes nested list-of-dicts arrays (e.g., order line items) into virtual child tables (`self.child_tables`) without misclassifying custom SaaS tables (e.g., Salesforce `*__c`).
2. **Auto-Discovered Value-Overlap Join Graph (`_discover_joins`):**
   - Inverts identifier-like string columns across all tables to find exact value-set intersections (`O(N)` inverted index, zero hardcoded join bridges).
   - Verified offline: discovers **319 cross-system joins** across `erp_*`, `mes_*`, `qms_*`, `plm_*`, and `lake_observation_log` on `norvale_dev30.db` (addressing the 0/12 cross-system C2 failure in prior static ontology tests), and **186 foreign-key joins** across 27 Salesforce tables on CRMArena-Pro.
3. **Generic Signed-Ledger & Object Timeline Reconstruction (`generic_ledger_balances`, `linked_order_or_line_rows`, `object_timeline`):**
   - Detects tables with signed numeric columns (both positive and negative movements) and aggregates them by low-cardinality categorical buckets (automatically producing `Raw Materials - NCC = 264.0`, `Quarantine - NCC = 0.0` on `T3-0001` with zero warehouse hardcoding).
   - Surfaces open/active child line items and chronological cross-app event timelines for every focal entity mentioned in the query.
4. **Empirical State-Transition Induction (`induce_transitions`):**
   - Computes empirical `P(state_{t+1} | state_t)` transition probabilities from historical `<= cutoff_date` object event sequences (e.g., process activity transitions in BPI 2019).
5. **Versioned Expert Rule Cards & Universal Citation Verifier (`ExpertRuleCard`, `verify_citations`):**
   - Company-specific decision policies live as dated, versioned data cards (`v1 -> v2`, respected by `valid_from <= cutoff_date`) rather than hardcoded Python extractors.
   - Verifies that every cited record ID exists in the ingested workspace/database (supporting canonical IDs and 15/18-char SaaS IDs).

---

## 2. How `EnterpriseHarness` Wires It (`src/enterpriseharness/harness.py`)

- **Default general path (`enable_domain_analyzers=False` / `--arm harness_generic`):** Builds `MinimalWorldModel`, injects active `KnowledgeStore` corrections as `ExpertRuleCard`s, renders a budgeted `< 4 KB` focal brief, and checks citation provenance.
- **Legacy Norvale reference (`replay.py`, `verifier.py`):** Retained only as an explicit legacy/ceiling reference for existing offline unit tests; not used for cross-benchmark claims.
- **OCEL 2.0 IR (`ocel_kg.py`):** Retained as the lightweight object-centric graph summary and table-visibility tracker.

---

## 3. State Clock, Event Clock & Counterfactuals (Demonstrated vs. Roadmap)

| Capability | Status | Where |
|---|---|---|
| **State Clock + Cross-System Joins** | **Demonstrated** | `MinimalWorldModel._discover_joins` (Norvale `dev30`, CRMArena-Pro `28/44 = 63.64%`) |
| **Prospective Event Clock (single timeline `t -> t+1`)** | **Demonstrated** | Norvale Type-3 (`14/25` 0-card, `19–22/25` +4 cards; Codex Luna `18/25`), BPI 2019 (`10/20`, 2.5× cheaper) |
| **Versioned Expert Rule Cards (`v1 -> v2` as data)** | **Demonstrated (manual cards)** | `ExpertRuleCard` / `KnowledgeStore` (`Bare+Cards 17/25` vs `MinimalWM+Cards 19–22/25`) |
| **Automatic Rule Induction from Employee History** | **Proposed (`v0.3`)** | Mine & validate candidate rule cards on historical cutoffs (`<= t` fit, `t+1..t+k` replay score) with zero answer-key access |
| **Counterfactual Interventions (`Engine.fork()`)** | **Proposed (`v0.3`)** | Evaluate *"what if we change a policy or intervene at `t`?"* using [EnterpriseEngine](https://github.com/debsagar/enterpriseengine) branching (not possible on static logs like BPI 2019 or CRMArena) |
| **External Prospective Benchmark Expansion** | **Proposed (`v0.3`)** | Add **World of Workflows** (`arXiv:2601.22130`) and **Era by Eon** (`arXiv:2609.30055`, pending data access), plus held-out Norvale dates and a second EnterpriseEngine company (Managed Services) |

## Norvale v0.3 execution

The runner requires local Docker with the Python 3.12 slim image already installed. Each Python call runs without networking as an unprivileged user with a read-only task mount. Preflight checks this path before any model request. Malformed proposer JSON gets one retry within the remaining budget. If both attempts fail, dependent tasks cannot reuse an older parent. With fail-fast disabled, independent timelines can continue. Revision r2 writes separate task results under `norvale_parity_r2`.
