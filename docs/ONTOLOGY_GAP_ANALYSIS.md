# EnterpriseHarness — Ontology Audit & Gap Analysis

This audit evaluates our converged OCEL 2.0 Temporal KG + `MinimalWorldModel` ontology ([`src/enterpriseharness/world_model.py`](../src/enterpriseharness/world_model.py)) against industrial semantic layers (Palantir Foundry Ontology, Celonis OCPM), our manager's vision (`V1–V9`), and top-venue paper requirements.

---

## 1. Current Ontology Coverage (What Is Built & Working)

| Ontology Layer | Current Implementation | Verified On |
|---|---|---|
| **Objects (`O`)** | Auto-discovered primary entities from any JSONL table or SQLite table (`_primary_id`, `_canonical_id`, `status`, `last_date`). | Norvale 9-app, Norvale `dev30`, CRMArena-Pro (27 Salesforce tables), BPI 2019 |
| **Events (`E`)** | Cutoff-enforced dated rows (`record_date <= cutoff_date`, fail-closed), normalized child line-item tables (`self.child_tables`). | Same 4 datasets |
| **Links (`E2O` / `O2O` / Joins)** | Exact value-overlap join discovery (`_discover_joins`) + free-text entity-ID mention linking (zero hardcoded field lists). | 319 cross-system joins (`dev30`), 186 Salesforce FKs (`CRMArena`), `cases <-> events` (`BPI 2019`) |
| **Quantitative State (Ledgers)** | Generic signed-numeric ledger detection (`+` and `-` movements) grouped by low-cardinality categorical buckets. | Norvale `T3-0001` (`Raw Materials - NCC = 264.0`, `Quarantine - NCC = 0.0`) |
| **Dynamics (`P(s_{t+1} \| s_t)`)** | Empirical state-transition matrix over historical `<= cutoff_date` object timelines (`induce_transitions`). | BPI 2019 real PO transitions (2.8× cheaper + higher accuracy) |
| **Norms & Rules (`ExpertRuleCard`)** | Versioned bi-temporal rule cards (`learned_at <= cutoff`, `valid_from <= cutoff`, `retired`, `evidence_ids`), plus pure `evolve_from_snapshots`. | Claude Code high-effort `+12 pp` from pure auto-evolved cards (`56% -> 68%`) |
| **Visibility & Provenance** | 0-byte role-hidden tables marked `UNKNOWN` (never `0`); universal citation existence verifier (`verify_citations`). | All 25 Norvale tasks (`69/69 = 100%` indexed, `0` future leaks) |

---

## 2. Six Concrete Ontology Gaps (Prioritized for SOTA & Real-World Deployment)

| Priority | Gap | Why It Matters | Concrete Fix |
|---|---|---|---|
| **P0** | **No First-Class Action / Intervention Schema (`Verbs`)** | Palantir Ontology has Objects + Links + **Actions** (preconditions, side effects, authority). Today we model observed events, not callable actions + their predicted effects. | Add an `ActionSpec` schema (`name`, `target_object_type`, `preconditions`, `authorized_roles`, `observed_side_effects`) learned from historical `(action, pre_state, post_state)` tuples and tested via `EnterpriseEngine.fork()`. |
| **P0** | **Unstructured Text → Structured Event Extraction** | Emails, Slack/Matrix, and call transcripts (`VoiceCallTranscript__c`) currently link only by ID mention. Implicit facts (e.g., Era by Eon's 36% hidden-knowledge gap, or Norvale's `request_info` reasons) stay trapped in raw strings. | Add a lightweight, cutoff-enforced **claim/decision extractor** that turns dated text messages into typed OCEL events (`decision`, `escalation`, `override`, `exception`) with source-span provenance. |
| **P1** | **No Explicit Authority / RBAC Graph** | Role visibility is currently inferred from 0-byte stubs, and CRMArena's internal-vs-external caller rules aren't represented in the ontology itself. | Represent `Role` and `Actor` as first-class OCEL objects with `can_read(table/field)` and `can_execute(action)` edges—allowing automatic RBAC/confidentiality checks without hardcoded `_INTERNAL_ONLY_TABLES`. |
| **P1** | **No Entity Resolution Across Synonyms / Fuzzy Keys** | `_discover_joins` finds *exact* string overlaps. Real enterprises have `"Acme Corp"` vs `"ACME Corporation"` or 15-char vs 18-char IDs across systems. | Add normalized-key + 15-char prefix + deterministic alias-table resolution with owner confirmation for uncertain links (`V1`). |
| **P2** | **Single-Hop Transitions Only (No Conditional / Multi-Object Dynamics)** | `induce_transitions` computes `P(next_state \| current_state)` for one object at a time; it misses *multi-object* bottlenecks (e.g., Sales Order delayed because BOM raw material PO is overdue). | Extend transition induction to **1-hop neighbor state conditioning** (`P(next_state(o) \| state(o), blocker_flag(neighbors(o)))`), validated via 60/20/20 replay. |
| **P2** | **No Formal Invariant / Constraint Layer (`V5`/`V7`)** | Exact constraints (e.g., *"no release without passing QA"*, *"margin >= 28.7%"* in ERP-Bench) are currently checked ad hoc rather than stored as executable ontology invariants. | Store executable Python/constraint predicates alongside `ExpertRuleCard`s, gated by zero false-positive violations on historical replay. |
