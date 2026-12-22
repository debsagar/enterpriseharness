# EnterpriseHarness Converged Checkpoint (2026-12-22)

This checkpoint locks the converged architecture, verified baselines, edge-case defenses, and next milestones so any new agent session starts with identical ground truth.

## 1. Converged Architecture
- **Core:** [`src/enterpriseharness/world_model.py`](../src/enterpriseharness/world_model.py) (`MinimalWorldModel`) — ingests multi-app JSONLs or arbitrary SQLite DBs, enforces `record_date <= cutoff_date` fail-closed, marks 0-byte role-hidden tables as `UNKNOWN`, auto-discovers cross-table joins via exact value overlap, aggregates signed numeric ledgers by categorical bucket, reconstructs per-object timelines, induces empirical `P(next | current)` transitions, exports a full **OCEL 2.0 Temporal KG** (`export_ocel_kg()`), and verifies citation provenance.
- **Interactive OCEL 2.0 KG Visualizers (offline HTML):**
  - [`docs/kg_norvale_t3_0001.html`](kg_norvale_t3_0001.html) (Norvale `T3-0001`, cutoff `2027-02-12`)
  - [`docs/kg_crmarena_b2b.html`](kg_crmarena_b2b.html) (CRMArena-Pro B2B, 27 Salesforce tables)
  - [`docs/kg_bpi2019.html`](kg_bpi2019.html) (BPI Challenge 2019 real-company PO log)
  - Generator: [`scripts/visualize_kg.py`](../scripts/visualize_kg.py)
- **v0.3 Pure Evolution Loop:** [`src/enterpriseharness/evolution.py`](../src/enterpriseharness/evolution.py) — pure `evolve_from_snapshots(snapshots_by_day, role, cutoff_date)` with 60/20/20 chronological split, process-hold separation, bi-temporal `learned_at <= cutoff` + `valid_from <= cutoff` + `retired` gating, and shuffle/future-record invariance tests ([`tests/test_evolution.py`](../tests/test_evolution.py)).
- **Legacy Reference:** `replay.py` (Norvale-specific ERPNext formulas) is retired to legacy reference only and never used for generalization claims.

## 2. Verified Empirical Baselines (`openai/gpt-6-luna`, One Unmodified `world_model.py`)
- **Norvale Type-3 (25 tasks, Multi-App Prospective Event Clock):** Bare `11/25 (44.0%)` → `MinimalWM v2 (0 cards)` `14/25 (56.0%)` → `Bare + 4 Cards` `17/25 (68.0%)` → `MinimalWM v2 + 4 Cards` `19/25 (76.0%)` (v1: `22/25 = 88.0%`). Fast Codex Luna: `12/25 (48.0%)` → `18/25 (72.0%)`.
- **Norvale `dev30` Cross-System C2 (12 tasks, ERP/MES/QMS/PLM):** Prior Auto Ontology `0/12` → Bare `6/12 (50.0%)` → `MinimalWM v2` `9/12 (75.0%)`.
- **CRMArena-Pro B2B (44 tasks, Salesforce State Clock + RBAC, fair `temp=0.6`):** Bare `25/44 (56.82%)` → Legacy CRM adapter `23/44 (52.27%)` → `MinimalWM v2` `28/44 (63.64%)`.
- **BPI Challenge 2019 (60 real-company POs, Prospective Event Clock):** Bare `39/60 (65.0%, $0.106)` → `MinimalWM v2` `41/60 (68.33%, $0.038 — 2.8× cheaper)`.

## 3. High-Effort Subscription Ablations & Diversified 84 (Completed)
- **Codex Luna (`gpt-6-luna`, `effort=high`, Norvale 25):** Bare `15/25 (60.0%)` → `MinimalWM v2 (0 cards)` `16/25 (64.0%)` → `MinimalWM v2 + Auto-Evolved Cards` `16/25 (64.0%, 2 timeouts)`.
- **Claude Code (`sonnet`, `effort=high`, Norvale 25):** `MinimalWM v2 (0 cards)` `14/25 (56.0%)` → **`MinimalWM v2 + Auto-Evolved Cards` `17/25 (68.0%, +12 pp)`**; Bare (run last) returned 0 structured outputs due to quota exhaustion.
- **Diversified 84 (`ontology-bench` C1–C7, `gpt-6-luna`):** Overall `70/84 (83.33%)` both arms — splitting cleanly into 2-table static SQL (`bpi2019`: Bare `26/27` vs WM `24/27`, saturated) vs. 47-table multi-system (`norvale_dev30`: Bare `44/57` → WM **`46/57`**, C2 cross-system `6/12 -> 9/12`).

## 4. Next Milestones
- Sealed new-seed EnterpriseEngine test (dated policy drift + Managed Services company), counterfactual `Engine.fork()` tasks, and Stage 2 external benchmarks (`ERP-Bench` Odoo 19 Docker via `harbor`, `World of Workflows` with ServiceNow dev instance).
