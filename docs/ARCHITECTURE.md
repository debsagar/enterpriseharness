# EnterpriseHarness Architecture

![EnterpriseHarness World Model & Temporal KG Architecture](architecture.svg)

## 1. How the Temporal KG Is Built

Enterprise state is split across 9 independent applications (`ERP`, `MES`, `QMS`, `PLM`, `Mail`, `Matrix`, `Gitea`, `Calendar`, `Directory`) exported as role-scoped, cutoff-enforced (`business_date <= cutoff_date`) JSONLs (`sandbox.py`).

- **`v0.2` (Implemented — Turnkey OCEL 2.0 IR in `ocel_kg.py`):** Auto-discovers every JSONL file in any role-scoped sandbox, quarantines undated rows (fail-closed), marks 0-byte role-hidden tables as `unknown` (never `0`), and builds an **Object-Centric Event Log (OCEL 2.0)** Temporal KG:
  - **Objects:** `PO`, `SO`, `Item`, `Batch/Lot`, `Invoice`, `Ticket`, `Thread`
  - **Events:** timestamped `stock_move`, `approval_decision`, `inspection`, `email_reply`, `status_transition`
  - **Edges (`E2O` / `O2O`):** links every event to the objects it touched, preserving full history instead of overwritten snapshots.

## 2. What the World Model Is

The **Enterprise World Model at cutoff $t$** is three layers working together:
1. **State & Forward Dynamics:** Released vs. quarantine stock, active vs. deferred/rejected Draft POs, 14-day burn rates, BOM/receipt dynamics, and FIFO order-queue pressure.
2. **Induced Decision Norms:** Observed operational cadence (e.g., 2-day review loop, 3-review deferral cap), flag-to-action transition rates (`P(action_{t+1} | state_t)`), and evidence-linked citations.
3. **Versioned Memory (`KnowledgeStore`):** Persistent `LearnedRule`s + expert `1-Correction` cards scoped by validity date and role, compounding across tasks (`v1 -> v2 -> ...`).

## 3. How It Is Queried, Verified & Evolved

1. **Hybrid Query Layer (`v0.1`):** Focuses on task entities and gives the **exact same locked LLM** (e.g., `gpt-6.3-astra`) both a targeted `<= 4 KB` evidence-cited brief and direct bash/Python access over the KG + raw files.
2. **AutoHarness Code Verifier (`v0.2` Implemented — `verifier.py`, DeepMind pattern):** Runs executable Python invariant checks (workspace citation provenance, focal-PO supply exclusion, `0 <= P(complete) <= E[fill] <= 1`, `approve` vs `will_defer` mutual exclusion) and triggers bounded retry (`max_retries=2`) with concrete counterexamples on violation.
3. **Harness² Meta-Loop (`v0.3` Roadmap — Google Cloud AI Research pattern):** Runs `Propose -> Probe -> Compose` using historical replay (`<= t` fit, `t+1..t+k` score, zero answer-key access) to keep only harness edits that empirically beat the baseline and persist reusable experience into `KnowledgeStore`.
