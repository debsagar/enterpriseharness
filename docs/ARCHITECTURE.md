# EnterpriseHarness Architecture

![EnterpriseHarness Architecture](architecture.svg)

## Design Principle

`EnterpriseHarness` separates **what the enterprise knows at cutoff $t$** from **the underlying LLM**. Every benchmark comparison locks the exact same model (e.g., `gpt-6.3-astra`), the exact same strict JSON output schema, and the exact same role-scoped workspace sandbox, changing only the harness layer.

---

## Layer-by-Layer Breakdown

| Layer | Module(s) | Status | Responsibility |
|---|---|---|---|
| **1. Cutoff-Enforced Sandbox** | [`src/enterpriseharness/sandbox.py`](../src/enterpriseharness/sandbox.py) | Implemented (`v0.1`) | Exports role-scoped, uniform 43-file JSONL workspaces strictly filtered to `business_date <= cutoff_date`, with 0-byte stubs for invisible tables, `leak_audit()`, and `verify_citations()`. |
| **2. Event-Clock World Model** | [`src/enterpriseharness/replay.py`](../src/enterpriseharness/replay.py), [`knowledge_store.py`](../src/enterpriseharness/knowledge_store.py), [`harness.py`](../src/enterpriseharness/harness.py) | Implemented (`v0.1`) | Induces observable decision norms (cadence, deferral cap, flag precedents), released vs. quarantine inventory, competing PO exclusion, 14-day burn projections, and FIFO sales-order queue pressure into a versioned `KnowledgeStore` + `<= 4 KB` evidence-cited brief. |
| **2b. AutoHarness + Harness² Loop** | *Planned* (`verifier.py`, `propose_probe_compose.py`) | Planned (`v0.2`) | Upgrades the static 1-shot brief into a true runtime harness: (1) **AutoHarness** (DeepMind) synthesizes executable Python action/invariant verifiers that reject invalid citations, cutoff violations, or broken supply math and trigger bounded retries; (2) **Harness²** (Google Cloud AI Research) runs contrastive **Propose → Probe → Compose** edits over traces without touching answer keys to evolve rules, tools, and prompts across tasks. |
| **3. Controlled Execution** | [`runners/base.py`](../src/enterpriseharness/runners/base.py), [`runners/codex_cli.py`](../src/enterpriseharness/runners/codex_cli.py), [`runners/harness_codex.py`](../src/enterpriseharness/runners/harness_codex.py) | Implemented (`v0.1`) | Runs stock baseline (`CodexRunner`) and harness-wrapped (`HarnessCodexRunner`) adapters head-to-head on identical tasks and saves full immutable transcripts (`prediction.json`, `tool_transcript.json`, `event_clock_brief.txt`, `world_model.json`). |
| **4. Deterministic Type-3 Grader** | [`src/enterpriseharness/grader.py`](../src/enterpriseharness/grader.py) | Implemented (`v0.1`) | Grades all 4 prospective families (`t3_flip_triage`, `t3_uncertainty_policy`, `t3_fulfilment_cohort`, `t3_next_review_loop`) and reports plain research metrics: pass rate, mean score, cohort Brier, cohort fill MAE, checkpoint accuracy, citation provenance, and effort. |

---

## Honest Boundary: `v0.1` vs. `v0.2`

`v0.1` is an **Event-Clock Context & World-Model Brief** wrapper (1-shot pre-computation + targeted prompt injection) around stock Codex CLI. It already proves that surfacing observable Event-Clock state improves `gpt-6.3-astra` from `80.0%` (`0.8832` mean score) to `84.0%` (`0.9445` mean score) on the 25-task dev set (`100%` on `t3_flip_triage` and `t3_uncertainty_policy`).

Moving to `v0.2` closes the gap from a static pre-processor to a **real closed-loop enterprise harness**:
- **Schema discovery instead of hardcoded ERPNext file paths/regexes** so the harness generalizes cleanly to unseen companies and Run #2+.
- **Executable post-generation verification & retry (AutoHarness)** so illegal actions, stale-draft double-counting, or uncalibrated probability contradictions are caught before final output.
- **Task-level & harness-level recursion (Harness²)** so the `KnowledgeStore` actually persists and compounds learned operational structure across tasks instead of resetting per task.
