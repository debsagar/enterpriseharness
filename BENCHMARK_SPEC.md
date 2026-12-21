# EnterpriseHarness — Type-3 Prospective Event-Clock Benchmark Specification (`v1.1-clean-25`)

## 1. The Three Enterprise Evaluation Regimes

Enterprise AI benchmarks fall into three distinct temporal regimes depending on *when* the agent is asked to reason relative to the target operational event:

| Regime | Clock Model | What It Tests | Current Status |
|---|---|---|---|
| **Type 1 — State Clock** | Static snapshot (`t = now`) | Cross-application point-in-time queries, ERP/QMS/MES joins, and balance reconciliation. | **Solved (100%)** by frontier coding agents. |
| **Type 2 — Retrospective Event Clock** | Post-hoc timeline (`t > event`) | Auditing past decisions, reconstructing root causes, and explaining historical outcomes after they occurred. | **Solved (100%)** by frontier coding agents. |
| **Type 3 — Prospective / Decision-Time Event Clock** | Pre-event cutoff (`cutoff_date < target_event_date`) | Making operational triage decisions, computing live policy/supply states, predicting multi-round review loops, and forecasting order fulfilment *before* the event occurs, using only role-scoped records visible up to `cutoff_date`. | **Open research gap** — stock frontier agents struggle with implicit operational norms, draft-PO accounting, burn projections, and FIFO queue pressure. |

This benchmark locks a **25-task Type-3 Prospective Event-Clock suite** (`benchmarks/type3_prospective/tasks/tasks.jsonl`) with paired private answer keys (`answer_key.jsonl`), strict JSON output schemas (`schemas/*.json`), and uniform 43-file observable sandboxes (`sandboxes/<task_id>/`).

---

## 2. The Four Type-3 Prospective Task Families (25 Tasks)

The frozen suite (`v1.1-clean-25`, shuffle seed `20261218`) contains **25 tasks** across 4 families (19 `SC_MGR` role-scoped tasks, 6 `ALL` role tasks; 14 Truth Type A, 11 Truth Type B):

| Family | Count | Decision-Time Capability Tested | Pass Criterion | Plain Family Metrics |
|---|---:|---|---|---|
| **`t3_flip_triage`** | 7 | Shortage triage & master-data change-request review, including paired temporal-flip scenarios where the right action reverses across dates. | Normalized `action` in `expected_actions`, not in `forbidden_actions` (0 guardrail violations), and `citations_total > 0` with `citation_ok == True`. | `pass_rate`, `action_acc`, `flip_pair_rate`, `guardrail_violations` |
| **`t3_uncertainty_policy`** | 7 | Decision-time effective competing supply (released vs. quarantine stock, active vs. deferred/rejected Draft POs) and live replenishment target. | `effective_supply` and `reorder_target` within `max(0.5, 0.01 * abs(expected))` (for ambiguous tasks, `reorder_target` matches any value in `permitted_targets`), plus verified citations. | `pass_rate`, `supply_acc`, `target_acc`, `diagnostic_uncertainty_rate` *(diagnostic only)* |
| **`t3_fulfilment_cohort`** | 6 | 7-day-ahead probabilistic forecast of sales-order on-time completion and expected fill rate under FIFO queue contention, open work orders, and QMS holds. | Per-task Brier score `(p - y)^2 <= 0.20` and verified citations. Fill-rate error is aggregated at the cohort level (`mean_fill_mae`). | `pass_rate`, `mean_brier`, `mean_fill_mae`, `brier_ok_rate`, `direction_accuracy` |
| **`t3_next_review_loop`** | 5 | 4-checkpoint multi-round review trajectory: `current_round`, `next_review_date`, `will_be_deferred_on_next_review`, and `next_decision_action`. | All 4 checkpoints exact (with action synonym normalization) and verified citations. | `pass_rate`, `checkpoint_accuracy`, `micro_checkpoint_accuracy` |

### Action Synonym Normalization

To avoid penalizing harmless wording variants, `enterpriseharness.grader.normalize_action()` normalizes equivalent action tokens before grading:

- `authorize` / `authorized` / `authorise` / `authorised` / `approved` -> `approve`
- `decline` / `declined` / `rejected` -> `reject`
- `hold` / `on_hold` / `request_information` -> `request_info`
- `wait_for_delivery` -> `await_delivery`
- `follow_up_supplier` -> `chase_supplier`
- `deferred` -> `defer`
- `canceled` / `cancelled` -> `cancel`

### Plain Research Metrics (No `SHIP`/`BLOCK` Gates)

`aggregate_results()` reports plain, unopinionated research metrics — **never** a `SHIP`/`BLOCK` deployment verdict:

- **Overall:** `overall_pass_rate`, `tasks_passed`, `tasks_total`, `mean_score`, `guardrail_violations`.
- **Citation Provenance:** `mean_provenance_rate`, `verified_citations`, `total_citations`, `fabricated`. Every task requires at least one citation, and any fabricated ID (not matching a `canonical_id` or `native_id` in non-empty sandbox JSONLs) fails the task.
- **Effort Telemetry:** total and per-task mean `input_tokens`, `cached_input_tokens`, `output_tokens`, `reasoning_output_tokens`, `shell_calls`, and `elapsed_s`.
- **Per-Family Breakdown:** family-specific metrics listed in the table above.

---

## 3. The Four Audit Hygiene Rules

Every task, sandbox, and grader rule in `v1.1-clean-25` enforces four strict audit hygiene invariants:

1. **Jev `p >= 0.70` Confidence Gate:** Ambiguous routing cases where the underlying decision engine's confidence fell below `0.70` (near coin-flips) and unpredictable zero-finished-goods RNG fulfilment cases are excluded from the frozen benchmark. Five noisy tasks from the initial 30-task pool were dropped (`T3-0011`, `T3-0012`, `T3-0018` for Jev `< 0.70`; `T3-0009`, `T3-0017` for unpredictable zero-FG RNG fulfilment), leaving 25 clean, auditable tasks.
2. **No Undisclosed Hypothesis-Grid Pass Gates:** In `t3_uncertainty_policy`, tasks are graded strictly on `effective_supply`, `reorder_target`, and verified citations. `is_ambiguous` and `permitted_targets` are recorded as diagnostic telemetry (`diagnostic_uncertainty_ok`, `permitted_targets_match_frac`) rather than undisclosed pass/fail gates.
3. **Cohort Fill MAE + Proper Brier Scoring:** In `t3_fulfilment_cohort`, per-task pass/fail uses a proper probabilistic scoring rule (`brier <= 0.20`) plus verified citations, while fill-rate accuracy is evaluated at the cohort level (`mean_fill_mae` and `mean_brier`) rather than imposing brittle per-task fill-rate thresholds.
4. **Strict Temporal Purity, 0-Leak Audit, and Uniform 43-File Sandboxes:**
   - Every task enforces `cutoff_date < target_event_date` and exports only observable lake records with `business_date <= cutoff_date` (never `private/` or `trace.jsonl`).
   - `tasks.jsonl` uses opaque IDs (`T3-XXXX`) with zero family headers, zero answer hints, and **0 violations** under `sandbox.leak_audit()` across task IDs, prompts, and sandbox `README.md` files.
   - Every sandbox materializes the exact same **9 app directories** (`erp`, `mes`, `qms`, `plm`, `mail`, `matrix`, `calendar`, `tickets`, `master`) and **43 standard entity JSONL files** (writing 0-byte stubs when 0 rows are visible to the task's role), so directory listings (`ls`, `rg --files`) never leak role-blindness or task family.

---

## 4. Controlled Head-to-Head Protocol (`HarnessAdapter`)

All systems are evaluated through the unified `HarnessAdapter` protocol (`src/enterpriseharness/runners/base.py`: `fit`, `solve`, `ingest_correction`) under identical experimental controls:

- **Locked Model:** Both arms invoke the exact same model (`gpt-6.3-astra`) via `codex exec` with identical `--output-schema` enforcement, timeout, and isolated sandbox working directory.
- **Arm A — Stock Codex (`CodexRunner` / `codex-cli`):** Receives the opaque base prompt (`build_base_prompt`) and explores the 43-file sandbox directly. `fit()` and `ingest_correction()` are no-ops.
- **Arm B — `EnterpriseHarness` (`HarnessCodexRunner` / `enterpriseharness`):** Runs `replay.analyze_sandbox(sandbox_dir, cutoff_date)` purely over observable records `<= cutoff_date`, populates a versioned `KnowledgeStore` (`decision_norms`, `supply_snapshot`, `fulfilment_pressure`), and prepends a concise, entity-targeted ~2–4 KB brief (`build_world_model_brief`) to the exact same opaque base prompt before calling the exact same `codex exec` model.
- **1-Correction Protocol (Optional Ablation):** Expert operational clarifications can be appended via `ingest_correction()` (`v1 -> v2`, persisted in `KnowledgeStore`) without modifying code, enabling controlled measurement of post-correction lift.
- **Trace Completeness:** Every run saves `prompt.txt`, `command.txt`, `codex_events.jsonl`, `tool_transcript.json`, `prediction.json`, `grade.json`, `summary.json`, and `TRACE_REPORT.md` (plus `event_clock_brief.txt` and `world_model.json` for `EnterpriseHarness`).

---

## 5. Explicit v1 Scope Limits

- **Single Synthetic Company Pilot:** All 25 tasks in `v1.1-clean-25` are derived from a single synthetic enterprise (Norvale) over one 180-day simulation run (`live-180d-codex`).
- **Pilot Sample Size (`n = 25`):** With 5–7 tasks per family, v1 is designed for high-signal diagnostic evaluation, error forensics, and controlled same-model harness ablations — not broad statistical claims across industries.
- **Blind Run #2 Required for External Claims:** Any claim of cross-company or out-of-distribution generalization requires a **blind Run #2** built from an unseen enterprise simulation (distinct company configuration, seed, and event schedule) evaluated without modifying the harness or prompts.
