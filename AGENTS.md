# Instructions for Coding Agents (EnterpriseHarness)

Read [`README.md`](README.md) → [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) → [`docs/CHECKPOINT.md`](docs/CHECKPOINT.md) before any work.

## Core Thesis (Do Not Drift)
- **State Clock vs. Event Clock:** Enterprise software records flat current snapshots (State Clock). Real operational decisions depend on the Event Clock (what happened, in what order, and why across separate systems).
- **One general, non-hardcoded World Model:** [`src/enterpriseharness/world_model.py`](src/enterpriseharness/world_model.py) (`MinimalWorldModel` + OCEL 2.0 Temporal KG export) is the single converged core. **Never** add company-specific warehouse names, email regexes, Salesforce table lists, or benchmark-specific calculators (`replay.py` is legacy reference only).
- **Company-specific rules live as versioned data, not code:** Use `ExpertRuleCard` / `KnowledgeStore` (`v1 -> v2`, gated by `learned_at <= cutoff` AND `valid_from <= cutoff`, with `retired` for drift).
- **Plug-in World Model + Governance Layer:** EnterpriseHarness plugs into *any* agent runtime (Codex, Claude Code, or API loops). Do not rebuild generic bash loops; focus on auto-discovered joins, signed ledgers, timelines, empirical transitions, pure historical-replay evolution, and provenance checks.

## Evolution Loop Invariants (`src/enterpriseharness/evolution.py`)
1. **Pure function:** `evolve_from_snapshots(snapshots_by_day, role, cutoff_date)` — zero shared mutable state across tasks. Must pass shuffle-invariance and future-record-invariance tests.
2. **True daily snapshots:** Never rewind a mutated final sandbox JSONL; use `ObservableLakeView.load_snapshot(day, role)`.
3. **Bi-temporal gating:** Every promoted card records `learned_at` (max evidence date) and `valid_from`.
4. **Process-hold separation:** Separate automated guardrail/process holds from manager judgment.
5. **Budget protection:** Always reserve brief space for focal evidence before rendering rule cards (max 4 cards).

## Branching & Hygiene
- Maintain two clean long-lived branches on `origin`: `main` (stable/verified) and `dev` (active integration). Use git worktrees for feature branches.
- Keep external benchmark data, traces, and SQLite snapshots under `external_benchmarks/` (gitignored). Never commit secrets, answer keys inside agent workspaces, or raw service dumps.
- Run `uv run ruff check .`, `uv run ruff format --check .`, and `uv run pytest tests -q` before committing.

## Pointers to Related Work
- **Simulator (State + Event Clock + `Engine.fork()`):** [`/data/enterprise/enterpriseengine`](https://github.com/debsagar/enterpriseengine)
- **Prior Ontology / World-Model / RCA Audits:** `/data/enterprise/ontology-bench/`, `/data/enterprise/world-model-harness/`, `/data/enterprise/world-model-bench/`
- **Manager Vision & Blog Draft:** `/data/enterpriseknowledge/meta/manager-context.json`, `/data/enterpriseknowledge/meta/sff-video-review/transcript.txt`, `/data/enterprise/blog-benchmark/BLOG_DRAFT.md`
