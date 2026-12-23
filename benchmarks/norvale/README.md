# Norvale — Unified Enterprise Event-Clock Benchmark

To eliminate duplicate Norvale dataset names (`type3_prospective`, `dev30`, `ontology-bench/norvale`), all Norvale evaluations are consolidated under **one benchmark (`norvale`)** with explicit subsets defined in [`manifest.json`](manifest.json):

| Subset | Tasks | What It Tests | Status |
|---|---:|---|---|
| `norvale/prospective_t3` | 25 | Decision-time Event Clock (`cutoff < target_event`) across 9 apps + role blindness | **Active (frozen)** |
| `norvale/cross_system` | 12 | 47-table cross-system ERP/MES/QMS/PLM join & lineage reconstruction | **Active** |
| `norvale/counterfactual_fork` | TBD | Counterfactual branching via `EnterpriseEngine.fork()` at cutoff `t` | Planned |
| `norvale/sealed_holdout` | TBD | Blind new-seed run with dated policy shift + second manager | Planned |

Companion external Event-Clock benchmarks: **BPI Challenge 2019** (real Dutch multinational PO log) and **World of Workflows** (ServiceNow, 93 workflows).
