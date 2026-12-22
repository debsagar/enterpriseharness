# EnterpriseHarness

## Abstract

`EnterpriseHarness` builds an Event-Clock world model and OCEL 2.0 temporal knowledge graph over role-scoped, cutoff-enforced multi-application enterprise logs (`ERP`, `MES`, `QMS`, `PLM`, `Mail`, `Matrix`, `Calendar`, `Gitea`, `Directory`), paired with an executable post-prediction invariant verifier. We evaluate it head-to-head against stock Codex CLI on the exact same locked model (`gpt-6.3-astra`) across 25 Type-3 Prospective Event-Clock tasks.

## Architecture

![EnterpriseHarness Architecture](docs/architecture.svg)

## Scores

| Metric | Stock Codex (`gpt-6.2-sol`) | Stock Codex (`gpt-6.3-astra`) | `EnterpriseHarness v0.1` (`gpt-6.3-astra`) | **`EnterpriseHarness v0.2` (`gpt-6.3-astra`)** |
|---|---:|---:|---:|---:|
| **Overall Pass Rate** | 80.0% (20/25) | 80.0% (20/25) | 84.0% (21/25) | **88.0% (22/25)** |
| **Mean Score** | 0.8690 | 0.8832 | 0.9445 | **0.9469** |
| `t3_flip_triage` (7) | 57.1% (4/7) | 85.7% (6/7) | **100.0% (7/7)** | **100.0% (7/7)** |
| `t3_next_review_loop` (5) | 80.0% (4/5) | 60.0% (3/5) | 60.0% (3/5) | **100.0% (5/5)** |
| `t3_uncertainty_policy` (7) | 85.7% (6/7) | 85.7% (6/7) | **100.0% (7/7)** | 85.7% (6/7) |
| `t3_fulfilment_cohort` (6) | 100.0% (6/6) | 83.3% (5/6) | 66.7% (4/6) | 66.7% (4/6) |
| **Citation Provenance** | 99.4% | 100.0% | 100.0% | **100.0%** |
| **Mean Effort (Cmds / Wall Clock)** | 6.24 / 37.8s | 6.12 / 35.9s | 7.48 / 42.0s | **5.92 / 34.6s** |
