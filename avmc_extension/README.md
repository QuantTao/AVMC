# avmc_extension: AVMC Phase II

This folder holds the Phase II extension of the AVMC project. It covers literature-grounded scientific agents, executable verification, and new VMC failure families on the 1D Bose–Hubbard ring (position basis, BosonTransFormer, minSR).

Start with `reports/extension_results.md`, which has the executive summary, the stage table, the pilot trajectories, resources, and reproduction commands. Then read `reports/scientific_findings.md` for the numerical results.

| Path | Contents |
|---|---|
| `protocol/` | `extension_protocol.json` (seeds, budgets, endpoints), `qualification_gates.json`, `scoring_rules.json`, `experiment_manifest.csv`, `CHANGELOG.md` |
| `literature/` | `claims_v2.json` (36 cards), `claims_v2_agent.json` (the agent-facing subset), `references.bib`, `source_notes.md`, `architecture_comparison.md`, `hypothesis_intervention_map.md`, and the minSR PDF |
| `src/fault_lab/` | `engine.py` (faultlab-identical training plus float64 diagnostics, snapshots and controlled interventions), `ansatz.py` (MLP and Jastrow) |
| `src/verification/` | `gates.py`: levels A/B/C, the public gate, and the private ED check (evaluation only) |
| `src/agents/` | `environment.py` (live-numerics actions, provenance, no-op semantics), `roles_v2.py` (prompts and the budgeted ledgered client), `run_episode.py` |
| `src/experiments/` | `qualify`, `make_cases`, `live_training`, `architecture`, `episodes` |
| `src/analysis/` | `sweep_inventory`, `phase1_verification`, `build_literature`, `recompute_level_c`, `aggregate`, `figures`, `manifest`, `progress` |
| `tests/` | 9 tests: engine equivalence, continuation, minSR equations, semantics, gates |
| `runs/` | `sweep_archive`, `qualification`, `cases`, `live_training`, `architecture`, `development` (episodes), `heldout` (empty), `model_call_ledger.jsonl` |
| `results/` | the CSV tables and `figures/` (PDF + PNG) |
| `reports/` | results, findings, limitations, audit, paper outline, held-out plan |
| `PROGRESS.md`, `progress.json` | machine-readable tracker; regenerate with `src/analysis/progress.py` |

Python: the numerics use `.venv/bin/python` (JAX 0.12.1, flax 0.12.12). The analysis and figures use the system `python3` (numpy, matplotlib 3.9.3).
