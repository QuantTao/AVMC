## Pre-freeze audit (2026-12-08, zero model calls)

Original evidence preserved verbatim in `results/audit_original/` (MANIFEST.json lists sha256 of every file and checkpoint).

### F2 starting gaps: two different stages

`qualification_results.csv` decision_delta and the original PROGRESS.md 'exact gap at start' describe DIFFERENT states:
- **Stage Q (qualification decision state)**: qualify.py `qualify_case` -> `rep` episode, start + 1 history step (step 0); used only as the Q3 oracle's starting point. Its gap is finite.
- **Stage S (agent start state)**: decision.npz, start + fault window stopped at the first failed step (steps 0, 1 accepted; step 2 rejected). This is the state behind the first public observation. Its exact gap is undefined (log-psi nonfinite).

| case | CSV decision_delta (stage Q) | recomputed stage Q | PROGRESS.md starting gap (stage S) | recomputed stage S via entry point | finite log-psi | decision.npz sha256 | step (Q / S) |
|---|---|---|---|---|---|---|---|
| F2_A_s3047731 | 37.3074 | 37.3074 | nonfinite (diverged F2 start, as in Phase IV) | nonfinite | 0/462 | `ff0c5bea9240b6fc…` | 1 / 2 |
| F2_B_s3047731 | 16.0338 | 16.0338 | nonfinite (diverged F2 start, as in Phase IV) | nonfinite | 0/462 | `ee92a740e4c9329c…` | 1 / 2 |
| F2_A_s1872952 | 0.1249 | 0.1249 | nonfinite (diverged F2 start, as in Phase IV) | nonfinite | 0/462 | `c608da8118a54c75…` | 1 / 2 |
| F2_B_s1872952 | 32.1249 | 32.1249 | nonfinite (diverged F2 start, as in Phase IV) | nonfinite | 0/462 | `a9ed23e1c5b818fd…` | 1 / 2 |

The first public observation the proposer receives comes from stage S (observation step 2, failed_steps [2]).

### Wiring

- The Phase V runner (`phase5/src/p5.py`) does not load checkpoints: it replays the fault history, its case list is hard-wired to seed 2311, and its fresh-chain seed strings point at Phase IV folders. Used as is for V-B it would run the wrong cases.
- Added `phase5b/src/paired.py`: `start_from_checkpoint(case, folder)` loads decision.npz (and init.npz for rollback) from a per-arm copy, keeps event/checkpoint writes in the arm's own folder, and seeds fresh-chain streams from one shared per-case string so both arms get the same evidence streams. `q5b.restore_episode` was rewired to the same code path, and the restore checks were repeated.

- Repeated restore checks: 8/8 cases, two independent processes each, all 16 fields equal to each other and to the live state.

### Q3 on F3-B seed 1872952

- Oracle (set_ridge shift 0.001, 3x100 steps): physical recovery **True**, converged at 0.01 J/site **False** (gap 0.0114), converged at 0.001 **False**.
- The historical Q3 predicate requires physical recovery only, so the case qualifies; all 8 selected cases are retained under the original Q1-Q4 rule.
- Historical precedent: none. No Phase IV qualification case had Q3 true with an oracle gap above 0.01, so this is the first such case.

### Paired dry run (mini arm vs Astra arm, API disabled)

| case | checkpoint copies = original | first observation identical | user message identical | private exact hidden | reference actions hidden | API calls |
|---|---|---|---|---|---|---|
| F2_A_s3047731 | True | True | True | True | True | 0 |
| F2_B_s3047731 | True | True | True | True | True | 0 |
| F3_A_s3047731 | True | True | True | True | True | 0 |
| F3_B_s3047731 | True | True | True | True | True | 0 |
| F2_A_s1872952 | True | True | True | True | True | 0 |
| F2_B_s1872952 | True | True | True | True | True | 0 |
| F3_A_s1872952 | True | True | True | True | True | 0 |
| F3_B_s1872952 | True | True | True | True | True | 0 |

Only the request envelope differs between arms (model, reasoning_effort, max_completion_tokens); the system and user messages are byte-identical.
