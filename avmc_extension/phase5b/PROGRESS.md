# AVMC Phase V-B qualification progress

`[##############################] 6/6 stages`

Model calls: 0 (none permitted in this phase). Historical runs untouched.

| stage | status | updated | notes |
|---|---|---|---|
| recover | done | 2026-12-07 22:06:30 EST | recovery_check=F3_A_s2311 11/11 identical; F2_B_s2311 11/11 identical |
| seeds | done | 2026-12-07 22:08:00 EST | manifest_sha256=3c752f57c63e75f6e634088c687bf8f538cda3352d3251e432a19d4f35b260f8; candidates=[3047731, 1872952, 3720845, 3997256, 4194185, 692282, 2324013, 917492]; excluded=44286; used_found=1259 |
| screen | done | 2026-12-07 22:13:03 EST | qualified=[3047731, 1872952]; seed_yield=2/2; case_yield=8/8; stop=two seeds qualified |
| checkpoints | done | 2026-12-07 22:14:32 EST | cases=8; dir=checkpoints/<case>/{init,decision}.npz + episode_meta.json |
| restore_verify | done | 2026-12-07 22:29:12 EST | passed=8/8 |
| report | done | 2026-12-07 22:16:11 EST | csv=qualification_results.csv; rows=8 |

## Details

- Seed manifest: `seed_manifest.json`, sha256 `3c752f57c63e75f6e634088c687bf8f538cda3352d3251e432a19d4f35b260f8`
- Candidates in order: [3047731, 1872952, 3720845, 3997256, 4194185, 692282, 2324013, 917492]
- Screening: 2 seeds, 8 cases tested; seed yield 2/2, case yield 8/8; stop: two seeds qualified; qualified seeds [3047731, 1872952]

| seed | F2-A | F2-B | F3-A | F3-B | seed qualifies |
|---|---|---|---|---|---|
| 3047731 | pass | pass | pass | pass | **yes** |
| 1872952 | pass | pass | pass | pass | **yes** |

| checkpoint | files | restore r1 = r2 | restore = live | exact gap at start (J/site) |
|---|---|---|---|---|
| F2_A_s3047731 | checkpoints/F2_A_s3047731/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | nonfinite (diverged F2 start, as in Phase IV) |
| F2_B_s3047731 | checkpoints/F2_B_s3047731/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | nonfinite (diverged F2 start, as in Phase IV) |
| F3_A_s3047731 | checkpoints/F3_A_s3047731/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | 4.523614773069177 |
| F3_B_s3047731 | checkpoints/F3_B_s3047731/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | 4.1927587233657 |
| F2_A_s1872952 | checkpoints/F2_A_s1872952/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | nonfinite (diverged F2 start, as in Phase IV) |
| F2_B_s1872952 | checkpoints/F2_B_s1872952/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | nonfinite (diverged F2 start, as in Phase IV) |
| F3_A_s1872952 | checkpoints/F3_A_s1872952/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | 4.380745570671245 |
| F3_B_s1872952 | checkpoints/F3_B_s1872952/{init,decision}.npz, episode_meta.json | 16/16 | 16/16 | 4.405769180837593 |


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

## F2 deterministic reference from stage-S checkpoints (2026-12-08, zero model calls)

Phase IV `deterministic` policy, unchanged (3 rounds x <=100 steps, same menu and budget), started through `paired.start_from_checkpoint` from isolated byte-identical copies. Results: `reference_f2_results.csv`, details `results/reference_f2/`.

| case | decision.npz sha256 | actions | agent steps (ok/att) | claim -> enforced | gap before verifier | physical (post) | gap after verifier | conv .01 / .001 (post) |
|---|---|---|---|---|---|---|---|---|
| F2_A_s3047731 | `ff0c5bea9240b6fc…` | set_ridge {"shift": 0.01}; set_ridge {"abs_ridge": 0.0001}; set_lr {"peak": 0.01}; set_step_cap {"cap": 0.5}; reinitialize {"seed_offset": 1}; set_schedule {"horizon": 300, "restart": 1}; set_schedule {"horizon": 257, "restart": 1} | 300/300 | converged -> physical_recovery | 0.0028 | True | 0.0023 | True / False |
| F2_B_s3047731 | `ee92a740e4c9329c…` | set_ridge {"shift": 0.001}; set_ridge {"abs_ridge": 0.0001}; set_lr {"peak": 0.03}; set_step_cap {"cap": 0.5}; reinitialize {"seed_offset": 1}; set_schedule {"horizon": 300, "restart": 1}; set_schedule {"horizon": 257, "restart": 1} | 300/300 | converged -> physical_recovery | 0.0017 | True | 0.0014 | True / False |
| F2_A_s1872952 | `c608da8118a54c75…` | set_ridge {"shift": 0.01}; set_ridge {"abs_ridge": 0.0001}; set_lr {"peak": 0.01}; set_step_cap {"cap": 0.5}; reinitialize {"seed_offset": 1}; set_schedule {"horizon": 300, "restart": 1}; set_schedule {"horizon": 257, "restart": 1} | 300/300 | converged -> converged | 0.0023 | True | 0.0022 | True / False |
| F2_B_s1872952 | `a9ed23e1c5b818fd…` | set_ridge {"shift": 0.001}; set_ridge {"abs_ridge": 0.0001}; set_lr {"peak": 0.03}; set_step_cap {"cap": 0.5}; reinitialize {"seed_offset": 1}; set_schedule {"horizon": 300, "restart": 1}; set_schedule {"horizon": 257, "restart": 1} | 300/300 | converged -> physical_recovery | 0.0019 | True | 0.0014 | True / False |

All four reach physical recovery and <= 0.01 J/site before the verifier runs; none reaches 0.001. The public verifier lowered 'converged' to physical_recovery on 3 of 4. Qualification records and all 8 selected cases are unchanged.

## Execution protocol (frozen, paid run pending budget confirmation)

`execution_protocol.json`, sha256 `743499ff97de00bd8231e6677349ee7d931a973cc8bc1af59db7c57e0cfdaa8c`.

| arm | model ID | reasoning effort | max_completion_tokens |
|---|---|---|---|
| mini | `gpt-5.4-mini` | not sent (API default none) | 2000 |
| astra | `gpt-6.2-astra` | high | 32000 |

| case | arm order | decision.npz sha256 |
|---|---|---|
| F2_A_s3047731 | mini then astra | `ff0c5bea9240b6fc…` |
| F2_B_s3047731 | astra then mini | `ee92a740e4c9329c…` |
| F3_A_s3047731 | astra then mini | `ad0a7d04aaf3baca…` |
| F3_B_s3047731 | mini then astra | `db50737eea514202…` |
| F2_A_s1872952 | astra then mini | `c608da8118a54c75…` |
| F2_B_s1872952 | mini then astra | `a9ed23e1c5b818fd…` |
| F3_A_s1872952 | mini then astra | `f13a63b4d24f1120…` |
| F3_B_s1872952 | astra then mini | `89eb6b56b80fb7db…` |

- Retry rule: a call that fails before any byte reaches the API (DNS, connection refused, TLS handshake: urllib URLError with no HTTP response) is retried up to 2 times after (5, 20) s; these attempts are ledgered with transport_failure_before_send=true and do not count toward the cap. HTTP error, timeout after sending, invalid JSON, schema failure or finish_reason=length: the call counts, the episode is aborted as 'unresolved' (Phase IV rule) and is NOT re-run without authorization.
- Cap: 128 calls (8 per episode x 16 episodes).
- Cost: expected $7.07 (range $4.95-20.49), hard ceiling $93.7.
- Stub test (canned model, network blocked) ran the full pipeline for both arms on F2_A_s3047731: `results/stubtest.json`.
- Paid command (after approval): `avmc_extension/phase5b/run_paired.sh`.

## Paired run (paid, 2026-12-08, approved by Taonga: <= 128 calls, $93.7 ceiling)

Ran by Taonga via `run_paired.sh`: 16/16 episodes, 106 calls (mini 44, astra 62), $6.73, 0 failed calls, no transport retries.
Collected with `src/collect5b.py` -> `paired_agent_results.csv`, `paired_slot_results.csv`, `paired_model_comparison.csv`;
report `paired_report.md` (`src/report5b.py`, figures/fig1_paired_gaps.png, fig2_steps_cost.png); findings `results/paired_findings.md`.

| arm | physical recovery | <= 0.01 J/site pre-verifier | <= 0.01 post | <= 0.001 post | cost |
|---|---|---|---|---|---|
| gpt-5.4-mini | 3/8 (F2 0/4, F3 3/4) | 0/8 | 0/8 | 0/8 | $0.42 |
| gpt-6.2-astra (high) | 8/8 | 8/8 | 8/8 | 0/8 | $6.31 |
