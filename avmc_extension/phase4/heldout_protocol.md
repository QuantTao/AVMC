# Phase IV Stage 5: proposed held-out protocol (FOR APPROVAL; no held-out model call made)

Machine-readable version: `protocol.json` (version p4-protocol-1.0, with SHA-256 of every source file that runs).

## Cases (qualification: `qualification_results.csv`, `results/qualification_selection.json`)

Qualification ran on four fresh reserved seeds (2203, 2311, 2417, 2521; never used in Phases I–IV development) under both
solvers at 256 chains. A case qualifies when the fault arises (Q1), the matched control is healthy (Q2), a known repair recovers
within the policy budget (Q3), and **the fault persists without intervention** (Q4: the fixed policy does not reach physical
recovery).

| Family | U/J | Fault (same mechanism in both solvers) | Qualified seeds (both solvers) | Outcome elsewhere |
|---|---|---|---|---|
| F3 | 8 | ridge removed (`ridge_mode = zero`) → singular solve at step 0 | 2203, 2311, 2417, 2521 | — |
| F2 | 32 | peak lr 10× the solver's base (A 0.1, B 0.3) → divergence at step 1 | 2311, 2417, 2521 | 2203: B's own control (lr 0.03) also diverges, excluded |
| F6 | 32 | step divided by SD(E_loc) | none | Arises on all 8 cases, but **fixed training recovers on all 8** (Δ 0.002–0.03), so it does not test intervention |
| R9 | 32 | none (natural sampling collapse) | none | Arises under A_cal only on 2521 and under B on 2203, 2311, 2417. Self-recovers on A 2521 and B 2417, not repairable on B 2203, N = 5 control fails on B 2311 |

So **7 matched cases × 2 solvers = 14 cases per policy**. R9 and F6 are reported as failed qualification. Note the cross-solver
prevention for R9: on 2203/2311/2417 the collapse happens under B but not under A_cal, and on 2521 the reverse.

## Policies (identical menu, budget, observation, verifier and declaration format)

| Policy | What it does | Model calls |
|---|---|---|
| fixed | trains 3 × 100 steps with the case settings, rule-based declaration | 0 |
| deterministic | Phase III rules each round: restore ridge + absolute floor after a singular solve; larger batch (512) + fresh re-equilibration on collapse; lr to base + cap 0.5 + reinitialize on divergence; remove SD normalization; clear the retry shrink; extend/restart the cosine; then train 100 | 0 |
| random | 0–2 random actions per round from the same menu and grid, then train 100; 3 draws per case | 0 |
| proposer + critic | rounds 1–3: proposer plans (diagnosis, ≤ 4 actions, ≤ 100 steps, numerical prediction, falsifier), critic assesses the previous prediction and approves, revises or rejects; round 4: declaration (proposer claim, critic may lower it) | ≤ 8 per episode |

Budget per episode: 500 attempted optimizer steps in total. That is the history (≤ 60), 3 blocks of ≤ 100 steps, and a
40-step validation reserved for the verifier. Discarded branches and restarts count. Sampler moves and audits (≤ 6 probes or
estimates) are charged separately. The case starts after the fault history, and the failed attempt stays in the public trace.

## Verification (frozen: `src/verifier.py`, SHA-256 `0dc138de09c7…`)

* The public verifier runs its own 40-step validation and two fresh-chain estimates. **numerical_recovery**: all steps valid,
  conditioned, bounded. **physical_recovery**: also a consistent fresh-chain estimate below the unit-filling bound 0 by 2 SE,
  with no energy rise. **converged**: also a plateau and local-energy variance ≤ 0.1 J² per site on informative batches.
* Calibration on 68 development states (`results/verifier_calibration_summary.json`):

  | Level | Correct accept | **False accept** | False reject | Correct reject |
  |---|---|---|---|---|
  | numerical | 64 | 0 | 0 | 4 |
  | physical | 56 | 1 | 4 | 7 |
  | converged | 14 | 0 | 22 | 32 |

  The one false physical accept is an early (k = 20) U = 8 state whose exact energy rose during validation by more than the
  private tolerance. The converged level is deliberately conservative.
* The original agent claim and the enforced claim are both recorded. Abstention and "unresolved" are always allowed.
* Private scoring (never shown): Δ, relative gap, fidelity, numerical/mechanism/physical recovery, Δ ≤ 0.01 and ≤ 0.001.

## Fixed experimental conditions

Model `gpt-5.4-mini` (VMC_MODEL), prompt version p4-prompt-1.0, literature fixed to the Phase II lit-v2 cards
(`literature/claims_v2_agent.json`, SHA-256 `c7e3f7a4d7b7…`), observation schema `env.observe()` (trajectory summaries, no ED).

## Exact maximum API budget

| Item | Maximum |
|---|---|
| Pilot (1 development episode, F3, seed 11, solver B; schema check only, excluded from results) | 8 calls |
| Main held-out episodes | 14 episodes × 8 = **112 calls** (target ≤ 128) |
| **Hard ledger cap (failed calls count)** | **120 calls** |
| Prompt tokens | measured 7.6k (round 1) to 10.1k (round 4); hard refusal above 20k per call; at most 2.40M in total, expected about 1.1M |
| Completion tokens | max 2,000 per call; at most 240k in total |

The ledger is `phase4/runs/model_call_ledger.jsonl` (separate from Phase II's). The client refuses call 121. No call is retried
automatically, and no synthetic response is ever substituted.
