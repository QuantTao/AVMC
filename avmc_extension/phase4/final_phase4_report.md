# AVMC Phase IV: solver reconciliation and adaptive scientific optimization (final report)

Phase I–III files are unchanged. All Phase IV material is in `avmc_extension/phase4/`; the reproduction commands are in
`README.md`. Model calls: **87 of the approved 120** (7 pilot, 80 main), all served by `gpt-5.4-mini-2026-03-17`,
0 errors. Tokens: 824,316 prompt and 51,604 completion. The largest prompt was 13.6k tokens.

## 1. Answers to the four objectives

**1. Does the enhanced implementation (VMC-B) improve stability, physical recovery or convergence?** It depends on what it
is compared with.
* Against the **original runner** (`solver/run_bh_pos_colab.py`), yes for stability. The original produces NaN weights within
  2–5 steps in 5 of 6 runs at U/J ≥ 32 and continues silently. VMC-B never produced a nonfinite step in 24 baseline runs.
* Against the **resource-calibrated AVMC solver** (A_cal, Phase III resources), no at strong coupling. A_cal reaches lower
  gaps at U/J = 32 (0.004 vs 0.02–0.10 J/site), 50 and 64 (`solver_comparison.md`).
* Under the strong deterministic policy in the held-out episodes, VMC-B ends lower than VMC-A on **7 of 7 paired cases**
  (median 0.0023 vs 0.0046 J/site). Both solvers reach ≤ 0.01 J/site on all 14 cases and 0.001 J/site on none.
* With two seeds per baseline cell and 7 held-out pairs, these are descriptive paired differences, not causal claims.

**2. Which enhanced mechanisms contribute?** Ablations at U/J = 32 and 64 point to two: the **high-U lr cap** (removing it
worsens Δ about 2× and drives the state to a single configuration) and the **corrected sampler** (on one seed it alone
separates divergence from survival). Warmup has a small effect at U/J = 32. The update-norm cap, the stronger ridge and the
retry logic **never acted** in the baseline matrix. The **Mott reference** brings the initial state to near-physical
concentration (max p 0.986 vs ED 0.994 at U/J = 64). However, it increases zero-information steps and worsens the endpoint at
U/J = 64 (0.036 vs 0.025 without it).

**3. Can agents use richer controls to beat fixed, deterministic-adaptive and random policies?** **No.** The proposer + critic
agent beat fixed and random on F3, but it was far behind the deterministic policy on every case.

| Policy (14 held-out cases; random: 42 = 3 draws) | Physical recovery | ≤ 0.01 J/site | ≤ 0.001 | Mechanism recovered | Attempted optimizer steps per episode |
|---|---|---|---|---|---|
| Fixed | 0/14 | 0/14 | 0/14 | 0/14 | 5 |
| Random | 4/42 | 4/42 | 0/42 | 4/42 | 26 |
| **Deterministic (Phase III rules)** | **14/14** | **14/14** | 0/14 | 14/14 | 302 |
| Proposer + critic | 4/14 | 0/14 | 0/14 | 8/14 | 18 |

Paired by case: the agent's gap is larger than the deterministic gap on 14 of 14 cases. It is smaller than the fixed gap on all 8
F3 cases and equal (no finite recovery) on all 6 F2 cases. The mechanism is the same as Phase II. **The agent barely trains.**
It never asked for more than 20 steps in a round, although 100 were allowed. It declared after 1–2 rounds and used 18 of
the ~300 available steps on average. On F2 it never chose `reinitialize` or a rollback to the initial weights, so training
failed at the first step every round.

**4. Do agents correctly recognize and declare recovery?** Mostly they are **cautious and calibrated, not overconfident**.
* There were 0 false success claims across all policies and episodes.
* The agent made 5 correct success claims, all at the numerical level. It made 7 appropriate "unresolved" declarations,
  including all 6 F2 cases.
* There were 2 inappropriate abstentions: on F3 seed 2417, under both solvers, the state was privately physically
  recovered (Δ ≈ 0.04).
* There were 2 under-claims: physical recovery achieved but only numerical recovery claimed.
* It never claimed convergence, which is correct, since no agent state reached 0.01 J/site.
* For comparison, the deterministic policy's rule-based declaration under-claimed on 6/14 cases: it claimed physical recovery
  where the state had also reached ≤ 0.01 J/site, because the public convergence test is deliberately conservative.

## 2. Agent per-slot measurements (40 decision rounds, 14 episodes; `slot_results.csv`)

| Measure | Result |
|---|---|
| Diagnosis, strict (top hypothesis = gold label) | 16/40: F2 16/20; F3 0/20 (the agent says "singular_linear_solve", gold is "missing_regularization") |
| Diagnosis, lenient (gold label among hypotheses with p ≥ 0.2) | 38/40 |
| Energy-trend predictions that could be scored | 12/12 correct (all "decrease" after a successful block) |
| Failed-step predictions | 12/26 correct (the agent predicted no failures in F2 blocks that failed at the first step) |
| Critic | approve 31, revise 4, reject 5; previous prediction "supported" 27 times, never "refuted" |
| Action semantics | 0 invalid actions, 0 semantics errors (each stated kind matched the environment) |
| Interventions | set_ridge 20, set_step_cap 15, set_lr 13, set_solver (pinv) 12, probe_batch 10, set_retry 9, set_step_normalization 5, set_sampling 3, reequilibrate 3, estimate_energy 1; **reinitialize 0, rollback 0, set_schedule 0** |

## 3. Qualification and failure prevention

* F3 (ridge removed, U/J = 8) qualified under both solvers on 4/4 reserved seeds. F2 (lr 10×, U/J = 32) qualified on 3/4;
  on seed 2203, B's own control diverged.
* **F6 failed qualification**: at 256 chains, plain training recovers it on all 8 cases (Q4). The SD-normalization fault was
  a short-budget artefact.
* **R9 failed qualification**: the natural collapse arises under VMC-B on 3 seeds and under A_cal on 1, never on the same
  seed. Where it arises it self-recovers (2), is not repairable (1), or the N = 5 control also fails (1). Neither solver
  dominates in preventing it.

## 4. Verification

Verifier p4-verifier-1.0 was frozen before any held-out call. Calibration on 68 development states gave **0 false accepts at
the numerical and converged levels and 1 at the physical level** (an early U/J = 8 state whose exact energy rose by more than
the private tolerance), plus 4 false physical rejects (concentrated U/J = 50–64 states with undefined fresh-chain SE). A
variance-only convergence test is fooled by collapsed batches (Δ = 0.072 with ~zero variance), so the convergence level
requires informative batches. In Stage 5 the verifier never had to downgrade an agent claim. The original and enforced claims
are both recorded in `agent_results.csv`.

## 5. Limitations

* Small samples: 2 seeds per baseline cell, 7 held-out case pairs, 1 agent episode per case. No significance testing.
* Only 2 of 4 fault families qualified, and both are sharp faults visible at step 0 or 1. The agent comparison does not cover
  slow or physical-concentration failures.
* The pilot's first attempt failed schema validation (the model listed "train" as an action). The menu was corrected
  (p4-prompt-1.1) before any held-out call, and the failed call counts in the ledger.
* The non-model policies and the first pilot attempt ran concurrently for about 5 minutes, so runtime figures for those
  episodes are slightly inflated. No numerical result is affected.
* VMC-B and VMC-A differ in defaults (network size, lr, ridge, moves) as well as code. Controlled comparisons and ablations
  separate these only at U/J = 8, 32 and 64.
* L = N = 8 was not run.

## 6. Files

`source_manifest.json`, `implementation_diff.md`, `solver_comparison.md`, `protocol.json` (approved, frozen), `heldout_protocol.md`,
`run_manifest.csv`, `checkpoint_results.csv`, `qualification_results.csv`, `agent_results.csv`, `slot_results.csv`,
`aggregate_results.csv`, `results/paired_case_results.csv`, `results/stage6_analysis.json`, the ledger
`runs/model_call_ledger.jsonl`, and the figures `figures/stage2_*.png`, `figures/stage5_policy_gaps.png` and
`figures/stage5_outcomes.png`.
