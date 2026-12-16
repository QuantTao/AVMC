# Phase III Stage 1: implementation audit

This note compares the original position-space NNVMC runner with the AVMC Phase II environment that the agents acted in. Every value below was read from code or from Phase II records. Where a value could not be recovered, the note says so.

## 1. What I found and where

| Item | Location | SHA-256 (first 12) | Status |
|---|---|---|---|
| Original runner, version with every requested flag | `~/Downloads/run_bh_pos_colab(5).py` (Aug 17) | `46dd4b032640` | Found. Its flag set matches the Stage 2 list exactly. |
| Original runner, later revision | `~/Downloads/run_bh_pos_colab(5)(1).py` (Aug 19) | `60b35e6274d2` | Found. It adds `--mott_ref_strength`, which defaults to c = 0 below the high-U threshold. At U = 9 it is numerically the same algorithm as v5. |
| Earlier runner (no high-U, retry or cap logic) | `vmc_replay/solver/run_bh_pos_colab.py` | `5baf3f79e3b5` | Archived in `solver/snapshot.json`. It lacks `high_u_*`, `warmup`, `max_step_norm`, `max_retries` and `retry_shrink`, so it cannot run the requested configuration. |
| `vmc.py`, snapshot version | `solver/vmc.py` = `~/Downloads/vmc0.py` = `vmc1.py` | `bfa3422b57b7` | The "far" proposal draws any site, including the source site. That gives a null move. |
| `vmc.py`, Aug 19 version | `~/Downloads/vmc.py` | `cb2da300b108` | This is the only difference: `far = (src + randint(1, L)) % L`, so the far proposal never picks the source site. |
| Network, lattice/ED | `solver/bose_qstage.py`, `solver/bose_lattice.py` | `6715fb4774d5`, `0c73d8add106` | `bose_lattice.py` is identical in both places. |
| Archived output of an original L = N = 7, U = 9 run | none | n/a | **Not found.** No log or result containing E0 = −3.0947885 exists anywhere in `~/Downloads`. Stage 2 can therefore re-execute the original code. It cannot be compared with an archived original result, except for the ED value. |

**Unrecoverable configuration fact.** The record does not say which `vmc.py` was imported when the original 256-chain, 500-step result was produced. The file dates suggest v5 (Aug 17) ran with the snapshot `vmc.py`, and v5_1 (Aug 19, 15:26) with the Aug 19 `vmc.py` (15:19). This is an inference from timestamps only. Stage 2 therefore runs both combinations and labels them A and B. It does not claim either one is the original.

## 2. Original runner and AVMC environment, side by side

"Original" means `run_bh_pos_colab(5).py` with the Stage 2 flags. "AVMC" means the Phase II engine (`avmc_extension/src/fault_lab/engine.py`, which uses `faultlab/lab.py`'s minSR step unchanged) as it ran the reserved cases (`runs/cases/*.json`).

| Quantity | Original runner (Stage 2 flags) | AVMC Phase II cases | Difference |
|---|---|---|---|
| System | L = N = 7, J = 1, U = 9 (dim 1716) | L = N = 6 (dim 462); U = 32 for R9, F6, F2; U = 8 for F3 | Different physical system. Phase II never ran L = 7. |
| Network | BosonTransFormer d_model 32, depth 2, heads 4, MLP 64; 19,650 parameters | width 24, depth 2, heads 4, MLP 48; 11,258 parameters | Smaller AVMC network |
| Chains, and samples per optimizer update | 256 chains, 256 samples per update (one configuration per chain) | 32 chains, 32 samples per update | 8× fewer samples per update in AVMC |
| Thermalization | `therm*L` = 50·7 = 350 single-boson moves per chain, once | `thermalization*L` = 30·6 = 180 moves per chain, once | Shorter in AVMC |
| Moves between updates | `sweeps*L` = 6·7 = 42 proposals per chain | `sweeps*L` = 4·6 = 24 proposals per chain | Fewer in AVMC |
| Chain initialization | All chains at unit filling (`vmc.init_configs`) | Same (`chain_init="unit"`) | Same. At U ≥ 32 this puts every chain on the Mott configuration. |
| Total optimizer steps | 500 | 60 per case fit. `continue_training` adds **20** steps per action. | See §3 for the steps agents actually ran. |
| Learning rate | 0.03 | 0.01 (F2 fault: 0.1). `reduce_learning_rate` multiplies by 0.1. | Different peak values |
| LR schedule | Cosine with floor: `0.05 + 0.95·½(1+cos(π·it/(steps−1)))` | Cosine with floor: `0.05 + 0.95·½(1+cos(π·step/total))`. For the case fits, total = 60. Each `continue_training` recomputes total = max(60, step+20). | Different denominator (steps−1 vs total). In AVMC, a continuation from step ≥ 40 starts low on the cosine. F6 (decision step 59) continues at ≈ 0.05–0.1 × lr. |
| Warmup | Linear over 10 steps, **only in large-U mode (U ≥ 50 J)**, so inactive at U = 9 | None | Inactive in both at the studied couplings |
| High-U settings | U ≥ 50: lr → min(lr, 0.002), shift → max(shift, 0.05). Inactive at U = 9 **and would be inactive at U = 32.** | None | n/a |
| Ridge | Trace-relative: `shift·tr(T)/C`, with shift = 0.001 | Trace-relative: `shift·tr(T)/n`, with shift = **0.01** (10× larger). F3 fault: ridge = 0. Actions: `absolute_ridge_floor` (max with 1e-4) and `pinv_solve` (float64 eigen-cutoff 1e-12). | The AVMC default ridge is 10× the original |
| Solve | `jnp.linalg.solve(T + ridge·I, ε)`, float32 | Same equation in float32. Float64 diagnostics (spectrum, condition number, residual) are recorded but not applied, except under `pinv_solve`. | Diagnostics only |
| Energy-SD normalization | None | None by default. F6 divides the direction by max(SD(E_loc), 1). | The F6 fault exists only in AVMC. |
| Update-norm bound | Projection of the parameter step to ‖Δθ‖ ≤ max_step_norm = 0.5, **only in large-U mode**, so ‖Δθ‖ is uncapped at U = 9 (`effective_max_step_norm = inf`) | `norm_cap=None` by default (uncapped). Actions: `trust_region` rejects a step with lr·‖d‖ > 1 and halves the lr. F6 qualification also used norm_cap 0.01. | Both uncapped at their default couplings |
| Nonfinite handling | A nonfinite proposal is rejected and retried up to 3 times with lr × 0.2. The shrink persists through `adaptive_lr_scale`. After 3 retries the run raises `FloatingPointError`. | No retry. A nonfinite local energy, solve, direction or weight **stops** the run. The pre-failure weights are kept, and the failure is a qualification criterion. | The original runner would hide a single nonfinite step by retrying. AVMC exposes it. |
| Checkpointing | **None.** Weights are never written. No resume and no rollback. | Snapshot (weights, chains, PRNG key, lr scale) at every training step. `restart_from_valid_checkpoint` returns to the last step that passes level A with >1 distinct configuration and a nonzero update. `continue_training` continues the exact sampler state. | Rollback exists only in AVMC |
| Final energy estimate | 50 more blocks of `4·sweeps·L` moves on the **same** training chains. SE = std/√(12,800), which ignores autocorrelation. `--exact_eval` gives ⟨ψ\|H\|ψ⟩ exactly. | Unchanged Phase I evaluator: 16 **fresh** chains (random starts, reserved seed), 64 retained samples, between-chain SE, plus a 2×-length repeat, exact energy, ED, and squared fidelity | The AVMC estimate is the independent one. |
| Precision | float32 network and solve | float32 network and solve, float64 diagnostics | Same arithmetic in the update |

### Consequences for interpreting Phase II

1. **Phase II was not a short-budget copy of the original configuration.** Besides chains and steps, it differs in system size, U, network width, peak lr, ridge size (10× larger), moves per update, and nonfinite handling. Stage 3 changes **only** chains and horizon, keeping every other Phase II setting, so the experiment isolates the budget question.
2. At U = 32 the original runner would *not* have engaged its high-U protection (threshold 50). Its retry rule would have shrunk the lr after the first nonfinite solve instead of stopping the run. A run that AVMC counts as an R9 failure could therefore have continued silently under the original runner.

## 3. Optimizer steps the agents actually ran (Phase II held-out records)

Source: `results/episode_budget_audit.csv`, built from every `runs/heldout/*/events.jsonl` and `cont_*/run.json` by `src/records.py`.

| Policy | Episodes | Episodes with any training | Training steps run in the episode |
|---|---|---|---|
| Model agents (6 methods) | 48 | 19 | 0 steps in 29 episodes, 20 in 16, 40 in 1, 60 in 1, and 1 in 1 (a continuation that failed at its first step) |
| Rule | 8 | 0 | 0 |
| Random (8 policies) | 64 | 32 | 0 in 32, 20 in 16, 1–2 in 16 (failed at the first step) |

By family, for the model agents:

- **F2** (12 episodes) and **R9** (12 episodes): no agent ever trained, apart from one R9 continuation that failed immediately (R9 727 `pair`, nonfinite at step 22). The weights they left behind were the decision-step weights, after 3–4 steps (F2) or 10 and 22 steps (R9).
- **F3**: 9 of 12 episodes trained for 20–60 steps. The weights they left behind had at most 60 optimizer steps.
- **F6**: 9 of 12 episodes trained for 20 steps on top of the 59-step SD-normalized fit, at the tail of the cosine (lr ≈ 0.0005–0.001).

The largest number of steps embodied in any retained model-agent checkpoint is **79** (F6). That compares with 500 in the original configuration. Every agent update used 32 samples, compared with 256.

Two record-keeping notes:

- In 0 of the 48 model episodes did a settings change come after a continuation. Each agent's final settings can therefore be applied at its start checkpoint without reordering its actions (`settings_changed_after_continuation` column).
- The F2 `pair-lit-v2` episode on seed 613 restarted from step 3 (the last valid checkpoint), then set lr 0.01 and the trust region. It never trained.

## 4. Other open items checked

- **Sweep count 382 vs 386.** This was already reconciled in Phase II (`results/sweep_reconciliation.json`). There are 386 run directories and CSV rows (36 + 264 + 86, after removing 8 names shared between "perturb" and "followup"). 382 is the stated audited total; 378 configurations are unique once 8 duplicate-configuration groups are merged. `results_jsonl` has 402 lines because 16 harness-error runs were retried. Nothing in Phase III depends on this count.
- **Companion PDFs** (`position_space_vmc_runner_clean_math.pdf` and others) could not be text-searched on this machine, because no PDF text tool is installed. No configuration value in this audit was taken from them.
