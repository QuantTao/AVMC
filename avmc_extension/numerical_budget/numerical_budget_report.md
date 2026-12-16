# AVMC Phase III: numerical budget and recovery horizon

**Status.** Complete. This was a numerical follow-up on the eight Phase II reserved cases (R9, F3, F6 and F2 on seeds 613 and 727). It made **zero LLM calls**, and Phase II files were only read. These cases were examined in Phase II, so this is **not** a new untouched held-out evaluation.

## Bottom line

Most agent-selected interventions did not fail because the interventions themselves were wrong. They failed because Phase II gave them almost no training to work with. Where an agent changed the right setting (F3) or left a fault that is really a schedule problem (F6, R9), the same weights and settings reach physical recovery once they get 256 chains and a full-length learning-rate schedule. F2 is the exception. No intervention applied at the degraded weights survives even one step, so F2 needs a rollback or a restart from the initial weights, and agents never chose the restart. **No branch of the 148, and not even the original runner itself, reaches the frozen 0.001 J/site ground-state goal.** The best gap is 0.0032 J/site. The goal is beyond what this network and budget can reach at all, so it cannot tell any method apart.

## 1. Implementation audit (details in `implementation_audit.md`)

- **The original runner exists.** `~/Downloads/run_bh_pos_colab(5).py` (sha `46dd4b03…`) has exactly the flag set you specified. The later version (5)(1) is numerically the same at U = 9.
- **One configuration fact is unrecoverable.** Two `vmc.py` versions exist, and they differ only in the "far" Metropolis proposal. The record does not say which one produced the original 256-chain result. No archived output of that run exists either, so Stage 2 is a re-execution, not a match to a reported number.
- **Phase II was not a short-budget copy of the original.** It differs in system (L = 6 vs 7, U = 32/8 vs 9), network width (24 vs 32), peak lr (0.01 vs 0.03), ridge (0.01·tr/n vs 0.001·tr/C), moves per update (24 vs 42), and nonfinite handling (stop vs retry with lr × 0.2). The original's high-U warmup, lr cap and step cap switch on only at U ≥ 50, so they would have been off at U = 32 too.
- **Agents trained very little.** Of the 48 model-agent episodes, **29 ran zero optimizer steps**, 16 ran 20, 1 ran 40, 1 ran 60, and 1 ran 1 (it failed immediately). No F2 agent ever trained, and no R9 agent trained successfully. The most optimizer steps embodied in any retained agent checkpoint is 79. The original runner uses 500 steps at 256 samples per update, while every Phase II update used 32 samples.

## 2. Reproduction of the original configuration (`results/reproduction.csv`, `figures/reproduction_L7_U9.*`)

I ran the original file verbatim with the exact Stage 2 flags, in two environments: **A** is v5 with `solver/vmc.py`, and **B** is v5_1 with the Aug 19 `vmc.py`. A copy whose only change was saving the weights produced a printed training trace identical line for line to the verbatim run (both environments). That shows the instrumentation changed nothing. The ED energy is −3.09478855 J, as expected.

| Step | Exact E (A) | Gap/site (A) | Fidelity (A) | Fresh-chain E_MC ± SE (A) | Exact E (B) | Gap/site (B) |
|---|---|---|---|---|---|---|
| 0 | 35.242 | 5.48 | 0.023 | 36.07 ± 0.50 | 35.242 | 5.48 |
| 20 | −2.9224 | 0.0246 | 0.980 | −2.924 ± 0.025 | −2.9259 | 0.0241 |
| 120 | −3.0292 | 0.0094 | 0.996 | −3.038 ± 0.018 | −3.0298 | 0.0093 |
| 500 | **−3.0700** | **0.0035** | **0.9986** | −3.077 ± 0.012 | −3.0615 | 0.0047 |

The runner's own final estimate (−3.0647 ± 0.0065 in A) reuses the training chains, and its SE ignores autocorrelation. At step 490 a single training batch read E_MC = −3.424, which is **below E0**, while the exact energy was −3.0700. A favorable sampled energy is not convergence. **Even the original configuration misses the 0.001 J/site goal** by a factor of 3.5–4.7.

## 3. Design of the controlled experiment (`protocol.json`, `run_manifest.csv`)

- **Cases.** The 8 reserved cases have L = N = 6, J = 1 and width 24, the same as Phase II. Only the chain count, horizon and schedule vary.
- **Arms per case.** Each case has an untreated continuation, the agent branches, physics references, a rollback (reference applied at the last valid checkpoint, using the Phase II rule), a reinit (reference applied at the initial weights), and the case settings run from the initial weights.
  - The references are: R9, absolute floor 1e-4 and the pseudo-inverse; F3, the trace ridge restored; F6, the SD normalization removed, with and without the floor; F2, lr × 0.1 with the applied step capped at ‖Δθ‖ ≤ 0.5.
- **Agent branches.** I froze these in `agent_branch_selection.json` (sha recorded in `protocol.json`) **before** any extended run. All 48 model-agent episodes map to **15 distinct (start checkpoint, final settings) branches**, and none was dropped. Eight of the 15 are identical to the untreated continuation, because the agent changed no setting (it only ran `fresh_batch`, `inspect`, `continue_training` or stop). Those run once, and their provenance is kept.
- **Run size.** There are 180 arm labels, which became 148 unique branches after deduplication. Each ran with 32 and 256 chains, for up to 500 steps, with checkpoints at k = 0, 20, 60, 120, 250 and 500.
- **Schedules.**
  - *short*: exactly the Phase II cosine, total = max(60, start+20), held at its floor afterwards.
  - *ext*: one cosine over the 500 continuation steps.
  - Reinit branches use *ext* only.
- **Chain expansion.** A 256-chain branch replicates the 32-chain sampler state 8×, using the same weights and the same PRNG key. The random stream differs from the 32-chain branch after the first step, which is unavoidable.
- **Validation.** The F3 trace-ridge branch at 32 chains on the short schedule reproduces the Phase II agent continuation **exactly**: E_full = −1.463726604722301 after 20 steps, bit-for-bit.

## 4. Results by question (`recovery_summary.csv`, `checkpoint_results.csv`, `figures/convergence_*.png`)

The gap is (E_full − E0)/L in J/site. "Physical" means the Phase II `scientific_ok` criterion: E_full at or below the trial bound, at least 20 continuation steps, and the public level-C gate passing on the last 20 steps.

### 4.1 Does a larger chain count resolve natural R9 collapse? **Yes, it stops the collapse from terminating training.**

| R9 (decision weights) | 32 chains | 256 chains |
|---|---|---|
| Untreated, ext | nonfinite at the first step (abs step 10 / 22) | **runs all 500 steps**; gap 0.022 / 0.031; physical ✓ |
| Absolute floor or pinv, ext | finite, but **312–400 of 500 steps carry no information** (≤ 1 distinct state or a zero update); gap stalls at 0.065–0.069 | Identical to untreated: at 256 chains the trace ridge always exceeds 1e-4, so the floor never binds |
| Zero-information steps (ext, 500 steps) | 309–400 | 1–13 |

This is a sampling-statistics effect of a genuinely concentrated state, not a sampler defect. ED puts probability 0.977 on the unit-filling configuration. If the chains were independent, all 32 would land on the same configuration with probability 0.977³² ≈ 0.47, compared with 0.977²⁵⁶ ≈ 0.002 for 256 chains. Reinit at 256 chains reaches the best R9 gaps (0.0044 / 0.0032).

### 4.2 Does F3 stay singular without regularization at larger budgets? **Yes.**

The untreated zero-ridge branch stops with a nonfinite solve at its first step for both seeds, both chain counts and both schedules (4 of 4 branches per seed). With 256 chains, T is 256×256, but the centering null vector still makes it singular.

### 4.3 Do previously unsuccessful agent repairs recover with more training? **Yes for F3, F6 and R9. No for F2.** (`agent_counterfactuals.csv`)

| Family | Agent settings | Phase II gap | 32 ch, short, 500 | 32 ch, ext, 500 | 256 ch, ext, 500 |
|---|---|---|---|---|---|
| F3 (10 episodes) | trace ridge restored (± floor, ± pinv) | 0.11–0.29 (or 4.2, untrained) | 0.053–0.073 | 0.017–0.030 | **0.0044–0.0049**, physical ✓ |
| F6 (12 episodes) | unchanged, or trust region (never binds) | 13.5–14.1 | 10.1 (stuck at the lr floor) | nonfinite at step ≈ 281–292 | **0.017–0.018**, physical ✓ |
| R9 (12 episodes) | unchanged | 0.074 / 0.146 | nonfinite at the first step | nonfinite at the first step | **0.022 / 0.031**, physical ✓ |
| F2, untreated settings or reduced lr or trust region alone (11 episodes) | at the degraded weights | not evaluable (nonfinite) | nonfinite at the first step | nonfinite at the first step | nonfinite at the first step |
| F2 613 `pair-lit-v2` | restart to step 3, lr 0.01, trust region | 32.13 | 10.8 | 10.8 | 32.13 (the trust region rejects every step) |

On F3 the agents' repair is the physics reference, and it lands within 10% of it. The agents in Phase II reached the right repair but scored low because their training stopped at 20–60 steps on the short schedule.

### 4.4 Can F6 recover from its degraded checkpoints? **Yes, but only with 256 chains or a corrected step.**

- Removing the SD normalization at the degraded weights gives a gap of **0.0039 / 0.0041** at 256 chains on the ext schedule, and 0.016 after only 60 steps.
- Even *untreated* F6 recovers (0.017) once the extended schedule restores a non-floor lr at 256 chains.
- At 32 chains, untreated runs fail nonfinite near step 280–290. The plain-minSR reference fails near step 74 because it reproduces the R9 collapse; it survives with the floor but stalls at 0.057–0.065.
- The original short schedule holds the lr at 0.05 × peak after step 79. That keeps the state at a gap of about 10 for 500 steps, regardless of chain count.

### 4.5 Does F2 need rollback or reinitialization? **Continuation always fails. Rollback is unreliable. Reinitialization works at 256 chains.**

| F2 (seed 613 / 727) | 32 chains | 256 chains |
|---|---|---|
| Continuation at degraded weights (any settings, incl. reference) | nonfinite at the first step | nonfinite at the first step |
| Rollback + conservative, ext | nonfinite at abs step 53 / 146 | gap **0.081** (physical ✓) / 16.1 (stuck) |
| Rollback + conservative, short | 5.09 / nonfinite at 117 | 0.076 (physical ✓) / 5.55 |
| Reinit + conservative, ext | nonfinite at abs step 17 / 17 | gap **0.0036 / 0.0043**, physical ✓ |
| Reinit with the faulty lr = 0.1 | nonfinite at step 3–4 | nonfinite at step 2 |

### 4.6 Did the short-horizon evaluation underestimate intervention effectiveness? **Yes, by one to two orders of magnitude in the gap. But it did not change which numerical states are dead ends.**

`figures/horizon_k20_vs_k500.png` shows this. At 256 chains every surviving R9, F3 and F6 branch ends below its 20-step gap, by 3× (R9 untreated) to about 600× (F6 untreated on the extended schedule); F3 improves about 50×. The F2 branches started from degraded weights barely move. The underestimate comes from three sources together: too few steps, a schedule already at its floor (F6), and 32-sample batches that cannot represent a 98%-concentrated state (R9, F6 reference). Untreated F3 and every F2 continuation at the degraded weights fail at any budget. **Ground-state convergence (≤ 0.001 J/site): 0 of 148 branches.** The loose sensitivity goal (≤ 0.01) is reached only at 256 chains on the ext schedule, at k ≥ 120.

### 4.7 Optimizer steps vs computational work

One 256-chain step costs 8× the sampler proposals and ~7× the wall time of a 32-chain step (median 0.080 s vs 0.0115 s). At **equal sampling work** (32 chains × 500 steps ≈ 384k proposals vs 256 chains × 60 steps ≈ 369k), 256 chains is as good or better wherever both survive:

- F3: 0.013–0.016 vs 0.017–0.030
- F6 reference: 0.016–0.017 vs 0.057–0.065
- R9 reinit: 0.018–0.023 vs 0.063–0.066

256 chains also survives where 32 chains terminates (R9 untreated, F6, F2 reinit). The benefit is per unit of work, not just from extra compute (`figures/gap_vs_work.png`).

## 5. Scoring, kept separate (original criteria; the sensitivity analyses are labeled)

- **Numerical validity:** level A passed on every step. All 60 terminated branches fail this. The 88 surviving branches all pass.
- **Mechanism recovery (original level B):** the F3 rule requires batch diversity ≥ half the chains. A *converging* F3 state concentrates and fails this rule even though the ridge is restored and the update is finite and nonzero. This happens in all eight 256-chain F3 treated branches at k = 500. *Sensitivity (`mechanism_stationary`):* dropping the nonzero-update requirement changes no R9/F6 verdict here. The F3 diversity rule should be read as a frozen-batch criterion, not a training-outcome criterion.
- **Physical recovery:** the trial bound (Mott state, 0 J) is weak at U = 32. Branches stuck at gap 0.065 (R9 floor at 32 chains) still count as recovered. Report the gap alongside it.
- **Convergence:** 0 of 148 branches. Loose, ≤ 0.01: 41 branch-checkpoints, all at 256 chains on the ext schedule, at k = 120–500. Fidelity ≥ 0.99 is in `checkpoint_results.csv`.
- **Estimator check:** 7 of 613 audited checkpoints have |E_MC − E_full| > 4 SE. Six are F2 states with low acceptance (0.04–0.10), where 1–13 of 16 fresh chains never move and E_MC is off by up to 120 J. The seventh is an R9 rollback at 256 chains, k = 250. Under any budget, no checkpoint had E_MC + 2 SE below E0.

## 6. Failures, exclusions and limitations

- **60 of 148 branches stopped nonfinite.** They are kept with their termination step, and their retained pre-failure weights were audited. All 60 evaluator refusals (checkpoint rows) are F2 weights whose sampled energies are nonfinite. No untreated control was repaired.
- **Exclusions:** none. Every planned arm ran or is a documented duplicate.
- **Hidden duplicates.** Some branches with different settings are numerically identical: the R9 floor and untreated at 256 chains (the floor never binds), the R9 and F6 "reinit + floor" branches (the same configuration reached from two cases), and the F6 trust-region agent and untreated (the trust region never binds). These are reported, not merged.
- **Two documented deviations from Phase II replay.** A 256-chain branch changes the random stream after its first step. The *short* schedule holds the floor after T, whereas Phase II recomputed T at each `continue_training`. This only matters for a second F6 continuation, which no model agent ran.
- **Scope.** Both seeds come from the same two Phase II cases per family. The results show the effect of budget on these checkpoints. They are not new evidence about agent diagnosis, and the agents were not re-run.
- **Agent settings.** Agent settings are applied at the start checkpoint. No agent changed a setting after a continuation (verified for 48 of 48), so this preserves their action order.
- **Reproduction stage.** No archived original output exists, and the `vmc.py` used originally is unknown. Both variants were run.

## 7. Reproduction commands

From `~/Downloads/vmc_replay` (numerics use `.venv/bin/python`, analysis uses the system `python3`):

~~~bash
.venv/bin/python -m avmc_extension.numerical_budget.src.reproduce_original
python3 -m avmc_extension.numerical_budget.src.records
.venv/bin/python -m avmc_extension.numerical_budget.src.budget plan
.venv/bin/python -m avmc_extension.numerical_budget.src.budget smoke
.venv/bin/python -m avmc_extension.numerical_budget.src.budget run
python3 -m avmc_extension.numerical_budget.src.analyze
~~~

- `reproduce_original` is Stage 2 (about 6 min).
- `records` freezes the agent selection. It refuses to overwrite an existing selection.
- `plan` writes `protocol.json` and `run_manifest.csv`. **Rerunning it overwrites them, including the `frozen_utc` stamp in `protocol.json`.** `run` refuses to start if `agent_branch_selection.json` no longer matches the hash in `protocol.json`.
- `smoke` runs 5 branches for 20 steps.
- `run` is resumable and took 121 min. `--only F3` restricts it to one family.
- `analyze` writes the CSV tables, figures and progress files.

## 8. Files

`implementation_audit.md`, `protocol.json`, `agent_branch_selection.json`, `run_manifest.csv`, `checkpoint_results.csv` (678 rows), `recovery_summary.csv` (148 branches), `agent_counterfactuals.csv` (48 episodes), `results/episode_budget_audit.csv`, `results/reproduction.csv`, `figures/` (PNG and PDF), `logs/` (verbatim runner logs and matrix log), `runs/<branch_id>/` (per-segment `training.jsonl`, `checkpoint.msgpack`, `audit.json`, `state_k*.npz`, `checkpoints.jsonl`), `reproduction/` (verbatim sources plus `SHA256SUMS`, checkpoints and evaluations), `src/`.
