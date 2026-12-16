# Phase IV Stage 2: VMC-A versus VMC-B (numerical comparison, no model calls)

Setup: L = N = 6, J = 1, U/J ∈ {1, 8, 16, 32, 50, 64}, development seeds 11 and 23, 256 chains, 500 optimizer steps,
checkpoints at k = 0, 20, 60, 120, 250, 500. Every checkpoint gets an independent evaluation: exact variational energy over
all 462 states, ED gap, squared fidelity, and fresh-chain Monte Carlo (64 random-start chains, corrected sampler, 1× and 2×
length). Primary measure: the continuous gap Δ = (E_var − E0)/(L J). Criteria: Δ ≤ 0.01 (approximate), Δ ≤ 0.001 (high
precision). Data: `checkpoint_results.csv` (one row per checkpoint, 95 runs), `run_manifest.csv`, `runs/main`, `runs/ablation`.
Figures: `figures/stage2_convergence.png`, `figures/stage2_final_gap_fidelity.png`, `figures/stage2_sampling.png`.

Configurations. **Native-default comparisons:** A_runner (the original `solver/run_bh_pos_colab.py`), A_cal (the AVMC
environment the Phase II agents used, with Phase III resources), B_native (enhanced runner, threshold 50), B_hu32 (enhanced
runner, threshold 32). **Controlled comparisons:** A_matched (A code paths with B's network and base hyperparameters) and the
ablations. With two seeds per cell, every statement below is descriptive and not a significance claim.

## 1. Native-default results (Δ at k = 500, seeds 11 / 23)

| U/J | A_runner (original) | A_cal (AVMC, calibrated) | B_native | B_hu32 |
|---|---|---|---|---|
| 1 | 0.0001 / 0.0001 | 0.0004 / 0.0005 | 0.0002 / 0.0001 | = B_native |
| 8 | 0.0015 / 0.0027 | 0.0032 / 0.0048 | 0.0021 / 0.0023 | = B_native |
| 16 | 0.0062 / 0.0040 | 0.0050 / 0.0051 | 0.0055 / 0.0048 | = B_native |
| 32 | **NaN at step 5** / 0.0722 | **0.0043 / 0.0037** | 0.1022 / 0.0222 | 0.0112 / 0.0213 |
| 50 | NaN at step 2 / NaN at step 3 | **0.0209 / 0.0109** | 0.0429 / 0.0423 | = B_native |
| 64 | NaN at step 2 / NaN at step 3 | **0.0124 / 0.0290** | 0.0365 / 0.0351 | = B_native |

"= B_native" means the identical computation (the threshold is irrelevant at that U), so it was run once.

* **No configuration reaches 0.001 J/site at U/J ≥ 8**, matching Phase III. 0.01 J/site is reached by everything at U/J ≤ 16,
  only by A_cal at U/J = 32, and by nothing at U/J ≥ 50 (A_cal comes closest: 0.011–0.029).
* **The original runner fails at strong coupling.** It produces NaN weights within 2–5 steps on 5 of 6 runs at U/J ≥ 32, and it
  never checks finiteness, so it continues silently on NaN weights to the end. Seed 23 at U = 32 survives but collapses to
  Δ = 0.072 with 37 zero-information steps.
* **VMC-B prevents those divergences** (0 nonfinite steps, 0 retries used in 24 runs). That is genuine failure prevention relative
  to the original runner. Its large-U package stops the NaNs but leaves the state stuck: Δ improves only from 0.10 → 0.04
  (U = 50) and 0.08 → 0.036 (U = 64) over 500 steps.
* **VMC-B is not better than the resource-calibrated AVMC solver (A_cal).** A_cal is better at U/J = 32, 50 and 64, about
  equal at 16, and slightly worse at 1 and 8. Its advantage at weak coupling is speed: at k = 20, B and A_runner are at
  Δ ≈ 0.004 (U = 1) while A_cal is at 0.055.
* **Activating the B safeguards at U/J = 32 helps relative to B_native** on seed 11 (0.102 → 0.011) and does not change seed 23
  (0.022 → 0.021). It is still worse than A_cal (0.004).

## 2. Which mechanisms matter (controlled comparisons and ablations; `results/ablation_table.md`)

| Comparison | U/J = 32 (s11 / s23) | U/J = 64 (s11 / s23) | Reading |
|---|---|---|---|
| A_matched (A code, B hyperparameters) vs B_native | 0.092 / 0.0018 vs 0.102 / 0.022 | NaN at step 2 vs 0.036 / 0.035 | At U = 32, B's base hyperparameters (lr 0.03, shift 1e−3), not its code, drive the poor result. A_cal's 10× ridge and lower lr are what make it work. |
| B_hu32 minus lr cap (lr 0.03 kept) | 0.011 → 0.083 / 0.021 → 0.054 | 0.036 → 0.061 / 0.035 → 0.061 | **The lr cap is the active high-U component.** Without it the state over-concentrates (max p = 1.000) and 493 of 500 steps carry no information. |
| minus Mott reference | 0.011 → 0.021 / 0.021 → 0.019 | **0.036 → 0.025 / 0.035 → 0.024** | Mixed at U = 32; **removing it helps at U = 64** (see §3). |
| minus warmup | 0.011 → 0.016 / 0.021 → 0.038 | 0.036 → 0.035 / 0.035 → 0.034 | Small help at U = 32, none at 64. |
| minus update cap | identical | identical | **Inactive**: the 0.5 cap never binds at lr ≤ 0.002. |
| ridge 0.001 instead of 0.05 | 0.011 → 0.012 / 0.021 → 0.024 | identical to 4 digits | Negligible at lr 0.002. |
| minus retry | identical | identical | **Inactive**: no nonfinite proposal ever occurred under B. |
| old sampler (null moves) in B_hu32 | 0.011 → 0.052 / 0.021 → 0.035 | 0.036 → 0.035 / 0.035 → 0.036 | The corrected sampler helps at U = 32 (a 2-seed difference). |
| old sampler in B_native | 0.102 → **NaN at step 5** / 0.022 → 0.072 | n/a | On seed 11 the corrected sampler alone separates divergence from survival (B with the old sampler reproduces the original runner's NaN exactly). |
| cosine denominator T instead of T−1 | 0.102 → 0.025 / 0.022 → 0.022 | n/a | Seed-11 difference reflects trajectory sensitivity, not the denominator itself (they differ by 0.2% in lr). |

Summary: of the six enhanced mechanisms, **the high-U lr cap and the corrected sampler change outcomes**. Warmup has a small
effect at U = 32. **The update cap, the stronger ridge and the retry logic never act** in this matrix. The Mott reference speeds
up the start but limits the endpoint at U = 64.

## 3. Does the Mott reference concentrate the state enough to remove sampling information?

| U/J = 64, seed 11 | k = 0: max p(config) | k = 0: Δ | k = 500: max p (ED 0.994) | zero-information steps | k = 500: Δ |
|---|---|---|---|---|---|
| B_native (Mott c = 3.81) | 0.986 | 0.080 | 0.996 | 207 (s23: 270) | 0.0365 |
| B_native, c = 0 | 0.002 | 43.0 | 0.996 | 192 (s23: 165) | 0.0254 |
| A_cal (no reference) | 0.003 | 44.0 | 0.995 | 188 (s23: 210) | 0.0124 |

* The reference places the initial state almost at the physical concentration (0.986 versus the ED value 0.994), so the first
  batches already contain ~2–5 distinct configurations out of 256.
* Every solver ends **over-concentrated** (max p above the ED value). Once the batch is ~2 configurations, 30–55% of steps are
  zero-information. This is what limits the endpoint at U ≥ 50, with or without the reference.
* With the reference, zero-information steps are somewhat more frequent (207/270 versus 192/165 on the two seeds) and the endpoint
  is worse (0.036 versus 0.025). **So yes: at U = 64 the reference increases concentration early enough to cut useful sampling
  information, and removing it improves the final gap by about 30%.** At U = 32 the effect is mixed (two seeds).
* Reported acceptance in VMC-A overstates movement by about 10× in this regime (U = 32: 0.091 reported versus 0.008 actual moves;
  `figures/stage2_sampling.png`). VMC-B's reported acceptance equals actual movement.

## 4. Implications for Stage 5

* The **solver effect** (A versus B) is regime dependent and not monotone. A Stage 5 comparison must therefore report solver
  and policy effects separately and pair them case by case.
* The strongest numerical baseline at strong coupling is A_cal with Phase III resources. The deterministic policy should be
  measured against it, not against the original runner.
* Several B safeguards are inert. An agent that "activates" them should not be credited with an intervention (the environment
  logs `cap_scale` and retries, so inert actions are detectable).
* L = N = 8 was not run. The L = 6 results already separate the solvers at U ≥ 32, and the remaining time went to
  qualification. It is a cheap optional extension (`baselines run --group L8`, 9 runs).
