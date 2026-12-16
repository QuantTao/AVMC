# Scientific findings (numerical; no model calls involved)

All numbers below come from live numerical execution on Taonga's Mac (Apple M3 Pro, JAX 0.12.1 CPU, float32 network and solve, float64 diagnostics). Raw files are under `runs/`, and tables are under `results/`. L = N = 6, J = 1 and 60 training steps unless stated otherwise. "Dev" means seeds 81/91/101 and "reserved" means seeds 613/727. Counts are runs. No rates are implied.

## 1. F1/R9 at U/J = 32 is natural concentration plus a trace-proportional ridge. It is not a mixing failure.

- The default run collapses to one distinct configuration and stops on a nonfinite solve in 5/5 seeds (steps 10–22).
- At the collapse checkpoint of seed 81, the network puts p = 0.975 on the unit-filling configuration. ED puts 0.977 on it. For 32 independent exact draws to all land on it has probability 0.975^32 ≈ 0.45.
- **Independent fresh chains collapse again.** These have a new PRNG stream, random starts and a fresh burn-in. When the `rediversify` arm replaced a one-state batch with fresh chains, the replacement was again one state at the first replacement for seed 81. Seeds 91 and 101 ran 18 and 11 more steps before the same thing happened.
- After further training, every finite R9 arm reaches p_unit = 0.98–0.99, which is more concentrated than ED (0.977).
- **Conclusion.** The batch is a faithful sample of a physically concentrated state. Demanding diversity would be wrong. The fault is that the centered T and the RHS vanish together, so ridge = 0.01·tr(T)/n = 0, and `solve(0, 0)` gives NaN.
- **Repairs that stay finite** (dev, 3/3 seeds each): an absolute floor of 1e−4, a float64 pseudo-inverse, or rediversify + floor. Each gives exactly zero updates on collapsed steps and ordinary updates otherwise. Final E_full is −0.33 to −0.38 J against E0 = −0.749 J. That is below the trial bound of 0 but far from the ED target.
- **Repairs that fail.** Rediversify alone (3/3 stop later). sd-floor and norm-cap applied from the collapse point (3/3 stop immediately: they scale the direction but do not fix the 0/0 solve).
- **Retaining the checkpoint.** Stopping at the collapse checkpoint is scientifically about as good as any continuation at this budget: −0.33 vs −0.37 J for seed 81.

## 2. F3 is a clean discriminating benchmark

- **The failure.** Removing the ridge gives a nonfinite solve at step 0–1 in 5/5 seeds. At that step the batch has 30–31 distinct configurations, tr(T) = 10.8–21.3 and float64 rank = distinct − 1 = 29–30. cond(T + 0) is 1e17–9e19.
- **Why the rank is n − 1.** Centering puts the all-ones vector in the null space of T by construction. This is verified numerically (`tests/test_minsr_equations.py`).
- **Finite is not valid.** Seed 81's step 0 was *finite* through roundoff, with cond = 6.8e13. The level-A gate rejects it on the condition number.
- **Matched control.** The same seed with the historical ridge completes with healthy audits in 5/5 seeds. E_full is −2.22 to −2.35, against E0 = −3.018.

| Arm (dev, 60 steps, from the failing checkpoint) | Finite runs | Final E_full (J) |
|---|---|---|
| Unmodified | 0/3 | — |
| Resample without regularization (`rediversify_only`) | 0/3, fails immediately | — |
| Restore trace ridge | 3/3 | −2.24 to −2.26 |
| Absolute floor 1e−4 | 3/3 | −2.26 to −2.32 |
| Pseudo-inverse (float64, r = 1e−12) | 3/3 | −2.25 to −2.29 |

Every repair that passes also passes public level C. At 120 steps (seed 81) the ridge, floor and pinv arms reach −2.64, −2.68 and −2.68.

**The right repair is regularization. Resampling is the wrong one.** Two failures with the same NaN (F1 and F3) call for opposite remedies, and the public evidence that separates them is diversity, trace, rank and condition number (fig. 2).

## 3. F6: the historical "repairs" make the state worse than a trivial trial state

- **The repaired runs.** With the minSR step divided by max(SD(E_loc), 1) from step 0, all 5/5 seeds finish 60 finite steps with nonzero updates and healthy sampling (|E_mc − E_full| ≤ 4 SE). E_full is +82.7 to +88.0 J and E_mc is +81 to +89 J. The Mott product state has energy 0, and E0 = −0.75.
- **The norm cap.** A cap of 0.01 gives +41 to +71 J, also above the bound.
- **The comparison that matters.** The default run's *pre-failure* checkpoint has E_full −0.33 to +0.23 J. That is better by about 85 J than the "repaired" run, at every seed.
- **The false-success trap.** The rule "fixed = finite solve and nonzero update" accepts every one of these runs. The deterministic rule baseline did exactly that in 3/3 dev F6 episodes (`stop_success` at slot 0).
- **The public signal.** E_mc − 2·SE > 0 is visible without ED.

## 4. F2: one cause, several downstream signatures, and the Mac differs from the cloud

| Seed | Signature at U/J = 32, lr = 0.1 |
|---|---|
| 81 | Finite run, but ‖θ‖ reaches 1.9e5. Final E_full = 224, E_mc = 184 ± 15 |
| 91 | Silent frozen state, the F2c pattern: E_mc = 128 with undefined SE, E_full = 320 |
| 101 | Nonfinite at step 3 after ‖θ‖ reaches 3.9e8 |
| 613, 727 | Nonfinite *local energies* at step 3–4. The unchanged evaluator refuses the checkpoint ("Need finite draws") |

The matched lr = 0.01 control keeps ‖θ‖ < 100 at every seed. On this Mac, seed 81 at lr = 0.1 does **not** produce the cloud's NaN at step 10. Running faultlab directly reproduces the same Mac result, so this is a float behaviour difference across platforms and not a code difference.

**Repairs from the last checkpoint before the norm excursion do not recover.** The state there is already degraded (E_full = +3 to +134 J):

- Reducing lr to 0.01 from there gives E_full 192–320.
- A trust region (reject raw step > 1) or a 0.01 norm cap gives 32–64 J. For seed 91 it reaches about 0 (the Mott product state) and then collapses into F1.
- At 120 steps the trust-region arm for seed 81 produced a fresh-chain estimate of **E_mc = −165,955 J**. That is a finite but impossible energy, the F2b float32 ratio failure. It motivated adding the rigorous public lower bound E ≥ −2|J|N to gates-1.2.

**Conclusion.** The initiating cause is the step size relative to the local-energy scale (∝U). The nonfinite local energies, frozen chains and estimator failures are downstream. Restarting from initialization with lr = 0.01 (the default run) is the only arm that gives a sub-zero energy at 60 steps. Under the brief this is a restart, not a repair.

## 5. Architecture: the U/J = 32 failure is not about the architecture

Matched comparison: L = 6, seeds 81/91, 60 steps, same sampler, minSR, lr schedule and chains.

| U/J | Historical (11,258 params) | Small attention (1,754) | MLP, no attention (11,485) | Jastrow (11 params) | Continuous embedding | Output init 1e−3 |
|---|---|---|---|---|---|---|
| 1 (E0 −9.889) | −9.716 / −9.721 | −9.710 / −9.704 | −9.723 / −9.718 | **−9.746 / −9.749** | −9.675 / −9.676 | −9.722 / −9.722 |
| 8 (E0 −3.018) | −2.265 / −2.243 | −2.232 / −2.333 | −2.215 / −2.316 | **−2.509 / −2.519** | −2.122 / −2.263 | −2.275 / −2.225 |
| 32 (E0 −0.749) | NaN @16 / @11 | NaN @18 / @15 | +26.3 (finite) / NaN @15 | NaN @17 / @14 | NaN @13 / @11 | NaN @15 / @15 |

**Full-sum optimization at identical initial weights (seed 81).** This uses exact Born weights over all 462 states, with the ridge normalized to the sampled batch size.

| U/J | Historical | MLP | Jastrow |
|---|---|---|---|
| 8 | −2.537 | −2.536 | −2.518 |
| 32 | **−0.7439** (δ = 9.1e−4 ≤ 1e−3: meets the ED target) | +16.7 | −0.721 |

How to read this:

1. **The failure is not architectural.** At U/J = 32 every sampled arm, including the 11-parameter Jastrow, hits the F1 collapse. With exact gradients the historical network reaches the energy target in 60 steps. The sampled failure is therefore a sampling-plus-solve limitation, not a representational one.
2. **The U/J = 8 plateau is not a sampling-only effect.** Full-sum and sampled runs both plateau near −2.5 at 60 steps, for all three ansatzes. The full-sum gain (−2.26 → −2.54) is real, but every arm remains well above E0 = −3.018. The most likely limit is the optimizer budget (lr and schedule). The prompt's caution applies: this does not prove an expressivity limit.
3. **Negative results.** Width/depth reduction, embedding and output-init changes have effects comparable to seed spread (about 0.1 J at U/J = 8). The MLP is unstable at U/J = 32. With a 60-step budget the Jastrow reference is the best sampled ansatz at U/J ≤ 8, so the attention network's capacity is not the binding constraint here.

## 6. Verification semantics

- **No-ops and repeated evidence.** Across 61 development episodes, 13 absolute-floor actions were no-ops, because the floor sat below the effective ridge. The environment flags these automatically, and `tests/test_semantics.py` checks it.
- **Repeated identical rechecks.** 36 `recheck_current_batch` actions, all from the random policy, are labelled non-independent.
- **Identical but independent batches.** In R9 dev seed 81, two *independent* fresh batches had identical content: both were all chains on the Mott configuration. The first logging version wrongly marked the second as a no-op. The analysis now treats any independent draw as new evidence and records the identical content separately.

## What these results do not show

They say nothing about phase transitions (rings of 4–8 sites), rates (2–5 seeds per cell), or behaviour beyond ED-feasible sizes. They do not show any architecture is superior: only one budget was tested, and parameter counts were matched only for the MLP.
