# AVMC Phase IV-B: resource-utilization counterfactual (final report)

Zero model calls. Phase I–IV files were only read. All outputs are in `avmc_extension/phase4b/`; reproduction commands are in
`README.md`. The protocol (`protocol.json`) was frozen at 17:29 UTC, before any counterfactual continuation step ran.
These are **retrospective counterfactual evaluations of the 14 Phase IV held-out agent episodes, not new held-out evidence**.

Arms: **A** historical agent outcome · **B** persistence only (counterfactual) · **C** persistence + fresh cosine schedule
(counterfactual, externally engineered) · **D** historical deterministic reference · **S1, S2** F3-only sensitivity arms, not
part of the primary comparison. B and C outcomes are what the retained agent *state* reaches when training continues. They are
not agent outcomes, and they say nothing about how an agent would behave if forced to continue on its own.

## 1. Conclusion

* **F3 (ridge removed): the agents chose an effective intervention and then stopped training.** Their regularization choice
  (pseudo-inverse, ridge re-enabled) was adequate: continuing the retained state with nothing changed (arm B) reaches
  ≤ 0.01 J/site on **5/8** cases, and on 3 of the 4 VMC-A cases it ends *below* the deterministic reference gap. Insufficient training
  is the main cause of the 0/8 historical result.
* **The 3 F3 cases that persistence does not rescue are all VMC-B, and the cause is a learning-rate state the agent left
  unrepaired, not the schedule shape and not damaged weights.** The fault history left VMC-B's persistent retry shrink at
  `lr_scale = 0.008`, so those agents trained at an applied lr of about 2.4e-4 instead of 0.03. Only the agent on seed 2417
  called `set_lr`, which clears it. A fresh cosine (arm C) does not help (0/3). Giving the same weights the deterministic
  settings, which reset the lr scale (sensitivity S2), reaches ≤ 0.01 on 3/3, with a median gap of 0.0026 J/site.
* **A restarted schedule is never required, and it hurts.** C is worse than B on **8/8** F3 cases (median +0.027 J/site), because
  a fresh cosine over the ~260–290 remaining steps decays to the floor sooner than the original 500-step schedule. C reaches
  ≤ 0.01 on 4/8 versus 5/8 for B.
* **F2 (lr × 10): state recovery is necessary.** The retained agent weights have parameter norm 2e7–6e7. Both counterfactuals
  fail at the **first** continuation step on **6/6** cases (B and C), with no finite exact energy. A schedule change alone cannot
  help. The deterministic policy recovers all 6 only after reinitializing (D: median 0.0030 J/site).
* **Phase IV's agent recovery numbers depend on the verifier's own training.** Every Phase IV truth value is measured after
  the verifier's 40-step validation continuation. That is more than twice the agent's own mean training. Before
  verification, 0/14 agent states were within 0.05 J/site. 3/14 were below the trial bound, not 4/14: F3_A_s2203 went from
  E = +1.46 to −2.89 J only during verification.
* **No arm reaches 0.001 J/site** (A 0/14, B 0/14, C 0/14, D 0/14, S1 0/8, S2 0/8).

Answer to the objective: the agent failures came mainly from **insufficient training after effective interventions** (F3, VMC-A),
from **an unrepaired learning-rate state**, which is a learning-rate problem but not a schedule problem (F3, VMC-B), and from
**failure to recover damaged weights** (F2). **Intervention selection was not the bottleneck on F3**. On F2 the agent's
selections (lower lr, caps, ridge, pinv) could not work from a state with ‖θ‖ ≈ 1e7, and it never selected the needed
reinitialization or rollback.

## 2. Verification of the Phase IV numbers (raw records)

| Phase IV claim | Raw records | Status |
|---|---|---|
| Deterministic ≤ 0.01 J/site 14/14 | 14/14 (`runs/stage5/deterministic/*/result.json`); D rerun reproduces all 14 truth records and traces exactly | confirmed |
| Agent ≤ 0.01 J/site 0/14 | 0/14 (min 0.0117, F3_A_s2521) | confirmed |
| Agent mechanism recovery 8/14 | 8/14 (all 8 F3; 0/6 F2) | confirmed |
| Agent physical recovery 4/14 | 4/14 post-verification (F3 A 2203, A 2417, A 2521, B 2417); **3/14 pre-verification** | confirmed, with caveat |
| Mean attempted steps: deterministic 302, agent 18 | 301.9 and 18.2 (255/14); both **include fault-history steps** (F3 1, F2 3) and **exclude** the 40 verifier steps. Successful agent steps: 16.3 | confirmed |
| Zero agent reinitializations, rollbacks, schedule changes | 0 `reinitialize`, 0 `rollback`, 0 `set_schedule` / `set_warmup` / `set_lr_floor` in `events.jsonl` (`set_lr` 13 times) | confirmed |

## 3. Provenance (`checkpoint_provenance.csv`)

* **Phase IV never saved agent weights** (the environment's checkpoints were in memory only). I rebuilt every retained state
  by deterministic replay of the logged action sequence from the qualified fault spec. Nothing was approximated: a replay
  was accepted only because **all 14** reproduce every Phase IV trace row (all fields except wall time), the verifier's private
  truth and its public verdict **bit for bit**.
* The saved state (`checkpoints/<case>/pre_verification.npz`) holds weights, sampler chains, the training PRNG key, the
  accepted-update index, the schedule dict, the persistent retry shrink and the full solver spec. minSR keeps no optimizer moments,
  so nothing else exists to recover. Every arm starts from the state *loaded* from this file. Params SHA-256, chains, key,
  step, lr scale and schedule are checked against the replay.
* **The verifier does not change the retained state.** It trains a copy, and the retained params hash is unchanged. The post-
  verification state is saved separately. Arm B at continuation step 40 reproduces the historical post-verification gap
  exactly (F3_A_s2203: 0.0213037), which ties the two together.
* Reproducibility (`results/repro_check.json`): reload + 20-step continuation is bit-identical across two runs for F3 and F2
  under both solvers. `results/recheck.json` shows the same for three finished runs rerun with a cleared sampler cache (see §7).
* Matched budget R = deterministic attempted − agent attempted: F2 297–299, F3 260–288. Every arm stays within the Phase IV
  ceiling of 460 attempted steps. No refunds were given.

## 4. Results by case (gap in J/site after the Phase IV verifier; `paired_results.csv`)

| Case | A agent (pre → post verifier) | B persistence | C + fresh cosine | D deterministic | S1 det. ridge | S2 det. settings |
|---|---|---|---|---|---|---|
| F3_A_s2203 | 0.746 → 0.0213 | **0.0036** | 0.0045 | 0.0055 | 0.0042 | 0.0042 |
| F3_A_s2311 | 3.79 → 1.89 | **0.0080** | 0.0615 | 0.0048 | 0.0093 | 0.0058 |
| F3_A_s2417 | 0.161 → 0.0437 | **0.0032** | 0.0035 | 0.0054 | 0.0037 | 0.0031 |
| F3_A_s2521 | 0.247 → 0.0117 | **0.0032** | 0.0036 | 0.0045 | 0.0034 | 0.0034 |
| F3_B_s2203 | 3.61 → 2.70 | 1.09 | 1.49 | 0.0022 | 1.09 | 0.0022 |
| F3_B_s2311 | 3.71 → 3.65 | 3.41 | 3.50 | 0.0023 | 3.41 | 0.0039 |
| F3_B_s2417 | 0.214 → 0.0397 | **0.0042** | 0.0052 | 0.0027 | 0.0043 | 0.0018 |
| F3_B_s2521 | 3.60 → 2.73 | 1.12 | 1.53 | 0.0027 | 1.12 | 0.0030 |
| F2 (6 cases) | nonfinite | fail at step 1, 6/6 | fail at step 1, 6/6 | 0.0017–0.0046 (reinit) | – | – |

Bold: ≤ 0.01 J/site. Persistence closes ≥ 96 % of the agent–deterministic gap on the 5 cases it rescues, and 60 %, 7 % and 59 % on the
three lr-shrunk VMC-B cases. All B and C F3 runs used their full budget with no failed step, no retry, no cap activation and no
zero-information step. Pre- and post-verification gaps of B and C differ by less than 6 %, so their improvement comes from the
continuation, not from the verifier.

## 5. Aggregates (`aggregate_results.csv`; post-verification; failed branches stay in the denominator)

| Arm | F3 ≤ 0.01 | F3 physical | F3 median gap | F2 physical / ≤ 0.01 | ≤ 0.001 (all) |
|---|---|---|---|---|---|
| A agent (actual autonomous outcome) | 0/8 | 4/8 | 0.97 | 0/6 | 0/14 |
| B persistence (counterfactual) | **5/8** (A 4/4, B 1/4) | 5/8 | 0.0061 | 0/6 | 0/14 |
| C fresh schedule (counterfactual, external) | 4/8 (A 3/4, B 1/4) | 5/8 | 0.033 | 0/6 | 0/14 |
| D deterministic (historical) | 8/8 | 8/8 | 0.0036 | 6/6 | 0/14 |
| S1 sensitivity: det. regularization only | 5/8 | 5/8 | 0.0068 | – | 0/8 |
| S2 sensitivity: det. full settings, agent weights | 8/8 | 8/8 | 0.0032 | – | 0/8 |

## 6. Answers to the protocol questions

**F3.**
* Approximate convergence with persistence alone: **5/8** (all 4 VMC-A, plus VMC-B seed 2417).
* Requiring a restarted schedule: **0/8**. The restart never rescues a case that B misses, and it makes every case worse.
* Substantially worse than the deterministic reference (> 0.01 J/site, i.e. > 3× D) under both counterfactuals: **3/8**,
  VMC-B seeds 2203, 2311 and 2521. Under B, gaps are 1.09, 3.41 and 1.12 versus 0.002–0.003.
* Gap reduction: median B − A = −0.14 J/site (8/8 improve). B − D median +0.0024 (B better than D on 3/8, all VMC-A).
* Regularization adequacy: **adequate**. Replacing the agent's pinv/ridge with the deterministic ridge (S1) changes the final gap by
  ≤ 0.0013 J/site and makes it slightly worse on 8/8. What separates S2 (8/8) from S1 (5/8) is the lr state, not the regularization.

**F2.**
* Recovery without reinitialization: **no** (B 0/6, C 0/6).
* Continued training fails immediately: **yes**. Every B and C run fails at its first continuation step (nonfinite proposal),
  leaving 297–299 matched steps unused.
* Schedule restoration alone sufficient: **no**.
* State recovery rather than hyperparameter correction was necessary: **supported**. The agents' hyperparameter corrections
  (lr back to native, caps 0.01–1, ridge, pinv, step normalization, retries) all fail from ‖θ‖ ≈ 2e7–6e7, while D, using the same
  corrections plus reinitialization, recovers 6/6. The design does not separately test rollback to the initial weights.

## 7. Limitations and negative findings

* **n is small**: 8 F3 and 6 F2 cases, one retained state each, a single continuation each, no significance testing. The cases
  were selected by a qualification step that depends on the deterministic recipe (audit item 8), so D is an upper reference.
* **Retained states are replays, not archived files.** They are exact (bit-identical on every logged quantity), but the replay
  depends on this Mac's JAX/XLA build. Phase II showed cross-platform float differences for F2.
* **Arm C kept the persistent retry shrink** (`lr_scale`), because the protocol allows only the schedule to change in C. That is
  why C cannot help the three lr-shrunk VMC-B cases. Peak, floor and warmup configuration were kept. Warmup is inactive in all
  14 cases (U/J below the high-U threshold for VMC-B; VMC-A has none). The schedule semantics are each solver's own cosine form.
* **S2 changes several settings at once** (lr state, solver, ridge, and dropping the agent's step cap and step normalization).
  It shows that the weights are not damaged, but it does not attribute the gain to one setting. S1 versus S2 points to the lr state.
* **Latent bug in the reused Phase IV code**: `phase4/src/evaluate.mc_eval` caches samplers by `id(solver)`, and CPython reuses
  ids of freed objects. Here it caused one crash (a VMC-A sampler reused for a VMC-B solver) in the first arm-C pass. I fixed it
  locally in Phase IV-B by clearing the cache per run, without touching Phase IV code. Reuse between solvers of the same lineage
  is numerically equivalent (same network and wrapper). Three finished runs rerun with a cleared cache gave identical
  checkpoints, MC values and truth (`results/recheck.json`; only the folder-seeded verifier MC stream differs by design). Phase IV's
  verdicts were reproduced exactly, so its results are unaffected.
* The verifier's fresh-chain seeds depend on the episode folder path. For arm A I passed the original Phase IV path, which
  reproduces the historical verdict. B and C use their own folders.

## 8. Publication audit (separate from the counterfactual; `results/publication_audit.json`)

1. **Phase III "34/48"**: not found in any Phase III file and not reproducible. The per-episode record gives **36/48** physical
   recovery at k = 500 (256 chains, extended schedule: F3 12, F6 12, R9 12, F2 0) and **12/48** at ≤ 0.01 J/site (all F3). These
   36 episodes rest on only **9 distinct trajectories**, and the 12 F3 episodes on 4.
2. **Distinct Phase III trajectories reaching 0.01 J/site**: **16 of 148** branches (41 branch-checkpoints), all at 256 chains on the
   extended schedule. Kinds: F6 reference 4, F3 agent 2, F3 reference 2, F2/F6/R9 reinit 2 each, R9 reinit-untreated 2.
3. **Phase III denominators**: 180 arm labels → 148 unique branches (43 + 43 extended, 31 + 31 short at 32/256 chains). 60
   terminated. 678 checkpoint rows (k = 0: 148, 20: 148, 60: 99, 120: 97, 250: 96, 500: 90). 48 agent episodes map to 15 branches.
4. **F6 mechanism recovery has three definitions**. Phase II: a pass-through to public physical recovery. Phase III: the R9
   informative-update rule (> 1 distinct configuration and a nonzero update; normalization need not be removed). Phase IV:
   normalization removed AND private physical recovery. Phase III's is much weaker. Any cross-phase F6 mechanism comparison
   must say which one it uses.
5. **Phase II F2 denominators**: "0/48 model, 0/16 random, 0/8 rule" uses all-family totals for model and rule. The F2-only
   counts are **0/12 model, 0/16 random, 0/2 rule**. The conclusion is unchanged.
6. **Phase IV step accounting**: `attempted` counts step rows. A failed step counts once and retries are separate. It includes
   fault history and excludes the 40 verifier steps. `used.steps` is never incremented (always 0). All Phase IV truth values are
   post-verifier (see §1).
7. **Critic vs demonstrably failed predictions**: in held-out rounds, the critic called the previous prediction "supported" in
   **13 of 13** rounds where it was demonstrably wrong (all F2: "no failed steps" predicted, the block failed at step 1). It never
   said "refuted". The Phase IV report's "supported 27, never refuted" is correct but hides this.
8. **Recipe–qualification dependency**: qualification Q3 required a known repair to succeed. The F2 oracle is *identical* to the
   deterministic policy's F2 recipe (native lr, cap 0.5, reinitialize, 300-step restart). The F3 oracle is the deterministic F3
   recipe minus its absolute ridge floor. The deterministic 14/14 is therefore partly guaranteed by case selection.
9. Unchanged earlier item: sweep count 36 + 264 + 86 = 386 run directories versus 382 reported/audited
   (`results/sweep_reconciliation.json`).

## 9. Figures (`figures/`, PNG + PDF; agent red and deterministic blue as in Phase IV)

`fig1_gap_trajectories`, `fig2_convergence_rates`, `fig3_paired_final_gaps`, `fig4_effective_lr`, `fig5_step_accounting`.
Thresholds 0.01 and 0.001 J/site are drawn. Failed or nonfinite states are drawn as × at the top of the axis.
