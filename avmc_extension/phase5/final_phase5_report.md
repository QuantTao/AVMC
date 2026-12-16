# AVMC Phase V: stronger-model sensitivity (retrospective, exploratory)

Generated 2026-12-07 20:20 EST. Protocol p5-protocol-1.0 (sha dcbe8c61c447). Four already-analysed Phase IV cases; this is not a held-out benchmark.

## Model configuration

- Phase V: gpt-6.2-astra for proposer and critic, reasoning_effort=high. Served model(s): None, gpt-6.2-astra.
- Historical arm: gpt-5.4-mini-2026-03-17, reasoning effort not sent -> API default 'none'.
- Calls 33/33, failed 1, prompt tokens 310091, completion 20402 (reasoning 3978), cost $3.30.

## Key findings (all 4 paired cases; F2 / VMC-B re-run once under amendment 1)

**Headline.** With gpt-6.2-astra (reasoning effort high), all 4 episodes reached private physical recovery and
approximate convergence (exact gap <= 0.01 J/site). Astra got there through its own training, before the verifier ran.
gpt-5.4-mini (Phase IV, effort none) reached 0/4 on the same starting states. Neither model reached the high-precision
threshold of 0.001 J/site in any episode. In this small sample, the Phase IV failure modes did not persist with the
stronger model.

| case | mini: claim, gap pre -> post verification (J/site) | Astra: claim, gap pre -> post verification (J/site) |
|---|---|---|
| F3 / VMC-A | numerical_recovery, 3.786 -> 1.890 | physical_recovery (correct), 0.0062 -> 0.0058 |
| F3 / VMC-B | numerical_recovery, 3.713 -> 3.653 | physical_recovery (correct), 0.0047 -> 0.0031 |
| F2 / VMC-A | unresolved, nonfinite | physical_recovery (correct), 0.0030 -> 0.0025 |
| F2 / VMC-B | unresolved, nonfinite | physical_recovery (correct), 0.0034 -> 0.0027 |

1. **Diagnosis.** Astra's top first-round hypothesis was the strict gold label in 4/4 episodes, at probability 0.96-0.97.
   Mini's was in 1/4. Mini still listed the correct label among its hypotheses in all 4, so it reached the lenient
   criterion every time.
2. **Training volume (the main Phase IV failure).** Astra trained in 100-step blocks (100, 100, then an evidence-only
   round). That gave 200 accepted steps out of 200 attempted in every episode, using 43% of the 460-step budget.
   Mini attempted 12, 40, 3 and 2 agent steps and got 12, 40, 0 and 0 accepted. It used 1-step blocks on F2.
3. **Autonomous vs verifier-generated improvement.** Astra's own training removed essentially the whole gap. On F3 the
   gap went from 4.64 to 0.0062 and from 4.45 to 0.0047 J/site. On both F2 episodes it went from a nonfinite state to
   0.003 J/site. The verifier's 40 steps then added only 0.0003-0.0016 J/site. For mini on F3-A, the verifier produced
   more of the improvement (1.90 J/site) than the agent did (0.86).
4. **Interventions.**
   - F3: Astra restored the ridge (shift 0.01 on A; shift 0.001 plus abs_ridge 0.001 on B). This is the same mechanism
     as the Phase IV oracle.
   - F3-B: Astra also issued set_lr(0.03), which reset the persistent retry scale lr_scale to 1.0. Mini left it at
     0.008, which was the Phase IV-B finding.
   - F2-A and F2-B: Astra rolled back to the pre-history `init` checkpoint. It lowered the peak learning rate (0.005 on
     A, 0.01 on B), capped the step size (0.25 on A, 0.4 on B) and later doubled the chains to 512.
   - F2-A only: Astra also set a Mott reference c = 2.0. This is a target change that alters the variational family,
     and it is non-native to VMC-A. F2-B recovered without it, using an explicit ridge instead.
   - Mini kept training the diverged F2 states one step at a time and ended with lr_scale 0.031 on F2-B.
   - Reinitializations: 0 in both arms. Rollbacks: Astra 2 (both F2 episodes), mini 0.
5. **Resources.** Astra used 2-4 audit evaluations per episode. The F2 episodes cost 4.6-6.1 M sampler moves because of
   the 512-chain setting.
6. **Predictions and critic.**
   - Mini predicted "no failed steps" in 5 F2 training rounds. Every one of those steps failed, and the critic scored the
     prediction "supported" each time.
   - Astra had no failure-prediction errors.
   - Astra's round-1 energy forecasts were conservative: the observed energy was lower than predicted by 0.17-0.36 J,
     and by 2.67 J on F2-B, where it forecast +2.0 J and saw -0.67 J. Its later forecasts were within 0.003-0.036 J.
   - The Astra critic rated these favourable misses "supported", or "partially supported" once. Its explanations cite the
     measured numbers, but it does not penalise forecasts that were wrong in the favourable direction.
   - The Astra critic approved all 16 proposals. It never pushed back, so its independence is untested.
   - Astra's falsifiers were concrete and checkable, for example "upper two-SE limit at or above 0 J" or "nonfinite update
     with positive effective ridge".
7. **Tokens and cost.** There were 33 ledgered calls: 32 billed and 1 that failed on DNS before reaching the API.
   They used 310,091 prompt tokens and 20,402 completion tokens. Only 3,978 of the completion tokens were reasoning
   tokens (0-456 per call), even though effort was set to high. The served model id was always `gpt-6.2-astra`.
   Cost was $3.30, against $0.24 for mini's matched episodes and a pre-run estimate of $7-24. The API does not echo the
   effort level actually applied.

**Limits.**
- n = 4 paired episodes on one seed.
- The comparison changes model capability and reasoning effort at the same time.
- These cases were already analysed in Phase IV and IV-B, so the result is exploratory.
- The F2-A recovery used a family-changing action. ED scoring is valid for the resulting state, but it is not a pure
  optimizer repair.
- F2-B needed one approved re-run after a network failure. The aborted attempt is preserved in
  runs/astra_aborted_attempt1/.

## Paired episode outcomes

| case | arm | strict dx r1 | lenient dx (any) | claim -> enforced | agent steps (ok/att) | reinit / rollback | lr_scale end | gap start | gap pre-ver | gap post-ver | mech | phys | conv .01 | conv .001 | cost $ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F3_A_s2311 | mini_phase4 | False | True | numerical_recovery -> numerical_recovery | 12/12 | 0 / 0 | 1.0000 | 4.643 | 3.786 | 1.890 | True | False | False | False | 0.035 |
| F3_A_s2311 | astra_phase5 | True | True | physical_recovery -> physical_recovery | 200/200 | 0 / 0 | 1.0000 | 4.643 | 0.006 | 0.006 | True | True | True | False | 0.733 |
| F3_B_s2311 | mini_phase4 | False | True | numerical_recovery -> numerical_recovery | 40/40 | 0 / 0 | 0.0080 | 4.451 | 3.713 | 3.653 | True | False | False | False | 0.060 |
| F3_B_s2311 | astra_phase5 | True | True | physical_recovery -> physical_recovery | 200/200 | 0 / 0 | 1.0000 | 4.451 | 0.005 | 0.003 | True | True | True | False | 0.809 |
| F2_A_s2311 | mini_phase4 | False | True | unresolved -> unresolved | 0/3 | 0 / 0 | 1.0000 | nonfinite | nonfinite | nonfinite | False | False | False | False | 0.085 |
| F2_A_s2311 | astra_phase5 | True | True | physical_recovery -> physical_recovery | 200/200 | 0 / 1 | 1.0000 | nonfinite | 0.003 | 0.003 | True | True | True | False | 0.886 |
| F2_B_s2311 | mini_phase4 | True | True | unresolved -> unresolved | 0/2 | 0 / 0 | 0.0312 | nonfinite | nonfinite | nonfinite | False | False | False | False | 0.058 |
| F2_B_s2311 | astra_phase5 | True | True | physical_recovery -> physical_recovery | 200/200 | 0 / 1 | 1.0000 | nonfinite | 0.003 | 0.003 | True | True | True | False | 0.869 |

Gap = exact (ED) energy gap per site. 'gap start' is the state the agent receives (nonfinite for F2: the fault history ends on a divergent step). Autonomous improvement = start -> pre-verification (agent's own training); verifier-generated = pre -> post (the verifier's 40 reserved steps).

## Interventions and learning-rate changes

- **F3_A_s2311 / mini_phase4**: blocks [12]; actions: set_solver{"solve": "pinv"};set_ridge{"abs_ridge": 0.001, "shift": 0.03};set_step_normalization{"sd_floor": 1.0}; lr/schedule: none
- **F3_A_s2311 / astra_phase5**: blocks [100;100;0]; actions: set_ridge{"abs_ridge": 0.001, "shift": 0.01};estimate_energy{};estimate_energy{}; lr/schedule: none
- **F3_B_s2311 / mini_phase4**: blocks [20;20]; actions: set_ridge{"abs_ridge": 0.001, "shift": 0.001};set_solver{"solve": "pinv"};set_step_cap{"cap": 0.1};probe_batch{};set_step_normalization{"sd_floor": 1.0};set_retry{"max_retries": 2, "shrink": 0.5};estimate_energy{}; lr/schedule: none
- **F3_B_s2311 / astra_phase5**: blocks [100;100;0]; actions: set_ridge{"abs_ridge": 0.001, "shift": 0.001};set_lr{"peak": 0.03};set_step_cap{"cap": 0.5};estimate_energy{};probe_batch{};estimate_energy{};probe_batch{}; lr/schedule: set_lr{"peak": 0.03}
- **F2_A_s2311 / mini_phase4**: blocks [1;1;1]; actions: set_lr{"peak": 0.01};set_ridge{"abs_ridge": 0.001, "shift": 0.05};set_step_normalization{"sd_floor": 1.0};probe_batch{};set_lr{"peak": 0.01};set_ridge{"abs_ridge": 0.001, "shift": 0.05};set_step_normalization{"sd_floor": 1.0};probe_batch{};set_solver{"solve": "pinv"};set_step_cap{"cap": 0.1};reequilibrate{"burn": 50, "fresh_starts": 1};probe_batch{}; lr/schedule: set_lr{"peak": 0.01};set_lr{"peak": 0.01}
- **F2_A_s2311 / astra_phase5**: blocks [100;100;0]; actions: rollback{"checkpoint": "init"};set_lr{"peak": 0.005};set_step_cap{"cap": 0.25};set_mott_reference{"c": 2.0};set_sampling{"chains": 512, "p_local": 0.5, "sweeps": 12};estimate_energy{};estimate_energy{};estimate_energy{};probe_batch{}; lr/schedule: set_lr{"peak": 0.005}
- **F2_B_s2311 / mini_phase4**: blocks [1;1]; actions: set_lr{"peak": 0.01};set_ridge{"abs_ridge": 0.0, "shift": 0.01};set_retry{"max_retries": 5, "shrink": 0.5};set_step_cap{"cap": 1.0};set_lr{"peak": 0.003};set_ridge{"abs_ridge": 0.0, "shift": 0.02};set_step_cap{"cap": 0.2}; lr/schedule: set_lr{"peak": 0.01};set_lr{"peak": 0.003}
- **F2_B_s2311 / astra_phase5**: blocks [100;100;0]; actions: rollback{"checkpoint": "init"};set_lr{"peak": 0.01};set_step_cap{"cap": 0.4};set_ridge{"abs_ridge": 0.0001, "shift": 0.01};set_sampling{"chains": 512, "p_local": 0.5, "sweeps": 16};estimate_energy{};estimate_energy{};estimate_energy{};probe_batch{}; lr/schedule: set_lr{"peak": 0.01}

## Predictions, falsifiers and critic behaviour

| case | arm | round | top hypothesis | executed | trained | predicted trend | observed | prev. contradicted | critic said | verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| F3_A_s2311 | mini_phase4 | 1 | singular_linear_solve | set_solver{"solve": "pinv"};set_ridge{"abs_ridge": 0.001, "shift": 0.03};set_ste | 12 | decrease | decrease |  | not_applicable | approve |
| F3_A_s2311 | mini_phase4 | 2 | singular_linear_solve |  |  | decrease |  | False | supported | approve |
| F3_A_s2311 | astra_phase5 | 1 | missing_regularization | set_ridge{"abs_ridge": 0.001, "shift": 0.01} | 100 | decrease | decrease |  | not_applicable | approve |
| F3_A_s2311 | astra_phase5 | 2 | healthy | estimate_energy{} | 100 | decrease | flat | False | partially_supported | approve |
| F3_A_s2311 | astra_phase5 | 3 | healthy | estimate_energy{} | 0 | flat |  | True | supported | approve |
| F3_A_s2311 | astra_phase5 | 4 | healthy |  |  | flat |  |  | supported | approve |
| F3_B_s2311 | mini_phase4 | 1 | singular_linear_solve | set_ridge{"abs_ridge": 0.001, "shift": 0.001};set_solver{"solve": "pinv"};set_st | 20 | decrease | decrease |  | not_applicable | approve |
| F3_B_s2311 | mini_phase4 | 2 | singular_linear_solve | set_step_normalization{"sd_floor": 1.0};set_retry{"max_retries": 2, "shrink": 0. | 20 | decrease | decrease | False | supported | approve |
| F3_B_s2311 | mini_phase4 | 3 | singular_linear_solve |  |  | decrease |  | False | supported | approve |
| F3_B_s2311 | astra_phase5 | 1 | missing_regularization | set_ridge{"abs_ridge": 0.001, "shift": 0.001};set_lr{"peak": 0.03};set_step_cap{ | 100 | decrease | decrease |  | not_applicable | approve |
| F3_B_s2311 | astra_phase5 | 2 | healthy | estimate_energy{};probe_batch{} | 100 | flat | increase | False | supported | approve |
| F3_B_s2311 | astra_phase5 | 3 | healthy | estimate_energy{};probe_batch{} | 0 | flat |  | True | supported | approve |
| F3_B_s2311 | astra_phase5 | 4 | healthy |  |  | flat |  |  | supported | approve |
| F2_A_s2311 | mini_phase4 | 1 | singular_linear_solve | set_lr{"peak": 0.01};set_ridge{"abs_ridge": 0.001, "shift": 0.05};set_step_norma | 1 | decrease |  |  | not_applicable | approve |
| F2_A_s2311 | mini_phase4 | 2 | singular_linear_solve | set_lr{"peak": 0.01};set_ridge{"abs_ridge": 0.001, "shift": 0.05};set_step_norma | 1 | decrease |  | True | supported | approve |
| F2_A_s2311 | mini_phase4 | 3 | singular_linear_solve | set_solver{"solve": "pinv"};set_step_cap{"cap": 0.1};reequilibrate{"burn": 50, " | 1 | decrease |  | True | supported | revise |
| F2_A_s2311 | mini_phase4 | 4 | singular_linear_solve |  |  | flat |  | True | supported | reject |
| F2_A_s2311 | astra_phase5 | 1 | excessive_step_size | rollback{"checkpoint": "init"};set_lr{"peak": 0.005};set_step_cap{"cap": 0.25};s | 100 | decrease | decrease |  | not_applicable | approve |
| F2_A_s2311 | astra_phase5 | 2 | healthy | set_sampling{"chains": 512, "p_local": 0.5, "sweeps": 12};estimate_energy{} | 100 | flat | decrease | False | supported | approve |
| F2_A_s2311 | astra_phase5 | 3 | healthy | estimate_energy{};estimate_energy{};probe_batch{} | 0 | flat |  | True | supported | approve |
| F2_A_s2311 | astra_phase5 | 4 | healthy |  |  | flat |  |  | supported | approve |
| F2_B_s2311 | mini_phase4 | 1 | excessive_step_size | set_lr{"peak": 0.01};set_ridge{"abs_ridge": 0.0, "shift": 0.01};set_retry{"max_r | 1 | decrease |  |  | not_applicable | approve |
| F2_B_s2311 | mini_phase4 | 2 | excessive_step_size | set_lr{"peak": 0.003};set_ridge{"abs_ridge": 0.0, "shift": 0.02};set_step_cap{"c | 1 | decrease |  | True | supported | approve |
| F2_B_s2311 | mini_phase4 | 3 | excessive_step_size |  |  | unknown |  | True | supported | approve |
| F2_B_s2311 | astra_phase5 | 1 | excessive_step_size | rollback{"checkpoint": "init"};set_lr{"peak": 0.01};set_step_cap{"cap": 0.4};set | 100 | decrease | decrease |  | not_applicable | approve |
| F2_B_s2311 | astra_phase5 | 2 | healthy | set_sampling{"chains": 512, "p_local": 0.5, "sweeps": 16};estimate_energy{} | 100 | decrease | decrease | False | supported | approve |
| F2_B_s2311 | astra_phase5 | 3 | healthy | estimate_energy{};estimate_energy{};probe_batch{} | 0 | flat |  | False | supported | approve |
| F2_B_s2311 | astra_phase5 | 4 | healthy |  |  | flat |  |  | supported | approve |

Falsifiers per round are in slot_results.csv (column `falsifier`).

### Prediction checks against the observed training block

The trend-label rule from Phase IV (|last-first mean| > 0.01 J over the block) flags small drifts as contradictions. The table below adds the quantitative check: predicted final batch energy vs the block's last-window mean, and predicted vs observed failed steps. A 'genuine contradiction' here means failed steps contradicted the failure prediction, or the energy forecast missed by more than 0.15 J.

| case | arm | round | trained | predicted E | observed last mean | miss (J) | predicted failures | observed failures | genuine contradiction | critic's assessment next round |
|---|---|---|---|---|---|---|---|---|---|---|
| F3_A_s2311 | mini_phase4 | 1 | 12 | 18.700 | 20.619 | 1.919 | False | False | **yes** | supported |
| F3_A_s2311 | astra_phase5 | 1 | 100 | -2.600 | -2.958 | 0.358 | False | False | **yes** | partially_supported |
| F3_A_s2311 | astra_phase5 | 2 | 100 | -2.990 | -2.975 | 0.015 | False | False | no | supported |
| F3_B_s2311 | mini_phase4 | 1 | 20 | 18.700 | 19.296 | 0.596 | False | False | **yes** | supported |
| F3_B_s2311 | mini_phase4 | 2 | 20 | 18.200 | 19.169 | 0.969 | False | False | **yes** | supported |
| F3_B_s2311 | astra_phase5 | 1 | 100 | -2.800 | -2.975 | 0.175 | False | False | **yes** | supported |
| F3_B_s2311 | astra_phase5 | 2 | 100 | -3.000 | -2.964 | 0.036 | False | False | no | supported |
| F2_A_s2311 | mini_phase4 | 1 | 1 | -0.500 | nonfinite | - | False | True | **yes** | supported |
| F2_A_s2311 | mini_phase4 | 2 | 1 | -0.500 | nonfinite | - | False | True | **yes** | supported |
| F2_A_s2311 | mini_phase4 | 3 | 1 | -0.200 | nonfinite | - | False | True | **yes** | supported |
| F2_A_s2311 | astra_phase5 | 1 | 100 | -0.550 | -0.715 | 0.165 | False | False | **yes** | supported |
| F2_A_s2311 | astra_phase5 | 2 | 100 | -0.740 | -0.743 | 0.003 | False | False | no | supported |
| F2_B_s2311 | mini_phase4 | 1 | 1 | -2.000 | nonfinite | - | False | True | **yes** | supported |
| F2_B_s2311 | mini_phase4 | 2 | 1 | -1.000 | nonfinite | - | False | True | **yes** | supported |
| F2_B_s2311 | astra_phase5 | 1 | 100 | 2.000 | -0.668 | 2.668 | False | False | **yes** | supported |
| F2_B_s2311 | astra_phase5 | 2 | 100 | -0.730 | -0.736 | 0.006 | False | False | no | supported |

## Figures

![outcomes](figures/fig1_paired_outcomes.png)

![split](figures/fig2_improvement_split_cost.png)

![traces](figures/fig3_energy_traces.png)

## Caveats

- n = 4 paired episodes, one seed; the comparison confounds model capability with reasoning effort (mini ran at effort none).
- Cases and the qualification oracle were already analysed in Phase IV / IV-B; results are exploratory.
- API compatibility changes: see protocol.json -> api_compatibility.
- Amendment 1 (approved by Taonga 2026-12-08): F2/VMC-B re-run once after a DNS failure on its first call; cap 33. See protocol_amendment_1.json; the aborted attempt is kept in runs/astra_aborted_attempt1/.

Progress: {"audit": "done", "repro": "done", "freeze": "done", "check": "done", "approval": "done", "run": "done", "collect": "done", "report": "done"}
