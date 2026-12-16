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
