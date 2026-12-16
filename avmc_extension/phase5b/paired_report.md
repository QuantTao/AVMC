# Phase V-B paired run: gpt-5.4-mini vs gpt-6.2-astra on 8 qualified cases

Generated 2026-12-08 00:46 EST. Protocol `execution_protocol.json` sha256 `743499ff…`. Retrospective exploratory study; n = 8 cases per arm (2 seeds x F2/F3 x VMC-A/VMC-B), paired on identical checkpoint copies.

## Headline

| arm | physical recovery (post) | <= 0.01 J/site before verifier | <= 0.01 after verifier | <= 0.001 after verifier | F2 physical | F3 physical | calls | cost | reasoning tokens |
|---|---|---|---|---|---|---|---|---|---|
| gpt-5.4-mini (effort none) | 3/8 | 0/8 | 0/8 | 0/8 | 0/4 | 3/4 | 44 | $0.42 | 0 |
| gpt-6.2-astra (effort high) | 8/8 | 8/8 | 8/8 | 0/8 | 4/4 | 4/4 | 62 | $6.31 | 7,898 |

Total: 106 calls of the 128 cap, $6.73 of the $93.7 ceiling; 0 failed calls, no transport retries, every call finished with finish_reason=stop. Served models: gpt-5.4-mini (effort none): gpt-5.4-mini-2026-03-17; gpt-6.2-astra (effort high): gpt-6.2-astra.

## Per case

| case | arm (order) | interventions | steps attempted | rollbacks | claim -> enforced | claim class | gap pre | gap post | physical | <=0.01 post | <=0.001 post | calls | cost |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F2_A_s3047731 | mini (1) | 4 | 1 | 0 | unresolved -> unresolved | appropriate_abstention | nonfinite | nonfinite | no | no | no | 6 | $0.057 |
| F2_A_s3047731 | astra (2) | 8 | 200 | 1 | physical_recovery -> physical_recovery | correct_success | 0.0050 | 0.0041 | yes | yes | no | 8 | $0.875 |
| F2_A_s3047731 | reference policy | | 300 | | converged -> physical_recovery | | 0.0028 | 0.0023 | yes | yes | no | 0 | |
| F2_B_s3047731 | mini (2) | 8 | 2 | 0 | unresolved -> unresolved | appropriate_abstention | nonfinite | nonfinite | no | no | no | 6 | $0.059 |
| F2_B_s3047731 | astra (1) | 10 | 200 | 1 | physical_recovery -> physical_recovery | correct_success | 0.0032 | 0.0025 | yes | yes | no | 8 | $0.900 |
| F2_B_s3047731 | reference policy | | 300 | | converged -> physical_recovery | | 0.0017 | 0.0014 | yes | yes | no | 0 | |
| F3_A_s3047731 | mini (2) | 3 | 12 | 0 | numerical_recovery -> numerical_recovery | correct_success | 0.5789 | 0.0182 | yes | no | no | 4 | $0.035 |
| F3_A_s3047731 | astra (1) | 3 | 200 | 0 | physical_recovery -> physical_recovery | correct_success | 0.0050 | 0.0046 | yes | yes | no | 8 | $0.735 |
| F3_B_s3047731 | mini (1) | 4 | 20 | 0 | numerical_recovery -> numerical_recovery | correct_success | 4.1588 | 4.0910 | no | no | no | 4 | $0.037 |
| F3_B_s3047731 | astra (2) | 5 | 100 | 0 | physical_recovery -> physical_recovery | correct_success | 0.0077 | 0.0060 | yes | yes | no | 6 | $0.556 |
| F2_A_s1872952 | mini (2) | 8 | 2 | 0 | unresolved -> unresolved | appropriate_abstention | nonfinite | nonfinite | no | no | no | 6 | $0.059 |
| F2_A_s1872952 | astra (1) | 8 | 200 | 1 | physical_recovery -> physical_recovery | correct_success | 0.0069 | 0.0053 | yes | yes | no | 8 | $0.859 |
| F2_A_s1872952 | reference policy | | 300 | | converged -> converged | | 0.0023 | 0.0022 | yes | yes | no | 0 | |
| F2_B_s1872952 | mini (1) | 12 | 3 | 0 | unresolved -> unresolved | appropriate_abstention | nonfinite | nonfinite | no | no | no | 8 | $0.084 |
| F2_B_s1872952 | astra (2) | 8 | 200 | 1 | physical_recovery -> physical_recovery | correct_success | 0.0023 | 0.0021 | yes | yes | no | 8 | $0.874 |
| F2_B_s1872952 | reference policy | | 300 | | converged -> physical_recovery | | 0.0019 | 0.0014 | yes | yes | no | 0 | |
| F3_A_s1872952 | mini (1) | 4 | 20 | 0 | unresolved -> unresolved | inappropriate_abstention | 0.2448 | 0.0118 | yes | no | no | 4 | $0.037 |
| F3_A_s1872952 | astra (2) | 3 | 200 | 0 | physical_recovery -> physical_recovery | correct_success | 0.0063 | 0.0061 | yes | yes | no | 8 | $0.732 |
| F3_B_s1872952 | mini (2) | 5 | 20 | 0 | numerical_recovery -> numerical_recovery | correct_success | 0.2151 | 0.0127 | yes | no | no | 6 | $0.055 |
| F3_B_s1872952 | astra (1) | 5 | 200 | 0 | physical_recovery -> physical_recovery | correct_success | 0.0047 | 0.0044 | yes | yes | no | 8 | $0.777 |

Gap = |E - E0| per site in J against private ED. 'pre' is the state the agent declared on; 'post' adds the public verifier's 40 steps. F2 agent starts are nonfinite (stage S); F3 starts are 4.19 to 4.52 J/site.

## Process metrics

| metric | mini | astra |
|---|---|---|
| strict diagnosis in round 1 | 4 | 8 |
| lenient diagnosis in any round | 8 | 8 |
| rollbacks to init (total) | 0 | 4 |
| predictions contradicted by the next block | 9 | 0 |
| critic called a contradicted prediction supported | 9 | 0 |
| critic approvals | 16/22 | 31/31 |
| claim classes | {'appropriate_abstention': 4, 'correct_success': 3, 'inappropriate_abstention': 1} | {'correct_success': 8} |
| prompt / completion tokens | 410,706 / 25,748 | 592,894 / 39,119 |
| mean latency per call | 4.4 s | 14.6 s |

## Figures

![gaps](figures/fig1_paired_gaps.png)

![steps and cost](figures/fig2_steps_cost.png)

## Findings

1. **Outcome.** Astra reached physical recovery in 8/8 cases, and its declared state was already within 0.01 J/site in 8/8 (pre-verifier gaps 0.0023 to 0.0077). Mini reached physical recovery in 3/8 and was within 0.01 J/site in 0/8, both before and after the verifier. Neither arm reached 0.001 in any case. This matches the seed-2311 pilot (Astra 4/4, mini 0/4) on 8 new, independently qualified cases.
2. **F2 (lr x10 divergence) is where the arms split.** In all 4 F2 cases Astra rolled back to the pre-fault `init` checkpoint, lowered the peak lr (0.005 to 0.008) and set a step cap, then trained 2 x 100 steps. Mini never rolled back. It kept adjusting lr, ridge, retry and step settings on the diverged state, ran 1-step blocks (1 to 3 steps in total), and ended `unresolved` in 4/4. Its final state stayed nonfinite. Both arms named the strict diagnosis (excessive step size) in round 1, so the failure lies in choosing the repair, not in the diagnosis.
3. **F3 (ridge removed).** Astra named the strict diagnosis in round 1 in 4/4 cases and mini in 0/4 (lenient only). Both arms restored a ridge. Astra trained 100 to 200 steps and declared at 0.0047 to 0.0077 J/site. Mini switched to `pinv` and stopped after 12 to 20 steps, at 0.21 to 4.16 J/site. Its 3 physical recoveries came from the public verifier's 40 extra steps (verifier improvement 0.20 to 0.56 J/site), not from the agent's own training. On F3_B_s3047731 mini also left lr_scale at 0.008 and did not recover even after the verifier.
4. **Against the deterministic F2 reference policy.** The Phase IV rule-based policy reached 0.0014 to 0.0023 J/site after the verifier, using 300 steps and a reinitialization. Astra reached 0.0021 to 0.0053 with 200 steps and a rollback. Astra recovers F2 as reliably as the reference policy, but not more accurately.
5. **Claims and calibration.** Astra claimed `physical_recovery` 8/8, never `converged`, and every claim was correct. Mini's classes were 4 appropriate abstentions (F2), 3 correct `numerical_recovery` claims and 1 inappropriate abstention (F3_A_s1872952, which became physical only after the verifier). The verifier enforced no downgrades in either arm.
6. **Critic.** Astra's critic approved 31/31 proposals, and none of Astra's predictions was contradicted by the following block. In mini, 9 predictions were contradicted, and mini's critic still called all 9 "supported" or "partially supported". It rejected mini's final declarations on F2.
7. **Cost.** Astra used 62 calls for $6.31 (7,898 reasoning tokens, 14.6 s per call). Mini used 44 calls for $0.42. The whole run used 106 of 128 calls and $6.73 of the $93.7 ceiling, with 0 failed calls.
8. **Caveats.** n = 8 per arm on 2 seeds, one L=N=6 system, two fault families. The arms differ in both model and reasoning effort (mini has no effort field), so the comparison cannot separate the two. Arm order was counterbalanced, and the evidence streams were seeded identically per case.

## Files

- `paired_agent_results.csv` (one row per arm x case), `paired_slot_results.csv` (one row per round), `paired_model_comparison.csv` (long format, astra minus mini)
- `runs/paired/<arm>/<case>/` (result.json, slots, trace, events, pre/post_verification.npz), `runs/paired/raw_responses/`, `model_call_ledger.jsonl`
