# Paper v2: where each number comes from

All paths are relative to `avmc_extension/`. Every number below was checked against these records on 2026-12-08.

| Claim in the paper | Value | Record |
|---|---|---|
| Paired endpoint, gap <= 0.01 at declaration | Astra 8/8, mini 0/8 | `phase5b/paired_agent_results.csv` (`pre_verification_delta`) |
| Astra pre-verifier gaps | 0.0023–0.0077 | same file |
| Physical recovery after the verifier | Astra 8/8; mini 3/8 (F2 0/4) | same file (`physical`) |
| Gap <= 0.01 after the verifier | Astra 8/8, mini 0/8 (closest 0.0118) | same file (`post_verification_delta`) |
| Gap <= 0.001 | 0/16 | same file |
| F2 strict diagnosis in round 1 | 4/4 in both arms | same file (`diagnosis_strict_r1`) |
| F3 strict diagnosis in round 1 | Astra 4/4, mini 0/4 (top label `singular_linear_solve`) | `phase5b/paired_slot_results.csv` |
| Rollback on F2 | Astra 4/4, mini 0/4 | `paired_agent_results.csv` (`rollbacks`, `interventions`) |
| Agent steps attempted | mini F2 1–3, F3 12–20; Astra F2 200, F3 100–200 | `attempted_steps_agent` |
| Astra F2 peak lr | 0.005–0.008; later 0.012 in F2_B_s3047731 | `interventions` |
| Chains raised 256 -> 512 | Astra, all 4 F2 | `interventions`; `phase5b/checkpoints/*/episode_meta.json` (spec.chains 256) |
| Mott reference change | Astra F2_B_s1872952, c = 2.8 | `target_changes` |
| mini F3 pre-verifier gaps | 0.215–4.159; 0.579 -> 0.018 on F3_A_s3047731 | `pre/post_verification_delta` |
| VMC-B hidden lr multiplier | mini F3_B_s3047731 `lr_scale` 0.008, post gap 4.09; Astra `set_lr` on both F3/B | `lr_scale_final`, `interventions` |
| Deterministic F2 reference | 4/4 <= 0.01; post 0.0014–0.0023 vs Astra 0.0021–0.0053; 300 steps | `phase5b/reference_f2_results.csv` |
| Sampler moves per episode | Astra 1.0–7.0 M, mini 0.07–0.37 M | `sampler_moves` |
| Claims | Astra physical_recovery 8/8, all correct, none downgraded; mini 4 unresolved (F2), 3 numerical (correct), 1 inappropriate abstention | `claim`, `enforced`, `claim_class` |
| Critic | mini: 9 contradicted predictions, all called supported/partially; Astra approvals 31/31 | `contradicted_predictions`, `critic_accepted_contradicted`, `critic_verdicts` |
| Calls / cost | 106 of 128, $6.73, 0 failed; Astra 62 calls, 7,898 reasoning tokens | `phase5b/model_call_ledger.jsonl` |
| F2 start nonfinite on 462/462 configs | 0/462 finite log-psi | `phase5b/results/audit/f2_stage_audit.csv` |
| Seeds | 8 drawn, 2 screened, both qualified (8/8 cases) | `phase5b/PROGRESS.md`, `seed_manifest.json` |
| Restore checks | 16/16 fields, two processes | `phase5b/results/restore_checks.json` |
| Phase V pilot | Astra 4/4 at 0.0030–0.0062; mini 0/4 | `phase5/final_phase5_report.md` |
| Phase IV | mini 0/14, deterministic 14/14; steps 18.2 vs 301.9; max 20 per block; 0 rollback/reinit | `phase4b/final_phase4b_report.md` §2; v1 paper |
| Phase IV-B | persistence F3 5/8, F2 0/6; reference F2 6/6; lr_scale 0.008 on 3 VMC-B cases | `phase4b/final_phase4b_report.md` §1 |
| Phase I–III calls | 36 + 237 + 0 = 273; 148 branches | v1 paper Table 1 |
| Physical recovery definition | validity pass, E rise <= 0.005 J/site, E < 0 | `phase4/src/verifier.py` `private_truth` |

## Bibliography checks (web, 2026-12-08)

- Chen & Heyl 2024: Nat. Phys. 20(9), 1476–1481, doi 10.1038/s41567-024-02566-1 (added volume and pages).
- Bran et al. 2024: Nat. Mach. Intell. 6(5), 525–535, doi 10.1038/s42256-024-00832-8 (added issue and DOI).
- Madaan et al. 2023: full 16-author list (replaced "and others").
- Kapoor et al.: now published in TMLR 2025 (venue updated, arXiv kept).
- Boiko et al. 2023: Nature 624, 570–578, doi 10.1038/s41586-023-06792-0 (added DOI).
- Huang et al. ICLR 2024: authors confirmed.
- Not re-checked online: Carleo & Troyer 2017, Sorella 1998, Becca & Sorella 2017, Fisher et al. 1989, Lu et al. 2024, Yao et al. 2023, Shinn et al. 2023. These are standard references and the details match what I know.

## Open items
- A course style file, if one exists, would replace the NeurIPS-like preamble.
- Mean reasoning tokens are low even at effort high; the API does not report the applied effort.
