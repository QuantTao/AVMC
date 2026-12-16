# v3: review and edits (2026-12-08)

Verdict: v3 is an improvement over v2. Every new claim in it was checked against the records and holds:

- F2 mini: proposed 12–20 steps per block; each executed block stopped at its first (failed) update; 8 updates attempted, 0 accepted (`phase5b/paired_slot_results.csv`: proposed_train_steps, trained, train_failure).
- F3 mini: 12/12, 20/20, 20/20, 20/20 accepted; pseudoinverse in 4/4; top label singular_linear_solve 4/4.
- Mini F3 energies at declaration: −1.549 J and −1.727 J (already below 0), +0.455 J → −2.909 J on F3_A_s3047731 (`runs/paired/mini/*/result.json`).
- Critic: 9 contradicted predictions, all scored "supported" (8 F2 first-step failures, 1 F3_B_s3047731 decrease predicted, increase observed).
- Replay table: B 5/8 F3, 0/6 F2; C 4/8; S1 5/8; S2 8/8; D 6/6 and 8/8; random 4/42 (`phase4b/final_phase4b_report.md`).
- lr multiplier and next lr are in the public observation (`phase4/src/env.py` observe: lr_scale, next_lr).
- F3/B seed 1872952 qualification repair δ = 0.0114 (`phase5b/results/audit/q3_F3_B_s1872952.json`).

Edits made (text otherwise verbatim from Taonga's v3 PDF; LaTeX source rebuilt because only the PDF was sent):

1. Figure 1 redrawn (`make_figures.py`): Times font to match the text, a shaded 0.01 band, arrows from declaration to verified state, one nonfinite label, "not run on F3" in the reference panel instead of a note inside the plot.
2. "Beating zero at declaration establishes that part of the test" → the bound only guarantees the sign condition for a declared state more than 0.03 J below zero (verifier.py private_truth: E_after ≤ E_decl + 0.005·L).
3. Numerical recovery also requires a well-conditioned regularized metric (verifier.py validity: cond ≤ 1e12 unless pinv). Added.
4. "The earlier, overlapping pilot" → "the earlier pilot, on four Phase IV cases from one previously studied seed": the pilot does not overlap the fresh seeds.

Body ends on page 5; references follow.
