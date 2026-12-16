# Phase IV progress

Last update: 2026-11-28 22:35 EST. Model calls made: **87** (7 pilot, 80 main; cap 120). Phase I–III files: unchanged (only read; solver/ hashes verified on every import).

| Stage | Status | Main outputs |
|---|---|---|
| 1 Source reconciliation | done (mapping confirmed by Taonga) | `source_manifest.json`, `implementation_diff.md`, `sources/`, `results/diffs/` |
| 2 Native reproduction | done, all pass | `results/native_check.json` (A_cal bit-identical to faultlab; B and the original runner identical to their scripts) |
| 2 Numerical comparison | done: 50 main runs + 40 ablations, L = N = 6 | `solver_comparison.md`, `checkpoint_results.csv`, `run_manifest.csv`, `figures/stage2_*.png`, `results/ablation_table.md` |
| 2 L = N = 8 extension | not run (optional) | `baselines run --group L8` |
| 3 Environment | done, 24/24 tests pass | `src/env.py`, `results/env_tests.json` |
| 4 Verifier | frozen p4-verifier-1.0, calibrated on 68 dev states | `src/verifier.py`, `results/verifier_tau.json`, `results/verifier_calibration*.{csv,json}` |
| 5 Qualification | done: F3 4 seeds, F2 3 seeds qualify under both solvers; R9 and F6 fail | `qualification_results.csv`, `results/qualification_selection.json` |
| 5 Live comparison | done (approved; 87/120 calls) | `agent_results.csv`, `slot_results.csv`, `aggregate_results.csv`, `runs/stage5/` |
| 6 Final analysis | done | `final_phase4_report.md`, `results/stage6_analysis.json`, `results/paired_case_results.csv`, `figures/stage5_*.png` |

## Changes made during the work (all before any held-out call)

1. Native-check fix: VMC-B keeps the Mott wrapper at c = 0 (XLA fusion changed the trajectory at 1e−5 otherwise).
2. Verifier convergence level: the variance criterion counts only informative batches. Calibration found a collapsed batch with
   zero variance at Δ = 0.072, and tau = 0.1 gives precision 1.0 on development data.
3. Qualification v0 superseded (`runs/qualification_v0_superseded/`): `set_ridge` did not re-enable the trace ridge, the F2
   signature fired on B's natural first step, and the R9 control was identical to the case. Q4 (fault must persist) added after
   a development smoke run showed that F6 under B recovers with no intervention.
4. `set_lr` now clears B's persistent retry shrink (otherwise a repaired F3 case trains at 0.8% of its lr).

## Resume

```bash
cd ~/Downloads/vmc_replay && nohup avmc_extension/phase4/run_pipeline.sh >/dev/null 2>&1 &!
```
