# Phase IV-B progress

Last update: 2026-11-29 13:15 EST. Model calls: **0**. Phase I–IV files: unchanged (read only).

| Step | Status | Outputs |
|---|---|---|
| Inspect Phase IV records, verify reported numbers | done: all six headline numbers confirmed; physical 4/14 is post-verifier (3/14 before) | `final_phase4b_report.md` §2 |
| Checkpoint provenance | done: 14/14 replays bit-identical to Phase IV traces, truth and verdicts | `checkpoint_provenance.csv`, `checkpoints/` |
| Protocol freeze | done 2026-11-29 17:29 UTC, before any continuation | `protocol.json` |
| Reload / continuation checks | done: 4/4 identical; B at step 40 = historical post-verifier gap | `results/repro_check.json` |
| Arms B, C (28 runs) | done | `runs/B`, `runs/C` |
| Arm D reproducibility rerun (14) | done: 14/14 traces and truth identical | `runs/D_rerun` |
| F3 sensitivity S1, S2 (16 runs) | done (not primary) | `runs/S1`, `runs/S2` |
| Sampler-cache recheck (3 runs) | done: identical | `results/recheck.json` |
| Tables, figures, audit, report | done | `*.csv`, `figures/`, `results/publication_audit.json`, `final_phase4b_report.md` |

## Changes made during the work

1. First arm-C pass crashed on F3_B_s2417: the reused Phase IV `evaluate.mc_eval` caches samplers by `id(solver)` and a freed
   VMC-A solver's id was reused. Fixed in `phase4b/src/cf.py` only (cache cleared per run), the run resumed, and three finished
   runs were rerun and matched exactly. Phase IV code was not modified.

## Resume / reproduce

```bash
cd ~/Downloads/vmc_replay && nohup avmc_extension/phase4b/run_all.sh >/dev/null 2>&1 &!
```
