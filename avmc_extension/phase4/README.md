# AVMC Phase IV: solver reconciliation and adaptive scientific optimization

Everything Phase IV writes is in this folder. Phase I–III files are only read (hash-checked on import).
No model call has been made. Stage 5 (live agents) waits for approval of `protocol.json`.

## Reproduction commands (run from `~/Downloads/vmc_replay`, one numerical job at a time)

```bash
.venv/bin/python -m avmc_extension.phase4.src.native_check
```
Adapter vs native solvers (sampler, local energy, VMC-A vs faultlab, VMC-B vs the native runner). About 3 minutes.

```bash
.venv/bin/python -m avmc_extension.phase4.src.baselines run --group main
```
Stage 2 matrix (38 unique runs, about 45 minutes, resumable).

```bash
.venv/bin/python -m avmc_extension.phase4.src.baselines run --group ablation
```
Focused component ablations (about 40 runs).

```bash
.venv/bin/python -m avmc_extension.phase4.src.baselines collect --group main ablation
```
Rebuilds `checkpoint_results.csv`.

```bash
python3 avmc_extension/phase4/src/report.py
```
Stage 2 table and figures (system python3, matplotlib).

```bash
.venv/bin/python -m avmc_extension.phase4.tests.test_env
```
Stage 3 environment tests.

```bash
.venv/bin/python -m avmc_extension.phase4.src.calibrate tau
```
```bash
.venv/bin/python -m avmc_extension.phase4.src.calibrate tests
```
Stage 4 verifier calibration on development seeds.

```bash
.venv/bin/python -m avmc_extension.phase4.src.qualify
```
Numerical qualification of R9, F3, F6, F2 on the reserved seeds under both solvers.

```bash
.venv/bin/python -m avmc_extension.phase4.src.agent dryrun
```
Measures real prompt sizes on a development case without calling the model.

```bash
.venv/bin/python -m avmc_extension.phase4.src.protocol
```
Writes `protocol.json` (frozen hashes, verifier parameters, seeds, budget).

## Layout

| Path | Content |
|---|---|
| `sources/` | archived A and B source files, all candidates, `SHA256SUMS` |
| `src/solver.py` | VMC-A / VMC-B adapters, one checkpoint and diagnostics format |
| `src/evaluate.py` | independent exact and fresh-chain evaluation |
| `src/env.py` | Stage 3 environment (controls, budget, trajectory summaries) |
| `src/verifier.py` | Stage 4 public verifier and private truth |
| `src/policies.py`, `src/agent.py` | Stage 5 policies (agent not run) |
| `runs/` | raw run folders: `training.jsonl`, `ckpt_*.npz` (params SHA-256 inside), `eval_*.json`, `run.json` |
| `logs/` | run logs, native-runner stdout |
| `results/` | JSON/CSV results, diffs, calibration |
| `figures/` | figures |
