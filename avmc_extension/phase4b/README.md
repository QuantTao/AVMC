# AVMC Phase IV-B: resource-utilization counterfactual

Retrospective counterfactual on the 14 Phase IV held-out agent episodes (F2 × 3 seeds × 2 solvers, F3 × 4 seeds × 2 solvers).
Zero model calls. Phase I–IV files are only read; everything here is written under `avmc_extension/phase4b/`.
The protocol was frozen (`protocol.json`, with SHA-256 of the code) before any counterfactual continuation step ran.

## Reproduction (run from `~/Downloads/vmc_replay`, one numerical job at a time)

Whole pipeline, resumable, about 25 minutes on the Mac:

```bash
nohup avmc_extension/phase4b/run_all.sh >/dev/null 2>&1 &!
```

Or step by step:

```bash
.venv/bin/python -m avmc_extension.phase4b.src.cf provenance
```
Rebuilds each agent episode by replaying its logged actions, checks every Phase IV trace row and the verifier's truth/verdict
bit for bit, and saves `checkpoints/<case>/{pre,post}_verification.npz`. Writes `checkpoint_provenance.csv`. About 3 minutes.

```bash
.venv/bin/python -m avmc_extension.phase4b.src.cf freeze
```
Writes `protocol.json` (only needed once; do not rerun after results exist, it would change the timestamp).

```bash
.venv/bin/python -m avmc_extension.phase4b.src.cf repro
```
Checkpoint-reload and deterministic-continuation checks on F3 and F2 under both solvers (`results/repro_check.json`).

```bash
.venv/bin/python -m avmc_extension.phase4b.src.cf run
```
Primary matrix: arms B (persistence only) and C (persistence + fresh cosine), 14 cases each.

```bash
.venv/bin/python -m avmc_extension.phase4b.src.cf drerun
```
Arm D reproducibility rerun of the Phase IV deterministic policy, with dense exact checkpoints for the figures.

```bash
.venv/bin/python -m avmc_extension.phase4b.src.cf sens
```
Optional F3 sensitivity arms S1 (deterministic regularization) and S2 (deterministic settings) on the agent's weights. Not primary.

```bash
.venv/bin/python -m avmc_extension.phase4b.src.cf recheck
```
Reruns three finished runs with a cleared fresh-chain sampler cache and compares them with the originals (`results/recheck.json`).

```bash
python3 avmc_extension/phase4b/src/collect.py
```
Builds `run_manifest.csv`, `checkpoint_results.csv`, `episode_results.csv`, `paired_results.csv`, `aggregate_results.csv`, `progress.json`.

```bash
python3 avmc_extension/phase4b/src/figures.py
```
Figures in `figures/` (PNG + PDF).

```bash
python3 avmc_extension/phase4b/src/audit.py
```
Publication audit of Phase II–IV records → `results/publication_audit.json`.

## Layout

| Path | Content |
|---|---|
| `protocol.json` | frozen counterfactual protocol, budgets per case, code hashes |
| `checkpoint_provenance.csv` | per episode: replay match, retained state, step accounting, pre/post-verification exact energies, matched budget |
| `checkpoints/<case>/` | `pre_verification.npz` (retained agent state), `post_verification.npz`, `provenance.json` |
| `runs/{B,C,S1,S2}/<case>/` | `result.json`, `checkpoints.jsonl`, `episode/trace.jsonl` + `events.jsonl` (raw step logs incl. the replay) |
| `runs/D_rerun/<case>/` | deterministic rerun: `result.json` (match flags), `checkpoints.jsonl` (exact gap every 5 attempted steps) |
| `runs/A_replay/`, `runs/repro/` | replay and reproducibility logs |
| `logs/` | pipeline and per-stage logs |
| `final_phase4b_report.md` | results and interpretation |
| `PROGRESS.md`, `progress.json` | status |
