# AVMC: Agentic Variational Monte Carlo

Can a language-model agent repair a failing neural quantum state, or only name what is wrong with it?

AVMC puts a proposer–critic agent in control of a variational Monte Carlo (VMC) calculation with an
injected fault. The agent sees sampled evidence, picks interventions within a fixed step budget and
decides when to stop. An evaluator with the exact ground energy, hidden from the agent, then scores
the state it left behind.

Paper: [*From Diagnosis to Recovery in Agentic Variational Monte Carlo*](../paper/avmc_paper.pdf)
(Taonga Ndolo, MIT 6.S951, Fall 2026)

## Main result

Eight paired cases: two faults, two solvers and two fresh seeds, on the 1D Bose–Hubbard ring with L = N = 6.

| | gpt-5.4-mini | gpt-6.2-astra (high effort) |
|---|---|---|
| Within 0.01 J per site of the ground energy | 0/8 | 8/8 |
| Within 0.001 J per site | 0/8 | 0/8 |
| Named the cause of the divergence fault (F2) | 4/4 | 4/4 |
| Recovered from the divergence fault (F2) | 0/4 | 4/4 |

Both agents diagnosed F2 correctly. Astra restored a pre-fault checkpoint and trained from it. Mini kept
the diverged weights, and every update it attempted failed.

The two configurations differ in model, requested reasoning effort and token allowance, so this does not
isolate the effect of the model. The cases were also selected to be repairable by a known recipe.

## Quick start

No API key or GPU is needed:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python verify.py
python position_episode.py --record verified/position/frozen-batch-81.json --out runs/position-dev
```

To train the neural wavefunction, also run `pip install -r requirements-training.txt` (JAX, Flax, Optax).

To redraw Figure 1 from the recorded results:

```bash
pip install matplotlib
python avmc_extension/paper_v3/make_figures.py
```

Live agent runs need `OPENAI_API_KEY` and cost money. The `run_*.sh` scripts in `phase4/`, `phase5/` and
`phase5b/` start with `cd ~/Downloads/vmc_replay`, so change that line to your clone first.

## Layout

| Path | Contents |
|---|---|
| `paper/` | Latest paper PDF |
| `solver/` | Neural VMC: wavefunction, samplers, minSR, exact diagonalization |
| `replay/`, `faultlab/` | Instrumented training adapter and fault injection |
| `runs/`, `results_synthesis/`, `verified/` | First study: episodes, analysis, qualification records |
| `avmc_extension/{src,runs,results,reports}/` | Phase II: new fault families, verification, live interventions |
| `avmc_extension/numerical_budget/` | Phase III: how far the agents' choices get with more training |
| `avmc_extension/phase4/` | Phase IV: solver comparison and the 14-episode agent study |
| `avmc_extension/phase4b/` | Phase IV-B: continuing the agents' own final states |
| `avmc_extension/phase5/` | Phase V: four-case pilot with the stronger model |
| `avmc_extension/phase5b/` | Phase V-B: the eight-case paired comparison above |
| `avmc_extension/paper_v2/`, `paper_v3/` | LaTeX source and figures for earlier drafts |

Start with the [Phase V-B report](../avmc_extension/phase5b/paired_report.md). The original
[study guide](../README.md) and the [onboarding notes](../ONBOARDING.md) cover the physics and the protocol.

## What is not included

Training snapshots and most parameter files (`.npz`, `.msgpack`, about 400 MB) are left out. The JSON, JSONL
and CSV records are here, as are the checkpoints saved in Phases IV-B, V and V-B. Analyses that read raw
snapshots from other phases need those runs regenerated.

Logs and manifests record absolute paths from the original machine. They are left as they were because
several files are covered by recorded SHA-256 hashes.

## Credits

The wavefunction is adapted from [Q-stage](https://github.com/tzaklama1/Q-stage) by Timothy Zaklama
(Apache 2.0). See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
