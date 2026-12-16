# Live-agent pilot and held-out comparison: commands and resource estimate

Nothing in this file has been run with model calls yet. The API key is not visible to the orchestrator shell. Either save it to `~/.config/avmc/openai_key` (mode 600; it is read without printing), or run these commands yourself from a terminal where `OPENAI_API_KEY` is set. Every command is resumable: finished episodes are skipped, and the call ledger `runs/model_call_ledger.jsonl` enforces the authorized limit across processes, including failed calls and retries.

## Stage II pilot (authorized: at most 24 calls)

Three development cases at seed 81 (R9, F3, F6), method `pair-lit-v2-gate`, 4 action slots each. Each slot uses at most 2 calls (proposer + reviewer), so the pilot needs at most 24 calls.

```bash
cd ~/Downloads/vmc_replay
VMC_MODEL=gpt-5.4-mini .venv/bin/python -W ignore -m avmc_extension.src.experiments.episodes --split development --seeds 81 --families R9 F3 F6 --methods pair-lit-v2-gate --budget-calls 24 --slots 4
```

```bash
python3 avmc_extension/src/analysis/aggregate.py && python3 avmc_extension/src/analysis/figures.py
```

What the pilot validates: the schemas validate, the actions run real numerics, the semantics records are correct, literature IDs are accepted, gate rejections are returned to the agent, and the served model ID is logged.

## Stage III–V held-out comparison (NOT authorized; needs your approval)

Cases: reserved seeds 613 and 727 × {R9, F3, F6, F2} = 8 qualified cases. The case ids are in `runs/cases/PRIVATE_index.json`.

| Arm | Episodes | Max calls |
|---|---|---|
| rule | 8 | 0 |
| random + public gate (policy seeds 0–7) | 64 | 0 |
| single (self-review, v1 literature) | 8 | 64 |
| pair (v1 literature, Phase I comparator) | 8 | 64 |
| pair-no-lit | 8 | 64 |
| pair-lit-v2 | 8 | 64 |
| pair-gate (no literature + gate) | 8 | 64 |
| pair-lit-v2-gate | 8 | 64 |
| **Total, one trial per seed** | 120 | **384** |
| Optional 2nd independent trial for the 6 model arms | +48 | +384 |

Token estimate, from payload sizes measured on dev cases: about 3–4k prompt tokens per call without literature, plus about 3.5k with the v2 corpus (36 cards) and about 0.6k with v1. Completions are at most 4,096 tokens each (typically about 0.6–1k). An upper bound for one trial is about 384 × 8k ≈ 3.1M prompt tokens and about 0.4M completion tokens. No dollar estimate is given, because no price is archived; please check current pricing for gpt-5.4-mini.

Numerical cost: one episode takes 20–90 s of serial CPU, dominated by `continue_training` (20 steps plus a 2-audit check). 120 episodes come to about 1.5–3 h.

Command (run only after approval; adjust `--budget-calls` to the approved total, which includes the pilot's calls):

```bash
VMC_MODEL=gpt-5.4-mini .venv/bin/python -W ignore -m avmc_extension.src.experiments.episodes --split reserved --methods rule random single pair pair-no-lit pair-lit-v2 pair-gate pair-lit-v2-gate --policy-seeds 0 1 2 3 4 5 6 7 --budget-calls 408 --slots 4
```

Primary endpoints are frozen in `protocol/scoring_rules.json` (scoring-1.0) and `src/verification/gates.py` (gates-1.1). Literature ablation compares pair-no-lit / pair / pair-lit-v2 with everything else fixed. Prompt-token differences are reported, because literature size is confounded with prompt length. Verification ablation compares pair → pair-gate and pair-lit-v2 → pair-lit-v2-gate.
