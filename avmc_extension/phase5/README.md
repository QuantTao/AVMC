# AVMC Phase V: stronger-model sensitivity experiment

Retrospective, exploratory re-run of the Phase IV proposer + critic agent with gpt-6.2-astra (reasoning effort high)
on the four seed-2311 matched cases (F3/F2 x VMC-A/VMC-B), compared with the historical gpt-5.4-mini episodes.
All Phase IV code is imported read-only; Phase V writes only here.

- `protocol.json` (+ `protocol.sha256`): frozen protocol, file hashes, API compatibility changes, cost estimate.
- `results/mini_reasoning_audit.json`: historical mini ran with no reasoning_effort (API default none), 0 reasoning tokens on 87/87 calls.
- `results/initial_state_repro.{json,csv}`: 4/4 qualified fault states reproduced bit-identically.
- `run_phase5.sh`: the paid run (check -> run -> collect -> report). Needs OPENAI_API_KEY and approval.
- Outputs: `agent_results.csv`, `slot_results.csv`, `paired_model_comparison.csv`, `model_call_ledger.jsonl`,
  `final_phase5_report.md`, `figures/`, `checkpoints/astra/<case>/*.npz` (weights, chains, PRNG key, schedule + lr_scale).
- Progress: `PROGRESS.md`, `progress.json`.

Transport note (2026-12-07): the first `check` failed with URLError CERTIFICATE_VERIFY_FAILED (python.org Python 3.13 ships
no CA bundle). `run_phase5.sh` now exports SSL_CERT_FILE to the .venv certifi bundle. Request content, model settings and the
frozen protocol are unchanged; that failed check was a free GET, not a model call (ledger still 0).
