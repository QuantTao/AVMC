# Audit

## Preservation

- No file under `solver/`, `replay/`, `results_synthesis/`, `runs/` (original), `corpus/` or `protocol/` (original) was modified. Hashes are in `results/hash_manifest.json`.
- `faultlab/` was copied unchanged from the project library (`position_faults/faultlab/`) into `vmc_replay/faultlab/`. Its SHA-256 values are listed in the manifest. The sweep archive was extracted unchanged into `avmc_extension/runs/sweep_archive/`.
- The original sweep files in `~/Downloads` (FAULTS.md, results.csv, all_runs.md, runs.tar.gz) were only read.

## Exact replay, live numerics and live model calls

| Kind | Where |
|---|---|
| Exact replay of archived records | `results/phase1_verification.json` and `sweep_inventory.csv` (archived files only) |
| Live numerical execution | everything under `runs/qualification`, `runs/live_training`, `runs/architecture`, and every action inside `runs/development/*` episodes |
| Live model calls | the 3 development pilot episodes (16 calls) and 48 held-out model episodes (237 calls), all logged in `runs/model_call_ledger.jsonl` with requested and served model ids |

No model output was synthesized, edited or substituted. The rule and random baselines are code, labelled as such.

## Information barrier

- Agent payloads contain the public view built by `environment.Episode.public_view` and the menu, history and literature. They contain no case family, no injected knob names (only measured quantities, the effective ridge and the step-normalization status), no ED energy, no E_full and no run paths.
- Case files are named by an opaque hash. The `run_folder` and `private` fields of the case files are never serialized into prompts.
- Known hint: the F6 case states that a step-normalization repair was applied earlier (see limitations.md).

## Deviations and corrections made during the work

1. **gates-1.0 → 1.1 → 1.2** (protocol/CHANGELOG.md). Changes: frozen chains and zero updates became warnings (natural concentration), and a rigorous lower bound was added. Both changes were made before any model call and before held-out use.
2. **Nonfinite-detection bug in the extension engine.** A float64 diagnostic (cond = inf for a singular T under pinv) briefly stopped one live-training arm (F3 s81 pinv). The detection was restricted to calculation quantities, which matches faultlab's own behaviour, and the arm was rerun. No qualification result depended on it; the default path is verified bit-identical to faultlab by test.
3. **No-op logging.** The first environment version flagged an independent fresh batch with identical content (two collapsed Mott batches), and a continuation that failed at its first step, as no-ops. The environment and analysis now treat any new independent evidence as not a no-op. The as-logged values are kept (`no_op_as_logged`). The pilot ran with the earlier logging and is corrected in analysis.
4. **Live-training level C** was first computed with gates-1.0. `recompute_level_c.py` recomputes it with the current gate and keeps the 1.0 columns.

## Known data gaps

- Dollar costs: unmeasured.
- ESS: not estimated.
- F4, F5 and F7 were not re-qualified in Phase II.
- Fig. 8 (literature ablation) uses the held-out run (n = 8 per arm).
- Reserved seeds were used only for qualification and the held-out episodes, so there are no live-training repair arms on them.
- Episode events log actions and messages but not the per-slot measurement, so time-to-mechanism-recovery cannot be reconstructed. The final state is scored.
- In 48 held-out model episodes, the payload sizes matched the plan's estimate (about 3–4k tokens without literature, about 7k with v2).
