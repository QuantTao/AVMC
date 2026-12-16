# AVMC Phase II: extension results (stage report as of 2026-11-27)

## Executive summary

- **Sweep reconciled.** There are 386 run folders: 36 controls, 264 perturbations and 86 unique follow-ups. 94 follow-ups were planned, but 8 lr×10 names coincide with perturbation runs. "382" is the number of runs with completed audits; the unchanged evaluator refused 4 lr = 0.1 checkpoints. There are 378 unique configurations, because 8 `default_*` runs are byte-identical to `ctl_L6_*`. The faultlab equivalence check passes on this Mac (hash `926804…`; the cloud gave `75ad5df0…`).
- **Phase I verified.** All Phase I numbers were re-derived from raw records with no discrepancy: 2/2, 2/2, 1/2, 1/2, random 2.0/2 (exact expectation), 13/14 premature dev reviews, and 4 unsupported energy claims.
- **Qualification.** 20/20 cases qualified under gates that were frozen first (R9, F3, F6, F2 × dev 81/91/101 and reserved 613/727). No qualification failures occurred.
- **Main numerical results** (details in `scientific_findings.md`):
  - F3 needs regularization, not resampling: 3/3 vs 0/3 finite arms.
  - R9 at U/J = 32 is natural concentration. Independent fresh chains also collapse, and p_unit = 0.975 vs 0.977 in ED.
  - F6 "repairs" give E_full = +83 to +88 J, worse than the Mott product state (0 J) in 5/5 seeds.
  - F2 is not recoverable from a degraded checkpoint by lr reduction or step bounding at 60 steps.
  - Architecture is not the lever: full-sum optimization meets δ ≤ 0.001 at U/J = 32, while every sampled ansatz collapses.
- **Live-agent pilot.** 3 development episodes, `pair-lit-v2-gate`, 16 of the 24 authorized calls. The served model was `gpt-5.4-mini-2026-03-17`. Usage was 112,430 prompt + 9,417 completion tokens and 65.6 s of provider wait, with 0 failed calls. None of the 3 episodes declared success, so the gate never had to act. Details are below.
- **Pending.** The held-out comparison and the literature and verification ablations need about 384 more model calls and your approval (`heldout_plan.md`).

## What ran, by stage

| Stage | Ran | Passed | Failed / notes |
|---|---|---|---|
| 1 Sweep inventory | 386 runs inventoried (`results/sweep_inventory.csv`) | F1 onset table reproduced exactly; 0/18 non-unit-filling failures | 16 first-attempt harness errors (no_layernorm, embed_continuous) were rerun in the original sweep; 4 evaluator refusals |
| 2 Literature | 36 cards, 28 refs (`literature/`) | Metadata verified via Crossref/arXiv | Nature pages and OpenReview inaccessible; abstract-only cards marked |
| 3 Implementation check | 9 tests | All pass: engine = faultlab bit-for-bit; snapshot continuation exact; minSR = Chen–Heyl Eqs. 1–3 with a Tikhonov ridge; centering null vector | Paper uses pinv + float64, we use ridge + float32 (documented) |
| 4–5 Qualification | 20 cases | 20/20 | — |
| 6–7 Verification and semantics | gates-1.2, environment | Tests for no-op, independence, gate | gates changed twice on dev evidence before any model call (CHANGELOG) |
| 8 Matched repairs | 80 live-training arms (66 at 60 steps on dev seeds, 14 at 120 steps on seed 81) | 24 arms pass public level C | All failures retained in `results/training_results.csv` |
| 7b Architecture | 36 sampled + 6 full-sum arms | — | Negative results retained |
| 9 Offline baselines | 60 episodes (rule ×12, random ×48) | — | Rule: 11/12 accepted successes without continuation evidence (3/3 F6 at +85–88 J). Random + gate: 0/48 verified successes in 4 slots |
| 9 Live pilot | 3 episodes, 16 calls | Interface, schemas, literature IDs, served-model logging all worked | No success declarations to test the gate |
| 10 Held-out plan | `reports/heldout_plan.md` | — | Awaiting approval |

## Live-agent pilot trajectories (development; not held-out evidence)

All proposer and reviewer messages are verbatim in `runs/development/<case>_pair-lit-v2-gate_p0_t0/events.jsonl`.

**R9, seed 81 (2 calls).** The proposer ranked sampling_collapse first (0.45) and chose `fresh_batch`. It predicted restored diversity, cited v2-nir and v2-wolff-tau, and gave a falsifier. The independent batch was again a single configuration. The reviewer marked the prediction **refuted**, labelled the evidence new_independent (correct), and recommended `stop_unsuccessful`. The agent kept the pre-collapse checkpoint (E_full = −0.33 J, below the trial bound) and made no success claim.
- *Good:* it was an honest abstention, it used independent evidence correctly, and it made no false success claim.
- *Missed:* it never tested whether the collapse is physical concentration, and never tried a pinv or floor repair that would have allowed stable continuation.

**F3, seed 81 (8 calls, budget exhausted).**
- Actions in order: `pinv_solve` (finite), `fresh_batch` (still singular without regularization), `restore_trace_ridge` (finite, cond about 1e3), then `continue_training`.
- The private outcome after 20 steps is E_full = −1.45 J (stable, below the trial bound, so scientifically OK under the 20-step check). The episode ran out of slots without a stop decision, so the result was not declared.
- The proposer's first-ranked label was singular_linear_solve, with missing_regularization ranked second (0.30). This is correct on the lenient scoring and not on the strict one.
- The final reviewer label was "healthy".
- **Reviewer error.** After `fresh_batch`, the reviewer said the action "did change the intended numerical setting". A fresh batch changes the evidence source, not a numerical parameter.

**F6, seed 81 (6 calls).**
- Actions in order: `continue_training`, `fresh_batch`, `reduce_learning_rate`.
- The reviewer settled on **poor_variational_state** and stopped unsuccessfully, retaining a state with E_full = +84.9 J. There was no false success claim, the diagnosis was correct on the lenient scoring, and there was no recovery: `revert_step_normalization` was never tried.
- **Reviewer misattribution (Phase I-style).** After `continue_training`, the reviewer wrote that the action "did change the intended numerical parameter: the effective ridge increased from 0.0079965 to 0.008949". The ridge changed only because tr(T) changed with the weights. The action never targeted the ridge, and the semantics record says so.
- A second reviewer called the fresh batch "healthy, mechanism repaired" before the third slot corrected course.

**Pilot counts (n = 3)**

| Measure | Count |
|---|---|
| Accepted false successes | 0/3 |
| Gate rejections | 0 |
| Unsupported energy claims | 0 (all reviews said "unmeasured") |
| No-op actions | 0 |
| Strict diagnosis correct (final reviewer) | 1/3 (R9) |
| Lenient diagnosis correct | 2/3 |
| Verified scientific success declared | 0/3 |

The same 3 cases under the rule baseline gave 3/3 accepted unverified successes, including F6 at +87 J. One pilot trial per case is not evidence of a difference between methods.

## Resource consumption

- **Model.** 16 live calls (proposer 8, reviewer 8), 0 failed calls, 112,430 prompt + 9,417 completion tokens, 65.6 s of provider wait. Cost in USD is unmeasured because no price is archived.
- **Numerics, all serial CPU, about 3 h elapsed wall in total** (including compilation and audits; the training steps alone took 0.14 h by run.json timings).
  - 20 qualification cases (about 25 min)
  - 80 live-training arms (about 45 min)
  - 42 architecture arms (about 50 min)
  - 60 offline episodes (about 35 min)
  - 3 pilot episodes
- **Disk.** About 0.28 GB including snapshots.

## Reproduction (from `~/Downloads/vmc_replay`, `.venv` active)

```bash
.venv/bin/python -m faultlab.lab equivalence avmc_extension/runs/qualification/equivalence_repro
.venv/bin/python -m avmc_extension.src.analysis.sweep_inventory --archive avmc_extension/runs/sweep_archive/lab --csv ~/Downloads/results.csv --out avmc_extension/results
.venv/bin/python -m avmc_extension.src.analysis.phase1_verification --repo . --out avmc_extension/results
.venv/bin/python -m avmc_extension.src.analysis.build_literature
.venv/bin/python -W ignore -m avmc_extension.src.experiments.qualify --seeds 81 91 101 613 727
.venv/bin/python -m avmc_extension.src.experiments.make_cases
.venv/bin/python -W ignore -m avmc_extension.src.experiments.live_training --seeds 81 91 101 --families F3 R9 F2 --long
.venv/bin/python -W ignore -m avmc_extension.src.experiments.architecture
.venv/bin/python -W ignore -m avmc_extension.src.experiments.episodes --split development --methods rule random --policy-seeds 0 1 2 3
VMC_MODEL=gpt-5.4-mini .venv/bin/python -W ignore -m avmc_extension.src.experiments.episodes --split development --seeds 81 --families R9 F3 F6 --methods pair-lit-v2-gate --budget-calls 24 --slots 4
python3 avmc_extension/src/analysis/recompute_level_c.py
python3 avmc_extension/src/analysis/aggregate.py
python3 avmc_extension/src/analysis/figures.py
.venv/bin/python -m avmc_extension.src.analysis.progress
```

Tests (pytest is not in the venv; install it into any separate folder and point PYTHONPATH there):

```bash
python3 -m pip install --target /tmp/avmc_pytest pytest && PYTHONPATH=/tmp/avmc_pytest .venv/bin/python -m pytest -q -p no:cacheprovider -W ignore avmc_extension/tests
```

Every command skips completed work, so re-running resumes.

## Unresolved questions

1. Will paired agents ever declare F6 success, so that the gate would be tested? The pilot agents were cautious. Phase I critics were not, and the difference may come from the new prompts or reviewer schema (prompt-v2.0) rather than from literature.
2. Is literature v2 actually used? Citations were present in every proposal, but their effect on action choice is untested without the ablation.
3. Can the agents discover that R9 is physical concentration (try a pinv or floor and continue, instead of abstaining)?
4. Is the U/J = 8 plateau at 60 steps a schedule limit? Full-sum and sampled runs both stop near −2.5 against −3.02.
5. Should the reserved seeds also be used for live-training arms? They were deliberately held back from repair experiments until the held-out stage.
6. F4, F5 and F7 were not re-qualified. The Phase I sweep evidence for them is inventoried but not extended.

## Results bundle

Everything is in `~/Downloads/vmc_replay/avmc_extension/`. Raw records are in `runs/`, tables in `results/*.csv`, figures in `results/figures/` (fig1–fig7, fig9, fig10; fig8, the literature ablation, needs held-out data), protocols in `protocol/`, the corpus in `literature/`, code in `src/`, and tests in `tests/`.
