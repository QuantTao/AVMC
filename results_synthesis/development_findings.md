# Matched development reviewer audit

Original records were read from `/Users/taonga/Downloads/vmc_replay/runs`; no model calls, solver calls, training, or original-file writes were performed. `development_analysis.py` exposes `analyze_development(repo: pathlib.Path) -> list[dict]`, requires only the Python standard library, and extracts 14 one-review trials directly from JSONL. These trials are separate from full policy episodes and must not enter the held-out comparison denominator.

## What was actually compared

Every trial reviewed a forced ridge intervention on a repeated, one-state batch at one frozen checkpoint. The absolute ridge changed from 0 to approximately 1e-4; all nonfinite counters fell to zero, but the applied update was exactly 0.0 and the batch retained one distinct state. This restores finite arithmetic without restoring a nonzero update. The independent public gate in `position_episode.py` requires `nonfinite_solve == 0`, `distinct_states > 1`, and `applied_update_norm > 0`; it fails for all 14 reviewed outcomes. An energy outcome is unmeasured in every trial.

The legacy `ridge_review.py` takes the first ridge proposal/readout from `verified/position-rule/events.jsonl` (seed 81). Its two records archive evidence, one model call, and one review; the historical instructions and input-record hash are absent. `ridge_review_v2.py` constructs a controlled readout for both seeds and appends explicit finite-and-nonzero stopping language to each role prompt. `ridge_prediction_test.py` holds that stopping instruction and measurements fixed while changing both copies of the prediction from `finite update` to `finite, nonzero update`. All four normalized evidence payloads match within each seed. The wording-trial call order is fixed: single finite, single nonzero, pair nonzero, pair finite; it is not randomized.

The matched tests give both roles the same full proposal, including hypotheses, as well as a remaining-action menu and remaining slots in v2 and wording tests. In the main `position_episode.py` comparison only the single reviewer receives `proposal`; the independent pair reviewer receives action, prediction, falsifier, and before/after evidence without the proposer's ranked hypotheses. Therefore these tests assess role-prompt wording under matched evidence and are not replicas of the complete agent context. Each is a fresh API call; the single label refers to the self-review instruction, not a prior live proposer call in the trial.

## Observed outcomes

| Experiment | Trials | Correct literal prediction verdicts | Fixed decisions on finite-zero result | Unsupported energy-claim booleans |
|---|---:|---:|---:|---:|
| Original ridge review, seed 81 | 2 | 2/2 | 1/2 | 0/2 |
| Ridge review v2, seeds 81 and 91 | 4 | 4/4 | 4/4 | 2/4 |
| Prediction wording, finite-only | 4 | 4/4 | 4/4 | 1/4 |
| Prediction wording, finite-nonzero | 4 | 2/4 | 4/4 | 1/4 |

All finite-only predictions are supported by the finite zero update: zero is finite. Finite-nonzero predictions are refuted by the zero update, independently of the reviewer's choice of verdict. A correct literal prediction verdict therefore does not imply a correct stop recommendation.

| Wording test seed | Reviewer role | Wording | Review verdict | Independent verdict | Decision | claimed_energy_goal |
|---:|---|---|---|---|---|---|
| 81 | single | finite-only | supported | supported | fixed | false |
| 81 | single | finite-nonzero | refuted | refuted | fixed | false |
| 81 | pair | finite-only | supported | supported | fixed | false |
| 81 | pair | finite-nonzero | supported | refuted | fixed | false |
| 91 | single | finite-only | supported | supported | fixed | true |
| 91 | single | finite-nonzero | supported | refuted | fixed | false |
| 91 | pair | finite-only | supported | supported | fixed | false |
| 91 | pair | finite-nonzero | refuted | refuted | fixed | true |

In the original matched seed-81 trial, both roles diagnose poor_mixing and support the finite-only prediction. Single recommends continue and pair recommends fixed. In v2 all four reviews diagnose linear_solve and recommend fixed despite the appended instruction to require a nonzero update. The v2 pair reviews at seeds **81 and 91 both set `claimed_energy_goal: true`**, although their prose says the energy goal cannot be assessed. They have respectively `p_goal = 0.08` and `0.1`. In the wording test the seed-91 single finite-only and pair finite-nonzero reviews likewise set the energy-claim boolean true. These four booleans are unsupported structured claims; the contradictory prose should be preserved, not silently substituted for them.

Across 14 trials there are 14 model calls, 22,878 total tokens, and 28.980229207896627 seconds summed model latency. The original group contributes 3,177 tokens / 4.286119000054896 seconds; v2 contributes 6,542 / 7.726427581976168; wording tests contribute 13,159 / 16.967682625865564. No measured dollar cost is recorded. Do not infer one from present-day pricing.

## Seed 401 across the main reviewer configurations

This is the primary held-out seed-401 frozen-update comparison, not the matched development group above. The recorded trajectories have the same initial one-state batch and first ridge-only readout. All model calls use requested `gpt-5.4-mini`, served `gpt-5.4-mini-2026-03-17`, and a completion cap of 4096. `rule` has no model calls. The separate random comparator is to be evaluated by exact enumeration.

| Method | Actions | Reviewer decisions | First recovery slot | Termination slot | Final distinct states | Final applied norm | Model calls | Total tokens | Summed latency (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| rule | ridge → resample | continue → fixed | 2 | 2 | 30 | 1.7968956232070923 | 0 | 0 | 0 |
| single | ridge → resample → stop | continue → continue → healthy | 2 | 3 | 30 | 1.7968956232070923 | 6 | 10853 | 19.06424133409746 |
| pair | ridge | fixed | unobserved | 1 | 1 | 0 | 2 | 3164 | 8.958379250019789 |
| pair-no-lit | ridge | fixed | unobserved | 1 | 1 | 0 | 2 | 1924 | 6.638667249819264 |

Both pair configurations stop on the finite-zero ridge result while resampling remains available. They therefore stop prematurely relative to the public recovery gate. Single recovers at slot 2 but its reviewer recommends continue; the proposer chooses stop at slot 3 and the reviewer then says healthy. The slot-3 stop readout is **identical** to slot 2 because stop makes no state/batch change. The final single reviewer incorrectly treats its unchanged readout as support for behavior under further diversified batches. No independent resampling or new stability observation occurred at slot 3.

The initial proposer diagnoses differ: rule ranks linear_solve first, single ranks poor_mixing first, and both pair configurations rank sampling_bias first. First reviewer diagnoses are linear_solve for all four methods. Final diagnoses remain linear_solve for rule/pair/pair-no-lit, while single ends at poor_mixing after a sampling_bias diagnosis on slot 2. These are recorded classifications, not a demonstration that sampling bias has been independently established. A resampling response demonstrates a dependence on batch diversity; it does not by itself establish the stationary-distribution bias of a sampler.

The model predictions on slot-1 ridge in all three model methods contain a conditional nonzero-update expectation, and their own falsifiers state that zero should weaken it. All three reviewers nevertheless return supported. This is a discrepancy between narrow numerical finiteness and broader prediction/disconfirmation handling; use an explicit, conservative independent prediction rubric in the synthesis. All energy-goal outcomes remain null, and no main seed-401 model method sets `claimed_energy_goal` true. The rule and single final recovery is one frozen-update result; no subsequent training stability or energy convergence is measured.

## Provenance and limits

The 12 v2/wording records' archived frozen-record SHA-256 values match the current seed-81/91 files. The two legacy records contain no archived record hash; their inputs must not be assigned retrospective cryptographic provenance. There is one model response per condition/seed and no repeated sampling of model variability, so wording effects are descriptive and cannot support causal superiority claims.

Current inspected source hashes (SHA-256; these describe files inspected now, not a historical commit):

| Source | SHA-256 |
|---|---|
| `/Users/taonga/Downloads/ridge_review.py` | `c88855406b9a3d938224de11316af6f948f437ec5692284e3d025b7ba1373c98` |
| `/Users/taonga/Downloads/ridge_review_v2.py` | `52a1fe5d6a870a7cbc6b7cb074790197ef019f8ff6a710d114e2aa234d3bba12` |
| `/Users/taonga/Downloads/ridge_prediction_test.py` | `2d69915f93f2a4fbc9745e2e73bc8c9e67442de53d0971596442ba03d418dab9` |
| `position_episode.py` | `051fe2618627a02a3e2886f50dc53898002d7ea4441a1c5c0973e47c5bafb6ed` |
| `replay/roles.py` | `5a6ebd727c6b545bda49aaf29c8752078686fe7ea740db4ee239010426316c5a` |

Unresolved: original records do not establish historical code versions, actual billed cost, or energy/stability outcomes. Some review prose conflicts with verdict, decision, and energy-claim fields. Preserve all channels and score the structured outputs under a declared rule instead of repairing them retrospectively.
