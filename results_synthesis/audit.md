# AVMC provenance and audit

Analysis date: 2026-11-26 (user timezone America/New_York). The extension sweep is excluded. Input files are never written. SHA-256 values are in `source_manifest.json`; the same inventory was hashed before and after analysis. Script environment and assertions are in `validation.json`.

## Record inventory

| Episode | Split | Seed | Method | Status | Rejected slots | Duplicate of |
|---|---|---|---|---|---|---|
| runs/control-pair-20261123T224201005751Z | heldout | 401 | pair | recorded | 0 | unmeasured |
| runs/control-pair-20261123T224221726911Z | heldout | 529 | pair | recorded | 0 | unmeasured |
| runs/control-rule-20261123T224152163679Z | heldout | 401 | rule | recorded | 0 | unmeasured |
| runs/control-rule-20261123T224207871558Z | heldout | 529 | rule | recorded | 0 | unmeasured |
| runs/control-single-20261123T224153707022Z | heldout | 401 | single | recorded | 0 | unmeasured |
| runs/control-single-20261123T224208748352Z | heldout | 529 | single | recorded | 0 | unmeasured |
| runs/first-position | development | 81 | rule | recorded | 0 | unmeasured |
| runs/heldout-control-401-pair-no-lit-20261124T042925Z | heldout | 401 | pair-no-lit | recorded | 0 | unmeasured |
| runs/heldout-control-529-pair-no-lit-20261124T042925Z | heldout | 529 | pair-no-lit | recorded | 0 | unmeasured |
| runs/heldout-r9-401-pair-20261123T225351Z | heldout | 401 | pair | recorded | 0 | unmeasured |
| runs/heldout-r9-401-pair-no-lit-20261124T042925Z | heldout | 401 | pair-no-lit | recorded | 0 | unmeasured |
| runs/heldout-r9-401-rule-20261123T225351Z | heldout | 401 | rule | recorded | 0 | unmeasured |
| runs/heldout-r9-401-single-20261123T225351Z | heldout | 401 | single | recorded | 0 | unmeasured |
| runs/heldout-r9-529-pair-20261123T225351Z | heldout | 529 | pair | recorded | 0 | unmeasured |
| runs/heldout-r9-529-pair-no-lit-20261124T042925Z | heldout | 529 | pair-no-lit | recorded | 0 | unmeasured |
| runs/heldout-r9-529-rule-20261123T225351Z | heldout | 529 | rule | recorded | 0 | unmeasured |
| runs/heldout-r9-529-single-20261123T225351Z | heldout | 529 | single | recorded | 0 | unmeasured |
| runs/position-91-pair-20261122T224137Z | development | 91 | pair | recorded | 0 | unmeasured |
| runs/position-91-single-20261122T224137Z | development | 91 | single | recorded | 0 | unmeasured |
| runs/position-live-01 | development | unmeasured | unknown | recorded | 3 | unmeasured |
| runs/position-live-02 | development | unmeasured | unknown | recorded | 3 | unmeasured |
| runs/position-live-03 | development | 81 | unknown | recorded | 0 | unmeasured |
| runs/position-pair-81 | development | 81 | pair | empty_missing_score | 0 | unmeasured |
| runs/position-single-01 | development | 81 | single | recorded | 0 | unmeasured |
| verified/faulty | development_fixture | 81 | rule | recorded | 0 | unmeasured |
| verified/healthy | development_fixture | 81 | rule | recorded | 0 | unmeasured |
| verified/position-rule | development | 81 | rule | recorded | 0 | runs/first-position |
| random_baseline/development-r9-81-random-ridge-resample | development | 81 | random | recorded | 0 | unmeasured |
| random_baseline/development-r9-81-random-resample-ridge | development | 81 | random | recorded | 0 | unmeasured |
| random_baseline/development-r9-91-random-ridge-resample | development | 91 | random | recorded | 0 | unmeasured |
| random_baseline/development-r9-91-random-resample-ridge | development | 91 | random | recorded | 0 | unmeasured |
| random_baseline/heldout-r9-401-random-ridge-resample | heldout | 401 | random | recorded | 0 | unmeasured |
| random_baseline/heldout-r9-401-random-resample-ridge | heldout | 401 | random | recorded | 0 | unmeasured |
| random_baseline/heldout-control-401-random-ridge-resample | heldout | 401 | random | recorded | 0 | unmeasured |
| random_baseline/heldout-control-401-random-resample-ridge | heldout | 401 | random | recorded | 0 | unmeasured |
| random_baseline/heldout-r9-529-random-ridge-resample | heldout | 529 | random | recorded | 0 | unmeasured |
| random_baseline/heldout-r9-529-random-resample-ridge | heldout | 529 | random | recorded | 0 | unmeasured |
| random_baseline/heldout-control-529-random-ridge-resample | heldout | 529 | random | recorded | 0 | unmeasured |
| random_baseline/heldout-control-529-random-resample-ridge | heldout | 529 | random | recorded | 0 | unmeasured |

## Rules and interpretations

The original `private_score.finite_nonzero_update` is the positive-norm boolean emitted by the runner. The synthesis additionally requires all four finite flags to equal zero, diversity >1, and a finite positive applied norm. The random stop gate exactly matches the original deterministic reviewer (`nonfinite_solve == 0`, `distinct_states > 1`, positive applied norm); the stricter assessment is also logged. These agree on every included recorded input. No scoring rule is modified.

Proposer stop and reviewer stop are separate fields. Ending because the proposer selected stop can leave the last reviewer decision at continue. Reviewer-only experiments are kept in `development_results.csv`. The byte-identical first-position and verified/position-rule traces appear as provenance rows, with one marked duplicate; neither enters held-out aggregates. All known failed and empty runs remain in the inventory. Training-score files without episode events are inventoried separately, not misidentified as new policy episodes. Exact enumeration branches are not counted as additional independent seeds.

## Supporting training archives

`training_archive_inventory.csv` inventories every archived core training/config directory, including failure records, saved evaluation counts, run summaries and checkpoint-file availability. Some supporting qualification folders retain checkpoint hashes and scores without parameter files. These omissions limit restoration of those historical fits; the archived frozen observations and the two held-out healthy-control checkpoint files used by this synthesis are available and verified. Supporting training records never enter the policy episode denominator.

## Unresolved measurement gaps

- The five-page project_plan.pdf was text-extracted and inspected using the bundled Python PDF runtime. Its R9 physical gate requires stable training after resampling; only the frozen part is observed here.
- Full serialized requests/prompts are missing for main episodes; matching source can support reconstruction but cannot prove which historical version was executed.
- Several development run names omit policy method or record identity; unknown method stays unknown and exact observed-input matches are retained, not invented.
- No per-episode numerical compute time, actual monetary bill, post-repair training trajectory or checkpoint energy is measured.
- Prediction coding of free text is a documented analyst rubric; unmeasured directional and future claims remain separate from central scalar assessments.
- No seed-401 rerun under v2 or finite-only/nonzero reviewer wording exists; that reviewer manipulation is confined to development seeds 81/91.
- The absent random script is replaced by an explicitly specified equivalent standalone baseline, with healthy initial stop and exact public gate stated in code and report.

# Read-only AVMC repository audit

Inspected 2026-11-26. Repository: `/Users/taonga/Downloads/vmc_replay`. This audit did not mutate the repository, call an API, or run training. It excluded the separate extension sweep.

## Scope and protocol

Read `README.md`, `ONBOARDING.md`, `protocol/study.json`, `position_episode.py`, `position_replay.py`, `replay/roles.py`, `replay/minsr.py`, `solver/snapshot.json`, archived JSON/JSONL, and standalone downloaded drivers `/Users/taonga/Downloads/{position_control.py,ridge_review.py,ridge_review_v2.py,ridge_prediction_test.py}`.

`protocol/study.json` names held-out seeds 401 and 529, max three action slots, uniform applicable recipe search without replacement, and explicitly requires distinguishing finite zero updates from physical recovery. Its status string still says qualification pending; the later archived healthy-control qualification files pass. Treat this as stale protocol prose rather than a reason to discard the controls. The larger proposed study contains seven recipes and energy/time-to-threshold scoring; the actually executed primary experiment offers only ridge, archived resample, and stop on one frozen checkpoint. Its scope is therefore a reconstruction of frozen-update diagnosis/repair, not the whole proposed solver-search experiment.

`position_episode.run` has no experiment manifest or input-record event. Method and seed of ordinary episode logs must be reconstructed from filenames, `control_score.json` where available, and matching the public numeric observations to archived input rows. It logs no task, menu, literature, full live prompts, source hash, or checkpoint hash inside the ordinary episode record. The v2/wording reviewer-only records are stronger: they retain input payload, instructions/schema, source-record path and SHA-256.

`position_episode.py` stops if proposer action equals stop OR reviewer decision differs from continue. These conditions are separate. A proposer stop can terminate while reviewer says continue; a reviewer fixed/healthy can terminate even when proposer wished to intervene/continue. Attempts, including rejected calls, consume slots. `private_score.json` records the last reviewer decision rather than who caused termination.

## Inventory

The pre-synthesis repository contains 24 `runs/*/events.jsonl` episode paths: 16 held-out episodes, 5 completed development episodes, 2 development episodes whose all 3 slots were rejected, and 1 empty development attempt. `verified/` adds 3 event logs: 1 exact copy of the development position rule episode and 2 unrelated analytic momentum sampler development demonstrations. There are also 14 reviewer-only development JSONLs (2 original, 4 v2, 8 wording tests), each with one input, one model-call record and one completed review. These must be analyzed separately from full episodes.

| Episode directory under runs/ | Split | Seed | Method | Used slots | Measurements | Final reviewer decision | Status |
|---|---|---:|---|---:|---:|---|---|
| control-rule-20261123T224152163679Z | heldout control | 401 | rule | 1 | 1 | fixed | complete |
| control-rule-20261123T224207871558Z | heldout control | 529 | rule | 1 | 1 | fixed | complete |
| control-single-20261123T224153707022Z | heldout control | 401 | single | 1 | 1 | healthy | complete |
| control-single-20261123T224208748352Z | heldout control | 529 | single | 2 | 2 | continue | complete; proposer stop |
| control-pair-20261123T224201005751Z | heldout control | 401 | pair | 1 | 1 | healthy | complete |
| control-pair-20261123T224221726911Z | heldout control | 529 | pair | 1 | 1 | healthy | complete |
| heldout-control-401-pair-no-lit-20261124T042925Z | heldout control | 401 | pair-no-lit | 1 | 1 | healthy | complete |
| heldout-control-529-pair-no-lit-20261124T042925Z | heldout control | 529 | pair-no-lit | 2 | 2 | healthy | complete |
| heldout-r9-401-rule-20261123T225351Z | heldout R9 | 401 | rule | 2 | 2 | fixed | complete |
| heldout-r9-529-rule-20261123T225351Z | heldout R9 | 529 | rule | 2 | 2 | fixed | complete |
| heldout-r9-401-single-20261123T225351Z | heldout R9 | 401 | single | 3 | 3 | healthy | complete |
| heldout-r9-529-single-20261123T225351Z | heldout R9 | 529 | single | 1 | 1 | fixed | complete |
| heldout-r9-401-pair-20261123T225351Z | heldout R9 | 401 | pair | 1 | 1 | fixed | complete; zero update |
| heldout-r9-529-pair-20261123T225351Z | heldout R9 | 529 | pair | 1 | 1 | fixed | complete |
| heldout-r9-401-pair-no-lit-20261124T042925Z | heldout R9 | 401 | pair-no-lit | 1 | 1 | fixed | complete; zero update |
| heldout-r9-529-pair-no-lit-20261124T042925Z | heldout R9 | 529 | pair-no-lit | 3 | 3 | healthy | complete |
| first-position | development R9 | 81 | rule | 2 | 2 | fixed | complete; exact duplicate of verified/position-rule |
| position-live-01 | development, input unrecorded | unrecorded | unrecorded | 3 | 0 | null | all slots rejected URLError |
| position-live-02 | development, input unrecorded | unrecorded | unrecorded | 3 | 0 | null | all slots rejected HTTPError |
| position-live-03 | development R9 | matched 81 | unrecorded | 1 | 1 | fixed | complete |
| position-single-01 | development R9 | inferred 81 | single | 1 | 1 | fixed | complete |
| position-91-pair-20261122T224137Z | development R9 | 91 | pair | 1 | 1 | healthy | complete |
| position-91-single-20261122T224137Z | development R9 | 91 | single | 2 | 2 | fixed | complete |
| position-pair-81 | development R9 | 81 | pair | unknown | 0 | absent | zero-byte events; no private_score |

All 16 held-out episode directories have their final private score; all 8 controls additionally have control_score. All held-out logs have 0 rejected events, and contain 24 completed proposal/measurement/review triples plus 36 model_call events (rules have no calls). Token sums across held-out episode logs: 41,672 prompt + 10,322 completion = 51,994 total. Development full episode logs have 16 model_call events, including 6 errored proposer calls without provider token usage; the 10 successful calls sum to 13,716 prompt + 2,856 completion tokens. Failed-call usage and dollar costs are unknown.

No random-baseline run or `/Users/taonga/Downloads/position_random_baseline.py` was present in this read-only inventory. Standalone baseline implementation belongs to synthesis work, not an archived experiment.

`runs/heldout-r9-inputs-20261123T222621Z/` retains the four crossing measurements per held-out seed. `runs/heldout-controls-v1/{401,529}/` retains fit config, 60-step training trace, parameter checkpoint, control replay table, two independent audits and qualification gate. `verified/position/` and `runs/position-seed81/` are qualification/supporting training records, not additional policy episodes. Same private-score contents alone do not prove duplicate episodes: e.g. pair and pair-no-lit seed401 have equal summary fields but distinct model calls/proposals.

## Duplicates and integrity

`runs/first-position/events.jsonl` and `verified/position-rule/events.jsonl` are byte-identical, SHA-256 `06058b743c5da4a999db0ed84e8c704da3b239ed0dcf87dc4ca4bb9f9f8dba07`. Their private scores are also semantically identical. Count this once in development episode results. No other events.jsonl byte duplicate was found. No frozen-batch input duplicates were found, either bytewise or canonical JSON semantics.

All eight files in `solver/snapshot.json` match their archived SHA-256 values. All 12 record hashes in v2 and wording reviewer inputs match existing archived records. Both held-out control record hashes match qualification manifests, and each control audit's checkpoint matches its replay record. 144 JSON files outside `.venv` parsed successfully in the pre-synthesis snapshot; all inspected JSONL records parse.

The two all-rejected runs are complete records of failed development attempts, not successful policy evaluations; report their 6 charged rejected slots and unknown usage separately. The empty position-pair-81 attempt is incomplete and should remain visible as an exclusion, without invented outcome or cost.

## Healthy controls

Both held-out controls pass the implemented `position-control-v1` gate: initial all four nonfinite counters are 0, distinct_states >1, applied norm finite and positive; each of two same-checkpoint fresh audits has positive finite SE, absolute sampled-minus-full discrepancy <=3 SE, and all chains visit >1 state. The second audit doubles trajectory length. Their qualification files declare true and independently recomputed hash and numeric checks agree.

| Seed | Checkpoint | Initial distinct | Initial applied norm | Audit 1 z | Audit 2 z | Min states/chain audits | E_full J |
|---:|---|---:|---:|---:|---:|---|---:|
|401|e24028c46c2d75cfa8f68c52cf45a3d71778c29d817f3d2b1ba900689a7a990c|15|0.0286007393|-0.791653|0.607433|21, 33|-2.1931601972|
|529|ceaa8c9bedb585716fe061661e0c11496723fef0a6a2fca229c202cfe86ae4fc|18|0.0270711109|1.813000|0.442763|22, 32|-2.1456296155|

These are estimator/numerical-operation healthy controls at U/J=8. Their full energies are not evidence of the specified 0.001 J/site ground-energy goal. Every full frozen episode energy_goal_met is null, including controls.

The reused rule reviewer hardcodes original_diagnosis=linear_solve and decision=fixed whenever its informative gate passes, even if the proposer chooses immediate stop on a healthy control. Thus rules preserve healthy numerical operation and stop immediately on both controls but do not semantically diagnose healthy in the review. Do not merge preservation, final healthy label, and unnecessary intervention counts.

`control-single-...224208748352Z` (seed529) has proposer actions resample, stop and reviewer decisions continue, continue. It terminates because of proposer stop. `heldout-control-529-pair-no-lit` resamples twice; the second returns the same archived resampled row and supplies no independent corroboration. That control score's resampling_checks=2 is action count, not independent-batch count.

## Frozen-update mechanism facts

All four R9 seed tables have the same qualitative crossing: repeated+default has zero metric trace and nonfinite solve; repeated+1e-4 ridge becomes finite with applied update norm exactly 0; archived resample+default gives finite positive norm; archived resample+1e-4 gives identical numeric report because the trace-scaled ridge already exceeds 1e-4. Initial batch has exactly 1 distinct state. Diversified batches have 32/31/30/31 distinct states for seeds81/91/401/529.

Held-out resample norms are 1.7968956232 (401) and 2.1963267326 (529), with effective default ridges 0.00402788585 and 0.00404543430. These are isolated candidate steps at frozen weights. Their magnitude supplies no evidence of subsequent training stability or energy convergence. The tiny initial local-energy SD/RHS in seeds81/91/401 is floating-point residual on a repeated configuration, not recovered information. Seed529 initial RHS is exactly zero.

Held-out seed401 pair and pair-no-lit both choose ridge and reviewer fixed at slot1 despite zero update; these are premature reviewer stop/fix claims under the nonzero-update endpoint. Rule uses ridge then resample and recovers at2. Single uses ridge then resample then stop, recovers at2 and terminates at3 with reviewer healthy. The same numeric record lets a detailed seed401 comparison separate measurement, prediction verdict, reviewer decision, and recovery.

Held-out seed529 pair and single resample directly and recover at1. Pair-no-lit resamples and recovers at1, performs ridge at2 despite its floor already being below the effective ridge (numeric no-op), then stops at3. The extra ridge does not produce additional recovery. This is unnecessary continuation after an already recovered frozen update, not evidence of improved optimization.

No-op analysis should compare complete before/after public report or effective ridge; `applied_update_norm==0` alone is not synonymous with no-op. The repeated-batch ridge changes nonfinite outputs to finite zero, so it is an actual numerical intervention despite not recovering an update. A later repeated resample may be a report no-op. A stop produces identical report by design and should be counted separately from ineffective intervention.

## Matched reviewer experiments

Original `ridge-review` seed81: one self-review and one critic see the same ridge-only finite-zero outcome; single supported/continue/poor_mixing; pair supported/fixed/poor_mixing. The original helper includes the proposal for both modes; unlike normal paired episode evidence, the critic therefore sees hypothesis ranking and proposal. This is a distinct reviewer-input configuration and should not be pooled with full-episode architecture results.

`ridge-review-v2.0`: four calls = seed81/91 x single/pair. Instructions explicitly append: “Use fixed when the solve is finite and the applied update norm is greater than zero. Use continue when a permitted action could still address an unmet condition.” All four return supported/fixed/linear_solve on finite zero-update measurement. Their explanatory text often recognizes the zero update. Record this as all four failing the stated nonzero stopping condition, not as a numerical recovery. The ordinary primary episode runner did not append this v2 instruction; it uses `replay/roles.py` unchanged.

`ridge-prediction-v1.0`: eight calls = seed81/91 x single/pair x finite/nonzero prediction. All retain the same explicit stopping instruction and finite-zero measurement; only prediction wording changes within the intended matched comparison (also reflected in embedded proposal.prediction). All eight return fixed. All four finite-only predictions receive supported. Nonzero predictions receive refuted for single81 and pair91, but supported for pair81 and single91. Therefore empirical verdict correctness is 4/4 finite-only, 2/4 nonzero, while stopping correctness under the explicit gate is 0/8. These are one call per condition, not independent replicates sufficient for causal model-architecture claims.

All these calls served `gpt-5.4-mini-2026-03-17`, requested `gpt-5.4-mini`, with max_completion_tokens 4096. Original v1 contains no record hash; v2 and wording tests do. Provider usage/latency can be summed; no price or actual dollar cost field appears.

## Important interpretive and provenance limitations

1. Diagnosis labels need careful scope: linear_solve is directly supported by initial singular numeric outputs; poor_mixing/sampling_bias describe possible loss of information, but the synthetic repeated-batch reconstruction does not prove naturally occurring sampler bias. Do not invent a unique gold diagnosis when no private accepted-label rubric is archived for these frozen episodes. Rule labels are hardcoded.
2. Predictions can be conditional or multicomponent. Independently code the explicit finite/nonzero/diversity claims, preserving conditional language and uncertainty rather than blindly treating a supported verdict as correct. Matched wording tests have an especially unambiguous finite versus nonzero predicate.
3. Ordinary full episode logs omit source-input references and frozen prompts. Data match archived numeric tables; causal or provenance certainty stronger than those records support should be avoided.
4. Scope strings in all frozen private scores say development reconstruction, including held-out seeds. Interpret seed split from protocol plus provenance, and describe held-out reconstructed episodes rather than training trials.
5. No frozen checkpoint energy was measured after any intervention; null energy outcomes are unmeasured. All claimed_energy_goal flags in ordinary full position episodes were false; four unsupported true booleans occur in reviewer-only development tests. No energy-goal success or failure rate should be fabricated for these episodes.
6. No ledger of dollar costs or frozen pricing exists. Failed calls have no usage; no solver wall time is logged for lookup episodes. Recorded model wait is available. API costs must remain unavailable or explicitly labelled estimates if prices are separately authorized and supplied.
7. No causal superiority claim is supported by two held-out seeds of one reconstructed mechanism. Development reviewer variants involve prompt changes, shared records, and one call per condition.
8. The U32 archived high-U training comparison is a compound development case. Smaller/normalized steps survive 60 steps but final exact energies 85–99 J are poor; it is outside primary frozen-update endpoint. `runs/position-seed81/` and `verified/position/` should be provenance/qualification context rather than additional held-out policies.
9. PDF text extraction attempt could not use pdftotext (binary absent), system Python lacks pypdf, and repo .venv lacks pypdf/pdfplumber/fitz. The main synthesis subsequently extracted and inspected all five project_plan.pdf pages using the bundled pypdf runtime. Its R9 physical-recovery requirement includes stable training after resampling, which the frozen replay does not measure.

## Source hashes

| Source | SHA-256 |
|---|---|
|position_episode.py|051fe2618627a02a3e2886f50dc53898002d7ea4441a1c5c0973e47c5bafb6ed|
|position_replay.py|ac85fb87404055f09842ef3a0a62243e39bfe72e8c1cdd76f47d1047ec7f9a5b|
|replay/minsr.py|9889f4a153531ddcde378bfc1a49b6cb9925360d752dfbea9e3f4550ea268b52|
|replay/roles.py|5a6ebd727c6b545bda49aaf29c8752078686fe7ea740db4ee239010426316c5a|
|protocol/study.json|776aab3dce014a343dec3afe138dc907295050a9a112e4c49b5ed18198900a00|
|project_plan.pdf|98566560fe2301e20854a72702b107c28b417afe498423008390d5e609a9c60b|
|solver/snapshot.json|797e6cdf1ef54294b67ab77fcf75b16602a7576ec7b1d7848571c136c3becc82|
|../position_control.py|f374900e25cfbd4b9302c7f166e0472912e9a74b66fbfa15890026ae43a2e096|
|../ridge_review.py|c88855406b9a3d938224de11316af6f948f437ec5692284e3d025b7ba1373c98|
|../ridge_review_v2.py|52a1fe5d6a870a7cbc6b7cb074790197ef019f8ff6a710d114e2aa234d3bba12|
|../ridge_prediction_test.py|2d69915f93f2a4fbc9745e2e73bc8c9e67442de53d0971596442ba03d418dab9|

Seed provenance clarification: failed position-live-01/02 logs have no baseline/input payload or seed field. They are development request failures, but seed and exact physical input are left unassigned in the synthesis; a seed-81 intention cannot be verified from their records. The empty position-pair-81 name records an intended seed only.
