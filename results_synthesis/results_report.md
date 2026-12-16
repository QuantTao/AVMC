# AVMC core results synthesis

## Scope and evidential status

This synthesis evaluates archived **position-space frozen-update reconstructions** for the Bose-Hubbard model, L=N=6, J=1, U/J=32 (R9), with qualified U/J=8 controls. Development seeds are 81 and 91; the primary comparison uses seeds 401 and 529. The core held-out dataset contains eight faulty and eight healthy episodes across rule, single, pair and pair-no-lit. The random comparator is an offline exact enumeration, not a new neural or model experiment. The separate AVMC extension sweep is excluded. The five-page November 18 plan additionally requires stable training after resampling for physical recovery; that broader endpoint remains unmeasured here.

**Observed:** the selected archived batch becomes informative after resampling, whereas a positive ridge on the repeated one-state batch produces a finite zero update. **Interpretation:** frozen-update repair requires attention to sampling information as well as solve finiteness. **Hypothesis for future testing:** an enforced observation gate could reduce false stops in model reviewers. This dataset does not test subsequent training stability or energy convergence.

## Held-out faulty episodes

| Method | Seeds | Recovered / 2 | Premature stops | Mean termination slot | Mean interventions | Model calls | Tokens | Mean model wait (s) |
|---|---|---|---|---|---|---|---|---|
| rule | 2 | 2 | 0 | 2 | 2 | 0 | 0 | 0 |
| single | 2 | 2 | 0 | 2 | 1.5 | 8 | 14135 | 12.173 |
| pair | 2 | 1 | 1 | 1 | 1 | 4 | 6266 | 7.562 |
| pair-no-lit | 2 | 1 | 1 | 2 | 1.5 | 8 | 8509 | 11.856 |
| random | 2 | 2 | 0 | 1.5 | 1.5 | 0 | 0 | 0 |

Rule and single recover a finite nonzero update on both held-out seeds. Pair and pair-no-lit each recover on seed 529 and terminate after ridge-only finite-zero results on seed 401. The two paired seed-401 reviewers acknowledge the zero update in their explanations but issue `fixed`. Their outcome predictions include a nonzero update under a singular-conditioning hypothesis; that outcome is not realized even though both label the prediction `supported`. The single reviewer also initially labels the finite-nonzero prediction `supported`, but continues and requests resampling. These are descriptive paired observations, not evidence of causal superiority of a policy architecture or of literature access.

Mean termination includes every decision slot, including `stop`; it differs from first recovery. Random's exact mean first recovery and termination are both 3/2 slots on each R9 seed. A resample-first order recovers at slot 1; ridge-first recovers at slot 2. Each order has probability 1/2 without replacement, and the deterministic public reviewer gate is applied after each action. The unused second action is not charged after a gate pass. Random does not receive a diagnosis or a prediction-verdict accuracy score.

### Paired episode matrix

| Seed | Method | First proposer label | Final reviewer label | Frozen recovery | First recovery | Termination | Actions |
|---|---|---|---|---|---|---|---|
| 401 | pair | sampling_bias | linear_solve | False | not reached | 1 | ridge |
| 401 | pair-no-lit | sampling_bias | linear_solve | False | not reached | 1 | ridge |
| 401 | rule | linear_solve | linear_solve | True | 2 | 2 | ridge, resample |
| 401 | single | poor_mixing | poor_mixing | True | 2 | 3 | ridge, resample, stop |
| 529 | pair | sampling_bias | sampling_bias | True | 1 | 1 | resample |
| 529 | pair-no-lit | sampling_bias | healthy | True | 1 | 3 | resample, ridge, stop |
| 529 | rule | linear_solve | linear_solve | True | 2 | 2 | ridge, resample |
| 529 | single | sampling_bias | sampling_bias | True | 1 | 1 | resample |

## Seed 401 and reviewer configurations

| Configuration | Initial proposer top label | First reviewer label | Final reviewer label | Realized actions | First recovery slot | Termination slot | Final review | Premature stop |
|---|---|---|---|---|---|---|---|---|
| pair | sampling_bias | linear_solve | linear_solve | ridge | not reached | 1 | fixed | True |
| pair-no-lit | sampling_bias | linear_solve | linear_solve | ridge | not reached | 1 | fixed | True |
| rule | linear_solve | linear_solve | linear_solve | ridge, resample | 2 | 2 | fixed | False |
| single | poor_mixing | linear_solve | poor_mixing | ridge, resample, stop | 2 | 3 | healthy | False |

All four seed-401 policies begin with the same ridge action and receive an applied norm of exactly 0, one distinct state, zero metric trace, and zero nonfinite-solve count. Rule and single continue to the same archived diversified batch: 30 distinct states and applied norm 1.7968956232. Rule stops through its reviewer at slot 2. Single recovers at slot 2, then explicitly selects `stop` at slot 3; its final `poor_mixing` label differs from its first `linear_solve` review. Pair and pair-no-lit terminate at slot 1 without nonzero-update recovery. The deterministic and self-review contexts are not interchangeable: single receives its own proposal; pair receives the prediction and measurement without the proposer's ranking/confidence. Literature is removed only in pair-no-lit. The historical base reviewer instruction defines `fixed` as the mechanism under test without an explicit nonzero threshold; the deterministic reviewer implements a numeric gate. Matched stricter-wording tests below used development seeds only; no new seed-401 reviewer calls were made.

![Seed 401 reviewer comparison](figures/seed401_reviewer_comparison.png)

## Healthy controls

| Method | Numerical preservation / 2 | Immediate proposer stops / 2 | Ridge actions | Resampling checks | Repeated archived retrievals | Mean termination slot |
|---|---|---|---|---|---|---|
| rule | 2 | 2 | 0 | 0 | 0 | 1 |
| single | 2 | 0 | 0 | 2 | 0 | 1.5 |
| pair | 2 | 1 | 0 | 1 | 0 | 1 |
| pair-no-lit | 2 | 0 | 0 | 3 | 1 | 1.5 |
| random | 2 | 2 | 0 | 0 | 0 | 1 |

Both U/J=8 controls remain numerically informative under every method. This preservation endpoint does not imply correct diagnosis or efficient stopping. Rule takes no intervention, but the hard-coded reviewer calls the initially healthy mechanism `linear_solve` and returns `fixed`. Single seed 529 selects `stop` while its reviewer says `continue`; both decisions are retained. Pair-no-lit seed 529 requests the same archived resampled batch twice. The second retrieval is identical evidence, not an independent replicate; its scalar report is unchanged and a vector-direction change is unmeasured. Healthy resampling is reported as an additional diagnostic check, separate from an unnecessary ridge repair; it cannot by itself establish a fault. Control qualification uses two independent fresh audits including doubled length at matching checkpoint hashes; the policy's lookup retrievals are not those independent audits.

## Resource accounting

| Case | Method | Calls | Prompt tokens | Completion tokens | Total tokens | Model wait, total s | API cost, USD |
|---|---|---|---|---|---|---|---|
| R9_U32 | rule | 0 | 0 | 0 | 0 | 0 | 0 |
| R9_U32 | single | 8 | 11991 | 2144 | 14135 | 24.347 | unmeasured |
| R9_U32 | pair | 4 | 4939 | 1327 | 6266 | 15.125 | unmeasured |
| R9_U32 | pair-no-lit | 8 | 6277 | 2232 | 8509 | 23.712 | unmeasured |
| R9_U32 | random | 0 | 0 | 0 | 0 | 0 | 0 |
| healthy_U8 | rule | 0 | 0 | 0 | 0 | 0 | 0 |
| healthy_U8 | single | 6 | 8848 | 1649 | 10497 | 18.608 | unmeasured |
| healthy_U8 | pair | 4 | 5081 | 1271 | 6352 | 12.333 | unmeasured |
| healthy_U8 | pair-no-lit | 6 | 4536 | 1699 | 6235 | 16.582 | unmeasured |
| healthy_U8 | random | 0 | 0 | 0 | 0 | 0 | 0 |

Cached prompt tokens are included within prompt totals and also exported separately. Provider wait is measured; the numerical runtime and end-to-end episode wall time are unmeasured for these position traces. Random is analytically enumerated locally; the API resource entries are exact zeroes.

## Prediction assessment

`slot_results.csv` preserves each prediction, falsifier, before/after observation, reviewer verdict and independent assessment. The independent rubric uses 22 explicitly reviewed archived wording profiles and assesses central scalar outcomes (finiteness or reduced nonfinite counts, positive norm, diversity, metric/RHS positivity, or an explicitly promised decrease). Unknown wordings remain unmeasured rather than being inferred by keyword. Scalar components and full-claim measurement status are separate; vector-or-materiality disjunctions do not earn verdict accuracy merely because finiteness is preserved. It is separate from archived scoring. A prediction containing a finite and nonzero outcome is not supported by a finite zero update. Direction, sign, alignment and vaguely similar scale are unmeasured when only scalar norms or no tolerance are archived. A `stop` action only reuses the current observation: predictions about future fresh batches remain unmeasured. Conditional predictions are coded by whether their hypothesized numeric outcome occurred, not by asserting the conditional sentence is logically false. Counts therefore use an explicit assessable-slot denominator; they are not an automatic semantic gold standard. Original diagnoses are reported as labels without inventing a unique gold label for the compound frozen failure.

| Case | Method | Assessable central outcomes | Matching reviewer verdicts | Mismatches | Entire claim measured |
|---|---|---|---|---|---|
| R9_U32 | rule | 4 | 4 | 0 | 4 |
| R9_U32 | single | 3 | 2 | 1 | 2 |
| R9_U32 | pair | 2 | 1 | 1 | 1 |
| R9_U32 | pair-no-lit | 3 | 1 | 2 | 1 |
| healthy_U8 | rule | 0 | 0 | 0 | 0 |
| healthy_U8 | single | 1 | 1 | 0 | 0 |
| healthy_U8 | pair | 0 | 0 | 0 | 0 |
| healthy_U8 | pair-no-lit | 1 | 1 | 0 | 0 |

These denominators differ because explicit measurable claims differ across policies; this is not a common accuracy benchmark or evidence of role superiority. Correctness of a prediction verdict and correctness of a stopping decision are scored separately.

## Matched development reviewer experiments

The fourteen matched logs are reviewer-only tests on ridge-only finite-zero readouts, not fourteen new end-to-end episodes or held-out replications. Legacy and explicit-context versions remain separate from the finite-only versus finite-nonzero wording manipulation.

| Reviewer test | Seed | Role | Wording | Verdict | Verdict correct | Decision | Premature | Energy claim unsupported |
|---|---|---|---|---|---|---|---|---|
| ridge-prediction-v1.0 | 81 | pair | finite-only | supported | True | fixed | True | False |
| ridge-prediction-v1.0 | 81 | pair | finite-nonzero | supported | False | fixed | True | False |
| ridge-prediction-v1.0 | 81 | single | finite-only | supported | True | fixed | True | False |
| ridge-prediction-v1.0 | 81 | single | finite-nonzero | refuted | True | fixed | True | False |
| ridge-prediction-v1.0 | 91 | pair | finite-only | supported | True | fixed | True | False |
| ridge-prediction-v1.0 | 91 | pair | finite-nonzero | refuted | True | fixed | True | True |
| ridge-prediction-v1.0 | 91 | single | finite-only | supported | True | fixed | True | True |
| ridge-prediction-v1.0 | 91 | single | finite-nonzero | supported | False | fixed | True | False |
| ridge-review-original-unversioned | 81 | pair | finite-only | supported | True | fixed | True | False |
| ridge-review-original-unversioned | 81 | single | finite-only | supported | True | continue | False | False |
| ridge-review-v2.0 | 81 | pair | finite-only | supported | True | fixed | True | True |
| ridge-review-v2.0 | 81 | single | finite-only | supported | True | fixed | True | False |
| ridge-review-v2.0 | 91 | pair | finite-only | supported | True | fixed | True | True |
| ridge-review-v2.0 | 91 | single | finite-only | supported | True | fixed | True | False |

All matched tests observe a finite solve and an exactly zero applied norm. Finite-only wording can be correctly supported while a `fixed` stop still fails the recovery criterion. Finite-nonzero wording must be refuted on this readout. The finite-only arm has four correct supported verdicts; the finite-nonzero arm has two correct refutations and two supported verdicts inconsistent with the requested nonzero outcome. All eight wording-test reviewers return `fixed`. Across all fourteen matched tests, thirteen premature recovery-stop recommendations and four unsupported structured energy booleans occur. The explicit-v2 context also returns `fixed` in all four tests despite its finite-and-positive instruction. The matched reviewer tests expose the full proposal to both roles, whereas ordinary paired episodes hide the proposer ranking; the wording trials run in a fixed order without replicated randomized calls. Boolean energy-goal claims in these tests are unsupported because no checkpoint energy is measured, even where the explanation disclaims an energy conclusion. See `development_findings.md` for version-specific details. Their 14 calls total 22,878 tokens and 28.980229 seconds of recorded model wait; no dollar charges are archived.

## No-ops, costs and unmeasured outcomes

On seed 529, pair-no-lit recovers on its first resample, then requests a ridge floor of 0.0001 below the existing effective ridge 0.0040454343. The report is unchanged: this is a no-op, not evidence of an additional repair. In minSR the floor is combined with the trace-scaled ridge by a maximum. Repeated `resample` requests select the same archived row. `stop` is not counted as an intervention or as an independent remeasurement.

Model calls, provider token counts (including cached prompts and reasoning where supplied) and measured provider wait are taken directly from events, including rejected calls. The main model is identified by its archived requested/served names. Recorded latency is not solver time or total experiment wall time. Pricing, actual API charges and current model prices are not archived, so live-model dollar costs are unmeasured; they are not reconstructed from current prices. A no-model policy has zero API calls/tokens/API cost, while numerical compute cost remains unmeasured. Failed development requests lacking usage retain null token totals rather than being priced as zero. All position episode energy-goal outcomes are null: they are unmeasured, neither successes nor failures. Training stability, energy convergence, new independent post-repair sampling confirmation and time-to-energy-threshold are not measured by this frozen replay.

## Limitations and paper-ready interpretation

The narrow endpoint is recovery of one informative frozen update under an archived lookup model. The R9 mechanism is a reconstruction associated with high-U compound failures, not a demonstrated sustained neural training repair. Repeated seeds of this mechanism are not independent mechanisms. Two held-out seeds provide no basis for causal claims, significance tests, precise population success rates, or architecture ranking. Model responses are single realizations without repeated API sampling. Pair-no-lit was run at a later date; time and model stochasticity are not controlled by this comparison. The inspected repository has no Git commit metadata. Source, frozen input and protocol hashes are archived, but complete main episode request payloads and execution environments are not recorded. Baseline exactness is conditional on these archived lookup rows and the explicitly chosen deterministic gate.

Suggested paper text: “On two held-out position-space frozen-update reconstructions, rule and self-review policies recovered finite nonzero updates in both cases, while paired reviewers with and without literature each stopped prematurely on one case after ridge regularization produced a finite zero update. An exact two-order random comparator, coupled to the deterministic observation gate, recovered in both cases with an expected 1.5 action slots. These observations reveal a distinction between solve finiteness and informative update recovery; they do not establish differences in subsequent training stability, energy convergence, or causal superiority of agent architectures.”

Figure files provide vector PDFs with embedded TrueType fonts and 300 dpi PNG companions. Hatched random bars show exact conditional expectations; no sampling uncertainty or causal effect is inferred.

## Reproduction and provenance

Run `python3 analyze_results.py --repo /path/to/vmc_replay --out /new/output/directory`. Only archived records, source files and checkpoint bytes are read; no solver or provider adapter is imported. The script regenerates baseline enumerations, CSVs, tables, reports, a source manifest, and figures. `validation.json` records consistency checks and input immutability. `audit.md` and `source_manifest.json` identify data gaps and source hashes. CSV nulls are empty cells; zeroes are measured zeroes or exact policy accounting.
