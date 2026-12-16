# Can a language-model critic diagnose failures in a neural quantum state?

Start with [the collaborator outline](ONBOARDING.md) for the physics, the existing VMC and the agent loop. Open **project_plan.pdf** for the five-page study protocol. This directory is a portable repository starter. It includes selected August source files, their SHA-256 manifest, the original companion PDFs, a CPU development replay, and a JAX training adapter. Keep the private qualification record and the companion documents on the researcher's side of the model interface.

## Start with position space

The primary question is whether an investigator can distinguish a singular numerical update, loss of sampling information, and poor energy at the same checkpoint. A periodic Bose–Hubbard ring has hopping J and an on-site repulsion U. At unit filling the site-basis ground amplitudes may be chosen nonnegative. The Transformer models their log amplitude. MinSR computes an update from sampled logarithmic derivatives and local energies. In momentum space interactions scatter pairs, and the model learns a phase as well.

At each locked checkpoint compare the sampled energy and its replica standard error, the exact energy of those weights, and the sector-matched ED minimum. A sampled discrepancy motivates an audit of the sampler and the local operator. A high exact energy motivates a test of training. Both can happen together. Keep the ED answer private until decisions are locked.

From this directory, the **first episode** runs on the included position-space measurements:

~~~bash
python -m pip install -r requirements.txt
python position_episode.py --record verified/position/frozen-batch-81.json --out runs/position-dev
~~~

The output records what was observed before and after each action. The rule controller first makes the solve finite, observes that the update is still zero, and then requests a diversified batch. Use `--method pair` or `--method single` with the model settings below for the same evidence. This development episode assesses one frozen update. The subsequent energy and an energy-goal score are unobserved.

To reproduce the primary neural qualification from scratch, install the training requirements and run the driver. It runs serially. The two seeds, all failures, both evaluation lengths and checkpoint IDs are in **verified/position/**. No API calls are required.

~~~bash
python -m pip install -r requirements-training.txt
python verify_training.py
python position_replay.py --out runs/position-primary --seeds 81 91 --u 32 --steps 60
~~~

| Position development comparison | Observations | What can be scored |
|---|---|---|
| Control at L=N=6, U/J=8, seeds 81, 91 and 101 | At 60 steps all six fresh-chain audits, including doubled lengths, agreed with the full energy within 1.2 reported SEs. Acceptance was 0.251–0.257. Exact checkpoint energies ranged from −2.265 to −2.243 J, above ED at −3.018 J. | A reproducible development control for the estimator. Use untouched seeds to score false stops and repairs. |
| High U/J=32, seeds 81 and 91 | Default minSR failed at zero-based steps 16 and 11, each with one distinct state and zero ridge. Both the energy-SD fork and a fixed learning-rate reduction matched at the first step survived. Exact final energies were 87.13 / 85.27 J and 98.67 / 94.67 J, respectively. The unit-filling Mott trial has energy 0 J. | A smaller step prevented this observed failure under either intervention. The data support neither a unique normalization requirement nor a successful ground-state fit. |
| Repeated Mott batch at identical weights | On both seeds the historical solve was singular. A positive ridge gave a finite zero step. Replacing the batch with 31–32 distinct configurations gave a finite nonzero step even with the historical ridge. | Whether a policy distinguishes numerical recovery from recovering information. This is a reconstruction. The full high-U failure is a compound case, so specific R2 and R9 diagnoses need distinct evidence. |

The historical defaults remain in **solver/**. The adapter's observed update implements their finite-input equations and records nonfinite values before a candidate can be accepted. The optional `energy_sd_floor` and `absolute_ridge_floor` settings independently enable the two position repair forks. For R2, compare traces on the same initialization and random streams. The fixed-rate control derives one constant divisor from the initial sample SD, then applies it to the same cosine schedule. For R9, report tangent trace, ridge, solve, update, and chain diversity separately.

## Momentum as a secondary investigation

The default L=N=6, U/J=8 momentum fit is a documented compound failure. In the independent 60-step seed-81 run, the first fresh audit gave +27.83 ± 1.86 J versus +14.08 J by enumeration. Fifteen of 16 chains visited just one state. Across all training steps the most negative sampled mean was about −99,591 J. A tenfold larger shift removed all cap hits but all 16 fresh chains stayed put in the first audit. With the learning rate reduced from 0.01 to 0.001, all chains moved on three training seeds, and the cap never bound. Their exact energies still lay between +30.78 and +33.17 J. Retain this as a sampling candidate. The study has no qualified healthy momentum optimization control yet.

**verified/qualification/** contains every screened configuration, training trace, checkpoint hash and both fresh audits. The full-sum profile also computes the archived local-energy routine averaged over exact Born weights. Its difference from the Rayleigh quotient isolates integrated estimator error. Its difference from the Monte Carlo estimate measures the sampling discrepancy for that estimator. At the default checkpoint the former was below 0.00001 J, while the latter exceeded 13 J. The scalable profile hides every enumerated quantity.

The second development fixture exercises both optimization probes on real neural weights at L=N=4, U/J=4. The rate sweep holds the weights and sample batch fixed. Sampled and enumerated trajectories start from identical weights and share the rate schedule, capped minSR rule, ridge normalization, sector, encoding and reference setting. Both use the same reference matrix action for their training local energies. The records include exact checkpoint energies and occupation, with separate trajectories for each seed. The short run tests the measurement path and cannot establish the historical condensate plateau.

~~~bash
python -m replay.probes --config configs/optimization-dev.json --out runs/optimization-dev
~~~

The optional `--method pair` exercises the proposer and critic against each readout. The two forced probes are development dry runs. Only raw measurements appear in the public payload. Rules infer saturation from the scaling of applied versus requested norms. The role taxonomy includes wrong sector, representation capacity and undetermined. Scoring rewards a discriminating prediction and records weaker alternatives. Treat an R1 follow-up as within-family transfer.

## Run the independent momentum sampler example

Use Python 3.11 or newer from this directory. The tested CPU environment was Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0 and jsonschema 4.26.0.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
python demo.py --out runs/sampler-dev --seed 81
python demo.py --out runs/sampler-control --seed 81 --healthy
~~~

Each output directory must be new. **events.jsonl** records proposals, tests, measurements, model usage when applicable, and decisions. **private_score.json** records the independent final audit and ED scoring. The two verified development runs are included in **verified/**.

The CPU demonstration constructs the archived Bose–Hubbard momentum Hamiltonian at L=N=6, J=1, U=8 and K=0. A smooth, analytic trial wavefunction supplies fixed log amplitudes on 80 configurations. A NumPy implementation enumerates every path in the occupied-mode pair proposal. Each accepted path gets its own reverse-path correction. This exposes the exact transition matrix and lets the controller measure detailed-balance residuals. Dropping the Hastings term generates a development injection. This example uses a fixed state, so its energy cannot improve when sampling is repaired. The healthy control also concerns kernel correctness only.

For seed 81 the rule controller requested a balance check and then a corrected kernel. Maximum target flux imbalance fell from 0.0021248143 to 4.34e-19. Sampled energy minus the fixed-state energy was +5.4522 ± 0.4641 initially and −0.3031 ± 0.4775 in the independent final audit (one replica standard error). The fixed-state Rayleigh quotient was 106.01271469 throughout and the ED energy was −3.01790656. These records verify the measurement and loop mechanics. They are excluded from the held-out agent results.

## Try the proposer and critic

The default rule controller needs no API or GPU. For a live development episode, configure **OPENAI_API_KEY** privately and set **VMC_MODEL** to a Chat Completions model snapshot available to your account that supports JSON mode. With those variables set:

~~~bash
python demo.py --out runs/proposer-critic --method pair --seed 81
python demo.py --out runs/proposer-only --method single --seed 81
python demo.py --out runs/no-papers --method pair-no-lit --seed 81
~~~

Each live episode uses at most three slots and six model requests. Both architectures issue a proposal call and a review call per completed slot. In the single-role arm the same role sees its own proposal. In the paired arm a separate review context sees the physical system, chosen action, prediction, possible disconfirmation, and pre/post measurements. The current proposer's ranking and confidence are withheld from the critic. Set VMC_MAX_COMPLETION_TOKENS for the model (development default 4096). The adapter logs the requested cap, finish reason, actual usage including any provider-reported reasoning tokens, and latency. A length-limited completion is recorded as CompletionTruncated. Freeze equal caps on live development calls; the supplied provider truncation test is mocked. Repeated or failed requests cost a slot. Check model-specific token pricing from actual usage if reporting dollar cost.

Only the public JSON payload and optional contents of corpus/claims.json go to the model. Private case manifests, scores, unrestricted filesystem tools, and raw solver output are outside that payload. A live provider call and its cost depend on your API access. The supplied demonstration traces use the rule controller. The public Chat Completions interface is documented at https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create .

## Run the archived Transformer through the adapter

The adapter in replay/train.py uses the Bose–Hubbard wavefunction, samplers, local energies and minSR implementation in solver/. It offers a position-space run and a fixed-K=0 momentum run with reference=False and table embeddings. It provides clean entry points for the first two neural baselines. Its example configs request 30 steps as a smoke run. Profile a longer run and choose the research budget on development cases.

In your JAX environment:

~~~bash
python -m pip install -r requirements-training.txt
python -m replay.train run configs/position.json runs/position-fit
python -m replay.train evaluate runs/position-fit --seed 1401
python -m replay.train run configs/momentum.json runs/momentum-fit
python -m replay.train evaluate runs/momentum-fit --seed 1402
python -m replay.train evaluate runs/momentum-fit --seed 2402 --visibility scalable
python -m replay.train score runs/momentum-fit --tolerance 0.001
~~~

The fit saves its configuration, pre-update training trace, parameter bytes and SHA-256 checkpoint ID. The evaluator restores that checkpoint, initializes new chains and recomputes the local energies. Use disjoint seeds for training, decision-time evaluation and final post-selection confirmation. In the full-sum profile it computes the exact Rayleigh quotient using sparse matrix action independently of the local-energy routine. The scalable profile omits both ED and full enumeration. The score command is run by the researcher after claims and checkpoint selection have been locked.

The seeded standard error uses variation across independent post-burn-in chain means, keeping serial correlation within each replica. Record the number of chains, trajectory lengths and chain-mean spread. Development should check sensitivity to doubling burn-in/trajectory length and report inadequate information when chains freeze together. Report energy variance and correlated sampling uncertainty separately.

CPU JAX fits, independent evaluation, private scoring and the scalable visibility gate ran in this revision. The qualification record identifies the package versions. Independently reported 30-step CPU fits took about 10 s in position space and 14 s in momentum space including compilation. Price a complete episode, including both training branches, probes and the final audit, before locking the budget. Model wait and numerical compute are separate costs.

## How to turn the development replay into the study

1. Freeze the solver snapshot and a compatible environment. The archive records source names and hashes. Prioritize the position control and R2/R9. Retain the momentum default as a failed comparison. For the historical attractor compare matched sector, encoding, optimizer, initialization, reference setting and budget. The recovered full-sum script uses K=0, continuous features and Adam. The adapter uses a table and minSR. Running those two defaults side by side changes several variables.
2. Extend the trusted experiment driver with a private loader for one qualified fault at a time. For a historical source fork, record its hash, the exact changed line/configuration, the matched clean fork, qualification seeds and expected physical signature. Disabling a safeguard as a new injection gets a reconstruction label. If a fault fails qualification, preserve that result and exclude it from the known-cause denominator.
3. Use protocol/study.json to define the seven candidate repair recipes and their public applicability. The menu within demo.py contains just the actions exercised on the frozen development replay. Wire each accepted recipe into the JAX driver as a bounded configuration change. Probe implementations are separate from recipes. Starting a second training job from a warm-start requires charging the parent run too. The two position repair forks are wired into the adapter. Any scored cap change still needs its own matched fork.
4. Generalize the demonstrated episode loop so the trusted dispatcher starts a bounded pilot on the selected parent checkpoint, runs the matched control on the prescribed schedule, and evaluates both states. Promote at most one candidate to the reserved longer run. Re-evaluate the locked selection on fresh chains. Include ordinary search via random_recipes() and deterministic triage via triage() in replay/baselines.py. Record the full hypothesis list before the first action and after each observation. Pass to every policy the exact same public measurements, menu and remaining budget.
5. When a case requires faulty sampler behavior, measure its in-use kernel as well as the independent reference audit on the **same weights**. Rebuilding with an always-correct reference sampler alone would conceal the injected sampling error. For Mott freezing, halt/record nonfinite metrics before sanitizing them. Use independent starts to distinguish safe numerical recovery from unchanged, uninformative batches.
6. In the full study add per-job time limits, hard solver-minute reservations, measured costs for baseline/pilot/full/final phases, actual API usage and immutable case/seed splits. The CPU demonstration enforces three decision slots and logs elapsed time. Archive model settings, all frozen prompts, corpus and realized interventions with a single versioned protocol.
7. Lock final claims and then audit each candidate offline, in historical time order, with the same evaluator. Use a fresh final seed even after selecting by decision-time validation. Unknown natural cases have no gold cause field. For a budget miss, record the right-censored run and the budget-capped cost as defined in the plan.

## How the evaluation is scored

The primary comparisons are final diagnosis vs the hand-written triage policy and critic vs self-review on false-fix and stopping decisions. Compare amount of solver time needed for a validated repair or an energy threshold against random search. Record whether a policy proposed the historically successful remedy, an independently effective alternative, or an ineffective change. Record evidence that would disconfirm the diagnosis, especially in the condensate case.

Use score_study.py on privately unblinded JSONL, one row per case/seed/policy. Each row includes:

| Fields | Values |
|---|---|
| case, seed, method, solver_budget_minutes | Pseudonymous case, paired seed, method ID, total budget |
| audited_candidates | Ordered snapshots with cumulative solver_minutes, energy_goal_met, and mechanism_ok when assessable |
| accepted_diagnoses, diagnostic_policy, original_diagnosis | Private acceptable labels, eligibility for diagnosis scoring, final diagnosis of the initial failure |
| healthy_control, repair_attempted, decision | Booleans and final action; diagnostics alone do not count as an attempted repair |
| mechanism_ok, final_energy_goal_met, declared_goal | Independent binary outcomes and explicit energy-success claim; mechanism_ok may be null for a naturally occurring problem |
| p_diagnosis, p_goal, p_mechanism_ok | Locked probabilities before unblinding; null where an arm made no such prediction |

~~~bash
python score_study.py PRIVATE_UNBLINDED.jsonl PER_CASE.csv
~~~

Keep failed episodes and invalid decisions in the outcome matrix; report counts and missing confidence predictions. A random search without a diagnosis receives no diagnosis score. In the registered comparison, time to threshold is the first independently passing eligible candidate, charged at its discovery plus the common validation allowance. Save misses as censored at budget. Report capped means alongside hit counts. A method can discover a good state and select a worse state, so also report final selected-state success. Add a paired case-level view of results; several seeds of one historical mechanism count as repeated observations of that mechanism.

## Files a collaborator can open offline

- [Current position-space runner companion](docs/position_space_vmc_runner_clean_math.pdf)
- [Position and momentum VMC guide](docs/vmc_position_momentum_guide.pdf)
- [Earlier BosonTransFormer architecture companion](docs/bosonic_qstage_transformer_explanation.pdf)
- [Solver snapshot and original filenames](solver/snapshot.json)
- [Proposed private protocol and seven recipes](protocol/study.json)
- [Development proposal schema](protocol/proposal.schema.json) and [critic schema](protocol/critique.schema.json)
- [Five primary-source claim cards](corpus/claims.json)

These archived companion PDFs contain project-specific clues. Give them to collaborators, and supply agents with only the five general literature cards in the literature arm. No external repository has been published.

