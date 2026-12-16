# How to read one neural VMC investigation

Start with the site-occupation representation. The position and momentum calculations describe the same periodic Bose–Hubbard ring. A change of basis changes the sampling and learning problem. It also gives the project a way to test whether a successful diagnosis transfers.

## 1. Understand the physical problem

- Fix the number of sites L, particle number N, hopping J, repulsion U, and boundary conditions. In the site basis, a state is a list of occupations whose sum is N. Hopping moves one boson between neighboring sites. The interaction contributes U times the number of on-site pairs.
- At unit filling, the configuration with one boson on every site is a trial state with energy zero. That supplies an upper bound on the exact ground energy even when ED is hidden. A learned checkpoint above zero can be diagnosed as suboptimal.
- In the momentum basis, hopping is diagonal and the interaction scatters pairs subject to total crystal momentum conservation. The starter compares states in K=0 for its momentum examples. A sector restriction changes the optimization domain. State the domain for every reference energy.

## 2. Follow a position-space training step

1. The Transformer maps an occupation list and physical conditioning variables to a log amplitude. Site-basis ground states with this hopping convention admit a nonnegative amplitude. The momentum model uses amplitude and phase.
2. The Markov chains target the squared amplitude. The local energy for configuration x is (Hψ)(x)/ψ(x). A sample mean estimates the variational energy when the samples and operator evaluation are reliable.
3. MinSR centers the logarithmic derivatives and local energies, solves a regularized system in sample space, and updates the weights with a scheduled learning rate. Increasing U can change the spread of local energies and the update size. Identical configurations can make the centered derivatives and right-hand side vanish.
4. The training trace names the *pre-update* step. Use the saved hash to align independent evaluation and scoring on the *same final weights*. Training statistics and final-checkpoint estimates generally refer to different states. See [adapter](replay/train.py) and [instrumented updates](replay/minsr.py).

## 3. Read a checkpoint before proposing a fix

| Observation | Discriminating evidence |
|---|---|
| Sampled energy disagrees with the exact checkpoint energy | Start fresh chains. Inspect distinct states per chain and repeat at doubled length. On small rings, average the in-use local estimator over exact Born weights and compare it with the independent matrix action. |
| Sampled and exact checkpoint energies agree, but the state lies above a known trial | Examine the optimizer and initialization. A full-sum *evaluation* measures this checkpoint. A full-sum *optimization* from the same starting weights tests whether sampling is necessary to reproduce a training failure. |
| A solve becomes finite after adding a ridge | Look at the right-hand side, update norm and state diversity. A finite zero update on a repeated Mott batch leaves the state unchanged. |
| A reported energy or step is extreme | Inspect unmodified finite flags, local-energy tails, raw step size and applied norm. An extreme finite Monte Carlo estimate needs separate investigation from a NaN or infinity. |

For replay the researcher retains ED. For a scalable transfer the policy sees sampled evidence alone, plus independently valid trial bounds. If the ground state is unique and its excitation gap is known, the standard overlap bound requires the exact variational energy. Show sampled uncertainties separately. These small rings support claims about numerical diagnosis and give limited evidence about representation capacity.

## 4. Run one position episode, then consider momentum

Follow the commands and tables at the top of [README.md](README.md). The U/J=32 high-U run compares the historical equation, a per-step normalization by energy SD, and a smaller learning rate chosen to match the first normalized update. A separate fixed-weight Mott reconstruction crosses a repeated or diversified batch with the default or floored ridge. The two interventions test different parts of a possible failure chain.

Next, inspect the recorded momentum control failure. One test varies the rate on an identical batch and records requested and applied norms. Another follows matched sampled and full-sum training paths, recording the independent Rayleigh quotient and condensate fraction. The short supplied reconstruction exercises both probes. An exclusion of sampling as the sole explanation for a persistent condensate requires an actual reproduced plateau in the matched paths.

## 5. Make the generative component earn its place

The proposer ranks alternatives and predicts a falsifiable outcome before choosing a permitted measurement. A separate critic sees the prediction and the measurement before judging the original diagnosis and whether to stop. The experiment controller owns the Hamiltonian, evaluation, seed split, menus, and budget. It stores identifying labels and offline scores privately.

Run deterministic rules, random search, self-review, and a proposer plus critic on paired initial conditions. Repeat the paired policy without the literature cards. Count correct diagnoses on qualified mechanisms, incorrect repair/stop claims, cost to validated repair, and cost to the energy threshold. Compare probabilities with observed outcomes. Record truncations, null outcomes, and failed trials. Report when rules or ordinary search perform as well. See [study design](protocol/study.json) and [five-page project protocol](project_plan.pdf).
