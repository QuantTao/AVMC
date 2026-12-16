# Phase IV Stage 1: implementation diff, VMC-A versus VMC-B

Every statement below was read from the archived code in `phase4/sources/` (hashes in `sources/SHA256SUMS` and
`source_manifest.json`) or measured by `src/native_check.py` (`results/native_check.json`). Raw unified diffs are in
`results/diffs/`.

## 0. Which files these are

The six filenames in the spec do not exist on this machine. I matched local files by content and hash, and Taonga
confirmed the mapping on 2026-11-28.

| Spec name | Archived as | Local source | SHA-256 (12) |
|---|---|---|---|
| Original `bose_qstage(1).py` | `A/bose_qstage.py` | `solver/bose_qstage.py` | `6715fb4774d5` (byte-identical to the enhanced network file) |
| Original `run_bh_pos_colab(6).py` | `A/run_bh_pos_colab.py` | `solver/run_bh_pos_colab.py` | `5baf3f79e3b5` |
| Original `vmc(6).py` | `A/vmc.py` | `solver/vmc.py` (= `vmc0.py`, `vmc1.py`) | `bfa3422b57b7` |
| Enhanced `bose_qstage-9(3).py` | `B/bose_qstage.py` | `~/Downloads/bose_qstage-9.py` | `6715fb4774d5` |
| Enhanced `run_bh_pos_colab(5)(1)(1).py` | `B/run_bh_pos_colab.py` | `~/Downloads/run_bh_pos_colab(5)(1).py` | `60b35e6274d2` |
| Enhanced `vmc(7).py` | `B/vmc.py` | `~/Downloads/vmc.py` (Aug 19) | `cb2da300b108` |

VMC-A therefore has two executable forms in Phase IV:

* **A_runner**: the original runner script itself (256 chains, d_model 32, lr 0.03, shift 1e−3, `cos(π it/T)`, no
  safeguards, old sampler). This is the native original solver.
* **A_cal**: the AVMC environment the Phase II agents acted in (faultlab loop on the same `vmc.py` and network,
  width 24, lr 0.01, shift 0.01), with the Phase III resources (256 chains, 500-step cosine).

The original and enhanced **runners differ only in the safeguards and the far proposal**: diffing `A/run_bh_pos_colab.py`
against `B/run_bh_pos_colab.py` shows the same defaults (chains, sweeps, burn-in, network, lr, shift); B adds the
large-U package, retry, the Mott wrapper and the `T−1` cosine denominator (`results/diffs/runner_snapshot_vs_B.diff`).

## 1. What is identical (verified)

| Component | Evidence |
|---|---|
| Network class | Both lineages run `BosonTransFormer` (6715). faultlab's builder gives a byte-identical parameter tree and identical log ψ (max diff 0.0) at equal width. |
| Hamiltonian | `H = −J Σ_⟨ij⟩ (b_i†b_j + h.c.) + (U/2) Σ_i n_i(n_i−1)` on a periodic ring, fixed N. `make_local_energy` is the same in both `vmc.py` files. Σ_x |ψ(x)|² E_loc(x) over the full basis equals ⟨ψ|H|ψ⟩ from `bose_lattice.build_hamiltonian` to 1e-14 (with and without the Mott reference). |
| Local-energy clip | log-ratio clipped to [−30, 30] in both (a possible bias only for extremely concentrated states). |
| minSR equations | O centered and scaled by 1/√C, ε = (E_loc − Ē)/√C, T = O Oᵀ, (T + λI) v = ε, Δθ = −η Oᵀ v, λ = shift·tr(T)/C. float32 throughout. Only the operator order differs (A: shift·(tr/C); B: (shift·tr)/C), which is a last-bit difference. |
| Chain initialization | Every chain starts at unit filling (`init_configs`). The chain key is unused when N = L. |
| Precision | float32 network, sampler, local energy and solve in both. |

## 2. What differs

| Item | VMC-A (A_cal: Phase II/III AVMC loop; A_runner: original script) | VMC-B (enhanced runner) |
|---|---|---|
| Far proposal | `randint(0, L)`: may pick the source site (a null move) | `(src + randint(1, L)) % L`: never the source site |
| Network size (defaults) | A_cal width 24, MLP 48: 11,258 parameters; A_runner d_model 32, MLP 64: 19,618 | d_model 32, MLP 64: 19,618 parameters |
| Peak lr | A_cal 0.01; A_runner 0.03 | 0.03 |
| Ridge shift | A_cal 0.01 (10× B); A_runner 0.001 | 0.001 |
| Sampler moves | A_cal burn-in 30·L, 4·L per step; A_runner 50·L, 6·L | burn-in 50·L, 6·L per step |
| Cosine | denominator T in both A forms (A_runner `lr·(0.05+0.95·0.5·(1+cos(π it/T)))`); the Phase II continuation recomputed T (block-boundary bug) | `0.05 + 0.95·½(1+cos(π s/(T−1)))` |
| PRNG layout | A_cal: `key, k_init, k_chains, k_burn = split(PRNGKey(seed), 4)`, burn-in uses `k_burn`; A_runner: same layout as B; each step `key, k = split(key)` | `key, k_init, k_cfg = split(PRNGKey(seed), 3)`; burn-in and each step use `key, k = split(key)` |
| Nonfinite step | A_cal: run stops, pre-failure weights kept. A_runner: no check at all (NaN weights propagate silently); the adapter records the failure and stops | Up to 3 retries at lr × 0.2 each; the shrink persists (`adaptive_lr_scale`); then `FloatingPointError` |
| Checkpoints / rollback | Snapshot each step, rollback (Phase II engine) | None |
| Final estimate | Phase I/II fresh-chain evaluator | 50 blocks on the training chains, SE ignores autocorrelation (not independent) |

### Large-U mode in VMC-B (`U ≥ high_u_threshold·J`, default 50)

| Mechanism | Below threshold (U/J = 1, 8, 16, 32 natively) | At/above threshold (U/J = 50, 64 natively; 32 when threshold = 32) |
|---|---|---|
| lr | 0.03 | min(lr, 0.002) |
| Ridge shift | 0.001 | max(shift, 0.05) |
| Update cap | none (∞) | ‖Δθ‖ projected to ≤ 0.5 |
| Warmup | none | linear over 10 steps |
| Mott reference | c = 0 | c = log(U/(√2 J)): 3.119 (U = 32), 3.565 (50), 3.812 (64) |
| Corrected sampler, retry, T−1 cosine | active | active |

So at U/J ≤ 32 with defaults, **VMC-B is plain minSR with a 10× weaker ridge, 3× larger lr and a larger network**.
Its only "safeguard" there is the retry. The high-U package switches on all at once at U = 50.

## 3. PRNG and proposal symmetry

* Both samplers draw `far` and the `near` direction from the **same key `k2`**. Only one of the two is used per
  chain (selected by an independent `k3` draw), so the proposal distribution is unbiased. The bits are correlated
  but never used jointly.
* Proposal symmetry: source site uniform over L sites, destination near (±1, prob p_local·½) or far. For a move
  a → b the forward and reverse proposal probabilities are equal in both versions (A: (1−p)/L both ways, B: (1−p)/(L−1)
  both ways). Moves from empty sites are rejected (counted as not accepted). Both chains satisfy detailed balance.
* **Reported acceptance ≠ movement in VMC-A.** A null move (dst = src) passes the Metropolis test with log-ratio 0 and
  is counted as accepted. With p_local = 0.5 and L = 6, 1/12 of proposals are null. In the native check at fixed
  weights: A reported 0.063 acceptance while only 0.018 of proposals moved a boson; B reported 0.0166 and moved
  0.0166. At a concentrated (Mott-like) state VMC-A can therefore report ~8% acceptance while no chain moves.
  Phase IV logs `acceptance_reported`, `moved_fraction`, `null_proposal_fraction`, `invalid_proposal_fraction`,
  `mh_rejected_fraction` and `chains_changed_fraction` for every step and every evaluation.

## 4. Native reproduction (Stage 2 validation)

`python -m avmc_extension.phase4.src.native_check` (L = N = 6, 256 chains, 60 steps, seed 11): **all checks pass.**

| Check | Result |
|---|---|
| Sampler replica vs native `vmc.make_sampler` (A and B) | identical chains and acceptance |
| VMC-A adapter vs `faultlab.lab.train`, U = 8 and 32 | every per-step energy, lr and acceptance identical; final checkpoint SHA-256 identical |
| VMC-B adapter vs native runner subprocess, U = 8, 64, and 32 with `--high_u_threshold 32` | every printed E_MC, σ², acc, lr and step norm identical; final 50-block MC energy equal to 2e−9; exact energies equal to ≤ 5e−6 (evaluator float32 rounding) |

One subtlety found and fixed: VMC-B always wraps the network as `learned − c·D(n)`, even with c = 0. Dropping the
wrapper at c = 0 changes XLA fusion and the trajectory drifts at the 1e−5 level. The adapter keeps the wrapper.
