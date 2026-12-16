# The Q-stage BosonTransFormer, checked against the code and the literature

Source of truth: `solver/bose_qstage.py` (pinned, unchanged), instantiated by `replay/train.py:components` and re-implemented with knobs in `faultlab/lab.py:build_model` (bit-identical at defaults; `avmc_extension/tests/test_engine_equivalence.py`). Parameter counts are measured, not estimated.

## Diagram

```text
occupations n = (n_1..n_L), integers 0..N                      context rows (J, U, N/L): passed in, IGNORED
        │
  Embed table (N+1) × d, d=24      ← learned one-hot equivalent; clip(n, 0, N)
        +  fixed periodic code  [sin(2πik/L), cos(2πik/L)], k = 1..d/2     (absolute position; NOT equivariant)
        │
  ┌─ block × depth (2) ─────────────────────────────────────────┐
  │ h = LayerNorm(x); h = MHSA_4 heads(h) (lecun_normal); x += h │   pre-norm residual
  │ h = LayerNorm(x); h = Dense 48 → GELU → Dense 24;     x += h │
  └──────────────────────────────────────────────────────────────┘
        │
  LayerNorm → Dense 48 → GELU → Dense 2 (kernel N(0, 0.01²), bias 0)   per site
        │
  sum over sites  →  (a, φ);   φ := 0          log ψ(n) = a(n)      (real, positive ψ)
```

## Mathematics

For a configuration n on a ring of L sites, token i is t_i = E[n_i] + p_i with E ∈ R^{(N+1)×d} and p_i the fixed Fourier code. Each block applies x ← x + MHSA(LN(x)), then x ← x + W₂ GELU(W₁ LN(x) + b₁) + b₂. The head computes f(x_i) = w_o · GELU(W_h LN(x_i) + b_h), and log ψ(n) = Σ_i f(x_i). The second output channel (phase) is overwritten with 0, so ψ > 0 for every configuration. That is legitimate for the position-basis Bose–Hubbard ground state, which is nodeless (Perron–Frobenius), but it cannot represent excited or flux states.

| Property | What the code does |
|---|---|
| Occupation embedding | Learned table of size (N+1)×24; occupations above N are clipped (cannot occur in the N-particle sector) |
| Positional encoding | Fixed sin/cos harmonics 1..12 of the site index; gives a periodic coordinate system |
| Attention | flax `SelfAttention`, 4 heads, d=24, full (non-causal) attention over L tokens |
| Normalization | Pre-LayerNorm in each sub-block plus a final LayerNorm |
| Residuals | Around attention and around the MLP in each block |
| Activation | GELU (faultlab knobs: relu, tanh, identity) |
| Output head | Per-site MLP → 2 channels → sum over sites (extensive log ψ) |
| Amplitude/phase | log|ψ| only; phase identically zero |
| Particle number | Not encoded by the network; enforced by the sampler (number-conserving hops) and by enumeration in ED |
| Translation symmetry | **Not implemented.** Absolute positional codes break it; the docstring says so explicitly |
| Hamiltonian conditioning | **None.** The (J, U, N/L) rows are accepted and discarded (`del params`) |
| Initialization | lecun_normal attention kernels, flax defaults elsewhere, output kernel std 1e−2 ⇒ log ψ ≈ 0 (near-uniform state) at step 0 |
| Parameters | 11,210 (L=N=4), 11,258 (L=N=6), 11,306 (L=N=8). 49 output parameters (phase column and its bias) receive zero gradient |
| Samples per step | 32 chains ⇒ Ns = 32 ≪ Np ≈ 11k, the regime where the sample-space minSR form applies |

## Comparison with the literature (only what was actually read)

| Design choice | BosonTransFormer | Denis & Carleo 2025 (bosons, HTML) | Gu et al. 2026 (Hubbard, HTML) | Geier et al. 2025 (continuum, HTML) | Viteritti et al. 2023 (spins, abstract) |
|---|---|---|---|---|---|
| Token | site occupation, table embed | rescaled occupation n_i/n̄−1 into a CNN | 4-state site embedding | electron coordinates via periodic features | patches of spins (ViT) |
| Positional info | fixed absolute Fourier | translation-equivariant convolutions | learnable positional encodings | periodic coordinate features | not read |
| Symmetry | none | translation invariant Jastrow + equivariant backflow | none stated | permutation equivariance + determinants | not read |
| Physical prior | none (uniform at init) | two-body Jastrow, pre-optimized | backflow orbitals + determinants; pretraining | generalized Slater determinants | none read |
| Output | Σ_i scalar → log|ψ| | ln ψ = Σ_ij ñ_i W_{d_ij} ñ_j | Σ_k det Φ^k | Σ det | complex amplitude |
| Optimizer | minSR, Tikhonov ridge 0.01·tr(T)/n, float32 | SR, shift ~1e−3, 8192 samples | MARCH (regularized SR), damping 1e−3, norm constraint | KFAC natural gradient, damping 1e−3, norm constraint 1e−3, E_loc clipping | not read |
| Samples / step | 32 | 8192+ | 4096 | 4096 | not read |

Main differences that matter for the Phase II failure families:

1. **Regularization and solve.** Chen & Heyl apply T⁻¹ as an eigenvalue-cutoff pseudo-inverse (Methods Eqs. 20–23, r_pinv = 1e−12) and state that T and the solve should be computed in double precision. Our code adds a trace-relative Tikhonov ridge and calls a float32 dense `solve`. The ridge is proportional to tr(T), so it vanishes exactly when T does (F1), and removing it leaves a matrix that is singular by construction (F3). A pseudo-inverse would return a zero direction for T = 0 and a finite minimum-norm direction for a rank-deficient T. That makes it a mathematically defensible repair to test for F3, not an ad hoc floor.
2. **Batch size.** 32 samples is two to three orders of magnitude below every comparator. Small batches make duplicate and collapsed batches far more likely in a concentrated Born distribution (F1).
3. **No physical prior.** Denis & Carleo start from a pre-optimized Jastrow. The Q-stage network starts near the uniform state, which at large U/J is far from the Mott-like ground state, so early local energies (∝U) and RHS norms are large (F2, F4).
4. **Step-size control.** Three of the four comparators use an explicit norm constraint. The historical position path has none (the momentum path caps at 1/lr). This is directly relevant to F2.
5. **Local-energy clipping.** Our `make_local_energy` clips log-ratios at ±30. Geier and Gu clip local energies (ρ = 5). Clipping can hide estimator failures (F2b, F7) and is a design choice to audit, not to add.

## What the architecture experiments can and cannot show

The Phase I sweep already varied width, depth, activation, LayerNorm and embedding at two seeds × four U/J, and found no new failure family (FAULTS.md, "Knobs that produced no new failure"). Phase II adds a matched comparison (`src/experiments/architecture.py`) of the historical network, a depth-1 attention network, an attention-free per-site MLP, and a two-body Jastrow ansatz, at identical sampler, optimizer, seed and step budget, plus full-sum (exact gradient) optimization at identical initial weights to separate sampling from optimization. Results are in `results/architecture_results.csv`; the interpretation rules are in `reports/scientific_findings.md`.
