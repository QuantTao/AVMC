"""
Momentum-space NNVMC run, benchmarked against real-space ED.

    python run_bh_k.py --L 6 --U 8.0 --steps 200
"""
import argparse, time
import numpy as np
import jax, jax.numpy as jnp

from bose_qstage import BosonTransFormer, make_logpsi
from bose_lattice import observables_exact, dim_bosons, enumerate_fock_bosons
from mom_space import apply_pair_scatter, total_momentum
import vmc, vmc_k


def unit_test_scatter(L=5, N=5, ntest=6, seed=1):
    """JAX _pair_scatter vs the reference numpy matrix element."""
    rng = np.random.default_rng(seed)
    basis = enumerate_fock_bosons(L, N)
    xs = basis[rng.choice(len(basis), ntest, replace=False)]
    K1, K2, Q, W = vmc_k.scatter_tables(L, use_symmetry=False)
    y, amp = vmc_k._pair_scatter(jnp.array(xs), K1, K2, Q, L)
    y = np.asarray(y); amp = np.asarray(amp)
    K1n, K2n, Qn = np.asarray(K1), np.asarray(K2), np.asarray(Q)
    bad = 0
    for c in range(ntest):
        for m in range(len(K1n)):
            mref, aref = apply_pair_scatter(xs[c], K1n[m], K2n[m], Qn[m], L)
            if not np.isclose(amp[c, m], aref, atol=1e-6):
                bad += 1
            elif aref > 0 and not np.array_equal(y[c, m], mref):
                bad += 1
    print(f"[unit test] pair-scatter vs reference: "
          f"{'PASS' if bad == 0 else f'FAIL ({bad} mismatches)'} "
          f"({ntest * len(K1n)} elements)")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--U", type=float, default=8.0)
    ap.add_argument("--chains", type=int, default=192)
    ap.add_argument("--therm", type=int, default=50,
                    help="thermalisation sweeps in units of L proposals")
    ap.add_argument("--sweeps", type=int, default=6)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--dmodel", type=int, default=24)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp", type=int, default=48)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--shift", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--embedding", choices=("table", "continuous"), default="table",
                    help="integer occupation encoding used by the transformer")
    ap.add_argument("--reference", action="store_true",
                    help="start from a trainable condensate-depletion baseline")
    ap.add_argument("--uniform_sampler", action="store_true",
                    help="use the legacy all-mode proposal (slow; diagnostic only)")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    L = a.L
    N = a.N if a.N is not None else L

    if a.test:
        unit_test_scatter()

    from mom_space import total_momentum
    from bose_lattice import enumerate_fock_bosons
    d_k0 = sum(1 for s_ in enumerate_fock_bosons(L, N) if total_momentum(s_, L) == 0)
    print(f"\nk-space NNVMC | L={L} N={N} J={a.J} U={a.U} | "
          f"fixed-N dim={dim_bosons(L, N)}, K=0 block dim={d_k0}")

    ex = observables_exact(L, N, a.J, a.U)
    print(f"ED: E0={ex['E0']:.8f}  <n(n-1)>={ex['dbl_occ']:.6f}  "
          f"f_c={ex['condensate_fraction']:.6f}")

    model = BosonTransFormer(n_sites=L, n_max=N, d_model=a.dmodel,
                             depth=a.depth, n_heads=a.heads, mlp_dims=(a.mlp,),
                             complex_out=True, embed_mode=a.embedding,
                             reference=a.reference)
    log_psi = make_logpsi(model, L)

    key = jax.random.PRNGKey(a.seed)
    key, k1, kcfg = jax.random.split(key, 3)
    lam = jnp.tile(jnp.array([a.J, a.U, N / L], dtype=jnp.float32), (a.chains, 1))
    # Do not start every Markov chain in the identical condensate.  Random pair
    # scatters spread the population through the K=0 sector while preserving N.
    x = vmc_k.init_configs_k_random(kcfg, a.chains, L, N)
    p = model.init(k1, x, lam, train=False)
    print(f"ansatz: {sum(v.size for v in jax.tree.leaves(p))} params "
          f"({a.embedding} occupation encoding, reference={a.reference})")

    # The occupied-mode proposal avoids the 1/L^2 valid-proposal bottleneck of
    # the legacy sampler and includes the required Hastings correction.
    if a.uniform_sampler:
        sweep = vmc_k.make_sampler_k(log_psi, L, N)
        sampler_name = "legacy uniform-mode"
    else:
        sweep = vmc_k.make_sampler_k_occ(log_psi, L, N)
        sampler_name = "occupied-mode Metropolis-Hastings"
    print(f"sampler: {sampler_name}")
    sq_all = vmc_k.make_structure_factor(log_psi, L)
    e_loc, e_split = vmc_k.make_local_energy_k(log_psi, L, a.J, a.U)
    step = vmc.make_minsr_step_complex(log_psi, e_loc, lam, diag_shift=a.shift)

    key, ks = jax.random.split(key)
    x, acc = sweep(p, x, lam, ks, a.therm * L)
    ok, Ks = vmc_k.check_conservation(x, L, N)
    print(f"thermalisation acceptance = {float(acc):.3f}")
    print(f"conservation after thermalisation: sum n_k == N -> {ok}; "
          f"K sectors present -> {Ks}")

    t0 = time.time()
    for it in range(a.steps):
        key, ks = jax.random.split(key)
        x, acc = sweep(p, x, lam, ks, a.sweeps * L)
        lr_t = a.lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * it / a.steps)))
        p, E, V = step(p, x, lr_t)
        if it % 10 == 0 or it == a.steps - 1:
            rel = (float(E) - ex["E0"]) / abs(ex["E0"])
            print(f"  it {it:4d}  E={float(E):11.6f}  sigma2={float(V):9.5f}  "
                  f"rel.err={rel:+.3e}  acc={float(acc):.2f}")
    print(f"optimisation: {time.time()-t0:.1f}s")

    # ---- observables: n_k is DIAGONAL here ---------------------------------
    key, ks = jax.random.split(key)
    x, _ = sweep(p, x, lam, ks, 30 * L)
    els, kins, ints, nks, sqs = [], [], [], [], []
    for _ in range(25):
        key, ks = jax.random.split(key)
        x, _ = sweep(p, x, lam, ks, 4 * L)
        k_, i_ = e_split(p, x, lam)
        kins.append(np.asarray(k_).real); ints.append(np.asarray(i_).real)
        els.append(np.asarray(k_).real + np.asarray(i_).real)
        nks.append(np.asarray(x).mean(0))
        sqs.append(np.asarray(sq_all(p, x, lam)).mean(0))
    els = np.concatenate(els)
    E = els.mean(); E_err = els.std() / np.sqrt(len(els))
    E_int = np.concatenate(ints).mean()
    nk = np.mean(nks, axis=0)
    dbl = (2.0 * E_int / (a.U * L)) if a.U != 0 else 0.0   # <n_j(n_j-1)>
    g1 = np.array([np.mean(nk * np.cos(2 * np.pi * np.arange(L) * r / L))
                   for r in range(L)]) * 1.0

    print("\n---- observables: k-space NNVMC vs ED ----")
    print(f"{'quantity':<22}{'NNVMC':>16}{'ED':>16}{'rel.err':>12}")

    def row(name, v, e):
        r = (v - e) / abs(e) if abs(e) > 1e-12 else float("nan")
        print(f"{name:<22}{v:>16.6f}{e:>16.6f}{r:>12.2e}")

    row("E0", E, ex["E0"]); print(f"{'':<22}{'(+/- %.1e)' % E_err:>16}")
    row("E / L", E / L, ex["E_per_site"])
    row("<n_j(n_j-1)>", dbl, ex["dbl_occ"])
    row("condensate frac.", nk[0] / N, ex["condensate_fraction"])
    print("\n n(k)  (diagonal estimator)")
    print("   m   " + "".join(f"{m:>10d}" for m in range(L)))
    print("  VMC  " + "".join(f"{v:>10.5f}" for v in nk))
    print("  ED   " + "".join(f"{v:>10.5f}" for v in ex["nk"]))
    Sq = np.mean(sqs, axis=0) - np.array([N * N / L] + [0.0] * (L - 1))
    from bose_lattice import structure_factor_exact, ground_state
    _, psir, br, _ = ground_state(L, N, a.J, a.U)
    Sq_ex = structure_factor_exact(psir, br, L)
    qmin = 2 * np.pi / L
    print("\n S(q)  [the target diagnostic]")
    print("   m   " + "".join(f"{m:>10d}" for m in range(L)))
    print("  VMC  " + "".join(f"{v:>10.5f}" for v in Sq))
    print("  ED   " + "".join(f"{v:>10.5f}" for v in Sq_ex))
    print(f"  S(qmin)/qmin^2 :  VMC {Sq[1]/qmin**2:.5f}   ED {Sq_ex[1]/qmin**2:.5f}"
          f"   rel.err {(Sq[1]-Sq_ex[1])/abs(Sq_ex[1]):+.2e}")
    print("\n g1(r) = FT of n(k)")
    print("  VMC  " + "".join(f"{v:>10.5f}" for v in g1))
    print("  ED   " + "".join(f"{v:>10.5f}" for v in ex["g1"]))

    np.savez("nnvmc_kspace_result.npz", nk=nk, ed_nk=ex["nk"], g1=g1,
             ed_g1=ex["g1"], E=E, E0_ed=ex["E0"])


if __name__ == "__main__":
    main()
