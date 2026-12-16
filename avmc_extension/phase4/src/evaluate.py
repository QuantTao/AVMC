"""Independent checkpoint evaluation, identical for VMC-A and VMC-B.

exact_eval  (PRIVATE): full-basis variational energy <psi|H|psi>, energy variance, ED gap, squared fidelity,
            physical-concentration measures (max configuration probability, unit-filling weight,
            participation number) and the same measures for the ED ground state.
mc_eval     (PUBLIC):  fresh-chain Monte Carlo estimate with the corrected symmetric sampler, random starts,
            a reserved evaluation PRNG stream, burn-in, between-chain SE, a 2x-length repeat, and
            sampling statistics (reported acceptance vs actual movement, frozen chains, distinct states).
The Hamiltonian is the archived bose_lattice.build_hamiltonian (identical file in A and B).
"""
import numpy as np

from .common import load

_EXACT = {}


def exact_system(L, N, J, U):
    k = (L, N, float(J), float(U))
    if k not in _EXACT:
        bl = load("B", "bose_lattice")
        H, basis, idx = bl.build_hamiltonian(L, N, J, U)
        H = H.tocsr()
        if H.shape[0] <= 3000:
            w, v = np.linalg.eigh(H.toarray())
            E0, psi0 = float(w[0]), v[:, 0]
            gap1 = float(w[1] - w[0])
        else:
            from scipy.sparse.linalg import eigsh
            w, v = eigsh(H, k=2, which="SA", tol=1e-12, v0=np.random.default_rng(834).normal(size=H.shape[0]))
            o = np.argsort(w); w, v = w[o], v[:, o]
            E0, psi0, gap1 = float(w[0]), v[:, 0], float(w[1] - w[0])
        psi0 = psi0 * np.sign(psi0.sum())
        p0 = psi0 ** 2
        unit = np.all(basis == 1, axis=1) if N == L else np.zeros(len(basis), bool)
        D = 0.5 * (basis * (basis - 1)).sum(1)
        _EXACT[k] = dict(H=H, basis=np.asarray(basis, np.int32), psi0=psi0, E0=E0, spectral_gap=gap1, dim=len(basis), D=D,
                         unit=unit, ED_max_config_prob=float(p0.max()), ED_p_unit=float(p0[unit].sum()),
                         ED_double_occ=float(p0 @ (2 * D) / L), ED_participation=float(1.0 / (p0 ** 2).sum()))
    return _EXACT[k]


def exact_eval(solver, params, chunk=4096):
    import jax.numpy as jnp
    s = solver.spec
    ex = exact_system(s.L, s.N, s.J, s.U)
    basis = ex["basis"]
    lam1 = jnp.array([s.J, s.U, s.N / s.L], dtype=jnp.float32)
    parts = []
    for a in range(0, len(basis), chunk):
        xb = jnp.asarray(basis[a:a + chunk])
        parts.append(np.asarray(solver.log_psi(params, xb, jnp.broadcast_to(lam1, (len(xb), 3)))))
    lp = np.concatenate(parts)
    out = dict(E0=ex["E0"], dim=ex["dim"], ED_max_config_prob=ex["ED_max_config_prob"], ED_p_unit=ex["ED_p_unit"],
               ED_double_occ=ex["ED_double_occ"], ED_participation=ex["ED_participation"], spectral_gap=ex["spectral_gap"])
    if not np.isfinite(lp).all():
        out.update(exact_nonfinite=True, E_full=float("nan"))
        return out
    lr = lp.real.astype(np.float64)
    psi = np.exp(lr - lr.max()) * np.exp(1j * lp.imag.astype(np.float64))
    psi = psi / np.linalg.norm(psi)
    Hpsi = ex["H"] @ psi
    E = float(np.vdot(psi, Hpsi).real)
    var = float(np.vdot(Hpsi, Hpsi).real - E ** 2)
    p = np.abs(psi) ** 2
    L, J = s.L, abs(s.J)
    out.update(exact_nonfinite=False, E_full=E, full_variance=var, delta=(E - ex["E0"]) / (L * J),
               gap_rel=(E - ex["E0"]) / abs(ex["E0"]), fidelity=float(abs(np.vdot(ex["psi0"], psi)) ** 2),
               max_config_prob=float(p.max()), p_unit=float(p[ex["unit"]].sum()), double_occ=float(p @ (2 * ex["D"]) / L),
               participation=float(1.0 / (p ** 2).sum()))
    return out


_SAMPLERS = {}


def mc_eval(solver, params, eval_seed, chains=64, burn=100, samples=32, spacing=2, length_factor=1):
    """Fresh-chain estimate. Moves: burn*L burn-in, then `samples*length_factor` retained draws every spacing*L moves."""
    import jax
    import jax.numpy as jnp
    from .solver import make_sampler
    s = solver.spec
    k = (id(solver), chains)
    if k not in _SAMPLERS:
        _SAMPLERS[k] = make_sampler(solver.log_psi, s.L, s.N, 0.5, "corrected")
    smp = _SAMPLERS[k]
    lam = jnp.tile(jnp.array([s.J, s.U, s.N / s.L], dtype=jnp.float32), (chains, 1))
    key = jax.random.PRNGKey(7_000_000 + int(eval_seed))
    k0, k1, key = jax.random.split(key, 3)
    idx = jax.random.randint(k0, (chains, s.N), 0, s.L)
    x = jax.nn.one_hot(idx, s.L, dtype=jnp.int32).sum(axis=1)
    x, acc_b, st_b = smp(params, x, lam, k1, burn * s.L)
    x_start = np.asarray(x)
    ever_moved = np.zeros(chains, bool)
    E, accs, moved, prev = [], [], [], x_start
    configs = set()
    n = samples * length_factor
    for _ in range(n):
        key, kk = jax.random.split(key)
        x, acc, st = smp(params, x, lam, kk, spacing * s.L)
        xs = np.asarray(x)
        ever_moved |= np.any(xs != prev, axis=1)
        prev = xs
        configs.update(map(tuple, xs))
        e = np.asarray(solver.e_loc(params, x, lam)).real
        E.append(e)
        accs.append(st["acceptance_reported"])
        moved.append(st["moved_fraction"])
    E = np.asarray(E)                       # (n, chains)
    nonfinite = int((~np.isfinite(E)).sum())
    chain_means = E.mean(axis=0)
    Emc = float(E.mean())
    sd_between = float(chain_means.std(ddof=1))
    se = sd_between / np.sqrt(chains) if sd_between > 0 and np.isfinite(sd_between) else None
    return dict(eval_seed=int(eval_seed), chains=chains, samples_per_chain=n, burn_moves=burn * s.L, spacing_moves=spacing * s.L,
                E_mc=Emc, se=se, se_naive=float(E.std(ddof=1) / np.sqrt(E.size)), var_eloc=float(E.var()),
                acceptance_reported=float(np.mean(accs)), moved_fraction=float(np.mean(moved)),
                burn_acceptance_reported=float(acc_b), burn_moved_fraction=st_b["moved_fraction"],
                frozen_chains=int((~ever_moved).sum()), distinct_configs=len(configs), nonfinite_local=nonfinite)
