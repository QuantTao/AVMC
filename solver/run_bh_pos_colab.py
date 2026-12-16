
import argparse, time
import numpy as np
import jax, jax.numpy as jnp

from bose_qstage import BosonTransFormer, make_logpsi
from bose_lattice import observables_exact, dim_bosons, enumerate_fock_bosons, build_hamiltonian
import vmc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--N", type=int, default=None)
    ap.add_argument("--J", type=float, default=1.0)
    ap.add_argument("--U", type=float, default=8.0)
    ap.add_argument("--chains", type=int, default=256)
    ap.add_argument("--therm", type=int, default=50, help="thermalisation sweeps in units of L proposals")
    ap.add_argument("--sweeps", type=int, default=6)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--dmodel", type=int, default=32)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--shift", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exact_eval", action="store_true",
                    help="evaluate the neural-state energy over the full fixed-N basis")
    ap.add_argument("--exact_batch", type=int, default=2048,
                    help="basis states per neural-network batch during --exact_eval")
    ap.add_argument("--exact_every", type=int, default=50,
                    help="report exact neural-state energy every this many training steps")
    a = ap.parse_args()

    L = a.L
    N = a.N if a.N is not None else L

    print(f"\nposition-space NNVMC | L={L} N={N} J={a.J} U={a.U}")
    print(f"fixed-N Hilbert dimension = {dim_bosons(L, N)}")

    ex = observables_exact(L, N, a.J, a.U)
    print(f"ED: E0={ex['E0']:.8f}  <n(n-1)>={ex['dbl_occ']:.6f}  "
          f"f_c={ex['condensate_fraction']:.6f}")

    model = BosonTransFormer(
        n_sites=L,
        n_max=N,
        d_model=a.dmodel,
        depth=a.depth,
        n_heads=a.heads,
        mlp_dims=(a.mlp,),
        complex_out=False,
        embed_mode="table",
        reference=False,
    )
    log_psi = make_logpsi(model, L)

    key = jax.random.PRNGKey(a.seed)
    key, k_init, k_cfg = jax.random.split(key, 3)

    lam = jnp.tile(
        jnp.array([a.J, a.U, N / L], dtype=jnp.float32),
        (a.chains, 1)
    )

    x = vmc.init_configs(k_cfg, a.chains, L, N)
    p = model.init(k_init, x, lam, train=False)

    nparams = sum(v.size for v in jax.tree.leaves(p))
    print(f"ansatz: {nparams} parameters")

    sweep = vmc.make_sampler(log_psi, L, n_max=N)
    e_loc = vmc.make_local_energy(log_psi, L, a.J, a.U)
    step = vmc.make_minsr_step(log_psi, e_loc, lam, diag_shift=a.shift)

    # Thermalise before first optimisation update.
    key, ks = jax.random.split(key)
    x, acc = sweep(p, x, lam, ks, a.therm * L)
    print(f"thermalisation acceptance = {float(acc):.3f}")
    print(f"particle-number check: {bool(jnp.all(jnp.sum(x, axis=1) == N))}")

    # Optional exact variational energy evaluator.
    #
    # IMPORTANT: keep H sparse.  At L=N=10 the fixed-N Hilbert space has
    # 92,378 states, so densifying H would require ~31.8 GiB even in float32.
    # We also evaluate log(psi) in chunks so the transformer never sees the
    # entire Hilbert space in one GPU batch.
    if a.exact_eval:
        if a.exact_batch <= 0:
            raise ValueError("--exact_batch must be positive")
        if a.exact_every <= 0:
            raise ValueError("--exact_every must be positive")

        basis = np.asarray(enumerate_fock_bosons(L, N), dtype=np.int32)
        H_sparse, _, _ = build_hamiltonian(L, N, a.J, a.U)
        H_sparse = H_sparse.tocsr()
        lam_one = jnp.array([a.J, a.U, N / L], dtype=jnp.float32)

        @jax.jit
        def eval_logpsi_chunk(params, xb_chunk, lam_chunk):
            return log_psi(params, xb_chunk, lam_chunk)

        def exact_var_energy(params):
            """Exact <psi|H|psi>/<psi|psi> without ever densifying H."""
            lp_parts = []
            D = len(basis)

            for start in range(0, D, a.exact_batch):
                stop = min(start + a.exact_batch, D)
                xb_chunk = jnp.asarray(basis[start:stop])
                lam_chunk = jnp.broadcast_to(lam_one, (stop - start, 3))
                lp_chunk = eval_logpsi_chunk(params, xb_chunk, lam_chunk)
                lp_parts.append(np.asarray(jax.device_get(lp_chunk)))

            lp = np.concatenate(lp_parts)

            # A single global shift keeps exp(log psi) numerically stable while
            # leaving the normalized variational energy unchanged.
            lp = lp - np.max(lp.real)
            psi = np.exp(lp).astype(np.complex128, copy=False)

            Hpsi = H_sparse @ psi
            num = np.vdot(psi, Hpsi).real
            den = np.vdot(psi, psi).real
            return float(num / den)

        print(f"exact evaluator: sparse H with {H_sparse.nnz} nonzeros; "
              f"NN batch size = {a.exact_batch}")
    else:
        exact_var_energy = None

    print("\ntraining")
    t0 = time.time()

    for it in range(a.steps):
        key, ks = jax.random.split(key)
        x, acc = sweep(p, x, lam, ks, a.sweeps * L)

        # cosine decay, with a small nonzero floor
        lr_t = a.lr * (0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * it / a.steps)))
        p, E, V = step(p, x, lr_t)

        if it % 10 == 0 or it == a.steps - 1:
            rel = (float(E) - ex["E0"]) / abs(ex["E0"])
            msg = (f"it {it:4d}  E_MC={float(E):11.6f}  "
                   f"sigma2={float(V):10.5f}  rel.err={rel:+.3e}  "
                   f"acc={float(acc):.3f}")
            if (exact_var_energy is not None and
                    (it % a.exact_every == 0 or it == a.steps - 1)):
                Etrue = exact_var_energy(p)
                msg += f"  E_exact(theta)={Etrue:11.6f}"
            print(msg)

    print(f"\noptimisation: {time.time() - t0:.1f}s")

    # Better final MC estimate using more post-training samples.
    Es = []
    accs = []
    for _ in range(50):
        key, ks = jax.random.split(key)
        x, acc = sweep(p, x, lam, ks, 4 * a.sweeps * L)
        Es.append(np.asarray(e_loc(p, x, lam)))
        accs.append(float(acc))

    Es = np.concatenate(Es)
    E_final = float(Es.mean())
    E_err = float(Es.std(ddof=1) / np.sqrt(Es.size))

    print("\n===== FINAL =====")
    print(f"VMC energy = {E_final:.8f} +/- {E_err:.2e}")
    print(f"ED  energy = {ex['E0']:.8f}")
    print(f"|E_VMC-E_ED| = {abs(E_final - ex['E0']):.3e}")
    print(f"mean acceptance = {np.mean(accs):.3f}")

    if exact_var_energy is not None:
        Etrue = float(exact_var_energy(p))
        print(f"exact energy of final neural state = {Etrue:.8f}")
        print(f"exact neural-state gap to ED = {Etrue - ex['E0']:+.3e}")

if __name__ == "__main__":
    main()
