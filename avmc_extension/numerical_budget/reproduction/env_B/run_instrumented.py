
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
    ap.add_argument("--high_u_threshold", "--high-u-threshold",
                    type=float, default=50.0,
                    help="activate large-U stabilization at and above this U/J")
    ap.add_argument("--high_u_lr", "--high-u-lr", type=float, default=0.002,
                    help="learning-rate cap in the large-U regime")
    ap.add_argument("--high_u_shift", "--high-u-shift",
                    type=float, default=0.05,
                    help="minimum minSR diagonal shift in the large-U regime")
    ap.add_argument("--mott_ref_strength", "--mott-ref-strength",
                    type=float, default=None,
                    help=("coefficient c in exp[-c/2 sum_i n_i(n_i-1)]; "
                          "default: log(U/(sqrt(2)J)) at large U, otherwise 0"))
    ap.add_argument("--warmup", type=int, default=10,
                    help="linear learning-rate warmup steps")
    ap.add_argument("--max_step_norm", "--max-step-norm", "--max_step",
                    type=float, default=0.5,
                    help="trust-region cap on the norm of one parameter update")
    ap.add_argument("--max_retries", type=int, default=3,
                    help="retries after a non-finite minSR proposal")
    ap.add_argument("--retry_shrink", type=float, default=0.2,
                    help="learning-rate multiplier used after a failed proposal")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exact_eval", action="store_true",
                    help="evaluate the neural-state energy over the full fixed-N basis")
    ap.add_argument("--exact_batch", type=int, default=2048,
                    help="basis states per neural-network batch during --exact_eval")
    ap.add_argument("--exact_every", type=int, default=50,
                    help="report exact neural-state energy every this many training steps")
    a = ap.parse_args()

    if a.lr <= 0 or a.shift <= 0:
        ap.error("--lr and --shift must be positive")
    if a.high_u_lr <= 0 or a.high_u_shift <= 0:
        ap.error("--high_u_lr and --high_u_shift must be positive")
    if a.J <= 0:
        ap.error("--J must be positive")
    if a.mott_ref_strength is not None and a.mott_ref_strength < 0:
        ap.error("--mott_ref_strength must be nonnegative")
    if a.warmup < 0:
        ap.error("--warmup must be nonnegative")
    if a.max_step_norm <= 0:
        ap.error("--max_step_norm must be positive")
    if a.max_retries < 0 or not (0 < a.retry_shrink < 1):
        ap.error("--max_retries must be nonnegative and --retry_shrink in (0,1)")

    L = a.L
    N = a.N if a.N is not None else L

    large_u_mode = a.U >= a.high_u_threshold * a.J
    if large_u_mode:
        effective_lr = min(a.lr, a.high_u_lr)
        effective_shift = max(a.shift, a.high_u_shift)
        effective_max_step_norm = a.max_step_norm
    else:
        effective_lr = a.lr
        effective_shift = a.shift
        effective_max_step_norm = np.inf

    if a.mott_ref_strength is None:
        if large_u_mode:
            # First-order strong-coupling amplitude for one nearest-neighbour
            # doublon-hole excitation is approximately sqrt(2) J / U.
            ratio = max(a.U / (np.sqrt(2.0) * a.J), 1.0)
            mott_ref_strength = np.log(ratio)
        else:
            mott_ref_strength = 0.0
        mott_ref_source = "automatic"
    else:
        mott_ref_strength = a.mott_ref_strength
        mott_ref_source = "user supplied"

    print(f"\nposition-space NNVMC | L={L} N={N} J={a.J} U={a.U}")
    if effective_lr != a.lr or effective_shift != a.shift:
        print(f"large-U stabilization: lr {a.lr:g} -> {effective_lr:g}, "
              f"shift {a.shift:g} -> {effective_shift:g}, "
              f"max_step_norm={a.max_step_norm:g}")
    print(f"position-space Mott reference: c={mott_ref_strength:.6f} "
          f"({mott_ref_source})")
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
    base_log_psi = make_logpsi(model, L)

    def log_psi(params, occ, lam_values):
        """Learned residual multiplied by a position-space Mott reference.

        log psi_ref(n) = -c D(n),
        D(n) = 1/2 sum_i n_i(n_i-1),

        so every on-site boson pair receives an amplitude penalty exp(-c).
        The reference is parameter independent: minSR trains the transformer
        residual, while sampling and local-energy ratios use the full state.
        """
        learned_logpsi = base_log_psi(params, occ, lam_values)
        occ_float = occ.astype(jnp.float32)
        doublon_pairs = 0.5 * jnp.sum(
            occ_float * (occ_float - 1.0), axis=1
        )
        return learned_logpsi - mott_ref_strength * doublon_pairs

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
    step = vmc.make_minsr_step(log_psi, e_loc, lam,
                               diag_shift=effective_shift)

    @jax.jit
    def cap_parameter_step(old_params, proposed_params):
        """Project one minSR parameter update into a Euclidean trust region."""
        delta = jax.tree.map(lambda new, old: new - old,
                             proposed_params, old_params)
        squared_norm = sum(
            jnp.sum(jnp.square(leaf)) for leaf in jax.tree.leaves(delta)
        )
        raw_norm = jnp.sqrt(squared_norm)
        scale = jnp.minimum(
            1.0, effective_max_step_norm / (raw_norm + 1e-12)
        )
        capped = jax.tree.map(
            lambda old, change: old + scale * change, old_params, delta
        )
        return capped, raw_norm, scale

    def tree_is_finite(tree):
        return all(
            bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(tree)
        )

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
    adaptive_lr_scale = 1.0

    for it in range(a.steps):
        # >>> AVMC Phase III instrumentation (weights only; no RNG or numerical change)
        if __import__('os').environ.get('AVMC_SAVE_DIR') and it in (0, 20, 60, 120, 250):
            from flax import serialization as _ser
            open(__import__('os').path.join(__import__('os').environ['AVMC_SAVE_DIR'], f'params_{it:04d}.msgpack'), 'wb').write(_ser.to_bytes(p))
        # <<< instrumentation
        key, ks = jax.random.split(key)
        x, acc = sweep(p, x, lam, ks, a.sweeps * L)

        # Cosine decay with a nonzero floor.  A short warmup prevents the first
        # high-variance batches at large U from receiving the full update.
        decay = 0.05 + 0.95 * 0.5 * (
            1.0 + np.cos(np.pi * it / max(a.steps - 1, 1))
        )
        warmup = (
            1.0
            if (not large_u_mode or a.warmup == 0)
            else min(1.0, (it + 1) / a.warmup)
        )
        planned_lr = effective_lr * decay * warmup * adaptive_lr_scale

        # Never commit a non-finite proposal.  Compatible vmc.py revisions may
        # append diagnostics after (params, energy, variance), so only the first
        # three return values are required here.
        trial_lr = planned_lr
        for attempt in range(a.max_retries + 1):
            step_output = step(p, x, trial_lr)
            if len(step_output) < 3:
                raise RuntimeError("minSR step returned fewer than three values")
            proposed_p, E, V = step_output[:3]
            finite_stats = np.isfinite(float(E)) and np.isfinite(float(V))
            if finite_stats and tree_is_finite(proposed_p):
                proposed_p, raw_step_norm, cap_scale = cap_parameter_step(
                    p, proposed_p
                )
                if tree_is_finite(proposed_p):
                    p = proposed_p
                    break

            if attempt == a.max_retries:
                raise FloatingPointError(
                    f"minSR remained non-finite at iteration {it} after "
                    f"{a.max_retries} retries"
                )
            trial_lr *= a.retry_shrink
            adaptive_lr_scale *= a.retry_shrink
            print(f"it {it:4d}: rejected non-finite update; "
                  f"retrying with lr={trial_lr:.3g}")

        lr_t = trial_lr

        if it % 10 == 0 or it == a.steps - 1:
            rel = (float(E) - ex["E0"]) / abs(ex["E0"])
            msg = (f"it {it:4d}  E_MC={float(E):11.6f}  "
                   f"sigma2={float(V):10.5f}  rel.err={rel:+.3e}  "
                   f"acc={float(acc):.3f}  lr={lr_t:.3g}  "
                   f"step={float(raw_step_norm):.3g}")
            if float(cap_scale) < 0.999:
                msg += f"  [capped x{float(cap_scale):.3g}]"
            if (exact_var_energy is not None and
                    (it % a.exact_every == 0 or it == a.steps - 1)):
                Etrue = exact_var_energy(p)
                msg += f"  E_exact(theta)={Etrue:11.6f}"
            print(msg)

    print(f"\noptimisation: {time.time() - t0:.1f}s")
    # >>> AVMC Phase III instrumentation
    if __import__('os').environ.get('AVMC_SAVE_DIR'):
        from flax import serialization as _ser
        open(__import__('os').path.join(__import__('os').environ['AVMC_SAVE_DIR'], f'params_{a.steps:04d}.msgpack'), 'wb').write(_ser.to_bytes(p))
    # <<< instrumentation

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
