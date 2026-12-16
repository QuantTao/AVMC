"""
Full-summation (deterministic) VMC in the Q=0 momentum sector.

The Q=0 sector is small for N<=8, so the variational energy

    E(theta) = <psi_theta| H |psi_theta> / <psi_theta|psi_theta>

can be evaluated by exact summation over the sector. No sampling, no local
energy, no amplitude-ratio blowup -- this isolates ansatz expressivity from
sampler pathologies. Switch to vmc_k.py sampling once L is too large to
enumerate.

H = K + U*V built the same way as prepare_Q0_hamiltonian: act on each ket,
with momentum conservation fixing the second creation mode. O(dim * N^3).
"""
import argparse, time
import numpy as np
import jax, jax.numpy as jnp
import optax

from bose_lattice import enumerate_fock_bosons, ground_state, structure_factor_exact
from bose_qstage import BosonTransFormer, make_logpsi
import vmc_k


def q0_blocks(L, N, t=1.0):
    """Returns (states (D,L), K diagonal (D,), V matrix (D,D)) with H = K + U*V."""
    allst = enumerate_fock_bosons(L, N)
    keep = [tuple(int(v) for v in s) for s in allst
            if int(np.dot(np.arange(L), s) % L) == 0]
    pos = {s: i for i, s in enumerate(keep)}
    D = len(keep)

    eps = -2.0 * t * np.cos(2.0 * np.pi * np.arange(L) / L)
    K = np.array([float(np.dot(eps, s)) for s in keep])

    V = np.zeros((D, D))
    for col, s in enumerate(keep):
        for m4 in range(L):
            if s[m4] == 0:
                continue
            st1 = list(s); a1 = np.sqrt(st1[m4]); st1[m4] -= 1
            for m3 in range(L):
                if st1[m3] == 0:
                    continue
                st2 = list(st1); a2 = a1 * np.sqrt(st2[m3]); st2[m3] -= 1
                for m2 in range(L):
                    m1 = (m3 + m4 - m2) % L      # momentum conservation
                    st3 = list(st2); a3 = a2
                    st3[m2] += 1; a3 *= np.sqrt(st3[m2])
                    st3[m1] += 1; a3 *= np.sqrt(st3[m1])
                    V[pos[tuple(st3)], col] += a3
    V /= 2.0 * L
    return np.array(keep, dtype=np.int32), K, V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--U", type=float, default=8.0)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--dmodel", type=int, default=32)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--mlp", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    L = a.L; N = L

    states, Kdiag, V = q0_blocks(L, N, a.t)
    D = len(states)
    H = np.diag(Kdiag) + a.U * V
    H = 0.5 * (H + H.T)
    E_ed = float(np.linalg.eigvalsh(H)[0])
    print(f"L=N={L}  U/t={a.U}  |  Q=0 sector dim = {D}  |  ED E0 = {E_ed:.8f}")

    Hj = jnp.array(H)
    xs = jnp.array(states)

    model = BosonTransFormer(n_sites=L, n_max=N, d_model=a.dmodel, depth=a.depth,
                             n_heads=a.heads, mlp_dims=(a.mlp,),
                             complex_out=True, embed_mode="continuous",
                             reference=False)
    log_psi = make_logpsi(model, L)

    key = jax.random.PRNGKey(a.seed)
    lam = jnp.tile(jnp.array([a.t, a.U, 1.0], jnp.float32), (D, 1))
    p = model.init(key, xs, lam, train=False)
    print(f"ansatz: {sum(v.size for v in jax.tree.leaves(p))} params")

    def energy(p):
        lp = log_psi(p, xs, lam)
        lp = lp - jnp.max(lp.real)
        psi = jnp.exp(lp)
        num = jnp.vdot(psi, Hj @ psi).real
        den = jnp.vdot(psi, psi).real
        return num / den

    sched = optax.warmup_cosine_decay_schedule(
        init_value=a.lr * 0.1, peak_value=a.lr, warmup_steps=max(1, a.steps // 20),
        decay_steps=a.steps, end_value=a.lr * 1e-3)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    st = tx.init(p)

    @jax.jit
    def step(p, st):
        E, g = jax.value_and_grad(energy)(p)
        upd, st = tx.update(g, st, p)
        return optax.apply_updates(p, upd), st, E

    t0 = time.time()
    for it in range(a.steps):
        p, st, E = step(p, st)
        if it % max(1, a.steps // 10) == 0 or it == a.steps - 1:
            print(f"  it {it:5d}  E={float(E):12.7f}  "
                  f"rel.err={(float(E)-E_ed)/abs(E_ed):+.3e}")
    print(f"training: {time.time()-t0:.1f}s")

    # ---- observables from the converged ansatz ---------------------------- #
    lp = log_psi(p, xs, lam); lp = lp - jnp.max(lp.real)
    psi = np.asarray(jnp.exp(lp)); psi = psi / np.linalg.norm(psi)
    E_var = float(np.real(np.vdot(psi, H @ psi)))

    sq_all = vmc_k.make_structure_factor(log_psi, L)
    est = np.asarray(sq_all(p, xs, lam))
    w = np.abs(psi) ** 2; w = w / w.sum()
    Sq = (w[:, None] * est).sum(0) - np.array([N * N / L] + [0.0] * (L - 1))
    nk = (w[:, None] * states).sum(0)

    _, psir, br, _ = ground_state(L, N, a.t, a.U)
    Sq_ex = structure_factor_exact(psir, br, L)
    # exact ED vector in this sector, for overlap
    wv, vv = np.linalg.eigh(H); ex_vec = vv[:, 0]
    ovl = abs(np.vdot(ex_vec, psi)) / np.linalg.norm(psi)
    qmin = 2 * np.pi / L

    print(f"\n  E_var = {E_var:.8f}   E_ED = {E_ed:.8f}   "
          f"rel.err = {(E_var-E_ed)/abs(E_ed):+.3e}")
    print(f"  |<psi_ED|psi_theta>| = {ovl:.6f}   (infidelity {1-ovl:.2e})")
    print("\n  S(q)")
    print("    m  " + "".join(f"{m:>11d}" for m in range(L)))
    print("   NQS " + "".join(f"{v:>11.6f}" for v in Sq))
    print("   ED  " + "".join(f"{v:>11.6f}" for v in Sq_ex))
    print(f"\n  S(q_min)/q_min^2 :  NQS {Sq[1]/qmin**2:.6f}   "
          f"ED {Sq_ex[1]/qmin**2:.6f}   rel.err {(Sq[1]-Sq_ex[1])/abs(Sq_ex[1]):+.2e}")
    print("\n  n(k)")
    print("   NQS " + "".join(f"{v:>11.6f}" for v in nk))
    return dict(E_var=E_var, E_ed=E_ed, Sq=Sq, Sq_ex=Sq_ex, ovl=ovl)


if __name__ == "__main__":
    main()
