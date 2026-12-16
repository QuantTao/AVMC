"""
Momentum-space NNVMC for the Bose-Hubbard ring.

Configurations are k-occupations n_k with sum n_k = N and total momentum
K = sum_k m_k n_k (mod L) held fixed -- an EXACT symmetry projection, since
every Metropolis move is a pair scatter (k1,k2) -> (k1+q, k2-q).

Kinetic energy is diagonal. Off-diagonal connections come from the quartic
interaction: M = L^3 index triples (k1,k2,q), masked down to the ones with
n_{k1}, n_{k2} > 0.
"""
import functools
import numpy as np
import jax, jax.numpy as jnp


def eps_k_jnp(L, J):
    return -2.0 * J * jnp.cos(2 * jnp.pi * jnp.arange(L) / L)


def scatter_tables(L, use_symmetry=True):
    """(k1,k2,q) triples plus multiplicity. k1<=k2 halves the cost."""
    k1, k2, q = [], [], []
    w = []
    for a in range(L):
        for b in range(L):
            if use_symmetry and b < a:
                continue
            for c in range(L):
                k1.append(a); k2.append(b); q.append(c)
                w.append(2.0 if (use_symmetry and b > a) else 1.0)
    return (jnp.array(k1), jnp.array(k2), jnp.array(q),
            jnp.array(w, dtype=jnp.float32))


def _pair_scatter(x, K1, K2, Q, L):
    """
    x:(C,L) int -> (y:(C,M,L), amp:(C,M)) for b*_{k1+q} b*_{k2-q} b_{k2} b_{k1}.
    Applied right-to-left with sequential occupation bookkeeping.
    """
    M = K1.shape[0]
    K3 = (K2 - Q) % L
    K4 = (K1 + Q) % L
    e1 = jax.nn.one_hot(K1, L, dtype=x.dtype)[None]      # (1,M,L)
    e2 = jax.nn.one_hot(K2, L, dtype=x.dtype)[None]
    e3 = jax.nn.one_hot(K3, L, dtype=x.dtype)[None]
    e4 = jax.nn.one_hot(K4, L, dtype=x.dtype)[None]

    m = jnp.broadcast_to(x[:, None, :], (x.shape[0], M, L))

    def get(arr, idx):
        return jnp.take_along_axis(arr, idx[None, :, None], axis=2)[..., 0]

    v1 = get(m, K1).astype(jnp.float32)
    m = m - e1
    v2 = get(m, K2).astype(jnp.float32)
    m = m - e2
    v3 = get(m, K3).astype(jnp.float32) + 1.0
    m = m + e3
    v4 = get(m, K4).astype(jnp.float32) + 1.0
    y = m + e4

    ok = (v1 > 0) & (v2 > 0)
    amp = jnp.where(ok, jnp.sqrt(jnp.abs(v1 * v2 * v3 * v4)), 0.0)
    y = jnp.where(ok[:, :, None], y, x[:, None, :])
    return y, amp


def make_local_energy_k(log_psi, L, J, U, use_symmetry=True):
    K1, K2, Q, W = scatter_tables(L, use_symmetry)
    e = eps_k_jnp(L, J)

    @jax.jit
    def e_loc(p, x, lam):
        lp_x = log_psi(p, x, lam)
        kin = jnp.sum(x.astype(jnp.float32) * e[None, :], axis=1)   # DIAGONAL
        y, amp = _pair_scatter(x, K1, K2, Q, L)
        C, M, _ = y.shape
        lam_k = jnp.repeat(lam, M, axis=0)
        lp_y = log_psi(p, y.reshape(C * M, L), lam_k).reshape(C, M)
        d = lp_y - lp_x[:, None]
        # keep the PHASE: the k-space ground state is signed, and dropping the
        # sign turns the energy into sum|.|, whose minimum is the condensate
        ratio = jnp.exp(jnp.clip(d.real, -15.0, 15.0)) * jnp.exp(1j * d.imag)
        inter = (U / (2.0 * L)) * jnp.sum(W[None, :] * amp * ratio, axis=1)
        return kin + inter

    @jax.jit
    def e_split(p, x, lam):
        """(kinetic, interaction) separately -- gives <n_j(n_j-1)> for free."""
        lp_x = log_psi(p, x, lam)
        kin = jnp.sum(x.astype(jnp.float32) * e[None, :], axis=1)
        y, amp = _pair_scatter(x, K1, K2, Q, L)
        C, M, _ = y.shape
        lam_k = jnp.repeat(lam, M, axis=0)
        lp_y = log_psi(p, y.reshape(C * M, L), lam_k).reshape(C, M)
        d = lp_y - lp_x[:, None]
        # keep the PHASE: the k-space ground state is signed, and dropping the
        # sign turns the energy into sum|.|, whose minimum is the condensate
        ratio = jnp.exp(jnp.clip(d.real, -15.0, 15.0)) * jnp.exp(1j * d.imag)
        inter = (U / (2.0 * L)) * jnp.sum(W[None, :] * amp * ratio, axis=1)
        return kin, inter

    return e_loc, e_split


# --------------------------------------------------------------------------- #
#  K-conserving sampler
# --------------------------------------------------------------------------- #
def make_sampler_k(log_psi, L, N):
    def step(carry, key):
        x, lp, p, lam = carry
        C = x.shape[0]
        k1k, k2k, qk, uk = jax.random.split(key, 4)
        a = jax.random.randint(k1k, (C,), 0, L)
        b = jax.random.randint(k2k, (C,), 0, L)
        q = jax.random.randint(qk, (C,), 0, L)
        c = (b - q) % L
        d = (a + q) % L
        r = jnp.arange(C)

        # sequential occupation check: annihilate a, then b
        y = x.at[r, a].add(-1)
        ok = x[r, a] > 0
        ok = ok & (y[r, b] > 0)
        y = y.at[r, b].add(-1)
        y = y.at[r, c].add(1).at[r, d].add(1)
        y = jnp.where(ok[:, None], y, x)

        lp_y = log_psi(p, y, lam)
        dlp = jnp.clip(2.0 * (lp_y.real - lp.real), -60.0, 60.0)
        acc = (jnp.log(jax.random.uniform(uk, (C,)) + 1e-30) < dlp) & ok
        x = jnp.where(acc[:, None], y, x)
        lp = jnp.where(acc, lp_y, lp)
        return (x, lp, p, lam), acc.mean()

    @functools.partial(jax.jit, static_argnums=(4,))
    def sweep(p, x, lam, key, n_steps):
        lp = log_psi(p, x, lam)
        keys = jax.random.split(key, n_steps)
        (x, lp, _, _), accs = jax.lax.scan(step, (x, lp, p, lam), keys)
        return x, accs.mean()

    return sweep


def init_configs_k(C, L, N):
    """All bosons in the k=0 mode: the non-interacting ground state, K=0."""
    x = np.zeros((C, L), dtype=np.int32)
    x[:, 0] = N
    return jnp.array(x)


def check_conservation(x, L, N):
    xn = np.asarray(x)
    n_ok = np.all(xn.sum(1) == N)
    K = (xn * np.arange(L)[None, :]).sum(1) % L
    return bool(n_ok), np.unique(K)


# --------------------------------------------------------------------------- #
#  Static structure factor  S(q) = [<rho_q rho_-q> - |<rho_q>|^2] / L
#  rho_q = sum_k b*_k b_{k+q}.  rho_q rho_-q is a 4-operator product, applied
#  right-to-left:  b_{k-q}, b*_k, b_{k'+q}, b*_{k'}   -> M = L^2 connections.
# --------------------------------------------------------------------------- #
def _apply_ops(x, ops, L):
    """ops: list of (index_array (M,), sign) applied in order. sign -1 = b, +1 = b*."""
    C = x.shape[0]
    M = ops[0][0].shape[0]
    m = jnp.broadcast_to(x[:, None, :], (C, M, L))
    amp = jnp.ones((C, M), dtype=jnp.float32)
    ok = jnp.ones((C, M), dtype=bool)

    def get(arr, idx):
        return jnp.take_along_axis(arr, idx[None, :, None], axis=2)[..., 0]

    for idx, sign in ops:
        e = jax.nn.one_hot(idx, L, dtype=x.dtype)[None]
        if sign < 0:
            v = get(m, idx).astype(jnp.float32)
            ok = ok & (v > 0)
            amp = amp * jnp.sqrt(jnp.maximum(v, 0.0))
            m = m - e
        else:
            m = m + e
            v = get(m, idx).astype(jnp.float32)
            amp = amp * jnp.sqrt(jnp.maximum(v, 0.0))
    amp = jnp.where(ok, amp, 0.0)
    y = jnp.where(ok[:, :, None], m, x[:, None, :])
    return y, amp


def make_structure_factor(log_psi, L):
    kk, kp = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    kk = jnp.array(kk.ravel()); kp = jnp.array(kp.ravel())

    def sq_for_q(p, x, lam, q):
        ops = [((kk - q) % L, -1), (kk, +1), ((kp + q) % L, -1), (kp, +1)]
        y, amp = _apply_ops(x, ops, L)
        C, M, _ = y.shape
        lp_x = log_psi(p, x, lam)
        lam_k = jnp.repeat(lam, M, axis=0)
        lp_y = log_psi(p, y.reshape(C * M, L), lam_k).reshape(C, M)
        d = lp_y - lp_x[:, None]
        ratio = jnp.exp(jnp.clip(d.real, -15.0, 15.0)) * jnp.exp(1j * d.imag)
        return jnp.sum(amp * ratio, axis=1).real / L      # per-sample estimator

    @jax.jit
    def sq_all(p, x, lam):
        return jnp.stack([sq_for_q(p, x, lam, q) for q in range(L)], axis=1)

    return sq_all


# --------------------------------------------------------------------------- #
#  Occupied-mode sampler with Metropolis-Hastings correction.
#
#  The uniform sampler draws both annihilation modes from all L, so starting
#  from the condensate |N,0,...,0> the probability that BOTH land on an
#  occupied mode is ~1/L^2 (1/9 at L=3, 1/100 at L=10). Almost every proposal
#  is dead before |psi|^2 is even consulted, and it gets worse with L.
#
#  Drawing a, b only from occupied modes makes every proposal valid, but the
#  proposal is no longer symmetric, so the acceptance needs
#      A = min[1, |psi(y)/psi(x)|^2 * q(y->x)/q(x->y)]
#  with q(x->y) = 1/n_occ(x) * 1/n_occ(x - e_a) * 1/(L-1).
#  Reverse move in the same parameterisation is (a',b',q') = (d, c, -q), and
#  q is drawn from {1..L-1} to skip the guaranteed no-op at q=0.
# --------------------------------------------------------------------------- #
def make_sampler_k_occ(log_psi, L, N):
    def pick(key, mask):
        return jax.random.categorical(key, jnp.where(mask, 0.0, -1e30), axis=-1)

    def step(carry, key):
        x, lp, p, lam = carry
        C = x.shape[0]
        ka, kb, kq, ku = jax.random.split(key, 4)
        r = jnp.arange(C)

        occ_x = x > 0
        n_x = occ_x.sum(1)
        a = pick(ka, occ_x)

        x1 = x.at[r, a].add(-1)
        occ_x1 = x1 > 0
        n_x1 = occ_x1.sum(1)
        b = pick(kb, occ_x1)

        q = 1 + jax.random.randint(kq, (C,), 0, L - 1)      # skip q=0 no-op
        c = (b - q) % L
        d = (a + q) % L
        y = x1.at[r, b].add(-1).at[r, c].add(1).at[r, d].add(1)

        # reverse proposal: annihilate d then c
        occ_y = y > 0
        n_y = occ_y.sum(1)
        y1 = y.at[r, d].add(-1)
        n_y1 = (y1 > 0).sum(1)

        log_q = (jnp.log(n_x) + jnp.log(n_x1)
                 - jnp.log(n_y) - jnp.log(n_y1))
        lp_y = log_psi(p, y, lam)
        dlp = jnp.clip(2.0 * (lp_y.real - lp.real) + log_q, -60.0, 60.0)
        acc = jnp.log(jax.random.uniform(ku, (C,)) + 1e-30) < dlp

        moved = jnp.any(y != x, axis=1)          # q = (b-a) mod L is also a no-op
        x = jnp.where(acc[:, None], y, x)
        lp = jnp.where(acc, lp_y, lp)
        return (x, lp, p, lam), jnp.stack([(acc & moved).mean(), moved.mean()])

    @functools.partial(jax.jit, static_argnums=(4,))
    def sweep(p, x, lam, key, n_steps):
        lp = log_psi(p, x, lam)
        keys = jax.random.split(key, n_steps)
        (x, lp, _, _), st = jax.lax.scan(step, (x, lp, p, lam), keys)
        return x, st.mean(0)[0]        # acceptance of GENUINE (non-identity) moves

    return sweep


def init_configs_k_random(key, C, L, N):
    """Spread chains over the K=0 sector instead of starting them all identical."""
    x = jnp.zeros((C, L), dtype=jnp.int32).at[:, 0].set(N)
    sweep_keys = jax.random.split(key, 40)

    def body(xc, k):
        ka, kb, kq = jax.random.split(k, 3)
        r = jnp.arange(C)
        a = jax.random.categorical(ka, jnp.where(xc > 0, 0.0, -1e30), axis=-1)
        x1 = xc.at[r, a].add(-1)
        b = jax.random.categorical(kb, jnp.where(x1 > 0, 0.0, -1e30), axis=-1)
        q = 1 + jax.random.randint(kq, (C,), 0, L - 1)
        y = x1.at[r, b].add(-1).at[r, (b - q) % L].add(1).at[r, (a + q) % L].add(1)
        return y, None

    x, _ = jax.lax.scan(body, x, sweep_keys)
    return x
