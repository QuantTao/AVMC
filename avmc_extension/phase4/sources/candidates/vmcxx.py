"""
Neural-network VMC for the 1D Bose-Hubbard ring.

Replaces the supervised overlap loss of Q-stage with a variational energy:
  - Metropolis sampling of |psi|^2 restricted to the fixed-N boson sector
  - local energy E_loc(n) = sum_m H_nm psi(m)/psi(n)
  - minSR (Chen-Heyl) natural-gradient update, with plain Adam as a fallback

Only sqrt(n_j (n_i+1)) matrix elements distinguish this from a hardcore/spin
model; everything else is the standard NQS loop.
"""
import functools
import numpy as np
import jax, jax.numpy as jnp
import jax.flatten_util
import optax


# --------------------------------------------------------------------------- #
#  Connection tables (ring geometry, precomputed once)
# --------------------------------------------------------------------------- #
def hop_tables(L):
    """Directed hops b_dst^dag b_src across ring bonds. Returns (src, dst)."""
    src, dst = [], []
    for a in range(L):
        b = (a + 1) % L
        src += [b, a]
        dst += [a, b]
    return jnp.array(src), jnp.array(dst)


def pair_tables(L):
    """All (i,j) for the one-body density matrix <b_i^dag b_j>."""
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    return jnp.array(j.ravel()), jnp.array(i.ravel())   # (src=j, dst=i)


def _moved(x, src, dst, L):
    """x:(C,L) -> y:(C,K,L) with one boson src->dst, plus validity + amplitude."""
    n_src = x[:, src].astype(jnp.float32)              # (C,K)
    n_dst = x[:, dst].astype(jnp.float32)
    amp = jnp.sqrt(n_src * (n_dst + 1.0))
    delta = (jax.nn.one_hot(dst, L, dtype=x.dtype)
             - jax.nn.one_hot(src, L, dtype=x.dtype))[None]   # (1,K,L)
    y = x[:, None, :] + delta
    valid = n_src > 0
    y = jnp.where(valid[:, :, None], y, x[:, None, :])
    amp = jnp.where(valid, amp, 0.0)
    return y, amp


# --------------------------------------------------------------------------- #
#  Sampler
# --------------------------------------------------------------------------- #
def make_sampler(log_psi, L, n_max, p_local=0.5):
    def step(carry, key):
        x, lp, p, lam = carry
        C = x.shape[0]
        k1, k2, k3, k4 = jax.random.split(key, 4)
        src = jax.random.randint(k1, (C,), 0, L)
        far = jax.random.randint(k2, (C,), 0, L)
        near = (src + jnp.where(jax.random.bernoulli(k2, 0.5, (C,)), 1, -1)) % L
        use_local = jax.random.bernoulli(k3, p_local, (C,))
        dst = jnp.where(use_local, near, far)          # symmetric proposal mixture

        n_src = x[jnp.arange(C), src]
        y = x.at[jnp.arange(C), src].add(-1).at[jnp.arange(C), dst].add(1)
        ok = (n_src > 0) & (y.max(axis=1) <= n_max)
        y = jnp.where(ok[:, None], y, x)

        lp_y = log_psi(p, y, lam)
        logratio = 2.0 * (lp_y.real - lp.real)
        acc = (jnp.log(jax.random.uniform(k4, (C,)) + 1e-30) < logratio) & ok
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


def init_configs(key, C, L, N):
    """Start every chain at unit filling, then shuffle a little."""
    base = jnp.full((C, L), N // L, dtype=jnp.int32)
    rem = N - (N // L) * L
    if rem:
        idx = jax.random.randint(key, (C, rem), 0, L)
        base = base.at[jnp.arange(C)[:, None], idx].add(1)
    return base


# --------------------------------------------------------------------------- #
#  Local energy and observables
# --------------------------------------------------------------------------- #
def make_local_energy(log_psi, L, J, U):
    src, dst = hop_tables(L)

    @jax.jit
    def e_loc(p, x, lam):
        lp_x = log_psi(p, x, lam)
        y, amp = _moved(x, src, dst, L)
        C, K, _ = y.shape
        lam_k = jnp.repeat(lam, K, axis=0)
        lp_y = log_psi(p, y.reshape(C * K, L), lam_k).reshape(C, K)
        ratio = jnp.exp(jnp.clip((lp_y - lp_x[:, None]).real, -30.0, 30.0))
        kin = -J * jnp.sum(amp * ratio, axis=1)
        xf = x.astype(jnp.float32)
        pot = 0.5 * U * jnp.sum(xf * (xf - 1.0), axis=1)
        return kin + pot

    return e_loc


def make_obdm(log_psi, L):
    src, dst = pair_tables(L)

    @jax.jit
    def obdm(p, x, lam):
        lp_x = log_psi(p, x, lam)
        y, amp = _moved(x, src, dst, L)
        C, K, _ = y.shape
        lam_k = jnp.repeat(lam, K, axis=0)
        lp_y = log_psi(p, y.reshape(C * K, L), lam_k).reshape(C, K)
        est = amp * jnp.exp(jnp.clip((lp_y - lp_x[:, None]).real, -30.0, 30.0))
        diag = (dst == src)
        est = jnp.where(diag[None, :], x[:, src].astype(jnp.float32), est)
        return jnp.mean(est, axis=0).reshape(L, L).real   # rho[i,j] with i=dst,j=src

    return obdm


# --------------------------------------------------------------------------- #
#  minSR natural-gradient step
# --------------------------------------------------------------------------- #
def make_minsr_step(log_psi, e_loc_fn, lam, diag_shift=1e-3):
    def logpsi_real(p, xi, li):
        return log_psi(p, xi[None], li[None])[0].real

    @jax.jit
    def step(p, x, lr):
        eloc = e_loc_fn(p, x, lam)
        C = x.shape[0]
        eps = (eloc - eloc.mean()) / jnp.sqrt(C)

        jac = jax.vmap(jax.grad(logpsi_real), in_axes=(None, 0, 0))(p, x, lam)
        # leaf order matches ravel_pytree(p), so O.T @ v unravels correctly
        O = jnp.concatenate([l.reshape(C, -1) for l in jax.tree.leaves(jac)], axis=1)
        O = (O - O.mean(0, keepdims=True)) / jnp.sqrt(C)

        T = O @ O.T
        T = T + diag_shift * jnp.trace(T) / C * jnp.eye(C)
        v = jnp.linalg.solve(T, eps)
        dtheta = O.T @ v

        _, unrav_p = jax.flatten_util.ravel_pytree(p)
        upd = unrav_p(-lr * dtheta)
        p = jax.tree.map(lambda a, b: a + b, p, upd)
        return p, eloc.mean().real, eloc.var().real

    return step


def make_adam_step(log_psi, e_loc_fn, lam, tx):
    def loss(p, x, dE):
        lp = log_psi(p, x, lam).real
        return 2.0 * jnp.mean(dE * lp)

    @jax.jit
    def step(p, opt_state, x):
        eloc = e_loc_fn(p, x, lam)
        dE = jax.lax.stop_gradient(eloc - eloc.mean())
        g = jax.grad(loss)(p, x, dE)
        upd, opt_state = tx.update(g, opt_state, p)
        p = optax.apply_updates(p, upd)
        return p, opt_state, eloc.mean().real, eloc.var().real

    return step


def make_minsr_step_complex(log_psi, e_loc_fn, lam, diag_shift=1e-2, max_step=1.0):
    """
    minSR for a COMPLEX log-amplitude. Needed in momentum space: the k-space
    Bose-Hubbard ground state is NOT nodeless (Perron-Frobenius applies to the
    real-space basis only), so the ansatz must carry a sign/phase.

    max_step caps the norm of the APPLIED update (lr * dtheta).  This used to be
    hardcoded to 1.0, which silently discarded lr whenever lr*|dtheta| > 1: the
    applied update was then dtheta/|dtheta|, a unit-norm step independent of the
    learning rate.  The step now returns the uncapped norm lr*|dtheta| so the
    caller can see whether the cap is active; if that diagnostic sits at max_step
    for the whole run, lr is doing nothing and the cap is the real hyperparameter.

        O_ki = d log psi(x_k) / d theta_i      (complex)

    The network parameters theta are real, even though log(psi) is complex.
    Therefore the SR least-squares problem must be solved over real parameter
    increments.  Writing O = Or + i Oi and eps = er + i ei gives

        R = [Or; Oi],  e = [er; ei],
        dtheta = R^T (R R^T + lambda I)^-1 e.

    Solving the complex dual system and taking its real part afterwards is not
    equivalent: it allows an unphysical complex parameter increment inside the
    solve and generally produces the wrong natural-gradient direction.
    """
    def lp_re(p, xi, li):
        return log_psi(p, xi[None], li[None])[0].real

    def lp_im(p, xi, li):
        return log_psi(p, xi[None], li[None])[0].imag

    @jax.jit
    def step(p, x, lr):
        # No nan_to_num: a NaN local energy is a bug (usually an overflowing
        # amplitude ratio), and zeroing it silently biases E toward 0 instead
        # of failing loudly.
        eloc = e_loc_fn(p, x, lam)
        C = x.shape[0]
        jr = jax.vmap(jax.grad(lp_re), in_axes=(None, 0, 0))(p, x, lam)
        ji = jax.vmap(jax.grad(lp_im), in_axes=(None, 0, 0))(p, x, lam)
        Or = jnp.concatenate([l.reshape(C, -1) for l in jax.tree.leaves(jr)], axis=1)
        Oi = jnp.concatenate([l.reshape(C, -1) for l in jax.tree.leaves(ji)], axis=1)
        Or = (Or - Or.mean(0, keepdims=True)) / jnp.sqrt(C)
        Oi = (Oi - Oi.mean(0, keepdims=True)) / jnp.sqrt(C)

        # Realification of the complex tangent problem.  The target contains
        # both Re(E_loc) and Im(E_loc); discarding the latter loses the phase
        # contribution to the energy gradient.
        R = jnp.concatenate([Or, Oi], axis=0)              # (2C, P)
        eps = eloc - eloc.mean()
        target = jnp.concatenate([eps.real, eps.imag]) / jnp.sqrt(C)

        T = R @ R.T
        dual_dim = 2 * C
        scale = jnp.trace(T) / dual_dim
        T = T + diag_shift * (scale + 1e-12) * jnp.eye(dual_dim, dtype=T.dtype)
        v = jnp.linalg.solve(T, target)
        dtheta = R.T @ v
        # trust region: cap the norm of the APPLIED update at max_step
        raw = lr * jnp.linalg.norm(dtheta)
        dtheta = dtheta * jnp.minimum(1.0, max_step / (raw + 1e-12))

        _, unrav_p = jax.flatten_util.ravel_pytree(p)
        upd = unrav_p(-lr * dtheta)
        p = jax.tree.map(lambda a, b: a + b, p, upd)
        return p, eloc.mean().real, eloc.var().real, raw

    return step
