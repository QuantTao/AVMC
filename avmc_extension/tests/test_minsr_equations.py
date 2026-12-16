"""replay/minsr.py vs. Chen & Heyl (Nat. Phys. 2024) Eqs. (1)-(3), (9) and the ridge actually used.

Checks, on a real L=N=6 batch at initial weights:
 1. tangent/target equal O_bar = (O - <O>)/sqrt(Ns) and eps_bar = (E - <E>)/sqrt(Ns) (dtau absorbed in lr)
 2. direction = O_bar^T (T + r I)^{-1} eps_bar with r = shift*tr(T)/Ns  (Tikhonov, NOT the paper's pinv)
 3. the centered T has the all-ones null vector, so rank(T) <= Ns-1 by construction (F3 premise)
 4. with r -> 0 the regularized solution approaches the pseudo-inverse (minimum-norm) solution on range(T)
"""
import numpy as np


def _setup():
    import jax
    from faultlab.lab import LabConfig
    from avmc_extension.src.fault_lab.engine import Engine, ExtConfig
    eng = Engine(ExtConfig(lab=LabConfig(U=8.0, seed=81)))
    st = eng.init_state()
    x, _ = eng.sampler(st["params"], st["x"], eng.lam, jax.random.PRNGKey(5), 24)
    e = eng.local(st["params"], x, eng.lam)
    return eng, st["params"], x, e


def test_minsr_matches_paper_equations():
    import jax
    import replay.minsr as M
    eng, params, x, e = _setup()
    n = len(x)
    step = M.make_step(eng.wave, eng.lam, 0.01, False)
    _, m = step(params, x, 1.0, e)
    O, b = (np.asarray(a, np.float64) for a in eng.tangent_target(params, x, e))
    # (1) definitions
    raw = O * np.sqrt(n) + 0  # centered*sqrt(n)
    assert np.allclose(raw.mean(0), 0, atol=1e-5)
    assert np.allclose(b, (np.asarray(e).real - np.asarray(e).real.mean()) / np.sqrt(n), atol=1e-5)
    # (2) Tikhonov-regularized minSR direction
    Tm = O @ O.T
    r = 0.01 * np.trace(Tm) / n
    d = O.T @ np.linalg.solve(Tm + r * np.eye(n), b)
    assert np.isclose(float(m["ridge"]), r, rtol=1e-4)
    assert np.isclose(float(m["direction_norm"]), np.linalg.norm(d), rtol=2e-3)
    # (3) centering null vector
    assert np.linalg.norm(Tm @ np.ones(n)) < 1e-6 * np.trace(Tm)
    assert np.linalg.matrix_rank(Tm, tol=1e-10 * np.linalg.eigvalsh(Tm)[-1]) <= n - 1
    # (4) ridge -> 0 approaches pseudo-inverse on range(T)
    w, V = np.linalg.eigh(Tm)
    keep = w > 1e-10 * w[-1]
    d_pinv = O.T @ (V[:, keep] @ ((V[:, keep].T @ b) / w[keep]))
    d_small = O.T @ np.linalg.solve(Tm + 1e-9 * np.trace(Tm) / n * np.eye(n), b)
    assert np.linalg.norm(d_small - d_pinv) / np.linalg.norm(d_pinv) < 1e-3


def test_lab_step_equals_replay_minsr_at_defaults():
    import replay.minsr as M
    eng, params, x, e = _setup()
    _, a = M.make_step(eng.wave, eng.lam, 0.01, False)(params, x, 0.01, e)
    _, b = eng.fl_step(params, x, 0.01, e)
    for k in ["direction_norm", "metric_trace", "ridge", "rhs_norm"]:
        assert float(a[k]) == float(b[k]), k
