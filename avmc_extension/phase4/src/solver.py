"""Phase IV versioned VMC adapters (VMC-A and VMC-B) with one checkpoint / diagnostics format.

VMC-A  = the Phase II/III AVMC solver: faultlab.lab network + minSR step, solver/vmc.py sampler
         ("old far" proposal that can pick the source site), A cosine cos(pi*s/T), no safeguards,
         a nonfinite step stops the run.
VMC-B  = the enhanced runner run_bh_pos_colab(5)(1).py + vmc.py (Aug 19, corrected far proposal) +
         bose_qstage-9.py: cosine cos(pi*it/(T-1)), retry-with-shrink on nonfinite proposals, and in
         large-U mode (U >= high_u_threshold*J, default 50) an lr cap, a stronger ridge, a 10-step warmup,
         an update-norm projection and the position-space Mott reference.

Native paths call the archived native functions:
  A: faultlab.lab.make_step (the Phase II update, unchanged).
  B: vmc.make_minsr_step from sources/B plus a verbatim copy of the runner's cap_parameter_step.
The sampler is a replica of the native sampler with extra counters (actual moves, null proposals,
invalid proposals, Metropolis rejections). native_check.py proves replica == native and that each
adapter reproduces its native trajectory.

Any non-native control (zero/absolute ridge, pseudo-inverse, SD-normalization fault, cap at a
non-native coupling, ...) uses the faultlab step with that knob, i.e. one shared generic path.
"""
from dataclasses import asdict, dataclass, field, fields, replace
import functools
import json
import math
import time
from pathlib import Path

import numpy as np

from .common import ROOT, clean, load, sha, verify_sources

verify_sources()
import replay.physics  # noqa: F401,E402  (puts solver/ on sys.path; solver/ == sources/A, hash-checked)
import faultlab.lab as FL  # noqa: E402

INF = float("inf")


@dataclass(frozen=True)
class Spec:
    version: str = "B"              # code lineage "A" | "B"
    L: int = 6
    N: int = 6
    J: float = 1.0
    U: float = 8.0
    seed: int = 0
    chains: int = 256
    sweeps: int = 6                 # sampler moves per optimizer step = sweeps*L
    therm: int = 50                 # burn-in moves = therm*L
    p_local: float = 0.5
    sampler: str = "corrected"      # "old_far" (A vmc.py) | "corrected" (B vmc.py)
    width: int = 32
    depth: int = 2
    heads: int = 4
    mlp: int = 64
    lr: float = 0.03
    shift: float = 1e-3             # trace-relative ridge: shift*tr(T)/C
    horizon: int = 500              # schedule length (steps)
    floor: float = 0.05             # cosine floor fraction
    denom: str = "T-1"              # "T" (A) | "T-1" (B)
    warmup: int = 10
    warmup_always: bool = False     # B native: warmup only in large-U mode
    high_u_threshold: float = 50.0  # A: inf (no high-U logic)
    high_u_lr: float = 0.002
    high_u_shift: float = 0.05
    max_step_norm: float = 0.5
    mott_ref: float | None = None   # None = native rule (B: log(U/(sqrt2 J)) in large-U mode; A: 0)
    max_retries: int = 3            # A: 0 (nonfinite step stops the run)
    retry_shrink: float = 0.2
    # ---- controls / injected faults (defaults = native) ----
    ridge_mode: str = "trace"       # "trace" | "zero" (F3 fault)
    abs_ridge: float = 0.0          # absolute ridge floor
    solve: str = "solve"            # "solve" | "pinv" (float64 eigen-cutoff)
    rpinv: float = 1e-12
    sd_normalize: float | None = None   # F6 fault: direction / max(SD(E_loc), value)
    step_cap: float | None = None   # explicit update-norm cap at every U (None = native rule)
    runner: bool = False            # True: reproduce a standalone runner script (key layout, step call, lr expression)

    def __post_init__(self):
        assert self.version in {"A", "B"} and self.sampler in {"old_far", "corrected"}
        assert self.denom in {"T", "T-1"} and self.ridge_mode in {"trace", "zero"} and self.solve in {"solve", "pinv"}
        assert self.chains >= 2 and self.lr > 0 and self.shift >= 0 and 0 <= self.floor < 1
        assert self.width % 2 == 0 and self.width % self.heads == 0

    def to_json(self):
        return clean(asdict(self))

    @staticmethod
    def from_json(d):
        d = {k: (float(v) if v in ("inf", "-inf") else v) for k, v in d.items()}
        return Spec(**d)

    def key(self):
        d = self.to_json()
        if not d.get("runner"):
            d.pop("runner", None)      # keeps run ids of specs created before the runner field existed
        return sha(json.dumps(d, sort_keys=True).encode())[:12]


# --------------------------------------------------------------------------- #
#  Presets
# --------------------------------------------------------------------------- #
def A_native(U, seed, **kw):
    """Phase II AVMC defaults (32 chains, 60 steps, width 24, lr 0.01, shift 0.01)."""
    base = dict(version="A", U=U, seed=seed, chains=32, sweeps=4, therm=30, sampler="old_far", width=24, mlp=48,
                lr=0.01, shift=0.01, horizon=60, denom="T", warmup=0, high_u_threshold=INF, max_retries=0)
    base.update(kw)
    return Spec(**base)


def A_calibrated(U, seed, **kw):
    """VMC-A, resource-calibrated (Phase III): 256 chains, 500-step cosine; everything else Phase II."""
    return A_native(U, seed, **{"chains": 256, "horizon": 500, **kw})


def B_native(U, seed, **kw):
    """VMC-B with its own defaults (runner defaults, 256 chains, 500 steps, high-U threshold 50)."""
    return Spec(**{"version": "B", "U": U, "seed": seed, **kw})


def B_hu32(U, seed, **kw):
    """VMC-B with the high-U safeguards activated from U/J = 32."""
    return B_native(U, seed, **{"high_u_threshold": 32.0, **kw})


def A_runner(U, seed, **kw):
    """VMC-A as the ORIGINAL runner script solver/run_bh_pos_colab.py (5baf...) with solver/vmc.py and
    solver/bose_qstage.py: 256 chains, d_model 32, lr 0.03, shift 1e-3, cos(pi*it/T), no safeguards, old sampler."""
    base = dict(version="A", runner=True, U=U, seed=seed, chains=256, sweeps=6, therm=50, sampler="old_far", width=32, mlp=64,
                lr=0.03, shift=1e-3, horizon=500, denom="T", warmup=0, high_u_threshold=INF, max_retries=0)
    base.update(kw)
    return Spec(**base)


def A_matched(U, seed, **kw):
    """VMC-A code paths with VMC-B's network and base hyperparameters (controlled comparison)."""
    return A_calibrated(U, seed, **{"sweeps": 6, "therm": 50, "width": 32, "mlp": 64, "lr": 0.03, "shift": 1e-3, **kw})


PRESETS = {"A_native": A_native, "A_cal": A_calibrated, "A_runner": A_runner, "B_native": B_native, "B_hu32": B_hu32, "A_matched": A_matched}


def native_reference(spec):
    """The unmodified native spec of the same lineage, resources and system (for labelling controls)."""
    if spec.version == "A":
        ref = A_native(spec.U, spec.seed)
    else:
        ref = B_native(spec.U, spec.seed)
    keep = ("L", "N", "J", "U", "seed")
    return replace(ref, **{k: getattr(spec, k) for k in keep})


def resolve(spec):
    """Effective settings actually used (this is where the threshold logic lives)."""
    large = spec.U >= spec.high_u_threshold * spec.J
    eff_lr = min(spec.lr, spec.high_u_lr) if large else spec.lr
    eff_shift = max(spec.shift, spec.high_u_shift) if large else spec.shift
    if spec.step_cap is not None:
        cap = spec.step_cap
    else:
        cap = spec.max_step_norm if large else INF
    warm = spec.warmup > 0 and (large or spec.warmup_always)
    if spec.mott_ref is not None:
        mott, msrc = float(spec.mott_ref), "explicit"
    elif spec.version == "B" and large:
        mott, msrc = float(np.log(max(spec.U / (np.sqrt(2.0) * spec.J), 1.0))), "automatic large-U"
    else:
        mott, msrc = 0.0, "off"
    plain = (spec.ridge_mode == "trace" and spec.abs_ridge == 0 and spec.solve == "solve" and spec.sd_normalize is None)
    if spec.runner and spec.version == "A" and plain and not math.isfinite(cap):
        path = "A_runner_native"
    elif spec.version == "B" and plain:
        path = "B_native"
    else:
        path = "A_native" if spec.version == "A" else "generic_faultlab"
    return dict(large_u=large, lr=eff_lr, shift=eff_shift, cap=cap, warmup_active=warm, warmup=spec.warmup,
                mott_ref=mott, mott_source=msrc, step_path=path)


# --------------------------------------------------------------------------- #
#  Sampler replica (identical arithmetic/keys to vmc.make_sampler; extra counters)
# --------------------------------------------------------------------------- #
def make_sampler(log_psi, L, n_max, p_local, variant):
    import jax
    import jax.numpy as jnp

    def step(carry, key):
        x, lp, p, lam = carry
        C = x.shape[0]
        k1, k2, k3, k4 = jax.random.split(key, 4)
        src = jax.random.randint(k1, (C,), 0, L)
        if variant == "old_far":
            far = jax.random.randint(k2, (C,), 0, L)
        else:
            far = (src + jax.random.randint(k2, (C,), 1, L)) % L
        near = (src + jnp.where(jax.random.bernoulli(k2, 0.5, (C,)), 1, -1)) % L
        use_local = jax.random.bernoulli(k3, p_local, (C,))
        dst = jnp.where(use_local, near, far)
        n_src = x[jnp.arange(C), src]
        y = x.at[jnp.arange(C), src].add(-1).at[jnp.arange(C), dst].add(1)
        ok = (n_src > 0) & (y.max(axis=1) <= n_max)
        y = jnp.where(ok[:, None], y, x)
        lp_y = log_psi(p, y, lam)
        logratio = 2.0 * (lp_y.real - lp.real)
        acc = (jnp.log(jax.random.uniform(k4, (C,)) + 1e-30) < logratio) & ok
        x = jnp.where(acc[:, None], y, x)
        lp = jnp.where(acc, lp_y, lp)
        null = dst == src
        moved = acc & ~null
        stats = jnp.stack([acc.mean(), moved.mean(), null.mean(), (~(n_src > 0)).mean(), (ok & ~acc).mean()])
        return (x, lp, p, lam), stats

    @functools.partial(jax.jit, static_argnums=(4,))
    def sweep(p, x, lam, key, n_steps):
        x0 = x
        lp = log_psi(p, x, lam)
        keys = jax.random.split(key, n_steps)
        (x, lp, _, _), st = jax.lax.scan(step, (x, lp, p, lam), keys)
        changed = jnp.any(x != x0, axis=1).mean()
        return x, st[:, 0].mean(), st.mean(axis=0), changed

    def run(p, x, lam, key, n_steps):
        x, acc, st, changed = sweep(p, x, lam, key, n_steps)
        st = np.asarray(st)
        return x, acc, dict(acceptance_reported=float(acc), moved_fraction=float(st[1]), null_proposal_fraction=float(st[2]),
                            invalid_proposal_fraction=float(st[3]), mh_rejected_fraction=float(st[4]),
                            chains_changed_fraction=float(changed))
    return run


# --------------------------------------------------------------------------- #
class Solver:
    """Compiled functions for one Spec. State = dict(params, x, key, step, lr_scale, sched)."""

    def __init__(self, spec: Spec):
        import jax
        import jax.numpy as jnp
        from jax.flatten_util import ravel_pytree
        self.spec, s = spec, spec
        self.eff = resolve(spec)
        self.jax, self.jnp = jax, jnp
        self.lab = FL.LabConfig(sites=s.L, particles=s.N, J=s.J, U=s.U, seed=s.seed, steps=s.horizon, chains=s.chains,
                                sweeps=s.sweeps, thermalization=s.therm, p_local=s.p_local, lr=s.lr, shift=self.eff["shift"],
                                ridge_mode=s.ridge_mode, absolute_ridge_floor=s.abs_ridge, energy_sd_floor=s.sd_normalize,
                                norm_cap=(self.eff["cap"] if math.isfinite(self.eff["cap"]) else None),
                                width=s.width, depth=s.depth, heads=s.heads, mlp=s.mlp)
        if s.version == "A":
            self.model = FL.build_model(self.lab)
            self.vmc = load("A", "vmc")
        else:
            bq = load("B", "bose_qstage")
            self.model = bq.BosonTransFormer(n_sites=s.L, n_max=s.N, d_model=s.width, depth=s.depth, n_heads=s.heads,
                                             mlp_dims=(s.mlp,), complex_out=False, embed_mode="table", reference=False)
            self.vmc = load("B", "vmc")
        bq = load(s.version, "bose_qstage")
        base = bq.make_logpsi(self.model, s.L)
        c = self.eff["mott_ref"]
        # VMC-B natively always wraps the network (with c = 0 below the threshold); the extra ops change XLA
        # fusion, so the wrapper is kept for B even at c = 0 to stay bit-identical. VMC-A has no wrapper.
        if c or s.version == "B":
            def log_psi(params, occ, lam_values):
                learned = base(params, occ, lam_values)
                occ_float = occ.astype(jnp.float32)
                doublon_pairs = 0.5 * jnp.sum(occ_float * (occ_float - 1.0), axis=1)
                return learned - c * doublon_pairs
        else:
            log_psi = base
        self.log_psi = log_psi
        self.lam = jnp.tile(jnp.array([s.J, s.U, s.N / s.L], dtype=jnp.float32), (s.chains, 1))
        self.sampler = make_sampler(log_psi, s.L, s.N, s.p_local, s.sampler)
        self.e_loc = self.vmc.make_local_energy(log_psi, s.L, s.J, s.U)
        self.fl_step = FL.make_step(log_psi, self.lam, self.lab)
        if self.eff["step_path"] in ("B_native", "A_runner_native"):
            self.b_step = self.vmc.make_minsr_step(log_psi, self.e_loc, self.lam, diag_shift=self.eff["shift"])
        cap = self.eff["cap"]

        @jax.jit
        def cap_parameter_step(old_params, proposed_params):   # verbatim from the B runner
            delta = jax.tree.map(lambda new, old: new - old, proposed_params, old_params)
            squared_norm = sum(jnp.sum(jnp.square(leaf)) for leaf in jax.tree.leaves(delta))
            raw_norm = jnp.sqrt(squared_norm)
            scale = jnp.minimum(1.0, cap / (raw_norm + 1e-12))
            capped = jax.tree.map(lambda old, change: old + scale * change, old_params, delta)
            return capped, raw_norm, scale
        self.cap_step = cap_parameter_step

        def logpsi_real(p, xi, li):
            return log_psi(p, xi[None], li[None])[0].real

        @jax.jit
        def metric(p, x, eloc):
            C = x.shape[0]
            jac = jax.vmap(jax.grad(logpsi_real), in_axes=(None, 0, 0))(p, x, self.lam)
            O = jnp.concatenate([l.reshape(C, -1) for l in jax.tree.leaves(jac)], axis=1)
            O = (O - O.mean(0, keepdims=True)) / jnp.sqrt(C)
            eps = ((eloc - eloc.mean()) / jnp.sqrt(C)).real
            return O @ O.T, eps, O
        self.metric = metric
        self.ravel = ravel_pytree

    # ------------------------------------------------------------------ #
    def init_state(self):
        jax, s = self.jax, self.spec
        if s.version == "A" and not s.runner:
            key, k_init, k_chains, k_burn = jax.random.split(jax.random.PRNGKey(s.seed), 4)
            x = self.vmc.init_configs(k_chains, s.chains, s.L, s.N)
            params = self.model.init(k_init, x, self.lam, train=False)
            x, _, st = self.sampler(params, x, self.lam, k_burn, s.therm * s.L)
        else:
            key, k_init, k_cfg = jax.random.split(jax.random.PRNGKey(s.seed), 3)
            x = self.vmc.init_configs(k_cfg, s.chains, s.L, s.N)
            params = self.model.init(k_init, x, self.lam, train=False)
            key, ks = jax.random.split(key)
            x, _, st = self.sampler(params, x, self.lam, ks, s.therm * s.L)
        sched = dict(peak=self.eff["lr"], s0=0, H=s.horizon, floor=s.floor, warmup_active=self.eff["warmup_active"],
                     warmup=s.warmup)
        return dict(params=params, x=x, key=key, step=0, lr_scale=1.0, sched=sched, therm_stats=st)

    def n_params(self, params):
        return int(sum(np.size(a) for a in self.jax.tree.leaves(params)))

    def lr_at(self, step, state):
        sc = state["sched"]
        k = step - sc["s0"]
        om = 0.95 if sc["floor"] == 0.05 else 1.0 - sc["floor"]
        warm = 1.0 if not sc["warmup_active"] or sc["warmup"] == 0 else min(1.0, (k + 1) / sc["warmup"])
        if self.spec.denom == "T" and self.spec.runner:     # runner: lr*(0.05 + 0.95*0.5*(1+cos(pi*it/T)))
            H = sc["H"]
            kk = min(k, H)
            val = sc["peak"] * (sc["floor"] + om * 0.5 * (1.0 + np.cos(np.pi * kk / H)))
            return val * warm * state["lr_scale"]
        if self.spec.denom == "T":
            H = sc["H"]
            kk = min(k, H)
            val = sc["peak"] * (sc["floor"] + om * (1 + np.cos(np.pi * kk / H)) / 2)
            if warm != 1.0:
                val = val * warm
            return val * state["lr_scale"]
        Hm = max(sc["H"] - 1, 1)
        kk = min(k, Hm)
        decay = sc["floor"] + om * 0.5 * (1.0 + np.cos(np.pi * kk / Hm))
        return sc["peak"] * decay * warm * state["lr_scale"]

    # ------------------------------------------------------------------ #
    def _propose(self, params, x, lr, eloc):
        """One minSR proposal at learning rate lr. Returns (candidate params, metrics dict, finite flag)."""
        jax, jnp, s, eff = self.jax, self.jnp, self.spec, self.eff
        path = eff["step_path"]
        if path == "A_runner_native":     # runner: p, E, V = step(p, x, lr_t), applied as returned (no checks, no cap)
            proposed, E, V = self.b_step(params, x, lr)[:3]
            finite = bool(np.isfinite(float(E)) and np.isfinite(float(V)) and self._finite(proposed))
            fa, _ = self.ravel(proposed)
            fb, _ = self.ravel(params)
            nrm = float(np.linalg.norm(np.asarray(fa) - np.asarray(fb))) if finite else float("nan")
            ridge = float(eff["shift"]) * float(np.trace(np.asarray(self._T))) / s.chains
            return proposed, dict(path=path, raw_update_norm=nrm, applied_update_norm=nrm, cap_scale=1.0, ridge=ridge), finite
        if path == "B_native":
            proposed, E, V = self.b_step(params, x, lr)[:3]
            finite = bool(np.isfinite(float(E)) and np.isfinite(float(V)) and self._finite(proposed))
            m = dict(path=path)
            if finite:
                capped, raw, scale = self.cap_step(params, proposed)
                finite = self._finite(capped)
                m.update(raw_update_norm=float(raw), cap_scale=float(scale), applied_update_norm=float(raw) * float(scale))
                proposed = capped
            else:
                m.update(raw_update_norm=float("nan"), cap_scale=float("nan"), applied_update_norm=float("nan"))
            m["ridge"] = float(eff["shift"]) * float(np.trace(np.asarray(self._T))) / s.chains if self._T is not None else None
            return proposed, m, finite
        if s.solve == "pinv":
            return self._pinv(params, lr, eloc)
        cand, mm = self.fl_step(params, x, lr, eloc)
        mm = {k: v.item() for k, v in jax.device_get(mm).items()}
        finite = all(not v for k, v in mm.items() if k.startswith("nonfinite_")) and np.isfinite(mm["applied_update_norm"])
        raw = mm["raw_update_norm"]
        m = dict(path=path, raw_update_norm=raw, applied_update_norm=mm["applied_update_norm"], ridge=mm["ridge"],
                 cap_scale=(mm["applied_update_norm"] / raw if raw and np.isfinite(raw) and raw > 0 else 1.0),
                 nonfinite_solve=mm["nonfinite_solve"], nonfinite_direction=mm["nonfinite_direction"])
        return cand, m, finite

    def _pinv(self, params, lr, eloc):
        s, eff = self.spec, self.eff
        O = np.asarray(self._O, np.float64)
        b = np.asarray(self._eps, np.float64)
        Tm = O @ O.T
        w, V = np.linalg.eigh(Tm)
        top = np.abs(w).max() if w.size else 0.0
        cut = s.rpinv * top
        inv = np.where(np.abs(w) >= cut, 1.0 / np.where(w == 0, 1.0, w), 0.0) if top > 0 else np.zeros_like(w)
        d = O.T @ (V @ (inv * (V.T @ b)))
        if s.sd_normalize is not None:
            d = d / max(float(np.std(np.asarray(eloc))), s.sd_normalize)
        nrm = float(np.linalg.norm(d))
        cap = eff["cap"]
        scale = min(1.0, cap / (lr * nrm + 1e-12)) if math.isfinite(cap) else 1.0
        flat, unpack = self.ravel(params)
        delta = (-lr * scale * d).astype(np.float32)
        cand = np.asarray(flat) + delta
        finite = bool(np.isfinite(cand).all())
        return unpack(self.jnp.asarray(cand)), dict(path="pinv64", raw_update_norm=lr * nrm, applied_update_norm=float(np.linalg.norm(delta)),
                                                    cap_scale=scale, ridge=0.0, pinv_kept=int((np.abs(w) >= cut).sum()) if top > 0 else 0), finite

    def _finite(self, tree):
        return all(bool(self.jnp.all(self.jnp.isfinite(l))) for l in self.jax.tree.leaves(tree))

    def _diagnostics(self, params, x, eloc):
        T, eps, O = self.metric(params, x, eloc)
        self._T, self._eps, self._O = T, eps, (O if self.spec.solve == "pinv" else None)
        Tm = np.asarray(T, np.float64)
        b = np.asarray(eps, np.float64)
        out = dict(metric_trace=float("nan"), metric_eig_max=float("nan"), metric_eig_min=float("nan"), metric_rank=None,
                   cond_T_plus_ridge=float("nan"), rhs_norm=float(np.linalg.norm(b)) if np.isfinite(b).all() else float("nan"))
        if np.isfinite(Tm).all():
            ev = np.linalg.eigvalsh(Tm)
            tr = float(np.trace(Tm))
            emax = max(ev[-1], 0.0)
            if self.spec.ridge_mode == "zero":
                ridge = 0.0
            else:
                ridge = self.eff["shift"] * tr / self.spec.chains
            ridge = max(ridge, self.spec.abs_ridge)
            lo = ev[0] + ridge
            out.update(metric_trace=tr, metric_eig_max=float(emax), metric_eig_min=float(ev[0]),
                       metric_rank=int((ev > 1e-6 * max(emax, 1e-300)).sum()),
                       cond_T_plus_ridge=(float((ev[-1] + ridge) / lo) if lo > 0 else float("inf")), ridge_effective=ridge)
        return out

    # ------------------------------------------------------------------ #
    def train(self, state, n_steps, checkpoints=(), ckpt_dir=None, on_step=None, budget=None):
        """Advance `state` by up to n_steps optimizer steps.

        Every attempted proposal (including retries) is counted in `attempted`. A step whose proposals all fail
        ends training (failure dict). checkpoints: absolute step indices at which the PRE-update state is saved.
        Returns (state, rows, failure).
        """
        jax, s, eff = self.jax, self.spec, self.eff
        st = dict(state)
        rows, failure = [], None
        for _ in range(n_steps):
            step = st["step"]
            if ckpt_dir is not None and step in checkpoints:
                self.save(st, Path(ckpt_dir) / f"ckpt_{step:04d}.npz")
            t0 = time.perf_counter()
            params = st["params"]
            key, ks = jax.random.split(st["key"])
            x, acc, smp = self.sampler(params, st["x"], self.lam, ks, s.sweeps * s.L)
            planned = self.lr_at(step, st)
            eloc = self.e_loc(params, x, self.lam)
            ev = np.asarray(eloc)
            xs = np.asarray(x)
            distinct = len(np.unique(xs, axis=0))
            diag = self._diagnostics(params, x, eloc)
            trial = planned
            attempts, ok = 0, False
            for attempt in range(s.max_retries + 1):
                attempts += 1
                cand, m, ok = self._propose(params, x, trial, eloc)
                if ok:
                    break
                if attempt == s.max_retries:
                    break
                trial *= s.retry_shrink
                st["lr_scale"] *= s.retry_shrink
            flat, _ = self.ravel(params)
            pnorm = float(np.linalg.norm(np.asarray(flat)))
            zero_info = bool(distinct <= 1 or not np.isfinite(diag["rhs_norm"]) or diag["rhs_norm"] < 1e-9
                             or not (np.isfinite(diag["metric_trace"]) and diag["metric_trace"] > 1e-12))
            row = dict(step=step, lr_planned=planned, lr_applied=(trial if ok else float("nan")), lr_scale=st["lr_scale"],
                       attempts=attempts, accepted=ok, energy=float(ev.real.mean()), variance=float(ev.real.var()),
                       local_min=float(ev.real.min()), local_max=float(ev.real.max()), distinct_states=distinct,
                       double_occ_batch=float(np.mean(xs * (xs - 1))), unit_filling_batch=float(np.mean(np.all(xs == 1, axis=1))),
                       zero_info=zero_info, param_norm=pnorm, **smp, **diag, **m)
            st["key"], st["x"] = key, x
            if ok:
                st["params"] = cand
                st["step"] = step + 1
            row["wall"] = time.perf_counter() - t0
            rows.append(clean(row))
            if on_step:
                on_step(row)
            if not ok:
                failure = dict(step=step, reason=("nonfinite proposal after %d attempt(s)" % attempts), row=clean(row))
                break
        if ckpt_dir is not None and failure is None and st["step"] in checkpoints:
            self.save(st, Path(ckpt_dir) / f"ckpt_{st['step']:04d}.npz")
        return st, rows, failure

    # ------------------------------------------------------------------ #
    def save(self, st, path):
        from flax import serialization
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pb = serialization.to_bytes(st["params"])
        np.savez_compressed(path, params=np.frombuffer(pb, np.uint8), x=np.asarray(st["x"]), key=np.asarray(st["key"]),
                            step=st["step"], lr_scale=st["lr_scale"], sched=json.dumps(clean(st["sched"])),
                            spec=json.dumps(self.spec.to_json()), params_sha256=sha(pb))
        return sha(pb)

    def load(self, path):
        from flax import serialization
        z = np.load(path)
        template = self.init_template()
        params = serialization.from_bytes(template, z["params"].tobytes())
        return dict(params=params, x=self.jnp.asarray(z["x"]), key=self.jnp.asarray(z["key"]), step=int(z["step"]),
                    lr_scale=float(z["lr_scale"]), sched=json.loads(str(z["sched"])), params_sha256=str(z["params_sha256"]))

    def init_template(self):
        jax, s = self.jax, self.spec
        x = self.vmc.init_configs(jax.random.PRNGKey(0), s.chains, s.L, s.N)
        return self.model.init(jax.random.PRNGKey(1), x, self.lam, train=False)

    def params_sha(self, params):
        from flax import serialization
        return sha(serialization.to_bytes(params))
