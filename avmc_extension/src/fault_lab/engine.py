"""AVMC Phase II numerical engine (live numerical execution, serial CPU).

Builds on faultlab (unchanged) and the archived solver (unchanged).

* With every extension knob at its default, the parameter update is computed by
  faultlab.lab.make_step itself, so training is identical to faultlab (tested).
* Extension knobs are explicit, controlled interventions:
    solve_mode   "solve" (historical jnp.linalg.solve with ridge) | "pinv" (Chen-Heyl Eq. 22
                 eigenvalue-cutoff pseudo-inverse, float64)
    max_raw_update  trust-region-style rejection: a step whose raw norm lr*|d| exceeds it is
                 rejected (params unchanged) and the lr is halved for the next step.
* Every step records extra float64 diagnostics of the *same* batch: eigen-spectrum of T,
  rank at two tolerances, condition number of T+ridge, residual of the float64 solve,
  float32-vs-float64 direction discrepancy, the effective ridge, and batch provenance
  (content hash of the batch, sampler-key fingerprint, checkpoint hash).
* Snapshots (params, chains, PRNG key, step) are stored for every pre-update step so any
  run can be continued from any valid checkpoint with matched state.
Nonfinite values are kept as the strings 'nan'/'inf'. Nothing is sanitized.
"""
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import replay.physics as P  # noqa: F401 (adds solver/ to sys.path)
import replay.train as T
import faultlab.lab as FL
from faultlab.lab import LabConfig


@dataclass(frozen=True)
class ExtConfig:
    lab: LabConfig = field(default_factory=LabConfig)
    solve_mode: str = "solve"          # "solve" (historical) | "pinv"
    rpinv: float = 1e-12               # Chen-Heyl default relative cutoff
    max_raw_update: float | None = None  # trust-region rejection threshold on lr*|direction|
    rediversify: bool = False          # if the sampled batch has 1 distinct state, replace it by fresh independent chains
    arch: str = "bosontransformer"     # "bosontransformer" (historical) | "mlp" | "jastrow"
    def __post_init__(self):
        if self.solve_mode not in {"solve", "pinv"}:
            raise ValueError("solve_mode")

    def to_json(self):
        d = asdict(self); return d

    @staticmethod
    def from_json(d):
        d = dict(d); lab = LabConfig(**d.pop("lab")); return ExtConfig(lab=lab, **d)

    def with_lab(self, **kw):
        return replace(self, lab=replace(self.lab, **kw))


def sha(b: bytes):
    return hashlib.sha256(b).hexdigest()


def tojson(v):
    if isinstance(v, (np.floating, float)):
        v = float(v); return v if np.isfinite(v) else repr(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


class Engine:
    """Holds compiled functions for one physical system / network (rebuilt per ExtConfig)."""

    def __init__(self, ec: ExtConfig):
        import jax
        from jax import numpy as jnp
        from jax.flatten_util import ravel_pytree
        self.ec, c = ec, ec.lab
        if ec.arch == "bosontransformer":
            self.model, self.wave, self.sampler, self.local = FL.components(c)
        else:
            import vmc
            from bose_qstage import make_logpsi
            from avmc_extension.src.fault_lab.ansatz import build_alt
            self.model = build_alt(ec.arch, c)
            self.wave = make_logpsi(self.model, c.sites)
            self.sampler = vmc.make_sampler(self.wave, c.sites, c.particles, p_local=c.p_local)
            self.local = vmc.make_local_energy(self.wave, c.sites, c.J, c.U)
        self.lam = T.context_rows(c.stock(), c.chains)
        self.fl_step = FL.make_step(self.wave, self.lam, c)
        wave, lam = self.wave, self.lam

        def derivatives(params, x):
            def scalar(p, s, cond):
                return jnp.real(wave(p, s[None], cond[None])[0])
            tree = jax.vmap(jax.grad(scalar), in_axes=(None, 0, 0))(params, x, lam)
            return jnp.concatenate([a.reshape(len(x), -1) for a in jax.tree.leaves(tree)], axis=1)

        @jax.jit
        def tangent_target(params, x, energy):
            n = len(x)
            center = (lambda a: (a - a.mean(axis=0)) / jnp.sqrt(n)) if c.center else (lambda a: a / jnp.sqrt(n))
            return center(derivatives(params, x)), center(energy).real
        self.tangent_target = tangent_target
        self.ravel = lambda p: ravel_pytree(p)
        self._jax = jax

    # ------------------------------------------------------------------ #
    def init_state(self):
        jax, c = self._jax, self.ec.lab
        key, k_init, k_chains, k_burn = jax.random.split(jax.random.PRNGKey(c.seed), 4)
        if c.key_reuse == "all":
            k_init = k_chains = k_burn = key
        x = FL.init_chains(c, k_chains)
        params = self.model.init(k_init, x, self.lam, train=False)
        if c.param_scale != 1.0:
            params = jax.tree.map(lambda a: a * c.param_scale, params)
        x, _ = self.sampler(params, x, self.lam, k_burn, c.thermalization * c.sites)
        return dict(params=params, x=x, key=key, step=0, lr_scale=1.0)

    def lr_at(self, step, total=None):
        c = self.ec.lab
        total = total or c.steps
        if c.schedule == "cosine":
            return c.lr * (0.05 + 0.95 * (1 + np.cos(np.pi * step / total)) / 2)
        return c.lr

    # ------------------------------------------------------------------ #
    def diagnostics(self, params, x, energy, ridge):
        """Float64 linear-algebra audit of the batch actually used in this step."""
        tan, tgt = self.tangent_target(params, x, energy)
        O = np.asarray(tan, np.float64); b = np.asarray(tgt, np.float64)
        out = {}
        if not (np.isfinite(O).all() and np.isfinite(b).all()):
            return dict(diag_nonfinite_inputs=True), None
        Tm = O @ O.T
        ev = np.linalg.eigvalsh(Tm)
        emax = max(ev[-1], 0.0)
        r = float(ridge) if np.isfinite(ridge) else np.nan
        out.update(diag_nonfinite_inputs=False, T64_trace=float(np.trace(Tm)), T64_eig_max=float(emax),
                   T64_eig_min=float(ev[0]), T64_rank_rel1e6=int((ev > 1e-6 * max(emax, 1e-300)).sum()),
                   T64_rank_rel1e12=int((ev > 1e-12 * max(emax, 1e-300)).sum()), rhs64_norm=float(np.linalg.norm(b)),
                   ridge_effective=r)
        # rhs component in the null space of T (centering null vector etc.)
        w, V = np.linalg.eigh(Tm)
        null = w <= 1e-12 * max(emax, 1e-300)
        out["rhs_null_fraction"] = float(np.linalg.norm(V[:, null].T @ b) / max(np.linalg.norm(b), 1e-300)) if null.any() else 0.0
        A = Tm + (r if np.isfinite(r) else 0.0) * np.eye(len(Tm))
        cond = np.linalg.cond(A)
        out["cond_T_plus_ridge"] = float(cond) if np.isfinite(cond) else "inf"
        try:
            d64 = np.linalg.solve(A, b)
            res = np.linalg.norm(A @ d64 - b) / max(np.linalg.norm(b), 1e-300)
            out["solve64_residual_rel"] = float(res)
            out["direction64_norm"] = float(np.linalg.norm(O.T @ d64))
        except np.linalg.LinAlgError:
            out["solve64_residual_rel"] = "singular"; out["direction64_norm"] = "singular"
        return out, (O, b, w, V)

    def pinv_direction(self, O, b, w, V):
        cut = self.ec.rpinv * abs(w).max()
        inv = np.where(np.abs(w) >= cut, 1.0 / np.where(w == 0, 1.0, w), 0.0) if abs(w).max() > 0 else np.zeros_like(w)
        dual = V @ (inv * (V.T @ b))
        resid = np.linalg.norm(O @ (O.T @ dual) - b) / max(np.linalg.norm(b), 1e-300)
        return O.T @ dual, float(resid), int((np.abs(w) >= cut).sum()) if abs(w).max() > 0 else 0

    # ------------------------------------------------------------------ #
    def run(self, folder, state=None, n_steps=None, total_steps=None, tag="", stop_on_nonfinite=True,
            snapshot_every=1):
        """Train from `state` (or a fresh init) and write a faultlab-compatible run folder."""
        import jax
        from flax import serialization
        ec, c = self.ec, self.ec.lab
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
        (folder / "lab_config.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
        (folder / "ext_config.json").write_text(json.dumps(ec.to_json(), indent=2) + "\n")
        t0 = time.perf_counter()
        st = dict(state) if state is not None else self.init_state()
        start = st["step"]
        n_steps = n_steps if n_steps is not None else c.steps - start
        params, x, key, lr_scale = st["params"], st["x"], st["key"], st.get("lr_scale", 1.0)
        rows, snaps, failure = [], {}, None
        fixed_key = jax.random.split(key)[1]
        last_finite = params
        for step in range(start, start + n_steps):
            if step % snapshot_every == 0:
                snaps[step] = dict(params=serialization.to_bytes(params), x=np.asarray(x), key=np.asarray(key), lr_scale=lr_scale)
            pre_key = np.asarray(key).tobytes()
            if c.key_reuse == "none":
                key, k_sample = jax.random.split(key)
            else:
                k_sample = fixed_key
            x, acceptance = self.sampler(params, x, self.lam, k_sample, c.sweeps * c.sites)
            rediversified = False
            if ec.rediversify and len(np.unique(np.asarray(x), axis=0)) <= 1:
                x, _prov = self.fresh_chains(params, 2_000_000 + 1000 * c.seed + step)
                rediversified = True
            lr = self.lr_at(step, total_steps) * lr_scale
            eloc = self.local(params, x, self.lam)
            candidate, m = self.fl_step(params, x, lr, eloc)
            m = {k: v.item() for k, v in jax.device_get(m).items()}
            observed = np.asarray(eloc)
            ckpt_hash = sha(serialization.to_bytes(params))
            diag, la = self.diagnostics(params, x, eloc, m["ridge"])
            applied = "historical_solve"
            if ec.solve_mode == "pinv" and la is not None:
                O, b, w, V = la
                d, resid, kept = self.pinv_direction(O, b, w, V)
                if c.energy_sd_floor is not None:
                    d = d / max(float(np.std(observed)), c.energy_sd_floor)
                nrm = float(np.linalg.norm(d))
                scale = min(1.0, c.norm_cap / (lr * nrm + 1e-12)) if c.norm_cap is not None else 1.0
                flat, unpack = self.ravel(params)
                delta = (-lr * scale * d).astype(np.float32)
                cand_flat = np.asarray(flat) + delta
                candidate = unpack(cand_flat)
                m.update(direction_norm=nrm, raw_update_norm=lr * nrm, applied_update_norm=float(np.linalg.norm(delta)),
                         nonfinite_solve=int((~np.isfinite(d)).sum()), nonfinite_direction=int((~np.isfinite(d)).sum()),
                         nonfinite_weights=int((~np.isfinite(cand_flat)).sum()), ridge=0.0)
                diag.update(pinv_residual_rel=resid, pinv_kept_modes=kept)
                applied = "pinv64"
            rejected = False
            if ec.max_raw_update is not None and np.isfinite(m["raw_update_norm"]) and m["raw_update_norm"] > ec.max_raw_update:
                rejected = True
            row = dict(pre_update_index=step, learning_rate=float(lr), acceptance=float(acceptance),
                       distinct_states=len(np.unique(np.asarray(x), axis=0)),
                       energy=float(observed.real.mean()), variance=float(observed.var()),
                       local_real_min=float(observed.real.min()), local_real_max=float(observed.real.max()),
                       local_abs_max=float(np.abs(observed).max()),
                       double_occ_batch=float(np.mean(np.asarray(x) * (np.asarray(x) - 1))),
                       **m, **diag, solve_applied=applied, step_rejected=rejected, rediversified=rediversified,
                       batch_sha256=sha(np.ascontiguousarray(np.asarray(x)).tobytes()),
                       sampler_key_sha256=sha(pre_key)[:16], checkpoint_sha256=ckpt_hash)
            row = {k: tojson(v) for k, v in row.items()}
            rows.append(row)
            core = set(m) | {"energy", "variance", "local_real_min", "local_real_max", "local_abs_max", "acceptance"}
            # Only calculation quantities define a failure; float64 diagnostics (e.g. cond = inf for a
            # singular T under a pseudo-inverse) are reported but do not stop the run.
            nonfinite = any(isinstance(row.get(k), str) and row[k] in {"nan", "inf", "-inf"} for k in core) or any(
                v for k, v in m.items() if k.startswith("nonfinite_"))
            if nonfinite:
                failure = dict(step=step, stage="training", measurements=row)
                if stop_on_nonfinite:
                    break
            if rejected:
                lr_scale *= 0.5
                continue
            params = candidate
            last_finite = params
        final_state = dict(params=last_finite, x=x, key=key, step=step + 1 if failure is None else step, lr_scale=lr_scale)
        with (folder / "training.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        content = serialization.to_bytes(last_finite)
        (folder / "checkpoint.msgpack").write_bytes(content)
        np.savez_compressed(folder / "snapshots.npz", **{f"s{k}_{n}": (np.frombuffer(v[n], np.uint8) if n == "params" else np.asarray(v[n]))
                                                         for k, v in snaps.items() for n in ("params", "x", "key", "lr_scale")})
        info = {"checkpoint": sha(content), "wall_seconds": time.perf_counter() - t0, "failure": failure,
                "checkpoint_is": "pre-failure weights" if failure else "final weights", "start_step": start,
                "steps_executed": len(rows), "tag": tag, "n_params": int(sum(np.size(a) for a in jax.tree.leaves(last_finite))),
                "jax_version": jax.__version__, "precision": "float32 network/solve; float64 diagnostics"}
        (folder / "run.json").write_text(json.dumps(info, indent=2) + "\n")
        return info, rows, final_state

    def load_snapshot(self, folder, step):
        import jax
        from flax import serialization
        z = np.load(Path(folder) / "snapshots.npz")
        template = self.init_state()["params"]
        params = serialization.from_bytes(template, z[f"s{step}_params"].tobytes())
        key = jax.numpy.asarray(z[f"s{step}_key"])
        return dict(params=params, x=jax.numpy.asarray(z[f"s{step}_x"]), key=key, step=step,
                    lr_scale=float(z[f"s{step}_lr_scale"]))

    # ------------------------------------------------------------------ #
    def probe(self, params, x, energy=None):
        """One-step measurement at frozen weights on batch x (no parameter change)."""
        import jax
        c = self.ec.lab
        eloc = self.local(params, x, self.lam) if energy is None else energy
        lr = self.lr_at(0)
        _, m = self.fl_step(params, x, lr, eloc)
        m = {k: v.item() for k, v in jax.device_get(m).items()}
        diag, la = self.diagnostics(params, x, eloc, m["ridge"])
        if self.ec.solve_mode == "pinv" and la is not None:
            d, resid, kept = self.pinv_direction(*la)
            m.update(direction_norm=float(np.linalg.norm(d)), raw_update_norm=lr * float(np.linalg.norm(d)),
                     applied_update_norm=lr * float(np.linalg.norm(d)), nonfinite_solve=int((~np.isfinite(d)).sum()),
                     nonfinite_direction=int((~np.isfinite(d)).sum()), ridge=0.0)
            diag.update(pinv_residual_rel=resid, pinv_kept_modes=kept)
        obs = np.asarray(eloc)
        row = dict(distinct_states=len(np.unique(np.asarray(x), axis=0)), energy=float(obs.real.mean()),
                   variance=float(obs.var()), local_abs_max=float(np.abs(obs).max()), **m, **diag,
                   batch_sha256=sha(np.ascontiguousarray(np.asarray(x)).tobytes()))
        return {k: tojson(v) for k, v in row.items()}

    def fresh_chains(self, params, evidence_seed, burn_factor=1, chain_init="random"):
        """Genuinely independent batch: new PRNG stream, new random chain starts, fresh burn-in."""
        import jax
        c = self.ec.lab
        key = jax.random.PRNGKey(10**6 + evidence_seed)
        k1, k2, k3 = jax.random.split(key, 3)
        if chain_init == "random":
            idx = jax.random.randint(k1, (c.chains, c.particles), 0, c.sites)
            x = jax.nn.one_hot(idx, c.sites, dtype=jax.numpy.int32).sum(axis=1)
        else:
            x = FL.init_chains(c, k1)
        x, acc_burn = self.sampler(params, x, self.lam, k2, burn_factor * c.thermalization * c.sites)
        x, acc = self.sampler(params, x, self.lam, k3, c.sweeps * c.sites)
        return x, dict(evidence_seed=evidence_seed, key_provenance=f"PRNGKey(1000000+{evidence_seed})",
                       chain_init=chain_init, burn_moves=burn_factor * c.thermalization * c.sites,
                       acceptance=float(acc))


# ---------------------------------------------------------------------- #
#  Exact (private) physics of a checkpoint
# ---------------------------------------------------------------------- #
def exact_observables(lab: LabConfig, wave, params):
    """Exact enumeration: energy, variance, p(unit filling), mean n(n-1), var(n_i), condensate fraction."""
    stock = lab.stock()
    p, logpsi = T.enumerate_checkpoint(stock, wave, params)
    out = {}
    if not np.isfinite(logpsi).all():
        return dict(exact_nonfinite=True)
    psi, energy, var = P.exact_state(p, logpsi)
    prob = np.abs(psi) ** 2
    S = p.states.astype(float)
    out.update(exact_nonfinite=False, E_full=energy, full_variance=var,
               double_occ=float(prob @ (S * (S - 1)).sum(1) / lab.sites),
               occ_fluct=float(prob @ ((S - lab.particles / lab.sites) ** 2).mean(1)),
               max_config_prob=float(prob.max()))
    if lab.particles == lab.sites:
        unit = np.all(p.states == 1, axis=1)
        out["p_unit_filling"] = float(prob[unit].sum())
    # one-body density matrix rho_ij = <b_i^dag b_j>
    import bose_lattice
    lookup = bose_lattice.index_map(p.states)
    L = lab.sites
    rho = np.zeros((L, L))
    for idx, s in enumerate(p.states):
        if prob[idx] == 0:
            continue
        for j in range(L):
            if s[j] == 0:
                continue
            for i in range(L):
                if i == j:
                    rho[i, i] += prob[idx] * s[i]; continue
                t = s.copy(); t[j] -= 1; t[i] += 1
                k = lookup.get(tuple(t))
                if k is not None:
                    rho[i, j] += np.conj(psi[k]) * psi[idx] * np.sqrt(s[j] * (s[i] + 1)).real
    out["condensate_fraction"] = float(np.linalg.eigvalsh(rho)[-1] / lab.particles)
    return out


_ED = {}
def ed(lab: LabConfig):
    k = (lab.sites, lab.particles, lab.J, lab.U)
    if k not in _ED:
        from scipy.sparse.linalg import eigsh
        p = P.problem("position", lab.sites, lab.particles, lab.J, lab.U, None)
        w, v = eigsh(p.H, k=1, which="SA", v0=np.random.default_rng(834).normal(size=len(p.states)), tol=1e-12)
        psi = v[:, 0] * np.sign(v[:, 0].sum())
        prob = psi ** 2
        unit = np.all(p.states == 1, axis=1)
        _ED[k] = dict(E0=float(w[0]), p_unit_filling_ED=float(prob[unit].sum()) if lab.particles == lab.sites else None,
                      max_config_prob_ED=float(prob.max()), dim=len(p.states))
    return _ED[k]
