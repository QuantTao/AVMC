"""Position-space fault lab for the 6.S951 VMC study.

Run from the vmc_replay directory (the starter root):

    python -m faultlab.lab one '{"U": 32, "seed": 81}' runs/lab/u32-default
    python -m faultlab.lab equivalence          # proves defaults == stock adapter

Nothing under solver/ or replay/ is modified. This module re-implements the
adapter's training loop with extra knobs. Every knob defaults to the historical
value, and `equivalence` checks the default path reproduces replay.train
bit-for-bit (same trace, same checkpoint hash). Evaluation and scoring call the
unchanged replay.train.evaluate / replay.train.audit_checkpoint; only their
checkpoint loader is pointed at this run's weights and network.
"""
from dataclasses import asdict, dataclass, fields
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np

import replay.physics  # noqa: F401  (puts solver/ on sys.path)
import replay.train as T

# --------------------------------------------------------------------------- #
#  Configuration. Defaults are the historical adapter settings.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LabConfig:
    sites: int = 6
    particles: int = 6
    J: float = 1.0
    U: float = 8.0
    seed: int = 81
    steps: int = 60
    # sampler
    chains: int = 32
    sweeps: int = 4                 # sampler moves per sample = sweeps * sites
    thermalization: int = 30        # burn-in moves = thermalization * sites
    p_local: float = 0.5            # nearest-neighbour vs. anywhere proposal mix
    chain_init: str = "unit"        # "unit" (historical: every chain at the same Mott/uniform state) | "random"
    key_reuse: str = "none"         # "none" | "sample" (same sampler key every step) | "all" (init, chains, burn, steps share one key)
    # optimizer
    lr: float = 0.01
    schedule: str = "cosine"        # "cosine" (historical) | "constant"
    shift: float = 0.01             # relative diag shift: ridge = shift * trace(T) / n
    ridge_mode: str = "trace"       # "trace" (historical) | "const" (ridge = ridge_value) | "zero"
    ridge_value: float = 0.0
    absolute_ridge_floor: float = 0.0   # README repair fork R9
    energy_sd_floor: float | None = None  # README repair fork R2
    norm_cap: float | None = None   # cap on lr*|direction| (momentum trust region ported to position); None = historical (no cap)
    center: bool = True             # injected bug when False: skip centering of O and E_loc
    # network (BosonTransFormer)
    width: int = 24
    depth: int = 2
    heads: int = 4
    mlp: int = 48
    activation: str = "gelu"        # "gelu" (historical) | "relu" | "tanh" | "identity"
    out_init_std: float = 1e-2      # final Dense kernel stddev (historical 1e-2 -> log psi ~ 0)
    param_scale: float = 1.0        # multiply every initial weight (global init scale)
    embed_mode: str = "table"       # "table" (historical) | "continuous"
    layernorm: bool = True

    def __post_init__(self):
        if not 3 <= self.sites <= 8 or not 2 <= self.particles <= 8:
            raise ValueError("Reference code supports 3-8 sites and 2-8 particles.")
        if self.chain_init not in {"unit", "random"} or self.key_reuse not in {"none", "sample", "all"}:
            raise ValueError("bad chain_init/key_reuse")
        if self.schedule not in {"cosine", "constant"} or self.ridge_mode not in {"trace", "const", "zero"}:
            raise ValueError("bad schedule/ridge_mode")
        if self.activation not in ACTS or self.embed_mode not in {"table", "continuous"}:
            raise ValueError("bad activation/embed_mode")
        if self.width % 2 or self.width % self.heads:
            raise ValueError("width must be even and divisible by heads")

    def stock(self):
        """The RunConfig the unchanged evaluator needs (basis, sizes, couplings, lengths)."""
        return T.RunConfig(basis="position", sites=self.sites, particles=self.particles, J=self.J, U=self.U,
                           seed=self.seed, steps=self.steps, chains=self.chains, sweeps=self.sweeps,
                           thermalization=self.thermalization, lr=self.lr, shift=self.shift,
                           width=self.width, depth=self.depth, heads=self.heads, mlp=self.mlp)


def _acts():
    import jax.numpy as jnp
    import flax.linen as nn
    return {"gelu": nn.gelu, "relu": nn.relu, "tanh": jnp.tanh, "identity": lambda h: h}


ACTS = {"gelu", "relu", "tanh", "identity"}


# --------------------------------------------------------------------------- #
#  Network: BosonTransFormer with exposed activation / init / LayerNorm knobs.
#  Same parameter tree; defaults reproduce solver/bose_qstage.py exactly.
# --------------------------------------------------------------------------- #
def build_model(c: LabConfig):
    import jax.numpy as jnp
    import flax.linen as nn
    act = _acts()[c.activation]

    class Block(nn.Module):
        d_model: int
        n_heads: int
        mlp_dims: Sequence[int]
        ln: bool

        @nn.compact
        def __call__(self, x):
            h = nn.LayerNorm()(x) if self.ln else x
            h = nn.SelfAttention(num_heads=self.n_heads, kernel_init=nn.initializers.lecun_normal(),
                                 dropout_rate=0.0, deterministic=True)(h)
            x = x + h
            h = nn.LayerNorm()(x) if self.ln else x
            for dim in self.mlp_dims:
                h = nn.Dense(dim)(h); h = act(h)
            h = nn.Dense(self.d_model)(h)
            return x + h

    class Net(nn.Module):
        @nn.compact
        def __call__(self, occ, params, *, train: bool = False):
            del params, train
            B, L = occ.shape
            if c.embed_mode == "table":
                tok = nn.Embed(num_embeddings=c.particles + 1, features=c.width)(jnp.clip(occ, 0, c.particles))
            else:
                nf = occ.astype(jnp.float32)
                scale = float(max(c.particles, 1))
                feats = jnp.stack([nf / scale, jnp.log1p(nf), jnp.sqrt(nf), (nf > 0).astype(jnp.float32)], -1)
                tok = nn.Dense(c.width)(feats)
            pos_i = jnp.arange(L)
            harmonics = jnp.arange(1, c.width // 2 + 1)
            ang = 2 * jnp.pi * pos_i[:, None] * harmonics[None, :] / L
            x = tok + jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)[None]
            for i in range(c.depth):
                x = Block(c.width, c.heads, (c.mlp,), c.layernorm, name=f"ResidualSelfAttention_{i}")(x)
            h = nn.LayerNorm()(x) if c.layernorm else x
            h = nn.Dense(c.mlp)(h); h = act(h)
            h = nn.Dense(2, kernel_init=nn.initializers.normal(stddev=c.out_init_std),
                         bias_init=nn.initializers.zeros)(h)
            out = jnp.sum(h, axis=1)
            return out.at[:, 1].set(0.0)

    return Net()


def components(c: LabConfig):
    import vmc
    from bose_qstage import make_logpsi
    model = build_model(c)
    wave = make_logpsi(model, c.sites)
    sampler = vmc.make_sampler(wave, c.sites, c.particles, p_local=c.p_local)
    local = vmc.make_local_energy(wave, c.sites, c.J, c.U)       # unchanged Hamiltonian
    return model, wave, sampler, local


# --------------------------------------------------------------------------- #
#  minSR step: replay/minsr.py position path plus ridge/cap/centering knobs.
# --------------------------------------------------------------------------- #
def make_step(wave, lam, c: LabConfig):
    import jax
    from jax import numpy as jnp
    from jax.flatten_util import ravel_pytree

    def derivatives(params, x):
        def scalar(p, state, condition):
            return jnp.real(wave(p, state[None], condition[None])[0])
        tree = jax.vmap(jax.grad(scalar), in_axes=(None, 0, 0))(params, x, lam)
        return jnp.concatenate([a.reshape(len(x), -1) for a in jax.tree.leaves(tree)], axis=1)

    @jax.jit
    def step(params, x, lr, energy):
        n = len(x)
        center = (lambda a: (a - a.mean(axis=0)) / jnp.sqrt(n)) if c.center else (lambda a: a / jnp.sqrt(n))
        tangent = center(derivatives(params, x))
        target = center(energy).real
        metric = tangent @ tangent.T
        trace = jnp.trace(metric)
        if c.ridge_mode == "trace":
            ridge = c.shift * (trace / n + 0.0)
        elif c.ridge_mode == "const":
            ridge = jnp.asarray(c.ridge_value, metric.dtype)
        else:
            ridge = jnp.asarray(0.0, metric.dtype)
        if c.absolute_ridge_floor:
            ridge = jnp.maximum(ridge, c.absolute_ridge_floor)
        dual = jnp.linalg.solve(metric + ridge * jnp.eye(len(metric), dtype=metric.dtype), target)
        direction = tangent.T @ dual
        if c.energy_sd_floor is not None:
            direction = direction / jnp.maximum(jnp.std(energy), c.energy_sd_floor)
        norm = jnp.linalg.norm(direction)
        scale = jnp.minimum(1.0, c.norm_cap / (lr * norm + 1e-12)) if c.norm_cap is not None else 1.0
        delta = -lr * (direction * scale)
        flat, unpack = ravel_pytree(params)
        candidate = flat + delta
        eig = jnp.linalg.eigvalsh(metric)
        metrics = dict(direction_norm=norm, raw_update_norm=lr * norm,
                       applied_update_norm=jnp.linalg.norm(delta), metric_trace=trace, ridge=ridge,
                       metric_eig_max=eig[-1], metric_rank=(eig > 1e-6 * jnp.maximum(eig[-1], 1e-30)).sum(),
                       rhs_norm=jnp.linalg.norm(target), nonfinite_local=(~jnp.isfinite(energy)).sum(),
                       nonfinite_solve=(~jnp.isfinite(dual)).sum(),
                       nonfinite_direction=(~jnp.isfinite(direction)).sum(),
                       nonfinite_weights=(~jnp.isfinite(candidate)).sum(),
                       param_norm=jnp.linalg.norm(flat))
        return unpack(candidate), metrics
    return step


# --------------------------------------------------------------------------- #
#  Training loop (mirrors replay.train.run_vmc; knobs added, nothing sanitized)
# --------------------------------------------------------------------------- #
def init_chains(c, key):
    import jax, jax.numpy as jnp
    import vmc
    if c.chain_init == "unit":
        return vmc.init_configs(key, c.chains, c.sites, c.particles)
    idx = jax.random.randint(key, (c.chains, c.particles), 0, c.sites)
    return jax.nn.one_hot(idx, c.sites, dtype=jnp.int32).sum(axis=1)


def train(c: LabConfig, folder: Path):
    import jax
    from flax import serialization
    t0 = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "lab_config.json").write_text(json.dumps(asdict(c), indent=2) + "\n")
    model, wave, sampler, local = components(c)
    key, k_init, k_chains, k_burn = jax.random.split(jax.random.PRNGKey(c.seed), 4)
    if c.key_reuse == "all":
        k_init = k_chains = k_burn = key
    x = init_chains(c, k_chains)
    lam = T.context_rows(c.stock(), c.chains)
    params = model.init(k_init, x, lam, train=False)
    if c.param_scale != 1.0:
        params = jax.tree.map(lambda a: a * c.param_scale, params)
    update = make_step(wave, lam, c)
    x, _ = sampler(params, x, lam, k_burn, c.thermalization * c.sites)
    rows, failure = [], None
    fixed_key = jax.random.split(key)[1]
    last_finite = params
    for step in range(c.steps):
        if c.key_reuse == "none":
            key, k_sample = jax.random.split(key)
        else:
            k_sample = fixed_key
        x, acceptance = sampler(params, x, lam, k_sample, c.sweeps * c.sites)
        if c.schedule == "cosine":
            lr = c.lr * (0.05 + 0.95 * (1 + np.cos(np.pi * step / c.steps)) / 2)
        else:
            lr = c.lr
        eloc = local(params, x, lam)
        candidate, metrics = update(params, x, lr, eloc)
        observed = np.asarray(eloc)
        metrics = {k: v.item() for k, v in jax.device_get(metrics).items()}
        row = dict(pre_update_index=step, learning_rate=float(lr), acceptance=float(acceptance),
                   distinct_states=len(np.unique(np.asarray(x), axis=0)),
                   energy=float(observed.real.mean()), variance=float(observed.var()),
                   local_real_min=float(observed.real.min()), local_real_max=float(observed.real.max()),
                   local_abs_max=float(np.abs(observed).max()), **metrics)
        row = {k: (v if np.isfinite(v) else repr(v)) for k, v in row.items()}   # keep 'nan'/'inf' as text, never sanitize
        rows.append(row)
        if any(isinstance(v, str) for v in row.values()) or any(
                v for k, v in metrics.items() if k.startswith("nonfinite_")):
            failure = dict(step=step, stage="training", measurements=row)
            break
        params = candidate
        last_finite = params
    with (folder / "training.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    content = serialization.to_bytes(last_finite)
    (folder / "checkpoint.msgpack").write_bytes(content)
    fp = hashlib.sha256(content).hexdigest()
    info = {"checkpoint": fp, "wall_seconds": time.perf_counter() - t0, "failure": failure,
            "checkpoint_is": "pre-failure weights" if failure else "final weights",
            "n_params": int(sum(np.size(a) for a in jax.tree.leaves(params)))}
    (folder / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


# --------------------------------------------------------------------------- #
#  Evaluation through the UNCHANGED replay.train.evaluate / audit_checkpoint
# --------------------------------------------------------------------------- #
def _loader(c: LabConfig):
    def restore(folder):
        import jax
        from flax import serialization
        folder = Path(folder)
        import vmc
        model, wave, _, _ = components(c)
        stock = c.stock()
        # Same constructors replay.train.components uses (stock p_local=0.5, unchanged Hamiltonian),
        # but bound to THIS run's network so a perturbed architecture is evaluated as itself.
        sampler = vmc.make_sampler(wave, c.sites, c.particles)
        local = vmc.make_local_energy(wave, c.sites, c.J, c.U)
        template = model.init(jax.random.PRNGKey(1), T.start_chains(stock, jax.random.PRNGKey(0), 2),
                              T.context_rows(stock, 2), train=False)
        raw = (folder / "checkpoint.msgpack").read_bytes()
        fp = hashlib.sha256(raw).hexdigest()
        if fp != json.loads((folder / "run.json").read_text())["checkpoint"]:
            raise ValueError("Checkpoint does not match its run.")
        return stock, wave, sampler, local, serialization.from_bytes(template, raw), fp
    return restore


def evaluate(c, folder, seed, length_factor=1):
    T.restore = _loader(c)
    return T.evaluate(folder, seed, "fullsum", length_factor=length_factor)


def score(c, folder):
    T.restore = _loader(c)
    return T.audit_checkpoint(folder)


# --------------------------------------------------------------------------- #
#  Summary + flags
# --------------------------------------------------------------------------- #
def spectrum_bounds(c):
    from scipy.sparse.linalg import eigsh
    p = replay.physics.problem("position", c.sites, c.particles, c.J, c.U, None)
    top = float(eigsh(p.H, k=1, which="LA")[0][0])
    return top


def _num(rows, k):
    return [r[k] for r in rows if not isinstance(r.get(k), str)]


def summarize(c, info, rows, ev, ev2, sc, e_max):
    E0 = sc["E0"]
    out = dict(U_over_J=c.U / c.J, L=c.sites, N=c.particles, seed=c.seed, steps_run=len(rows),
               E0=E0, E_full=sc["E_full"], err_per_site=sc["error_per_site_in_J"],
               E_mc=ev["E_mc"], se=ev["se"], mc_minus_full_se=None,
               eval_acceptance=ev["acceptance"], eval_distinct=ev["distinct_states"],
               frozen_eval_chains=sum(1 for s in ev["states_per_chain"] if s == 1),
               E_mc_2x=ev2["E_mc"], se_2x=ev2["se"], born_minus_full=ev["born_local_minus_full"],
               local_action_residual=ev["local_action_residual"],
               train_acc_min=min(_num(rows, "acceptance")), train_acc_mean=float(np.mean(_num(rows, "acceptance"))),
               train_distinct_min=min(_num(rows, "distinct_states")),
               train_distinct_last=rows[-1]["distinct_states"],
               trace_min=min(_num(rows, "metric_trace")), trace_max=max(_num(rows, "metric_trace")),
               rank_min=min(_num(rows, "metric_rank")), ridge_min=min(_num(rows, "ridge")),
               raw_update_max=max(_num(rows, "raw_update_norm") or [None]),
               applied_update_last=rows[-1]["applied_update_norm"],
               param_norm_last=rows[-1]["param_norm"],
               train_energy_min=min(_num(rows, "energy")), train_energy_max=max(_num(rows, "energy")),
               local_abs_max=max(_num(rows, "local_abs_max")),
               failure_step=info["failure"]["step"] if info["failure"] else None,
               nonfinite={k: v for k, v in (info["failure"] or {}).get("measurements", {}).items()
                          if (k.startswith("nonfinite_") and v) or isinstance(v, str)},
               trial_upper_bound=ev["trial_upper_bound"], E_max=e_max, wall=info["wall_seconds"])
    if ev["se"]:
        out["mc_minus_full_se"] = (ev["E_mc"] - sc["E_full"]) / ev["se"]
    flags = []
    if info["failure"]:
        flags.append("NONFINITE@%d" % info["failure"]["step"])
    # A batch mean can dip below E0 by noise; flag only excursions > 5 batch SEs beyond the spectrum.
    outside = [r["pre_update_index"] for r in rows if not isinstance(r["energy"], str) and not isinstance(r["variance"], str)
               and (r["energy"] < E0 - 5 * np.sqrt(r["variance"] / c.chains) - 1e-6
                    or r["energy"] > e_max + 5 * np.sqrt(r["variance"] / c.chains) + 1e-6)]
    out["steps_mean_outside_spectrum"] = outside
    if outside:
        flags.append("TRAIN_MEAN_OUTSIDE_SPECTRUM")
    if out["local_abs_max"] > 10 * max(abs(E0), e_max):
        flags.append("HUGE_LOCAL_ENERGY")
    if out["raw_update_max"] is not None and out["raw_update_max"] > 1.0:
        flags.append("HUGE_STEP")
    if ev["se"] is None or abs(out["mc_minus_full_se"]) > 4:
        flags.append("MC_DISAGREES_FULL")
    if out["frozen_eval_chains"] > ev["chains"] // 2:
        flags.append("EVAL_CHAINS_FROZEN")
    if out["train_distinct_min"] <= 2:
        flags.append("TRAIN_BATCH_COLLAPSE")
    if ev["trial_upper_bound"] is not None and sc["E_full"] > ev["trial_upper_bound"] + 1e-6:
        flags.append("ABOVE_TRIAL_BOUND")
    if not info["failure"] and out["applied_update_last"] < 1e-8:
        flags.append("ZERO_UPDATE")
    if abs(ev["born_local_minus_full"]) > 1e-3:
        flags.append("LOCAL_ESTIMATOR_BIAS")
    out["flags"] = flags
    return out


def run_one(c: LabConfig, folder: Path, eval_seed=None):
    info = train(c, folder)
    rows = [json.loads(l) for l in (folder / "training.jsonl").read_text().splitlines()]
    eval_seed = eval_seed if eval_seed is not None else 10_000 + c.seed
    ev = evaluate(c, folder, eval_seed)
    ev2 = evaluate(c, folder, eval_seed + 1, length_factor=2)
    sc = score(c, folder)
    s = summarize(c, info, rows, ev, ev2, sc, spectrum_bounds(c))
    (folder / "eval.json").write_text(json.dumps({"eval": ev, "eval_2x": ev2, "score": sc}, indent=2) + "\n")
    (folder / "summary.json").write_text(json.dumps({"config": asdict(c), "summary": s}, indent=2) + "\n")
    return s


def resummarize(folder):
    """Recompute summary.json from saved files (no retraining)."""
    folder = Path(folder)
    c = LabConfig(**json.loads((folder / "lab_config.json").read_text()))
    info = json.loads((folder / "run.json").read_text())
    rows = [json.loads(l) for l in (folder / "training.jsonl").read_text().splitlines()]
    e = json.loads((folder / "eval.json").read_text())
    s = summarize(c, info, rows, e["eval"], e["eval_2x"], e["score"], spectrum_bounds(c))
    (folder / "summary.json").write_text(json.dumps({"config": asdict(c), "summary": s}, indent=2) + "\n")
    return s


def reeval(folder, eval_seed=None):
    """Redo evaluation + scoring of a saved run (no retraining)."""
    folder = Path(folder)
    c = LabConfig(**json.loads((folder / "lab_config.json").read_text()))
    eval_seed = eval_seed if eval_seed is not None else 10_000 + c.seed
    ev = evaluate(c, folder, eval_seed)
    ev2 = evaluate(c, folder, eval_seed + 1, length_factor=2)
    sc = score(c, folder)
    (folder / "eval.json").write_text(json.dumps({"eval": ev, "eval_2x": ev2, "score": sc}, indent=2) + "\n")
    return resummarize(folder)


def equivalence(out):
    """Default LabConfig must reproduce the stock adapter exactly."""
    import jax
    out = Path(out)
    stock = T.RunConfig(basis="position", steps=30)
    T.run_vmc(stock, out / "stock")
    lab = LabConfig(steps=30)
    train(lab, out / "lab")
    a = (out / "stock/training.jsonl").read_text().splitlines()
    b = (out / "lab/training.jsonl").read_text().splitlines()
    keys = ["energy", "variance", "acceptance", "distinct_states", "metric_trace", "ridge", "raw_update_norm"]
    same = all(json.loads(x)[k] == json.loads(y)[k] for x, y in zip(a, b) for k in keys) and len(a) == len(b)
    h1 = json.loads((out / "stock/run.json").read_text())["checkpoint"]
    h2 = json.loads((out / "lab/run.json").read_text())["checkpoint"]
    print(json.dumps({"trace_identical": same, "checkpoint_identical": h1 == h2, "stock": h1, "lab": h2}, indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "one":
        cfg = LabConfig(**json.loads(sys.argv[2]))
        print(json.dumps(run_one(cfg, Path(sys.argv[3])), indent=2))
    elif cmd == "reeval":
        for f in sys.argv[2:]:
            print(f, reeval(f)["flags"], flush=True)
    elif cmd == "resummarize":
        for f in sys.argv[2:]:
            print(f, resummarize(f)["flags"])
    elif cmd == "equivalence":
        equivalence(sys.argv[2] if len(sys.argv) > 2 else "runs/lab-equivalence")
    else:
        raise SystemExit("usage: one CONFIG_JSON OUTDIR | equivalence [OUTDIR]")
