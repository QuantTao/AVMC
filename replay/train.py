"""Adapter for the pinned JAX/Flax VMC. CLI from the project root: python -m replay.train -h."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .physics import exact_state, independent_means, problem, score_private, trial_upper_bound


@dataclass(frozen=True)
class RunConfig:
    basis: str
    sites: int = 6
    particles: int = 6
    J: float = 1.0
    U: float = 8.0
    seed: int = 81
    steps: int = 30
    chains: int = 32
    sweeps: int = 4
    thermalization: int = 30
    absolute_ridge_floor: float = 0.0
    energy_sd_floor: float | None = None
    lr: float = 0.01
    shift: float = 0.01
    width: int = 24
    depth: int = 2
    heads: int = 4
    mlp: int = 48

    def __post_init__(self):
        if self.basis not in {"position", "momentum"}:
            raise ValueError("Choose position or momentum.")
        if not 3 <= self.sites <= 8 or not 2 <= self.particles <= 8:
            raise ValueError("Supported sites 3–8, particles 2–8.")
        if self.width < 2 or self.heads < 1 or self.width % 2 or self.width % self.heads:
            raise ValueError("Use an even width divisible by the head count.")
        if min(self.steps, self.sweeps, self.thermalization, self.mlp, self.depth) < 1 or self.chains < 2:
            raise ValueError("Invalid training configuration.")
        if not np.isfinite([self.J, self.U, self.lr, self.shift]).all() or min(self.J, self.lr, self.shift) <= 0:
            raise ValueError("Invalid coupling or optimizer parameter.")
        if not np.isfinite(self.absolute_ridge_floor) or self.absolute_ridge_floor < 0:
            raise ValueError("Absolute ridge floor must be finite and nonnegative.")
        if self.energy_sd_floor is not None and (not np.isfinite(self.energy_sd_floor) or self.energy_sd_floor <= 0):
            raise ValueError("A configured energy SD floor must be finite and positive.")
        if self.basis != "position" and (self.absolute_ridge_floor or self.energy_sd_floor is not None):
            raise ValueError("These repair forks apply to the sampled position benchmark.")
        if self.seed < 0:
            raise ValueError("Use a nonnegative seed.")

    @property
    def sector(self):
        return 0 if self.basis == "momentum" else None


def components(c):
    import vmc, vmc_k
    from bose_qstage import BosonTransFormer, make_logpsi

    model = BosonTransFormer(n_sites=c.sites, n_max=c.particles, d_model=c.width,
                             depth=c.depth, n_heads=c.heads, mlp_dims=(c.mlp,),
                             embed_mode="table", complex_out=(c.basis == "momentum"), reference=False)
    wave = make_logpsi(model, c.sites)
    if c.basis == "position":
        sampler = vmc.make_sampler(wave, c.sites, c.particles)
        local = vmc.make_local_energy(wave, c.sites, c.J, c.U)
        optimizer = vmc.make_minsr_step
    else:
        sampler = vmc_k.make_sampler_k_occ(wave, c.sites, c.particles)
        local, _ = vmc_k.make_local_energy_k(wave, c.sites, c.J, c.U)
        optimizer = vmc.make_minsr_step_complex
    return model, wave, sampler, local, optimizer


def start_chains(c, key, chains, evaluation=False):
    import jax
    import jax.numpy as jnp
    import vmc, vmc_k

    if c.basis == "momentum":
        return vmc_k.init_configs_k_random(key, chains, c.sites, c.particles)
    if evaluation:
        indices = jax.random.randint(key, (chains, c.particles), 0, c.sites)
        return jax.nn.one_hot(indices, c.sites, dtype=jnp.int32).sum(axis=1)
    return vmc.init_configs(key, chains, c.sites, c.particles)


def context_rows(c, n):
    import jax.numpy as jnp
    return jnp.tile(jnp.array([c.J, c.U, c.particles / c.sites], jnp.float32), (n, 1))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_vmc(config, folder):
    """Fit one scoped model. The run ID is the unique output directory."""
    import jax
    from flax import serialization

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "config.json", asdict(config))
    t0 = time.perf_counter()
    c = config
    from .minsr import make_step
    model, wave, sampler, local, _ = components(c)
    key, k_init, k_chains, k_burn = jax.random.split(jax.random.PRNGKey(c.seed), 4)
    x = start_chains(c, k_chains, c.chains)
    lam = context_rows(c, c.chains)
    params = model.init(k_init, x, lam, train=False)
    update = make_step(wave, lam, c.shift, c.basis == "momentum",
                       absolute_ridge_floor=c.absolute_ridge_floor, energy_sd_floor=c.energy_sd_floor)
    x, _ = sampler(params, x, lam, k_burn, c.thermalization * c.sites)
    with (folder / "training.jsonl").open("w") as trace:
        for step in range(c.steps):
            key, k_sample = jax.random.split(key)
            x, acceptance = sampler(params, x, lam, k_sample, c.sweeps * c.sites)
            lr = c.lr * (0.05 + 0.95 * (1 + np.cos(np.pi * step / c.steps)) / 2)
            eloc = local(params, x, lam)
            candidate, metrics = update(params, x, lr, eloc)
            observed = np.asarray(eloc)
            metrics = {name: value.item() for name, value in jax.device_get(metrics).items()}
            diagnostics = dict(pre_update_index=step, learning_rate=float(lr),
                               acceptance=float(acceptance), distinct_states=len(np.unique(x, axis=0)),
                               energy=float(observed.real.mean()), variance=float(observed.var()),
                               local_real_min=float(observed.real.min()), local_real_max=float(observed.real.max()),
                               local_abs_max=float(np.abs(observed).max()), **metrics)
            row = {name: value if np.isfinite(value) else None for name, value in diagnostics.items()}
            trace.write(json.dumps(row, allow_nan=False) + "\n")
            if None in row.values() or any(v for k, v in metrics.items() if k.startswith("nonfinite_")):
                write_json(folder / "failure.json", {"step": step, "stage": "training", "measurements": row,
                                                      "wall_seconds": time.perf_counter() - t0})
                raise FloatingPointError("Nonfinite training step. See failure.json.")
            params = candidate
    if not all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(params)):
        write_json(folder / "failure.json", {"stage": "final_weights", "wall_seconds": time.perf_counter() - t0})
        raise FloatingPointError("Nonfinite final parameters.")
    content = serialization.to_bytes(params)
    (folder / "checkpoint.msgpack").write_bytes(content)
    fingerprint = hashlib.sha256(content).hexdigest()
    write_json(folder / "run.json", {"checkpoint": fingerprint, "wall_seconds": time.perf_counter() - t0,
                                      "devices": [d.platform for d in jax.devices()]})
    return str(folder)


def restore(folder):
    import jax
    from flax import serialization
    folder = Path(folder)
    c = RunConfig(**json.loads((folder / "config.json").read_text()))
    model, wave, sampler, local, _ = components(c)
    template_x = start_chains(c, jax.random.PRNGKey(0), 2)
    template = model.init(jax.random.PRNGKey(1), template_x, context_rows(c, 2), train=False)
    raw = (folder / "checkpoint.msgpack").read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    if fingerprint != json.loads((folder / "run.json").read_text())["checkpoint"]:
        raise ValueError("Checkpoint does not match its run.")
    return c, wave, sampler, local, serialization.from_bytes(template, raw), fingerprint


def enumerate_checkpoint(c, wave, params):
    import jax.numpy as jnp
    p = problem(c.basis, c.sites, c.particles, c.J, c.U, c.sector)
    values = []
    for block in range(0, len(p.states), 256):
        x = jnp.asarray(p.states[block:block + 256])
        values.append(np.asarray(wave(params, x, context_rows(c, len(x)))))
    return p, np.concatenate(values)


def evaluate(folder, seed, visibility="fullsum", chains=16, retained=64, length_factor=1):
    """Public measurements only. Recreate all chains at a reserved evaluation seed."""
    import jax
    if visibility not in {"fullsum", "scalable"} or min(chains, retained) < 2 or length_factor < 1:
        raise ValueError("Invalid evaluator profile.")
    c, wave, sampler, local, params, fingerprint = restore(folder)
    if seed < 0 or seed == c.seed:
        raise ValueError("Use a fresh, nonnegative evaluation seed.")
    key, k_init, k_burn = jax.random.split(jax.random.PRNGKey(seed), 3)
    x = start_chains(c, k_init, chains, evaluation=True)
    lam = context_rows(c, chains)
    x, _ = sampler(params, x, lam, k_burn, length_factor * c.thermalization * c.sites)
    energies, movement, samples = [], [], []
    for _ in range(retained * length_factor):
        key, k_sample = jax.random.split(key)
        x, acc = sampler(params, x, lam, k_sample, c.sweeps * c.sites)
        energies.append(np.asarray(local(params, x, lam)))
        movement.append(float(acc))
        samples.append(np.asarray(x))
    report = independent_means(np.asarray(energies).T)
    paths = np.stack(samples)
    visited = [len(np.unique(chain, axis=0)) for chain in paths.transpose(1, 0, 2)]
    report.update(states_per_chain=visited, distinct_states=len(np.unique(paths.reshape(-1, c.sites), axis=0)),
                  local_abs_max=float(np.abs(energies).max()), length_factor=length_factor)
    report.update(checkpoint=fingerprint, acceptance=float(np.mean(movement)), basis=c.basis,
                  sites=c.sites, particles=c.particles, J=c.J, U=c.U, sector=c.sector,
                  trial_upper_bound=trial_upper_bound(c.sites, c.particles, c.J, c.U, c.sector))
    if visibility == "fullsum":
        p, logpsi = enumerate_checkpoint(c, wave, params)
        psi, energy, variance = exact_state(p, logpsi)
        blocks = []
        for first in range(0, len(p.states), 32):
            batch = p.states[first:first+32]
            blocks.append(np.asarray(local(params, batch, context_rows(c, len(batch)))))
        local_all = np.concatenate(blocks)
        weighted = float(np.dot(abs(psi)**2, local_all.real))
        # Residual form avoids dividing by tiny amplitudes.
        op_residual = float(np.linalg.norm(psi * local_all - p.H @ psi))
        report.update(E_local_born=weighted, mc_minus_born_local=report["E_mc"] - weighted,
                      born_local_minus_full=weighted - energy, local_action_residual=op_residual)
        report.update(E_full=energy, mc_minus_full=report["E_mc"] - energy, full_variance=variance)
    return report


def audit_checkpoint(folder, tolerance=0.001):
    c, wave, _, _, params, fingerprint = restore(folder)
    p, logpsi = enumerate_checkpoint(c, wave, params)
    return {"checkpoint": fingerprint, **score_private(p, logpsi, tolerance)}


def main():
    parser = argparse.ArgumentParser(__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    run = commands.add_parser("run"); run.add_argument("config", type=Path); run.add_argument("folder", type=Path)
    ev = commands.add_parser("evaluate"); ev.add_argument("folder", type=Path)
    ev.add_argument("--seed", type=int, required=True)
    ev.add_argument("--visibility", choices=["fullsum", "scalable"], default="fullsum")
    ev.add_argument("--length-factor", type=int, default=1)
    audit = commands.add_parser("score"); audit.add_argument("folder", type=Path)
    audit.add_argument("--tolerance", type=float, default=0.001)
    args = parser.parse_args()
    if args.cmd == "run":
        print(run_vmc(RunConfig(**json.loads(args.config.read_text())), args.folder))
    elif args.cmd == "evaluate":
        print(json.dumps(evaluate(args.folder, args.seed, args.visibility, length_factor=args.length_factor), indent=2, allow_nan=False))
    else:
        print(json.dumps(audit_checkpoint(args.folder, args.tolerance), indent=2, allow_nan=False))

if __name__ == "__main__":
    main()
