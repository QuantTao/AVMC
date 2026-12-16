"""Shared helpers: auditing a run folder through the UNCHANGED evaluator, plus exact observables."""
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

import faultlab.lab as FL
from avmc_extension.src.fault_lab.engine import Engine, ExtConfig, exact_observables, ed, tojson

ROOT = Path(__file__).resolve().parents[2]


def audit(eng: Engine, folder, rows, info, eval_seed=None):
    """Public fresh-chain audits (1x, 2x) + private exact audit. Evaluator refusals are recorded, not hidden."""
    c = eng.ec.lab
    folder = Path(folder)
    eval_seed = eval_seed if eval_seed is not None else 10_000 + c.seed
    out = dict(public={}, private={})
    try:
        if eng.ec.arch == "bosontransformer":
            ev = FL.evaluate(c, folder, eval_seed)
            ev2 = FL.evaluate(c, folder, eval_seed + 1, length_factor=2)
            sc = FL.score(c, folder)
        else:
            import replay.train as T
            T.restore = _alt_loader(eng)
            ev = T.evaluate(folder, eval_seed, "fullsum")
            ev2 = T.evaluate(folder, eval_seed + 1, "fullsum", length_factor=2)
            sc = T.audit_checkpoint(folder)
        s = FL.summarize(c, info, rows, ev, ev2, sc, FL.spectrum_bounds(c)) if rows else None
        frozen = sum(1 for v in ev["states_per_chain"] if v == 1)
        out["public"] = dict(E_mc=ev["E_mc"], se=ev["se"], E_mc_2x=ev2["E_mc"], se_2x=ev2["se"], acceptance=ev["acceptance"],
                             distinct_states=ev["distinct_states"], frozen_eval_chains=frozen, chains=ev["chains"],
                             trial_upper_bound=ev["trial_upper_bound"], eval_seed=eval_seed, checkpoint=ev["checkpoint"])
        out["private"] = dict(E0=sc["E0"], E_full=sc["E_full"], delta=sc["error_per_site_in_J"],
                              energy_goal_met=sc["energy_goal_met"], fidelity=sc["squared_fidelity"],
                              born_minus_full=ev["born_local_minus_full"], local_action_residual=ev["local_action_residual"],
                              mc_minus_full_se=(ev["E_mc"] - sc["E_full"]) / ev["se"] if ev["se"] else None,
                              flags=s["flags"] if s else None)
        (folder / "eval.json").write_text(json.dumps({"eval": ev, "eval_2x": ev2, "score": sc}, indent=2, default=tojson) + "\n")
    except ValueError as exc:
        out["public"] = dict(evaluator_refused=str(exc), trial_upper_bound=None)
        out["private"] = dict(evaluator_refused=str(exc))
    try:
        from flax import serialization
        params = serialization.from_bytes(eng.init_state()["params"], (folder / "checkpoint.msgpack").read_bytes())
        out["private"].update(exact_observables(c, eng.wave, params))
    except Exception as exc:  # noqa: BLE001 - recorded
        out["private"]["exact_observables_error"] = f"{type(exc).__name__}: {exc}"
    out["private"].update(ed(c))
    (folder / "audit.json").write_text(json.dumps(out, indent=2, default=tojson) + "\n")
    return out


def num(rows, k):
    return [r[k] for r in rows if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]


def _alt_loader(eng):
    """Same contract as faultlab's loader (unchanged evaluator; stock sampler/local energy) for an alternative ansatz."""
    def restore(folder):
        import hashlib
        import vmc
        from flax import serialization
        c = eng.ec.lab
        raw = (Path(folder) / "checkpoint.msgpack").read_bytes()
        fp = hashlib.sha256(raw).hexdigest()
        if fp != json.loads((Path(folder) / "run.json").read_text())["checkpoint"]:
            raise ValueError("Checkpoint does not match its run.")
        sampler = vmc.make_sampler(eng.wave, c.sites, c.particles)
        local = vmc.make_local_energy(eng.wave, c.sites, c.J, c.U)
        return c.stock(), eng.wave, sampler, local, serialization.from_bytes(eng.init_state()["params"], raw), fp
    return restore
