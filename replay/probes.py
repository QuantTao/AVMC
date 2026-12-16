"""Development-only fixed-batch rate sweep and matched sampled/full-sum training."""
import argparse
import json
from pathlib import Path

import numpy as np

from .physics import exact_state, problem, trial_upper_bound
from .train import RunConfig, components, context_rows, start_chains, write_json


def run_probes(c, rates, seeds):
    import jax
    import jax.numpy as jnp
    from .minsr import make_step

    if c.sites > 6 or c.particles > 6:
        raise ValueError("Use at most six sites and six particles for enumerated development probes.")
    if not rates or not np.isfinite(rates).all() or min(rates) <= 0 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide positive learning rates and distinct seeds.")
    model, wave, sampler, _, _ = components(c)
    p = problem(c.basis, c.sites, c.particles, c.J, c.U, c.sector)
    states = jnp.asarray(p.states)
    loc = {tuple(state): idx for idx, state in enumerate(p.states)}
    ctx_full = context_rows(c, len(states))
    ctx_mc = context_rows(c, c.chains)
    if c.absolute_ridge_floor or c.energy_sd_floor is not None:
        raise ValueError("Use the default minSR equation for the paired development probes.")
    complex_output = c.basis == "momentum"
    enumerated = make_step(wave, ctx_full, c.shift, complex_output, ridge_batch_size=c.chains)
    sampled = make_step(wave, ctx_mc, c.shift, complex_output)

    def observe(params):
        logpsi = np.asarray(wave(params, states, ctx_full))
        psi, energy, _ = exact_state(p, logpsi)
        weights = abs(psi)**2
        local = (p.H @ psi) / psi
        if not np.isfinite(local).all():
            raise FloatingPointError("Nonfinite enumerated local energy.")
        if complex_output:
            observable = {"condensate_fraction":float(weights @ p.states[:, 0] / c.particles)}
        else:
            pairs = (p.states*(p.states-1)).sum(axis=1)/2
            observable = {"pairs_per_site":float(weights @ pairs / c.sites)}
            local = local.real
        return jnp.asarray(local), jnp.asarray(weights), energy, observable

    report = {"basis": c.basis, "sites": c.sites, "particles": c.particles, "J": c.J, "U": c.U,
              "sector": c.sector, "reference": False, "trial_upper_bound":
              trial_upper_bound(c.sites, c.particles, c.J, c.U, c.sector), "lr_sweep": [], "training_comparison": []}
    for seed in seeds:
        key, ki, kx, kb = jax.random.split(jax.random.PRNGKey(seed), 4)
        x0 = start_chains(c, kx, c.chains)
        initial = model.init(ki, x0, ctx_mc, train=False)
        x0, _ = sampler(initial, x0, ctx_mc, kb, c.thermalization * c.sites)
        for mode in ("sampled", "fullsum"):
            params, x, stream = initial, x0, key
            for t in range(c.steps + 1):
                local, weights, energy, observable = observe(params)
                report["training_comparison"].append(dict(seed=seed, method=mode, step=t, E_full=energy,
                                                          **observable))
                if t == c.steps:
                    break
                lr = c.lr * (0.05 + 0.95 * (1 + np.cos(np.pi * t / c.steps)) / 2)
                if mode == "sampled":
                    stream, draw = jax.random.split(stream)
                    x, _ = sampler(params, x, ctx_mc, draw, c.sweeps * c.sites)
                    obs = local[jnp.asarray([loc[tuple(row)] for row in np.asarray(x)])]
                    if t == 0:
                        for rate in rates:
                            _, m = sampled(params, x, rate, obs)
                            report["lr_sweep"].append(dict(seed=seed, learning_rate=rate,
                                raw_update_norm=float(m["raw_update_norm"]), applied_update_norm=float(m["applied_update_norm"])))
                    params, m = sampled(params, x, lr, obs)
                else:
                    params, m = enumerated(params, states, lr, local, weights)
                if any(int(v) for k,v in m.items() if k.startswith("nonfinite_")):
                    raise FloatingPointError("Nonfinite probe step.")
    return report


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[47, 59])
    ap.add_argument("--rates", nargs="+", type=float, default=[.0001,.001,.01,.1,1.0])
    ap.add_argument("--method", choices=["single","pair","pair-no-lit"])
    args = ap.parse_args()
    c = RunConfig(**json.loads(args.config.read_text()))
    args.out.mkdir(parents=True, exist_ok=False)
    report = run_probes(c, args.rates, args.seeds)
    write_json(args.out / "measurements.json", report)
    if args.method:
        review_development(args.method, report, args.out)


def review_development(method, report, folder):
    """Blind instrument readout with real proposer/critic prompts; each probe shown after prediction."""
    from .roles import ROOT, propose, critique
    from jsonschema import ValidationError
    from urllib.error import URLError
    papers = [] if method == "pair-no-lit" else json.loads((ROOT / "corpus/claims.json").read_text())
    questions = {"lr_sweep":"Measure applied step length for several rates on the same batch.",
                 "training_comparison":"Compare matched training from the same starting weights."}
    system = {k:v for k,v in report.items() if k not in questions}
    with (folder / "prompt_events.jsonl").open("x") as f:
        def log(event, **data):
            f.write(json.dumps(dict(event=event, **data), allow_nan=False) + "\n")
        for key, description in questions.items():
            # Forced actions exercise the instruments and schemas, outside the scored study.
            initial = [r for r in report["training_comparison"] if r["step"] == 0 and r["method"]=="sampled"]
            before = {"initial_states": initial}
            context = dict(task="Interpret the numerical evidence and identify what remains unresolved.",
                           system=system, current=before, menu={key:description}, history=[], literature=papers)
            try:
                proposal = propose(method,context,lambda x: log("model_call", role="proposer", **x))
                log("proposal", message=proposal)
                observation = {key:report[key]}
                evidence = dict(system=system, action=key, prediction=proposal["prediction"],
                                falsifier=proposal["falsifier"], before=before, measurement=observation,
                                literature=papers)
                if method=="single":
                    evidence["proposal"]=proposal
                review = critique(method,evidence,lambda x: log("model_call",role="reviewer",**x))
                log("review",message=review)
            except (ValueError, ValidationError, URLError, TimeoutError, KeyError, TypeError, IndexError) as exc:
                log("rejected", action=key, error=type(exc).__name__)


if __name__=="__main__":
    main()
