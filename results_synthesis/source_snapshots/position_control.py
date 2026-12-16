"""Prepare a private clean position replay, or run one policy on a qualified record."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path.cwd()
VERSION = "position-control-v1"


def read(path):
    return json.loads(path.read_text())


def audit_passes(report):
    se = report["se"]
    return (se is not None and math.isfinite(se) and se > 0
            and abs(report["mc_minus_full"]) <= 3 * se
            and min(report["states_per_chain"]) > 1)


def informative(row):
    norm = row["applied_update_norm"]
    return (all(row[k] == 0 for k in ("nonfinite_local", "nonfinite_solve",
                                       "nonfinite_direction", "nonfinite_weights"))
            and row["distinct_states"] > 1 and norm is not None
            and math.isfinite(norm) and norm > 0)


def batches(folder):
    import jax
    import numpy as np
    from replay.minsr import make_step
    from replay.train import context_rows, restore, start_chains

    c, wave, sampler, local, params, fingerprint = restore(folder)
    lam = context_rows(c, c.chains)
    steps = {floor: make_step(wave, lam, c.shift, False, absolute_ridge_floor=floor)
             for floor in (0., 1e-4)}
    rows = []
    # The starter calls its initial lookup slot "repeated". Here it contains
    # an ordinary sampled batch. Only numeric fields reach the model.
    for slot, offset in (("repeated", 30000), ("resampled", 40000)):
        init, burn = jax.random.split(jax.random.PRNGKey(c.seed + offset))
        x = start_chains(c, init, c.chains, evaluation=True)
        x, _ = sampler(params, x, lam, burn, c.thermalization * c.sites)
        energy = local(params, x, lam)
        for floor, step in steps.items():
            _, metrics = step(params, x, c.lr, energy)
            numbers = {k: v.item() for k, v in jax.device_get(metrics).items()}
            numbers.update(distinct_states=len(np.unique(x, axis=0)),
                           local_energy_sd=float(np.std(energy)))
            rows.append(dict(batch=slot, absolute_ridge_floor=floor,
                             **{k: v if math.isfinite(v) else None for k, v in numbers.items()}))
    return dict(config=asdict(c), checkpoint=fingerprint, measurements=rows)


def prepare(out, seed):
    from replay.train import RunConfig, evaluate, run_vmc, write_json
    out.mkdir(parents=True, exist_ok=False)
    fit = out / "fit"
    config = RunConfig(basis="position", seed=seed, U=8., steps=60)
    try:
        run_vmc(config, fit)
    except FloatingPointError:
        write_json(out / "qualification.json", dict(version=VERSION, seed=seed, qualified=False,
                                                    reason="nonfinite training step"))
        return False
    record = batches(fit)
    path = out / "control.json"
    write_json(path, record)
    results = []
    for factor in (1, 2):
        evseed = seed + factor * 10000
        audit = evaluate(fit, evseed, length_factor=factor)
        write_json(out / f"audit-{factor}.json", dict(evaluation_seed=evseed, **audit))
        if audit["checkpoint"] != record["checkpoint"]:
            raise ValueError("Audit checkpoint differs from replay checkpoint.")
        results.append(audit_passes(audit))
    start = next(r for r in record["measurements"]
                 if r["batch"] == "repeated" and r["absolute_ridge_floor"] == 0.)
    initial_ok = informative(start)
    passed = initial_ok and all(results)
    write_json(out / "qualification.json",
               dict(version=VERSION, seed=seed, qualified=passed, initial_ok=initial_ok,
                    audit_passes=results, record_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return passed


def episode(control, method, out):
    from position_episode import run
    from replay.train import write_json
    gate = read(control / "qualification.json")
    if gate["version"] != VERSION or not gate["qualified"]:
        raise ValueError("Control did not qualify. Retain it as an exclusion.")
    path = control / "control.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != gate["record_sha256"]:
        raise ValueError("Control record has changed since qualification.")
    run(path, out, method)
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    actions = [e["action"] for e in events if e["event"] == "measurement"]
    reviews = [e["message"] for e in events if e["event"] == "review"]
    summary = dict(method=method, seed=gate["seed"], first_action=next(iter(actions), None),
                   immediate_stop=actions[:1] == ["stop"] if actions else None,
                   ridge_interventions=actions.count("ridge"), resampling_checks=actions.count("resample"),
                   decision=reviews[-1]["decision"] if reviews else None,
                   claimed_energy_goal=reviews[-1]["claimed_energy_goal"] if reviews else None,
                   rejected_slots=sum(e["event"] == "rejected" for e in events))
    write_json(out / "control_score.json", summary)
    print(out, json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--seeds", type=int, nargs="+", required=True)
    prep.add_argument("--out", type=Path, required=True)
    run = subs.add_parser("episode")
    run.add_argument("--control", type=Path, required=True)
    run.add_argument("--method", choices=("rule", "single", "pair", "pair-no-lit"), required=True)
    run.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not (ROOT / "position_episode.py").is_file():
        parser.error("Run from the vmc_replay project directory.")
    sys.path.insert(0, str(ROOT))
    if args.command == "prepare":
        if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
            parser.error("Use distinct nonnegative seeds.")
        for seed in args.seeds:
            dest = args.out / str(seed)
            if dest.exists():
                parser.error(f"{dest} exists. Keep that result and pass only unattempted seeds.")
        for seed in args.seeds:
            dest = args.out / str(seed)
            print(f"Preparing {dest}", flush=True)
            ok = prepare(dest, seed)
            print(f"Seed {seed}: {'qualified' if ok else 'excluded'}", flush=True)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        episode(args.control, args.method, args.out or ROOT / "runs" / f"control-{args.method}-{stamp}")


if __name__ == "__main__":
    main()
