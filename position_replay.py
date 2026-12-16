"""Private position-space qualification, one CPU job at a time. Results stay outside agent inputs."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import jax
import numpy as np
from replay.minsr import make_step
from replay.train import audit_checkpoint, RunConfig, components, context_rows, evaluate, run_vmc, start_chains, write_json


def frozen_batch(c):
    """A reconstruction at identical neural weights. Contrast the ridge and the information in the batch."""
    model, wave, sampler, local, _ = components(c)
    ki,kx,kb = jax.random.split(jax.random.PRNGKey(c.seed),3)
    lam = context_rows(c,c.chains)
    frozen = np.ones((c.chains,c.sites),dtype=np.int32)
    params = model.init(ki,frozen,lam,train=False)
    diversified = start_chains(c,kx,c.chains,evaluation=True)
    diversified,_ = sampler(params,diversified,lam,kb,c.sites*c.thermalization)
    measurements=[]
    for floor in (0.,1e-4):
        step = make_step(wave,lam,c.shift,False,absolute_ridge_floor=floor)
        for name,x in [("repeated",frozen),("resampled",diversified)]:
            e = local(params,x,lam)
            _,m = step(params,x,c.lr,e)
            m={k:v.item() for k,v in jax.device_get(m).items()}
            row=dict(batch=name,absolute_ridge_floor=floor,distinct_states=len(np.unique(x,axis=0)),
                     local_energy_sd=float(np.std(e)),**m)
            measurements.append({k:(None if isinstance(v,float) and not np.isfinite(v) else v)
                                 for k,v in row.items()})
    return measurements


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--seeds",nargs="+",type=int,default=[81,91])
    ap.add_argument("--steps",type=int,default=60)
    ap.add_argument("--u",type=float,default=32.)
    ap.add_argument("--resume",action="store_true",help="Resume a qualification directory with the identical configuration.")
    args=ap.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or not args.seeds:
        ap.error("Use distinct development seeds.")
    args.out.mkdir(parents=True,exist_ok=args.resume)
    result_path=args.out/"summary.json"
    result=json.loads(result_path.read_text()) if args.resume and result_path.exists() else []
    for seed in args.seeds:
        c=RunConfig(basis="position",U=args.u,seed=seed,steps=args.steps)
        frozen_path=args.out/f"frozen-batch-{seed}.json"
        if args.resume and frozen_path.exists():
            if json.loads(frozen_path.read_text())["config"] != asdict(c):
                raise ValueError("Resume configuration differs from the stored settings.")
        else:
            write_json(frozen_path,dict(config=asdict(c),measurements=frozen_batch(c)))
        for arm,floor in [("archive",None),("sd",.01),("matched_lr",None)]:
            folder=args.out/f"{arm}-{seed}"
            if args.resume and any(r["seed"]==seed and r["arm"]==arm for r in result):
                continue
            trial=replace(c,energy_sd_floor=floor)
            if arm=="matched_lr":
                # Use the same initial batch. The frozen scale matches the first repaired
                # step; subsequent steps follow the same cosine schedule on a fixed scale.
                with (args.out/f"archive-{seed}"/"training.jsonl").open() as trace:
                    initial_variance=json.loads(next(trace))["variance"]
                trial=replace(trial,lr=c.lr/max(np.sqrt(initial_variance),.01))
            try:
                run_vmc(trial,folder)
                reports=[]
                for factor in (1,2):
                    evseed=seed+10000*factor
                    ev=evaluate(folder,evseed,length_factor=factor)
                    write_json(folder/f"eval-{factor}.json",dict(evaluation_seed=evseed,**ev))
                    reports.append(ev)
                write_json(folder/"private_score.json",audit_checkpoint(folder))
                trace=[json.loads(line) for line in (folder/"training.jsonl").read_text().splitlines()]
                result.append(dict(seed=seed,arm=arm,E_full=reports[0]["E_full"],
                                   E_mc=reports[0]["E_mc"],se=reports[0]["se"],
                                   acceptance=reports[0]["acceptance"],
                                   mc_minus_full=[r["mc_minus_full"] for r in reports],
                                   audit_se=[r["se"] for r in reports],
                                   max_raw_update_norm=max(r["raw_update_norm"] for r in trace),
                                   max_variance=max(r["variance"] for r in trace)))
            except (FloatingPointError,ValueError) as exc:
                result.append(dict(seed=seed,arm=arm,error=type(exc).__name__,message=str(exc)))
            write_json(args.out/"summary.json",result)

if __name__=="__main__":
    main()
