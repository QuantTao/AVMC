"""Batch driver: python -m faultlab.sweep PLAN OUTDIR [--jobs 4]

PLAN is one of the named plans below. Each run goes to OUTDIR/<name>/ and a
row is appended to OUTDIR/results.jsonl. Existing run folders are skipped, so
an interrupted sweep can be resumed by re-running the same command.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

U_GRID = [1.0, 3.3, 8.0, 32.0]          # superfluid, near the 1D unit-filling transition (U/J~3.3), Mott, deep Mott

PERTURB = {  # name -> overrides of the historical LabConfig
    "default": {},
    "lr_x10": {"lr": 0.1},
    "lr_x0.1": {"lr": 0.001},
    "lr_const": {"schedule": "constant"},
    "shift_1e-4": {"shift": 1e-4},
    "shift_1": {"shift": 1.0},
    "ridge_zero": {"ridge_mode": "zero"},
    "ridge_const_1e-3": {"ridge_mode": "const", "ridge_value": 1e-3},
    "ridge_floor_1e-4": {"absolute_ridge_floor": 1e-4},
    "sd_floor_1": {"energy_sd_floor": 1.0},
    "cap_0.01": {"norm_cap": 0.01},
    "chains_8": {"chains": 8},
    "chains_128": {"chains": 128},
    "sweeps_1": {"sweeps": 1},
    "sweeps_16": {"sweeps": 16},
    "therm_1": {"thermalization": 1},
    "p_local_1": {"p_local": 1.0},
    "chain_random": {"chain_init": "random"},
    "key_reuse_sample": {"key_reuse": "sample"},
    "key_reuse_all": {"key_reuse": "all"},
    "width_8": {"width": 8, "heads": 2, "mlp": 16},
    "width_64": {"width": 64, "mlp": 128},
    "depth_1": {"depth": 1},
    "depth_4": {"depth": 4},
    "act_relu": {"activation": "relu"},
    "act_tanh": {"activation": "tanh"},
    "act_identity": {"activation": "identity"},
    "out_init_1": {"out_init_std": 1.0},
    "param_scale_3": {"param_scale": 3.0},
    "param_scale_0.3": {"param_scale": 0.3},
    "no_layernorm": {"layernorm": False},
    "embed_continuous": {"embed_mode": "continuous"},
    "no_centering": {"center": False},
}


def plan(name):
    runs = []
    if name == "controls":
        for L in (4, 6, 8):
            for U in U_GRID:
                for seed in (81, 91, 101):
                    runs.append((f"ctl_L{L}_U{U:g}_s{seed}", dict(sites=L, particles=L, U=U, seed=seed)))
    elif name == "perturb":
        for p, over in PERTURB.items():
            for U in U_GRID:
                for seed in (81, 91):
                    runs.append((f"{p}_U{U:g}_s{seed}", dict(U=U, seed=seed, **over)))
    elif name == "followup":
        # (1) where in U/J does the default Mott-batch collapse start, and how does it scale with L?
        for L in (4, 6, 8):
            for U in (12.0, 16.0, 20.0, 24.0):
                for seed in (81, 91, 101):
                    runs.append((f"ctl_L{L}_U{U:g}_s{seed}", dict(sites=L, particles=L, U=U, seed=seed)))
        # (2) learning-rate threshold vs U/J at L=N=6
        for lr in (0.03, 0.1):
            for U in (1.0, 3.3, 8.0, 16.0, 32.0):
                for seed in (81, 91, 101):
                    tag = "lr_x10" if lr == 0.1 else "lr_x3"
                    runs.append((f"{tag}_U{U:g}_s{seed}", dict(U=U, seed=seed, lr=lr)))
        # (3) size dependence of the large-step fault
        for L in (4, 8):
            for U in (1.0, 32.0):
                for seed in (81, 91):
                    runs.append((f"lr_x10_L{L}_U{U:g}_s{seed}", dict(sites=L, particles=L, U=U, seed=seed, lr=0.1)))
        # (4) away from unit filling there is no single Mott configuration: does the collapse disappear?
        for L, N in ((6, 5), (5, 6), (7, 8)):
            for U in (8.0, 32.0):
                for seed in (81, 91, 101):
                    runs.append((f"fill_L{L}N{N}_U{U:g}_s{seed}", dict(sites=L, particles=N, U=U, seed=seed)))
        # (5) small init at intermediate U
        for U in (16.0,):
            for seed in (81, 91):
                runs.append((f"param_scale_0.3_U{U:g}_s{seed}", dict(U=U, seed=seed, param_scale=0.3)))
    else:
        raise SystemExit(f"unknown plan {name}")
    return runs


def worker(args):
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    name, over, out = args
    from faultlab.lab import LabConfig, run_one
    folder = Path(out) / name
    try:
        s = run_one(LabConfig(**over), folder)
        return {"name": name, "overrides": over, **s}
    except Exception as e:  # keep failures of the harness itself in the table
        return {"name": name, "overrides": over, "harness_error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan"); ap.add_argument("out"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", default=None, help="substring filter on run names")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = [(n, o, str(out)) for n, o in plan(a.plan)
            if not (out / n / "summary.json").exists() and (a.only is None or a.only in n)]
    for n, _, _ in todo:          # clear half-finished folders from an interrupted sweep
        d = out / n
        if d.exists():
            import shutil; shutil.rmtree(d)
    print(f"{len(todo)} runs")
    with ProcessPoolExecutor(a.jobs) as pool, (out / "results.jsonl").open("a") as log:
        for fut in as_completed([pool.submit(worker, t) for t in todo]):
            r = fut.result()
            log.write(json.dumps(r) + "\n"); log.flush()
            print(r["name"], r.get("flags", r.get("harness_error")), flush=True)


if __name__ == "__main__":
    main()
