"""Targeted architecture / initialization comparison and full-sum vs sampled optimization (no model calls).

    .venv/bin/python -m avmc_extension.src.experiments.architecture

Matched: same physical system, sampler, local energy, minSR equations, learning-rate schedule, chains,
solver seed and 60-step budget. Only the ansatz (or one init knob) changes. Full-sum arms replace the
32-sample batch by the exact Born distribution over all basis states (weighted minSR from replay/minsr.py,
ridge normalized by the sampled batch size so the regularization is comparable), at identical initial weights.
"""
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from faultlab.lab import LabConfig
from avmc_extension.src.fault_lab.engine import Engine, ExtConfig, exact_observables, ed
from avmc_extension.src.experiments.common import ROOT, audit, num

OUT = ROOT / "runs" / "architecture"
ARMS = {
    "historical": dict(),
    "small_attention": dict(lab=dict(width=12, heads=2, mlp=24, depth=1)),
    "mlp_no_attention": dict(arch="mlp"),
    "jastrow_reference": dict(arch="jastrow"),
    "continuous_embedding": dict(lab=dict(embed_mode="continuous")),
    "out_init_1e-3": dict(lab=dict(out_init_std=1e-3)),
}


def ec_for(arm, U, seed):
    spec = ARMS[arm]
    ec = ExtConfig(lab=LabConfig(sites=6, particles=6, U=U, seed=seed), arch=spec.get("arch", "bosontransformer"))
    if "lab" in spec:
        ec = ec.with_lab(**spec["lab"])
    return ec


def fullsum_train(ec, folder, steps=60):
    """Exact-gradient minSR: Born-weighted centering over all basis states (replay/minsr.py weighted path)."""
    import jax
    import jax.numpy as jnp
    from flax import serialization
    import replay.minsr as M
    import replay.train as T
    import replay.physics as P
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=False)
    eng = Engine(ec)
    c = ec.lab
    st = eng.init_state()
    params = st["params"]
    p = P.problem("position", c.sites, c.particles, c.J, c.U, None)
    X = jnp.asarray(p.states)
    lam = T.context_rows(c.stock(), len(X))
    step = M.make_step(eng.wave, lam, c.shift, False, ridge_batch_size=c.chains)
    rows = []
    t0 = __import__("time").perf_counter()
    for k in range(steps):
        lp = np.asarray(eng.wave(params, X, lam)).real
        w = np.exp(2 * (lp - lp.max())); w /= w.sum()
        # exact local energies for every basis state (unchanged local-energy function, batched)
        el = np.concatenate([np.asarray(eng.local(params, X[i:i + 64], T.context_rows(c.stock(), len(X[i:i + 64])))) for i in range(0, len(X), 64)])
        E = float(w @ el.real)
        lr = eng.lr_at(k)
        cand, m = step(params, X, lr, jnp.asarray(el), jnp.asarray(w, jnp.float32))
        m = {kk: float(v) for kk, v in jax.device_get(m).items()}
        rows.append(dict(pre_update_index=k, energy_exact=E, **m))
        if any(m[kk] for kk in m if kk.startswith("nonfinite_")):
            break
        params = cand
    content = serialization.to_bytes(params)
    (folder / "checkpoint.msgpack").write_bytes(content)
    (folder / "training.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ex = exact_observables(c, eng.wave, params)
    return rows, ex, __import__("time").perf_counter() - t0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for U in (1.0, 8.0, 32.0):
        for seed in (81, 91):
            for arm in ARMS:
                out = OUT / f"{arm}_U{U:g}_s{seed}"
                res = out / "result.json"
                if res.exists():
                    results.append(json.loads(res.read_text())); continue
                ec = ec_for(arm, U, seed)
                eng = Engine(ec)
                info, rows, _ = eng.run(out / "run")
                au = audit(eng, out / "run", rows, info)
                pub, pri = au["public"], au["private"]
                r = dict(arm=arm, mode="sampled", U=U, seed=seed, n_params=info["n_params"], steps_run=len(rows),
                         failure_step=(info["failure"] or {}).get("step"), E_full=pri.get("E_full"), E0=pri.get("E0"),
                         delta=pri.get("delta"), E_mc=pub.get("E_mc"), se=pub.get("se"), frozen=pub.get("frozen_eval_chains"),
                         acceptance=pub.get("acceptance"), min_distinct=min(num(rows, "distinct_states")),
                         raw_update_max=max(num(rows, "raw_update_norm") or [None]), condensate_fraction=pri.get("condensate_fraction"),
                         double_occ=pri.get("double_occ"), wall=info["wall_seconds"])
                res.write_text(json.dumps(r, indent=2, default=str) + "\n")
                results.append(r)
                print(arm, U, seed, r["n_params"], "fail", r["failure_step"], "E_full %.4f" % r["E_full"] if r["E_full"] is not None else None, "E0 %.4f" % r["E0"], flush=True)
    for U in (8.0, 32.0):
        for arm in ("historical", "mlp_no_attention", "jastrow_reference"):
            out = OUT / f"fullsum_{arm}_U{U:g}_s81"
            res = out / "result.json"
            if res.exists():
                results.append(json.loads(res.read_text())); continue
            ec = ec_for(arm, U, 81)
            rows, ex, wall = fullsum_train(ec, out / "run")
            r = dict(arm=arm, mode="fullsum", U=U, seed=81, steps_run=len(rows),
                     failure_step=rows[-1]["pre_update_index"] if any(rows[-1][k] for k in rows[-1] if k.startswith("nonfinite_")) else None,
                     E_full=ex.get("E_full"), E0=ed(ec.lab)["E0"], delta=(ex.get("E_full") - ed(ec.lab)["E0"]) / 6 if ex.get("E_full") is not None else None,
                     condensate_fraction=ex.get("condensate_fraction"), double_occ=ex.get("double_occ"), wall=wall)
            res.write_text(json.dumps(r, indent=2, default=str) + "\n")
            results.append(r)
            print("fullsum", arm, U, "E_full", r["E_full"], "E0", r["E0"], flush=True)
    keys = sorted({k for r in results for k in r})
    with (ROOT / "results" / "architecture_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(results)


if __name__ == "__main__":
    main()
