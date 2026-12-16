"""Stage 2: reproduce the original position-space NNVMC run (no LLM calls).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.numerical_budget.src.reproduce_original            # both environments
    .venv/bin/python -m avmc_extension.numerical_budget.src.reproduce_original --env A     # one environment

What it does, per environment (A = runner v5 + snapshot vmc.py, B = runner v5_1 + Aug-19 vmc.py):
  1. runs the ORIGINAL runner file verbatim (hash-checked) with the requested flags, log -> logs/;
  2. runs an instrumented copy whose only change is writing the weights at steps 0,20,60,120,250,500
     to disk (no RNG or numerical change); the two printed training traces are compared line by line;
  3. evaluates every saved checkpoint independently: exact variational energy and variance by
     enumeration, ED energy and squared fidelity, and a fresh-chain Monte Carlo estimate with a
     replica (between-chain) standard error from chains, seed and starts that training never used.
Resumable: finished pieces are skipped. Outputs: reproduction/results/*.json, results/reproduction.csv.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

NB = Path(__file__).resolve().parents[1]
REPRO = NB / "reproduction"
PY = sys.executable
FLAGS = dict(L=7, N=7, J=1.0, U=9.0, dmodel=32, depth=2, heads=4, mlp=64, chains=256, therm=50, sweeps=6,
             steps=500, lr=0.03, shift=0.001, high_u_threshold=50.0, high_u_lr=0.002, high_u_shift=0.05,
             warmup=10, max_step_norm=0.5, max_retries=3, retry_shrink=0.2, seed=0)
CKPTS = (0, 20, 60, 120, 250, 500)
EXPECTED_E0 = -3.09478855
ENVS = {"A": "runner v5 (Aug 17; exactly the requested flag set) + solver/vmc.py (sha bfa3422b; snapshot manifest)",
        "B": "runner v5_1 (Aug 19; adds --mott_ref_strength, automatic c=0 at U<50) + ~/Downloads/vmc.py (Aug 19, sha cb2da300; 'far' proposal excludes the source site)"}

PATCH_LOOP = "    for it in range(a.steps):\n"
PATCH_SAVE = (
    "    for it in range(a.steps):\n"
    "        # >>> AVMC Phase III instrumentation (weights only; no RNG or numerical change)\n"
    "        if __import__('os').environ.get('AVMC_SAVE_DIR') and it in (0, 20, 60, 120, 250):\n"
    "            from flax import serialization as _ser\n"
    "            open(__import__('os').path.join(__import__('os').environ['AVMC_SAVE_DIR'], f'params_{it:04d}.msgpack'), 'wb').write(_ser.to_bytes(p))\n"
    "        # <<< instrumentation\n")
PATCH_END = '    print(f"\\noptimisation: {time.time() - t0:.1f}s")\n'
PATCH_END_NEW = PATCH_END + (
    "    # >>> AVMC Phase III instrumentation\n"
    "    if __import__('os').environ.get('AVMC_SAVE_DIR'):\n"
    "        from flax import serialization as _ser\n"
    "        open(__import__('os').path.join(__import__('os').environ['AVMC_SAVE_DIR'], f'params_{a.steps:04d}.msgpack'), 'wb').write(_ser.to_bytes(p))\n"
    "    # <<< instrumentation\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def argv():
    out = []
    for k, v in FLAGS.items():
        out += [f"--{k}", str(v)]
    return out + ["--exact_eval", "--exact_every", "10"]


def make_instrumented(env):
    src = (env / "run_bh_pos_colab.py").read_text()
    assert src.count(PATCH_LOOP) == 1 and src.count(PATCH_END) == 1, "patch anchors not unique"
    dst = env / "run_instrumented.py"
    dst.write_text(src.replace(PATCH_LOOP, PATCH_SAVE).replace(PATCH_END, PATCH_END_NEW))
    return dst


def run(env, script, log, save_dir=None):
    if log.exists() and "===== FINAL =====" in log.read_text():
        print(f"  skip (done): {log.name}"); return
    e = dict(os.environ)
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True); e["AVMC_SAVE_DIR"] = str(save_dir)
    t0 = time.time()
    print(f"  running {script.name} in {env.name} -> {log.name}", flush=True)
    with log.open("w") as f:
        f.write(f"# cmd: {PY} {script.name} {' '.join(argv())}\n# cwd: {env}\n# script sha256: {sha(script)}\n")
        f.flush()
        p = subprocess.Popen([PY, script.name] + argv(), cwd=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e)
        n = 0
        for line in p.stdout:
            if "Warning" in line or "warnings.warn" in line:
                continue
            f.write(line); f.flush()
            if line.startswith("it "):
                n += 1
                if n % 5 == 0:
                    print(f"    [{'#' * (n // 5):<10}] {line.split()[1]}/{FLAGS['steps']}", flush=True)
        p.wait()
        f.write(f"# returncode {p.returncode}; wall {time.time() - t0:.1f}s\n")
    if p.returncode:
        raise SystemExit(f"runner failed; see {log}")


def parse_log(log):
    rows, final = [], {}
    for line in log.read_text().splitlines():
        if line.startswith("it "):
            t = line.split()
            r = dict(it=int(t[1]))
            for tok in t[2:]:
                if "=" in tok and not tok.endswith("="):
                    k, v = tok.split("=", 1)
                    try:
                        r[k] = float(v)
                    except ValueError:
                        pass
            if "E_exact(theta)=" in line:
                r["E_exact"] = float(line.split("E_exact(theta)=")[1].split()[0])
            rows.append(r)
        for k, tag in (("E_vmc", "VMC energy = "), ("E_ed", "ED  energy = "), ("acc", "mean acceptance = "),
                       ("E_exact_final", "exact energy of final neural state = "), ("opt_s", "optimisation: ")):
            if line.startswith(tag):
                v = line[len(tag):].replace("s", "").split()
                final[k] = float(v[0])
                if k == "E_vmc":
                    final["E_vmc_err"] = float(v[2])
        if line.startswith("thermalisation acceptance"):
            final["therm_acc"] = float(line.split("=")[1])
        if line.startswith("ansatz:"):
            final["n_params"] = int(line.split()[1])
    return rows, final


def independent_eval(env, params_file, seed, chains=64, retained=64):
    """Fresh-chain MC + exact enumeration for one saved checkpoint, using the env's own modules."""
    sys.path.insert(0, str(env))
    for m in ("vmc", "bose_qstage", "bose_lattice"):
        sys.modules.pop(m, None)
    import jax
    import jax.numpy as jnp
    from flax import serialization
    import vmc
    from bose_qstage import BosonTransFormer, make_logpsi
    from bose_lattice import build_hamiltonian, enumerate_fock_bosons, observables_exact
    sys.path.pop(0)
    F = FLAGS
    L, N = F["L"], F["N"]
    model = BosonTransFormer(n_sites=L, n_max=N, d_model=F["dmodel"], depth=F["depth"], n_heads=F["heads"],
                             mlp_dims=(F["mlp"],), complex_out=False, embed_mode="table", reference=False)
    log_psi = make_logpsi(model, L)  # c = 0 at U < high_u_threshold in both runner versions
    lam = jnp.tile(jnp.array([F["J"], F["U"], N / L], dtype=jnp.float32), (chains, 1))
    x0 = vmc.init_configs(jax.random.PRNGKey(0), chains, L, N)
    template = model.init(jax.random.PRNGKey(1), x0, lam, train=False)
    params = serialization.from_bytes(template, Path(params_file).read_bytes())
    # exact
    basis = np.asarray(enumerate_fock_bosons(L, N), dtype=np.int32)
    H = build_hamiltonian(L, N, F["J"], F["U"])[0].tocsr()
    lam1 = jnp.broadcast_to(jnp.array([F["J"], F["U"], N / L], dtype=jnp.float32), (len(basis), 3))
    lp = np.asarray(log_psi(params, jnp.asarray(basis), lam1), dtype=np.float64)
    out = {}
    if not np.isfinite(lp).all():
        out["exact_nonfinite"] = True
    else:
        psi = np.exp(lp - lp.max()); psi /= np.linalg.norm(psi)
        Hpsi = H @ psi
        E = float(psi @ Hpsi); E2 = float(Hpsi @ Hpsi)
        ex = observables_exact(L, N, F["J"], F["U"])
        # observables_exact returns psi on the same enumerate_fock_bosons ordering
        assert np.array_equal(np.asarray(ex["basis"]), basis)
        unit = np.all(basis == 1, axis=1)
        out.update(E_full=E, var_full=E2 - E * E, E0=float(ex["E0"]), fidelity=float((ex["psi"] @ psi) ** 2),
                   p_unit=float(psi[unit] ** 2 @ np.ones(unit.sum())), p_unit_ED=float((ex["psi"][unit] ** 2).sum()),
                   gap=E - float(ex["E0"]), delta=(E - float(ex["E0"])) / L, rel_gap=(E - float(ex["E0"])) / abs(float(ex["E0"])))
    # fresh-chain Monte Carlo (random starts, unused seed, longer burn-in)
    sweep = vmc.make_sampler(log_psi, L, n_max=N)
    e_loc = vmc.make_local_energy(log_psi, L, F["J"], F["U"])
    key = jax.random.PRNGKey(seed)
    k1, k2, key = jax.random.split(key, 3)
    idx = jax.random.randint(k1, (chains, N), 0, L)
    x = jax.nn.one_hot(idx, L, dtype=jnp.int32).sum(axis=1)
    x, acc_burn = sweep(params, x, lam, k2, 2 * F["therm"] * L)
    E_s, accs, cfgs = [], [], []
    for _ in range(retained):
        key, ks = jax.random.split(key)
        x, acc = sweep(params, x, lam, ks, F["sweeps"] * L)
        E_s.append(np.asarray(e_loc(params, x, lam))); accs.append(float(acc)); cfgs.append(np.asarray(x))
    E_s = np.stack(E_s)            # (retained, chains)
    chain_means = E_s.mean(0)
    cfgs = np.concatenate(cfgs)
    out.update(E_mc=float(E_s.mean()), se_replica=float(chain_means.std(ddof=1) / np.sqrt(chains)),
               se_naive=float(E_s.std(ddof=1) / np.sqrt(E_s.size)), var_loc_mc=float(E_s.var()),
               acceptance=float(np.mean(accs)), distinct_states=int(len(np.unique(cfgs, axis=0))),
               frozen_chains=int(sum(len(np.unique(cfgs[c::chains], axis=0)) == 1 for c in range(chains))),
               eval_seed=seed, eval_chains=chains, eval_retained=retained)
    if "E_full" in out:
        out["mc_minus_full_se"] = (out["E_mc"] - out["E_full"]) / out["se_replica"] if out["se_replica"] > 0 else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["A", "B"], nargs="*", default=["A", "B"])
    a = ap.parse_args()
    sums = dict(l.split()[::-1] for l in (REPRO / "SHA256SUMS").read_text().splitlines())
    (REPRO / "results").mkdir(exist_ok=True)
    logs = NB / "logs"; logs.mkdir(exist_ok=True)
    rows = []
    for name in a.env:
        env = REPRO / f"env_{name}"
        for f, h in sums.items():
            if f.startswith(f"env_{name}/") and sha(REPRO / f) != h:
                raise SystemExit(f"hash mismatch {f}")
        print(f"[env {name}] {ENVS[name]}")
        run(env, env / "run_bh_pos_colab.py", logs / f"repro_{name}_verbatim.log")
        inst = make_instrumented(env)
        save = REPRO / "results" / f"ckpt_{name}"
        run(env, inst, logs / f"repro_{name}_instrumented.log", save_dir=save)
        tv, fv = parse_log(logs / f"repro_{name}_verbatim.log")
        ti, fi = parse_log(logs / f"repro_{name}_instrumented.log")
        identical = tv == ti and {k: v for k, v in fv.items() if k != "opt_s"} == {k: v for k, v in fi.items() if k != "opt_s"}
        print(f"  verbatim vs instrumented training trace identical: {identical}")
        res_file = REPRO / "results" / f"eval_{name}.json"
        done = json.loads(res_file.read_text()) if res_file.exists() else {}
        for k in CKPTS:
            if str(k) in done:
                continue
            print(f"  independent evaluation, step {k}", flush=True)
            done[str(k)] = independent_eval(env, save / f"params_{k:04d}.msgpack", seed=777_000 + k)
            res_file.write_text(json.dumps(done, indent=2) + "\n")
        summary = dict(env=name, description=ENVS[name], flags=FLAGS, verbatim_log=f"logs/repro_{name}_verbatim.log",
                       instrumented_identical=identical, runner_final=fv, trace=tv, independent=done,
                       E0_matches_expected=abs(fv.get("E_ed", np.nan) - EXPECTED_E0) < 5e-8)
        (REPRO / "results" / f"summary_{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
        for k in CKPTS:
            d = done[str(k)]
            rows.append(dict(env=name, step=k, **{kk: d.get(kk) for kk in (
                "E_full", "E0", "gap", "delta", "rel_gap", "fidelity", "var_full", "E_mc", "se_replica", "se_naive",
                "mc_minus_full_se", "acceptance", "distinct_states", "frozen_chains", "p_unit", "p_unit_ED")},
                runner_E_vmc=fv.get("E_vmc") if k == 500 else None, runner_E_vmc_err=fv.get("E_vmc_err") if k == 500 else None,
                runner_E_exact_final=fv.get("E_exact_final") if k == 500 else None, runner_opt_seconds=fv.get("opt_s"),
                trace_identical=identical))
    import csv
    out = NB / "results" / "reproduction.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
