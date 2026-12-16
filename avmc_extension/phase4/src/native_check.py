"""Stage 2 validation: the Phase IV adapters reproduce each native solver when no modification is active.

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4.src.native_check

Checks (results -> phase4/results/native_check.json, logs -> phase4/logs/native_check/):
  1. Sampler replica == native vmc.make_sampler (A "old far" and B "corrected"): identical chains and acceptance.
  2. Local energy == Hamiltonian: sum_x |psi(x)|^2 E_loc(x) over the full basis equals <psi|H|psi> (with and
     without the Mott reference).
  3. VMC-A: adapter vs faultlab.lab.train (the Phase II/III training loop), 256 chains, 60 steps, U = 8 and 32:
     per-step energies identical and final checkpoint SHA-256 identical.
  4. VMC-B: adapter vs the native runner run_bh_pos_colab(5)(1).py executed as a subprocess from sources/B,
     60 steps, U = 8 (below threshold), 64 (native large-U) and 32 with --high_u_threshold 32: every printed
     value (E_MC, sigma2, acc, lr, step norm, E_exact(theta)) and the final MC estimate and exact energy agree.
"""
import json
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common import P4, ROOT, SRC, dump, load
from . import solver as S
from .evaluate import exact_eval, exact_system

OUT = P4 / "results" / "native_check.json"
LOG = P4 / "logs" / "native_check"
STEPS = 60
SEED = 11


def check_sampler():
    import jax
    res = []
    for ver, variant in (("A", "old_far"), ("B", "corrected")):
        sp = S.A_calibrated(8.0, SEED) if ver == "A" else S.B_native(8.0, SEED)
        sv = S.Solver(sp)
        st = sv.init_state()
        # perturb weights so the distribution is not uniform
        params = jax.tree.map(lambda a: a * 30.0, st["params"])
        native = load(ver, "vmc").make_sampler(sv.log_psi, sp.L, n_max=sp.N, p_local=0.5)
        key = jax.random.PRNGKey(5)
        xn, an = native(params, st["x"], sv.lam, key, 200)
        xr, ar, smp = sv.sampler(params, st["x"], sv.lam, key, 200)
        res.append(dict(version=ver, variant=variant, identical_chains=bool(np.array_equal(np.asarray(xn), np.asarray(xr))),
                        identical_acceptance=float(an) == float(ar), **smp))
    return res


def check_local_energy():
    import jax
    import jax.numpy as jnp
    res = []
    for sp in (S.B_native(8.0, SEED), S.B_native(64.0, SEED), S.A_calibrated(32.0, SEED)):
        sv = S.Solver(sp)
        params = jax.tree.map(lambda a: a * 20.0, sv.init_state()["params"])
        ex = exact_system(sp.L, sp.N, sp.J, sp.U)
        basis = jnp.asarray(ex["basis"])
        lam = jnp.tile(jnp.array([sp.J, sp.U, sp.N / sp.L], jnp.float32), (len(basis), 1))
        el = np.asarray(sv.e_loc(params, basis, lam), np.float64)
        lp = np.asarray(sv.log_psi(params, basis, lam)).real.astype(np.float64)
        p = np.exp(2 * (lp - lp.max())); p /= p.sum()
        ee = exact_eval(sv, params)
        res.append(dict(version=sp.version, U=sp.U, mott_ref=sv.eff["mott_ref"], E_from_eloc=float(p @ el), E_from_H=ee["E_full"],
                        abs_diff=abs(float(p @ el) - ee["E_full"])))
    return res


def check_A(U):
    from faultlab.lab import LabConfig, train
    folder = LOG / f"A_U{int(U)}_s{SEED}_faultlab"
    if folder.exists():
        shutil.rmtree(folder)
    info = train(LabConfig(sites=6, particles=6, U=U, seed=SEED, steps=STEPS, chains=256), folder)
    ref = [json.loads(l) for l in (folder / "training.jsonl").read_text().splitlines()]
    sv = S.Solver(S.A_calibrated(U, SEED, horizon=STEPS))
    st, rows, fail = sv.train(sv.init_state(), STEPS)
    e_same = all(r["energy"] == q["energy"] for r, q in zip(rows, ref)) and len(rows) == len(ref)
    lr_same = all(abs(r["lr_planned"] - q["learning_rate"]) == 0 for r, q in zip(rows, ref))
    acc_same = all(r["acceptance_reported"] == q["acceptance"] for r, q in zip(rows, ref))
    return dict(U=U, steps_native=len(ref), steps_adapter=len(rows), native_failure=info["failure"] is not None,
                adapter_failure=fail is not None, energies_identical=e_same, lr_identical=lr_same, acceptance_identical=acc_same,
                checkpoint_native=info["checkpoint"], checkpoint_adapter=sv.params_sha(st["params"]),
                checkpoint_identical=info["checkpoint"] == sv.params_sha(st["params"]))


PAT = re.compile(r"it\s+(\d+)\s+E_MC=\s*(\S+)\s+sigma2=\s*(\S+)\s+rel\.err=\S+\s+acc=(\S+)\s+lr=(\S+)\s+step=(\S+)(?:\s+\[capped x(\S+)\])?(?:\s+E_exact\(theta\)=\s*(\S+))?")


def check_B(U, threshold=None):
    tag = f"B_U{int(U)}_s{SEED}" + (f"_thr{int(threshold)}" if threshold else "")
    cmd = [sys.executable, "run_bh_pos_colab.py", "--L", "6", "--U", str(U), "--steps", str(STEPS), "--seed", str(SEED),
           "--exact_eval", "--exact_every", "10"] + (["--high_u_threshold", str(threshold)] if threshold else [])
    out = subprocess.run(cmd, cwd=SRC / "B", capture_output=True, text=True, check=True).stdout
    (LOG / f"{tag}_native.log").write_text(" ".join(cmd) + "\n" + out)
    nat = {int(m.group(1)): m.groups() for m in PAT.finditer(out)}
    fin = float(re.search(r"VMC energy = (\S+)", out).group(1))
    fin_exact = float(re.search(r"exact energy of final neural state = (\S+)", out).group(1))
    sp = S.B_native(U, SEED, horizon=STEPS, **({"high_u_threshold": float(threshold)} if threshold else {}))
    sv = S.Solver(sp)
    st0 = sv.init_state()
    st, rows, fail = sv.train(st0, STEPS)
    import jax
    mism = []
    for it, g in nat.items():
        r = rows[it]
        mine = dict(E=f"{r['energy']:.6f}", s2=f"{r['variance']:.5f}", acc=f"{r['acceptance_reported']:.3f}",
                    lr=f"{r['lr_applied']:.3g}", step=f"{r['raw_update_norm']:.3g}")
        theirs = dict(E=g[1], s2=g[2], acc=g[3], lr=g[4], step=g[5])
        for k in mine:
            if mine[k] != theirs[k]:
                # last-digit reduction-order differences in printed mean/variance are tolerated (|diff| <= 1 ulp printed)
                tol = {"E": 1.5e-6, "s2": 1.5e-5}.get(k, 0)
                if not (tol and abs(float(mine[k]) - float(theirs[k])) <= tol):
                    mism.append((it, k, mine[k], theirs[k]))
    # exact energies at the printed checkpoints need weights at that step: recompute along a second pass
    sv2 = S.Solver(sp)
    s2 = sv2.init_state()
    exact_mism = []
    for it in sorted(nat):
        if nat[it][7] is None:
            continue
        s2, _, _ = sv2.train(s2, it + 1 - s2["step"])
        mine = f"{exact_eval(sv2, s2['params'])['E_full']:.6f}"
        if abs(float(mine) - float(nat[it][7])) > 1e-5:  # evaluator float32 log-psi rounding only
            exact_mism.append((it, mine, nat[it][7]))
    # final 50-block estimate exactly as the runner computes it (same key stream, same training chains)
    key, x, Es = st["key"], st["x"], []
    for _ in range(50):
        key, ks = jax.random.split(key)
        x, acc, _ = sv.sampler(st["params"], x, sv.lam, ks, 4 * sp.sweeps * sp.L)
        Es.append(np.asarray(sv.e_loc(st["params"], x, sv.lam)))
    E_final = float(np.concatenate(Es).mean())
    return dict(tag=tag, U=U, threshold=threshold or 50.0, effective=sv.eff, printed_rows=len(nat), printed_mismatches=mism,
                exact_mismatches=exact_mism, final_native=fin, final_adapter=float(f"{E_final:.8f}"),
                final_abs_diff=abs(fin - E_final), final_exact_native=fin_exact,
                final_exact_adapter=exact_eval(sv, st["params"])["E_full"], adapter_failure=fail is not None,
                pass_=(not mism and not exact_mism and abs(fin - E_final) < 2e-6))


PAT_A = re.compile(r"it\s+(\d+)\s+E_MC=\s*(\S+)\s+sigma2=\s*(\S+)\s+rel\.err=\S+\s+acc=(\S+)(?:\s+E_exact\(theta\)=\s*(\S+))?")


def check_A_runner(U):
    """VMC-A original runner solver/run_bh_pos_colab.py (archived as sources/A/run_bh_pos_colab.py)."""
    tag = f"Arunner_U{int(U)}_s{SEED}"
    cmd = [sys.executable, "run_bh_pos_colab.py", "--L", "6", "--U", str(U), "--steps", str(STEPS), "--seed", str(SEED),
           "--exact_eval", "--exact_every", "10"]
    out = subprocess.run(cmd, cwd=SRC / "A", capture_output=True, text=True, check=True).stdout
    (LOG / f"{tag}_native.log").write_text(" ".join(cmd) + "\n" + out)
    nat = {int(m.group(1)): m.groups() for m in PAT_A.finditer(out)}
    fin = float(re.search(r"VMC energy = (\S+)", out).group(1))
    sp = S.A_runner(U, SEED, horizon=STEPS)
    sv = S.Solver(sp)
    st, rows, fail = sv.train(sv.init_state(), STEPS)
    import jax
    mism = []
    fstep = fail["step"] if fail else None
    nan_consistent = True
    for it, g in nat.items():
        if fstep is not None and it >= fstep:
            # the native runner never checks finiteness: after the first nonfinite step it continues with NaN weights
            nan_consistent &= g[1] == "nan"
            continue
        r = rows[it]
        for k, mine, theirs, tol in (("E", f"{r['energy']:.6f}", g[1], 1.5e-6), ("s2", f"{r['variance']:.5f}", g[2], 1.5e-5),
                                     ("acc", f"{r['acceptance_reported']:.3f}", g[3], 0)):
            if mine != theirs and abs(float(mine) - float(theirs)) > tol + 3e-7 * abs(float(theirs)):   # float32 reduction order
                mism.append((it, k, mine, theirs))
    fe = float(re.search(r"exact energy of final neural state = (\S+)", out).group(1))
    if fail:
        return dict(tag=tag, U=U, effective=sv.eff, printed_rows=len(nat), printed_mismatches=mism, adapter_failure_step=fstep,
                    adapter_failure=fail["reason"], native_final=fin, native_final_exact=fe, native_nan_after_failure=nan_consistent,
                    note="native runner silently continues with NaN weights; the adapter stops at the first nonfinite step",
                    pass_=(not mism and nan_consistent and np.isnan(fin)))
    key, x, Es = st["key"], st["x"], []
    for _ in range(50):
        key, ks = jax.random.split(key)
        x, acc, _ = sv.sampler(st["params"], x, sv.lam, ks, 4 * sp.sweeps * sp.L)
        Es.append(np.asarray(sv.e_loc(st["params"], x, sv.lam)))
    E_final = float(np.concatenate(Es).mean())
    mine_fe = exact_eval(sv, st["params"])["E_full"]
    return dict(tag=tag, U=U, effective=sv.eff, printed_rows=len(nat), printed_mismatches=mism, final_native=fin,
                final_adapter=E_final, final_abs_diff=abs(fin - E_final), final_exact_native=fe, final_exact_adapter=mine_fe,
                pass_=(not mism and abs(fin - E_final) < 2e-6 and abs(fe - mine_fe) < 1e-5))


def main_runner():
    LOG.mkdir(parents=True, exist_ok=True)
    res = json.loads(OUT.read_text())
    res["A_runner"] = [check_A_runner(U) for U in (8.0, 32.0)]
    print(json.dumps(res["A_runner"], indent=1, default=str))
    res["all_pass"] = (all(r["identical_chains"] and r["identical_acceptance"] for r in res["sampler"])
                       and all(r["abs_diff"] < 1e-6 for r in res["local_energy"])
                       and all(r["energies_identical"] and r["checkpoint_identical"] for r in res["A"])
                       and all(r["pass_"] for r in res["B"]) and all(r["pass_"] for r in res["A_runner"]))
    dump(OUT, res)
    print("ALL PASS" if res["all_pass"] else "SOME CHECKS FAILED", "->", OUT)


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    res = dict(sampler=check_sampler(), local_energy=check_local_energy())
    print(json.dumps(res, indent=1, default=str))
    res["A"] = [check_A(U) for U in (8.0, 32.0)]
    print(json.dumps(res["A"], indent=1, default=str))
    res["B"] = [check_B(8.0), check_B(64.0), check_B(32.0, threshold=32)]
    print(json.dumps(res["B"], indent=1, default=str))
    res["all_pass"] = (all(r["identical_chains"] and r["identical_acceptance"] for r in res["sampler"])
                       and all(r["abs_diff"] < 1e-6 for r in res["local_energy"])
                       and all(r["energies_identical"] and r["checkpoint_identical"] for r in res["A"])
                       and all(r["pass_"] for r in res["B"]))
    dump(OUT, res)
    print("ALL PASS" if res["all_pass"] else "SOME CHECKS FAILED", "->", OUT)


if __name__ == "__main__":
    main_runner() if sys.argv[1:] == ["runner"] else main()
