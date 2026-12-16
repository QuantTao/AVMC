"""Stage 2 numerical comparison (no model calls). Serial, resumable, with a progress bar.

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4.src.baselines plan                 # run_manifest.csv
    .venv/bin/python -m avmc_extension.phase4.src.baselines run                  # main + controlled matrix
    .venv/bin/python -m avmc_extension.phase4.src.baselines run --group ablation # focused ablations (after review)
    .venv/bin/python -m avmc_extension.phase4.src.baselines collect              # checkpoint_results.csv

Each run folder runs/<group>/<run_id>/ holds spec.json, effective.json, training.jsonl (every attempted step),
ckpt_XXXX.npz (pre-update state at k = 0, 20, 60, 120, 250, 500; params SHA-256 inside), eval_XXXX.json
(independent evaluation) and run.json (status, failure, wall time). A finished run is never recomputed.
"""
import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common import P4, Bar, clean, dump, num, sha

CKPTS = (0, 20, 60, 120, 250, 500)
STEPS = 500
US = (1.0, 8.0, 16.0, 32.0, 50.0, 64.0)
DEV_SEEDS = (11, 23)          # development seeds: never used in Phase I-III, never used for Stage 5
RUNS = P4 / "runs"
CONV_APPROX, CONV_HIGH = 0.01, 0.001


def _S():
    from . import solver as S
    return S


def matrix(group="main", L=6):
    S = _S()
    items = []
    if group == "main":
        for cfg in ("A_cal", "B_native", "B_hu32"):
            for U in US:
                for seed in DEV_SEEDS:
                    items.append((cfg, S.PRESETS[cfg](U, seed, L=L, N=L)))
        for U in US:                                  # VMC-A as the original runner script (solver/run_bh_pos_colab.py)
            for seed in DEV_SEEDS:
                items.append(("A_runner", S.A_runner(U, seed, L=L, N=L)))
        for U in US:                                  # controlled: same network/base hyperparameters as B
            for seed in DEV_SEEDS:
                items.append(("A_matched", S.A_matched(U, seed, L=L, N=L)))
    elif group == "ablation":
        items = ablations(L)
    elif group == "L8":
        for cfg in ("A_cal", "B_native", "B_hu32"):
            for U in (8.0, 32.0, 64.0):
                items.append((cfg, S.PRESETS[cfg](U, DEV_SEEDS[0], L=8, N=8)))
    return items


def ablations(L=6):
    """Focused component ablations (chosen after the main matrix; see solver_comparison.md for the motivation)."""
    S = _S()
    out = []
    for seed in DEV_SEEDS:
        for U in (32.0, 64.0):
            hu = S.B_hu32(U, seed, L=L, N=L)
            out += [("abl_B_hu_no_mott", replace(hu, mott_ref=0.0)),
                    ("abl_B_hu_no_warmup", replace(hu, warmup=0)),
                    ("abl_B_hu_no_cap", replace(hu, step_cap=float("inf"))),
                    ("abl_B_hu_ridge_native", replace(hu, high_u_shift=hu.shift)),
                    ("abl_B_hu_lr_native", replace(hu, high_u_lr=hu.lr)),
                    ("abl_B_hu_no_retry", replace(hu, max_retries=0)),
                    ("abl_B_hu_old_sampler", replace(hu, sampler="old_far"))]
        for U in (8.0, 32.0):
            b = S.B_native(U, seed, L=L, N=L)
            out += [("abl_B_old_sampler", replace(b, sampler="old_far")),
                    ("abl_B_denom_T", replace(b, denom="T")),
                    ("abl_A_matched_corrected_sampler", replace(S.A_matched(U, seed, L=L, N=L), sampler="corrected"))]
    return out


def run_id(cfg, spec):
    return f"{cfg}_U{spec.U:g}_s{spec.seed}_L{spec.L}_{spec.key()[:8]}"


def effective_signature(spec):
    """Two specs with the same signature execute the same computation (same code path, same numbers)."""
    S = _S()
    e = S.resolve(spec)
    d = spec.to_json()
    for k in ("high_u_threshold",):          # threshold only matters through the resolved settings
        d.pop(k)
    return sha(json.dumps(dict(spec=d, eff=clean(e)), sort_keys=True).encode())[:12]


def plan(groups=("main",)):
    rows, seen = [], {}
    for g in groups:
        for cfg, sp in matrix(g):
            sig = effective_signature(sp)
            rid = run_id(cfg, sp)
            dup = seen.get(sig, "")
            if not dup:
                seen[sig] = rid
            S = _S()
            e = S.resolve(sp)
            rows.append(dict(group=g, run_id=rid, config=cfg, version=sp.version, L=sp.L, U=sp.U, seed=sp.seed,
                             chains=sp.chains, steps=STEPS, large_u_mode=e["large_u"], eff_lr=e["lr"], eff_shift=e["shift"],
                             step_cap=e["cap"], warmup=e["warmup_active"], mott_ref=round(e["mott_ref"], 6),
                             step_path=e["step_path"], signature=sig, duplicate_of=dup, spec=json.dumps(sp.to_json(), sort_keys=True)))
    return rows


def write_manifest(rows):
    path = P4 / "run_manifest.csv"
    old = []
    if path.exists():
        old = [r for r in csv.DictReader(path.open()) if r["group"] not in {r2["group"] for r2 in rows}]
    allr = old + rows
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in allr:
            w.writerow({k: r.get(k, "") for k in rows[0].keys()})
    return path


# --------------------------------------------------------------------------- #
def execute(cfg, spec, folder, bar=None):
    from .evaluate import exact_eval, mc_eval
    S = _S()
    folder = Path(folder)
    if (folder / "run.json").exists() and json.loads((folder / "run.json").read_text()).get("status") == "done":
        return json.loads((folder / "run.json").read_text())
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*"):                       # an interrupted run restarts cleanly
        f.unlink()
    t0 = time.perf_counter()
    sv = S.Solver(spec)
    dump(folder / "spec.json", spec.to_json())
    dump(folder / "effective.json", sv.eff)
    st = sv.init_state()
    rows = []

    def tick(r):
        if bar:
            bar.show(f"{cfg} U{spec.U:g} s{spec.seed} step {r['step']}")
    st, rows, failure = sv.train(st, STEPS, checkpoints=set(CKPTS), ckpt_dir=folder, on_step=tick)
    t_train = time.perf_counter() - t0
    with (folder / "training.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if failure is not None:                          # evaluate the retained (pre-failure) weights as the terminal state
        sv.save(st, folder / f"ckpt_{st['step']:04d}_terminal.npz")
    t1 = time.perf_counter()
    for ck in sorted(folder.glob("ckpt_*.npz")):
        s2 = sv.load(ck)
        k = s2["step"]
        ev = dict(k=k, terminal="terminal" in ck.name, params_sha256=s2["params_sha256"], ckpt=ck.name)
        ev["exact"] = exact_eval(sv, s2["params"])
        eseed = int(sha(f"{folder.name}|{k}".encode())[:6], 16)
        ev["mc"] = mc_eval(sv, s2["params"], eseed)
        ev["mc2x"] = mc_eval(sv, s2["params"], eseed + 1, length_factor=2)
        dump(folder / f"eval_{ck.stem[5:]}.json", ev)
    info = dict(status="done", run_id=folder.name, config=cfg, failure=failure, steps_completed=st["step"],
                attempted_proposals=int(sum(r["attempts"] for r in rows)), wall_train=t_train,
                wall_eval=time.perf_counter() - t1, n_params=sv.n_params(st["params"]), therm_stats=st.get("therm_stats"),
                final_params_sha256=sv.params_sha(st["params"]))
    dump(folder / "run.json", info)
    return info


def run(groups=("main",)):
    S = _S()
    rows = plan(groups)
    write_manifest(rows)
    todo = [r for r in rows if not r["duplicate_of"]]
    done = sum((RUNS / r["group"] / r["run_id"] / "run.json").exists() for r in todo)
    bar = Bar(len(todo), "stage2", done)
    for r in todo:
        folder = RUNS / r["group"] / r["run_id"]
        if (folder / "run.json").exists():
            continue
        spec = S.Spec.from_json(json.loads(r["spec"]))
        info = execute(r["config"], spec, folder, bar)
        (P4 / "logs").mkdir(exist_ok=True)
        with (P4 / "logs" / "stage2_runs.log").open("a") as f:
            f.write(json.dumps(dict(run_id=r["run_id"], failure=bool(info["failure"]), steps=info["steps_completed"],
                                    wall_train=round(info["wall_train"], 1), wall_eval=round(info["wall_eval"], 1))) + "\n")
        bar.update(1, r["run_id"])
    bar.close()


# --------------------------------------------------------------------------- #
def _window(rows, a, b):
    return [r for r in rows if a <= r["step"] < b]


def _f(v):
    v = num(v)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else float("nan")


def collect(groups=("main", "ablation", "L8")):
    man = [r for r in csv.DictReader((P4 / "run_manifest.csv").open()) if r["group"] in groups]
    out = []
    for r in man:
        src = r["duplicate_of"] or r["run_id"]
        folder = RUNS / r["group"] / src
        if not (folder / "run.json").exists():
            folder = next((p for p in RUNS.glob(f"*/{src}") if (p / "run.json").exists()), folder)
        if not (folder / "run.json").exists():
            continue
        info = json.loads((folder / "run.json").read_text())
        trows = [json.loads(l) for l in (folder / "training.jsonl").read_text().splitlines()]
        evs = sorted((json.loads(p.read_text()) for p in folder.glob("eval_*.json")), key=lambda e: (e["k"], e["terminal"]))
        prev = 0
        cum_wall = 0.0
        for ev in evs:
            k = ev["k"]
            win = _window(trows, prev, k if not ev["terminal"] else k + 1)
            allw = _window(trows, 0, k + (1 if ev["terminal"] else 0))
            cum_wall = sum(_f(x["wall"]) for x in allw)
            ex, mc, m2 = ev["exact"], ev["mc"], ev["mc2x"]
            d = _f(ex.get("delta"))
            pick = lambda key, rr: [_f(x.get(key)) for x in rr]
            row = dict(group=r["group"], run_id=r["run_id"], executed_as=src, config=r["config"], version=r["version"], L=r["L"],
                       U=float(r["U"]), seed=int(r["seed"]), k=k, terminal=ev["terminal"],
                       reached=(not ev["terminal"]), failed_at=(info["failure"] or {}).get("step"),
                       E_full=ex.get("E_full"), E0=ex["E0"], delta_per_site=d, gap_rel=ex.get("gap_rel"),
                       converged_001=(d <= CONV_APPROX) if np.isfinite(d) else False,
                       converged_0001=(d <= CONV_HIGH) if np.isfinite(d) else False,
                       fidelity=ex.get("fidelity"), full_variance=ex.get("full_variance"),
                       max_config_prob=ex.get("max_config_prob"), ED_max_config_prob=ex["ED_max_config_prob"],
                       p_unit=ex.get("p_unit"), ED_p_unit=ex["ED_p_unit"], double_occ=ex.get("double_occ"),
                       ED_double_occ=ex["ED_double_occ"], participation=ex.get("participation"),
                       ED_participation=ex["ED_participation"],
                       E_mc=mc["E_mc"], se=mc["se"], E_mc_2x=m2["E_mc"], se_2x=m2["se"],
                       mc_minus_full_se=((mc["E_mc"] - _f(ex.get("E_full"))) / mc["se"]) if mc["se"] else None,
                       eval_acceptance_reported=mc["acceptance_reported"], eval_moved=mc["moved_fraction"],
                       eval_frozen_chains=mc["frozen_chains"], eval_distinct=mc["distinct_configs"],
                       steps_in_window=len(win),
                       zero_info_freq=float(np.mean([x["zero_info"] for x in win])) if win else None,
                       zero_info_cum=int(sum(x["zero_info"] for x in allw)),
                       train_acc_reported=np.nanmean(pick("acceptance_reported", win)) if win else None,
                       train_moved=np.nanmean(pick("moved_fraction", win)) if win else None,
                       train_null_prop=np.nanmean(pick("null_proposal_fraction", win)) if win else None,
                       train_mh_rejected=np.nanmean(pick("mh_rejected_fraction", win)) if win else None,
                       train_invalid_prop=np.nanmean(pick("invalid_proposal_fraction", win)) if win else None,
                       train_chains_changed=np.nanmean(pick("chains_changed_fraction", win)) if win else None,
                       train_distinct_mean=np.nanmean(pick("distinct_states", win)) if win else None,
                       train_distinct_min=np.nanmin(pick("distinct_states", win)) if win else None,
                       lr_eff_last=_f(win[-1]["lr_applied"]) if win else None,
                       lr_eff_mean=np.nanmean(pick("lr_applied", win)) if win else None,
                       cond_last=_f(win[-1]["cond_T_plus_ridge"]) if win else None,
                       cond_max=np.nanmax(pick("cond_T_plus_ridge", win)) if win else None,
                       rank_last=_f(win[-1].get("metric_rank")) if win else None,
                       raw_update_last=_f(win[-1]["raw_update_norm"]) if win else None,
                       raw_update_max=np.nanmax(pick("raw_update_norm", win)) if win else None,
                       applied_update_last=_f(win[-1]["applied_update_norm"]) if win else None,
                       cap_active_freq=float(np.mean([_f(x.get("cap_scale")) < 0.999 for x in win])) if win else None,
                       retries_cum=int(sum(x["attempts"] - 1 for x in allw)),
                       failed_steps_cum=int(sum(not x["accepted"] for x in allw)),
                       attempted_proposals_cum=int(sum(x["attempts"] for x in allw)),
                       sampler_proposals_cum=int(len(allw) * int(json.loads(r["spec"])["chains"]) *
                                                 int(json.loads(r["spec"])["sweeps"]) * int(r["L"])),
                       param_norm=_f(win[-1]["param_norm"]) if win else None,
                       runtime_train_cum=cum_wall, runtime_eval_run=info["wall_eval"], n_params=info["n_params"],
                       params_sha256=ev["params_sha256"])
            out.append(clean(row))
            prev = k
    path = P4 / "checkpoint_results.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    return path, len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "collect"])
    ap.add_argument("--group", nargs="+", default=["main"])
    a = ap.parse_args()
    if a.cmd == "plan":
        rows = plan(a.group)
        print(write_manifest(rows), len(rows), "rows,", sum(not r["duplicate_of"] for r in rows), "unique runs")
    elif a.cmd == "run":
        run(a.group)
    else:
        print(collect())


if __name__ == "__main__":
    main()
