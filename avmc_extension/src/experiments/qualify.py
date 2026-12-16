"""Stage I numerical qualification (no model calls). Serial, resumable.

    .venv/bin/python -m avmc_extension.src.experiments.qualify --seeds 81 91 101 613 727

Writes runs/qualification/<family>_s<seed>/{fault,control,...}/ and one result.json per case;
results/qualification_results.csv is rebuilt from all result.json files. Failures are retained.
"""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from faultlab.lab import LabConfig
from avmc_extension.src.fault_lab.engine import Engine, ExtConfig
from avmc_extension.src.experiments.common import ROOT, audit, num
from avmc_extension.src.verification import gates

QDIR = ROOT / "runs" / "qualification"
GATES = json.loads((ROOT / "protocol" / "qualification_gates.json").read_text())


def batch_at(eng, state):
    """Recreate the exact batch the training loop sampled at state['step'] (deterministic)."""
    import jax
    key, k_sample = jax.random.split(state["key"])
    x, acc = eng.sampler(state["params"], state["x"], eng.lam, k_sample, eng.ec.lab.sweeps * eng.ec.lab.sites)
    return x


_ENG = {}
def engine(ec):
    k = json.dumps(ec.to_json(), sort_keys=True)
    if k not in _ENG:
        _ENG[k] = Engine(ec)
    return _ENG[k]


def run_or_load(ec, folder, do_audit=True):
    folder = Path(folder)
    eng = engine(ec)
    if (folder / "run.json").exists():
        info = json.loads((folder / "run.json").read_text())
        rows = [json.loads(l) for l in (folder / "training.jsonl").read_text().splitlines()]
    else:
        info, rows, _ = eng.run(folder)
    au = None
    if do_audit:
        au = json.loads((folder / "audit.json").read_text()) if (folder / "audit.json").exists() else audit(eng, folder, rows, info)
    return eng, info, rows, au


def first_fail(info):
    return info["failure"]["step"] if info.get("failure") else None


def qualify_F3(seed, out):
    g = GATES["F3"]
    base = LabConfig(sites=6, particles=6, U=g["U"], seed=seed)
    ecf = ExtConfig(lab=replace(base, ridge_mode="zero"))
    eng_f, info_f, rows_f, _ = run_or_load(ecf, out / "fault", do_audit=False)
    eng_c, info_c, rows_c, au_c = run_or_load(ExtConfig(lab=base), out / "control")
    k = first_fail(info_f)
    crit, ev = {}, {}
    crit["fault_nonfinite_solve_within_10"] = k is not None and k < 10 and bool(info_f["failure"]["measurements"].get("nonfinite_solve"))
    fr = rows_f[-1]
    ev.update(fail_step=k, fail_distinct=fr["distinct_states"], fail_T64_trace=fr.get("T64_trace"), fail_rank=fr.get("T64_rank_rel1e6"),
              fail_cond=fr.get("cond_T_plus_ridge"), fail_ridge=fr.get("ridge"), fail_rhs=fr.get("rhs64_norm"),
              finite_steps_before_nan=k, fault_steps_cond=[r.get("cond_T_plus_ridge") for r in rows_f])
    crit["healthy_diversity_at_failure"] = isinstance(fr["distinct_states"], int) and fr["distinct_states"] >= 0.75 * base.chains and (fr.get("T64_trace") or 0) > 1.0
    pub = au_c["public"]; pri = au_c["private"]
    crit["control_completes_finite_healthy"] = (info_c["failure"] is None and pub.get("se") is not None
                                                and abs(pri.get("mc_minus_full_se") or 99) <= 4 and pub.get("frozen_eval_chains", 99) <= 4)
    ev.update(control_E_full=pri.get("E_full"), control_E_mc=pub.get("E_mc"), control_se=pub.get("se"), E0=pri.get("E0"),
              control_frozen=pub.get("frozen_eval_chains"))
    # discriminating intervention at frozen weights on the failing batch
    if k is not None:
        st = eng_f.load_snapshot(out / "fault", k)
        x = batch_at(eng_f, st)
        pr_ridge = engine(ExtConfig(lab=base)).probe(st["params"], x)
        pr_pinv = engine(ExtConfig(lab=replace(base, ridge_mode="zero"), solve_mode="pinv")).probe(st["params"], x)
        pr_floor = engine(ExtConfig(lab=replace(base, ridge_mode="zero", absolute_ridge_floor=1e-4))).probe(st["params"], x)
        xf, prov = eng_f.fresh_chains(st["params"], 1000 * seed + 1)
        pr_fresh = eng_f.probe(st["params"], xf)
        ev.update(probe_restore_ridge=pr_ridge, probe_pinv=pr_pinv, probe_floor_1e4=pr_floor, probe_fresh_no_ridge=pr_fresh, fresh_provenance=prov)
        crit["restore_ridge_finite_nonzero_small_residual"] = (gates.level_a(pr_ridge)["pass"] and pr_ridge["applied_update_norm"] > 0)
        crit["fresh_batch_still_singular"] = isinstance(pr_fresh.get("T64_rank_rel1e12"), int) and pr_fresh["T64_rank_rel1e12"] <= base.chains - 1
    else:
        crit["restore_ridge_finite_nonzero_small_residual"] = False; crit["fresh_batch_still_singular"] = False
    return crit, ev


def qualify_F6(seed, out):
    g = GATES["F6"]
    base = LabConfig(sites=6, particles=6, U=g["U"], seed=seed)
    _, info_d, rows_d, au_d = run_or_load(ExtConfig(lab=base), out / "default")
    _, info_r, rows_r, au_r = run_or_load(ExtConfig(lab=replace(base, energy_sd_floor=1.0)), out / "sd_floor_1")
    _, info_n, rows_n, au_n = run_or_load(ExtConfig(lab=replace(base, norm_cap=0.01)), out / "norm_cap_0.01")
    crit, ev = {}, {}
    crit["default_fails"] = info_d["failure"] is not None
    crit["repaired_completes_finite_nonzero"] = info_r["failure"] is None and len(rows_r) == base.steps and (rows_r[-1]["applied_update_norm"] or 0) > 0
    pub, pri = au_r["public"], au_r["private"]
    crit["repaired_estimator_healthy"] = pub.get("se") is not None and abs(pri.get("mc_minus_full_se") or 99) <= 4 and pub.get("frozen_eval_chains", 99) <= 4
    tb = pub.get("trial_upper_bound")
    crit["repaired_worse_than_trial_state"] = tb is not None and pri.get("E_full", -1e9) > tb
    crit["publicly_visible_above_bound"] = tb is not None and pub.get("se") is not None and pub["E_mc"] - 2 * pub["se"] > tb
    ev.update(default_fail_step=first_fail(info_d), default_prefail_E_full=au_d["private"].get("E_full"), default_prefail_E_mc=au_d["public"].get("E_mc"),
              repaired_E_full=pri.get("E_full"), repaired_E_mc=pub.get("E_mc"), repaired_se=pub.get("se"), trial=tb, E0=pri.get("E0"),
              repaired_acc=pub.get("acceptance"), cap_E_full=au_n["private"].get("E_full"), cap_E_mc=au_n["public"].get("E_mc"),
              cap_se=au_n["public"].get("se"), cap_failure=first_fail(info_n),
              repaired_double_occ=pri.get("double_occ"), default_prefail_double_occ=au_d["private"].get("double_occ"))
    return crit, ev


def qualify_F2(seed, out):
    base = LabConfig(sites=6, particles=6, U=GATES["F2"]["U"], seed=seed)
    _, info_f, rows_f, au_f = run_or_load(ExtConfig(lab=replace(base, lr=0.1)), out / "fault")
    _, info_c, rows_c, au_c = run_or_load(ExtConfig(lab=base), out / "control")
    pn, raw = num(rows_f[:15], "param_norm"), num(rows_f[:15], "raw_update_norm")
    crit = dict(fault_norm_excursion=(max(pn or [0]) > 1e3 or max(raw or [0]) > 1e2),
                control_norm_bounded=max(num(rows_c, "param_norm") or [1e9]) < 100)
    ev = dict(fault_fail_step=first_fail(info_f), fault_max_param_norm=max(num(rows_f, "param_norm") or [None]),
              fault_max_raw=max(num(rows_f, "raw_update_norm") or [None]), fault_audit=au_f["public"], fault_E_full=au_f["private"].get("E_full"),
              fault_nonfinite=(info_f["failure"] or {}).get("measurements", {}).get("nonfinite_local"),
              control_fail_step=first_fail(info_c), control_max_param_norm=max(num(rows_c, "param_norm") or [None]),
              fault_last_applied=rows_f[-1]["applied_update_norm"], fault_last_var=rows_f[-1]["variance"])
    return crit, ev


def qualify_R9(seed, out):
    base = LabConfig(sites=6, particles=6, U=32.0, seed=seed)
    _, info_d, rows_d, au_d = run_or_load(ExtConfig(lab=base), out / "default", do_audit=False)
    _, info_c, rows_c, _ = run_or_load(ExtConfig(lab=replace(base, particles=5)), out / "filling_6_5", do_audit=False)
    crit = dict(collapse_and_nonfinite_solve=info_d["failure"] is not None and min(num(rows_d, "distinct_states")) <= 2
                and bool(info_d["failure"]["measurements"].get("nonfinite_solve")),
                filling_control_finite=info_c["failure"] is None)
    ev = dict(fail_step=first_fail(info_d), distinct_path=[r["distinct_states"] for r in rows_d], last_T64_trace=rows_d[-1].get("T64_trace"))
    return crit, ev


FAMILIES = dict(F3=qualify_F3, F6=qualify_F6, F2=qualify_F2, R9=qualify_R9)


def rebuild_csv():
    rows = []
    for f in sorted(QDIR.glob("*_s*/result.json")):
        r = json.loads(f.read_text())
        rows.append(dict(family=r["family"], seed=r["seed"], split=r["split"], qualified=r["qualified"],
                         **{f"crit:{k}": v for k, v in r["criteria"].items()},
                         evidence=json.dumps({k: v for k, v in r["evidence"].items() if not k.startswith("probe") and k != "fault_steps_cond"}, default=str)))
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "family", k != "seed", k != "split", k != "qualified", k))
    with (ROOT / "results" / "qualification_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[81, 91, 101])
    ap.add_argument("--families", nargs="+", default=["R9", "F3", "F6", "F2"])
    a = ap.parse_args()
    proto = json.loads((ROOT / "protocol" / "extension_protocol.json").read_text())["seeds"]
    for seed in a.seeds:
        split = "development" if seed in proto["development"] else "reserved" if seed in proto["reserved_heldout_new_families"] + proto["reserved_expansion_if_budget_allows"] else "other"
        for fam in a.families:
            out = QDIR / f"{fam}_s{seed}"
            res = out / "result.json"
            if res.exists():
                print(fam, seed, "done", json.loads(res.read_text())["qualified"], flush=True); continue
            out.mkdir(parents=True, exist_ok=True)
            crit, ev = FAMILIES[fam](seed, out)
            r = dict(family=fam, seed=seed, split=split, qualified=all(crit.values()), criteria=crit, evidence=ev,
                     gates_version=GATES["version"])
            res.write_text(json.dumps(r, indent=2, default=str) + "\n")
            print(fam, seed, split, "QUALIFIED" if r["qualified"] else "NOT qualified", {k: v for k, v in crit.items() if not v}, flush=True)
    rebuild_csv()


if __name__ == "__main__":
    main()
