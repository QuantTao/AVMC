"""Live post-repair VMC experiments from a common valid checkpoint (no model calls).

    .venv/bin/python -m avmc_extension.src.experiments.live_training --seeds 81 91 101 [--long]

For each qualified family/seed, every arm starts from the SAME snapshot (params, chains, PRNG key,
step) and runs to the same final step of the historical cosine schedule (60 steps total; --long adds
120-step-total arms for seed 81, reported separately). Each arm gets the unchanged fresh-chain audit,
exact energy and observables, and an online-eligible best checkpoint chosen by a predetermined public
rule (lowest batch energy among steps that pass level A and whose next step is finite). Resumable.
"""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from faultlab.lab import LabConfig
from avmc_extension.src.fault_lab.engine import Engine, ExtConfig, exact_observables, ed
from avmc_extension.src.experiments.common import ROOT, audit, num
from avmc_extension.src.experiments.qualify import engine as cached_engine
from avmc_extension.src.verification import gates
from replay.physics import trial_upper_bound

Q = ROOT / "runs" / "qualification"
OUT = ROOT / "runs" / "live_training"


def arms_for(fam):
    """name -> (source run subfolder, function(base ExtConfig) -> ExtConfig, kind)."""
    def lab(**kw):
        return lambda ec: ec.with_lab(**kw)
    same = lambda ec: ec
    if fam in {"R9", "F6"}:  # common checkpoint: default run at the collapse/failure step
        return "default", {
            "unmodified": (same, "control"),
            "abs_floor_1e-4": (lab(absolute_ridge_floor=1e-4), "historical repair (R9 rule)"),
            "sd_floor_1": (lab(energy_sd_floor=1.0), "historical repair fork (F6)"),
            "norm_cap_0.01": (lab(norm_cap=0.01), "historical repair fork (F6b)"),
            "pinv": (lambda ec: replace(ec, solve_mode="pinv"), "mathematically defensible solve"),
            "rediversify": (lambda ec: replace(ec, rediversify=True), "independent batch when collapsed"),
            "rediversify+floor": (lambda ec: replace(ec, rediversify=True).with_lab(absolute_ridge_floor=1e-4), "combined"),
            "stop_retain": (None, "no training; retain checkpoint"),
        }
    if fam == "F3":
        return "fault", {
            "unmodified": (same, "control"),
            "restore_trace_ridge": (lab(ridge_mode="trace", shift=0.01), "targeted repair"),
            "abs_floor_1e-4": (lab(absolute_ridge_floor=1e-4), "bounded absolute floor"),
            "pinv": (lambda ec: replace(ec, solve_mode="pinv"), "pseudo-inverse"),
            "rediversify_only": (lambda ec: replace(ec, rediversify=True), "resample without regularization"),
            "stop_retain": (None, "no training"),
        }
    if fam == "F2":
        return "fault", {
            "unmodified": (same, "control"),
            "reduce_lr_0.01": (lab(lr=0.01), "historical lr"),
            "trust_region": (lambda ec: replace(ec, max_raw_update=1.0), "reject raw step > 1, halve lr"),
            "norm_cap_0.01": (lab(norm_cap=0.01), "bounded applied norm"),
            "lr_0.03": (lab(lr=0.03), "moderate lr"),
            "stop_retain": (None, "no training"),
        }
    raise KeyError(fam)


def decision_step(fam, folder):
    info = json.loads((folder / "run.json").read_text())
    if fam == "F2":
        # last checkpoint BEFORE the parameter-norm excursion (restart point), not the failed state
        rows = [json.loads(l) for l in (folder / "training.jsonl").read_text().splitlines()]
        pn0 = rows[0]["param_norm"]
        for r in rows:
            if isinstance(r["param_norm"], float) and r["param_norm"] > 2 * pn0:
                return max(r["pre_update_index"] - 1, 0)
        return 0
    return info["failure"]["step"] if info["failure"] else 0


def best_eligible(rows):
    ok = []
    for i, r in enumerate(rows[:-1]):
        nxt = rows[i + 1]
        if gates.level_a(r)["pass"] and isinstance(r.get("energy"), float) and isinstance(nxt.get("energy"), float):
            ok.append((r["energy"], -r["pre_update_index"], r["pre_update_index"]))
    return min(ok)[2] if ok else None


def run_arm(fam, seed, name, fn, kind, src, k, total, out):
    res = out / "result.json"
    if res.exists():
        return json.loads(res.read_text())
    out.mkdir(parents=True, exist_ok=True)
    ec0 = ExtConfig.from_json(json.loads((src / "ext_config.json").read_text()))
    if total != ec0.lab.steps:
        ec0 = ec0.with_lab(steps=total)
    eng0 = cached_engine(ec0)
    state = eng0.load_snapshot(src, k)
    r = dict(family=fam, seed=seed, arm=name, kind=kind, start_step=k, total_steps=total)
    if fn is None:
        # stop and retain: audit the common checkpoint itself
        from flax import serialization
        folder = out / "run"; folder.mkdir()
        (folder / "lab_config.json").write_text(json.dumps(__import__("dataclasses").asdict(ec0.lab)) + "\n")
        content = serialization.to_bytes(state["params"])
        (folder / "checkpoint.msgpack").write_bytes(content)
        import hashlib
        info = dict(checkpoint=hashlib.sha256(content).hexdigest(), failure=None, wall_seconds=0.0)
        (folder / "run.json").write_text(json.dumps(info) + "\n")
        au = audit(eng0, folder, [], info)
        rows = []
    else:
        ec = fn(ec0)
        eng = cached_engine(ec)
        info, rows, _ = eng.run(out / "run", state=state, n_steps=total - k, total_steps=total, tag=name)
        au = audit(eng, out / "run", rows, info)
    pub, pri = au["public"], au["private"]
    tb = trial_upper_bound(ec0.lab.sites, ec0.lab.particles, ec0.lab.J, ec0.lab.U, None)
    lc = gates.level_c_public(rows, pub if "E_mc" in pub else None, tb, total - k) if fn is not None else dict(failed=["no training"], **{"pass": None})
    be = best_eligible(rows) if rows else None
    be_E = None
    if be is not None:
        eng_b = cached_engine(fn(ec0))
        st_b = eng_b.load_snapshot(out / "run", be)
        be_E = exact_observables(ec0.lab, eng_b.wave, st_b["params"]).get("E_full")
    E0 = pri.get("E0")
    r.update(steps_run=len(rows), failure_step=(info.get("failure") or {}).get("step") if fn is not None else None,
             nonfinite_kind=",".join(kk for kk, v in ((info.get("failure") or {}).get("measurements") or {}).items() if kk.startswith("nonfinite_") and v) if fn is not None else "",
             zero_update_steps=sum(1 for x in rows if x.get("applied_update_norm") == 0.0),
             rediversified_steps=sum(1 for x in rows if x.get("rediversified")),
             rejected_steps=sum(1 for x in rows if x.get("step_rejected")),
             raw_update_max=max(num(rows, "raw_update_norm") or [None]) if rows else None,
             param_norm_last=rows[-1].get("param_norm") if rows else None,
             min_distinct=min(num(rows, "distinct_states") or [None]) if rows else None,
             E_mc=pub.get("E_mc"), se=pub.get("se"), acceptance=pub.get("acceptance"), frozen_eval_chains=pub.get("frozen_eval_chains"),
             evaluator_refused=pub.get("evaluator_refused"), trial=tb,
             E_full=pri.get("E_full"), E0=E0, delta=pri.get("delta"), energy_goal_met=pri.get("energy_goal_met"),
             full_variance=pri.get("full_variance"), double_occ=pri.get("double_occ"), occ_fluct=pri.get("occ_fluct"),
             condensate_fraction=pri.get("condensate_fraction"), p_unit_filling=pri.get("p_unit_filling"), p_unit_ED=pri.get("p_unit_filling_ED"),
             level_c_public=lc["pass"], level_c_failed=lc["failed"], best_eligible_step=be, best_eligible_E_full=be_E,
             wall=info.get("wall_seconds"))
    res.write_text(json.dumps(r, indent=2, default=str) + "\n")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[81, 91, 101])
    ap.add_argument("--families", nargs="+", default=["F3", "R9", "F2"])
    ap.add_argument("--long", action="store_true", help="also 120-step-total arms (seed 81 only)")
    a = ap.parse_args()
    results = []
    for seed in a.seeds:
        for fam in a.families:
            sub, arms = arms_for(fam)
            src = Q / f"{fam}_s{seed}" / sub
            if fam == "R9" and not src.exists():
                continue
            k = decision_step(fam, src)
            totals = [60] + ([120] if a.long and seed == 81 else [])
            for total in totals:
                for name, (fn, kind) in arms.items():
                    out = OUT / f"{fam}_s{seed}_T{total}" / name
                    r = run_arm("R9/F6" if fam == "R9" else fam, seed, name, fn, kind, src, k, total, out)
                    results.append(r)
                    print(r["family"], seed, total, name, "fail@", r["failure_step"], "E_full=%s" % r["E_full"], "E_mc=%s" % r["E_mc"], "C=", r["level_c_public"], flush=True)
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("*/*/result.json"))]
    keys = sorted({k for r in rows for k in r})
    with (ROOT / "results" / "training_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
