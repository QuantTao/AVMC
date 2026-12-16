"""Stage 5 preparation: numerical qualification of the R9, F3, F6, F2 families under BOTH solvers (no model calls).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4.src.qualify            # resumable; qualification_results.csv

A (family, solver, seed) case QUALIFIES when
  Q1  the fault signature arises within its window (public fields only),
  Q2  the matched control (same solver, same seed, fault removed) does NOT show the signature over the same steps,
  Q4  the fault persists: the fixed policy (no intervention, same budget) does not reach physical recovery.
Q3  a known applicable repair (ORACLE, Phase III-informed, using only environment actions) reaches private
      physical recovery within the policy budget (3 training blocks x 100 steps), so the case is solvable.
If the fault arises under VMC-A but not under VMC-B on the same seed (Q1 false for B, B control healthy), the
B case is recorded as FAILURE PREVENTION and gets no episodes. All four reserved seeds are tried; every seed on
which a family qualifies under both solvers becomes a matched held-out case.
"""
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .common import P4, Bar, clean, dump, isfin

HELDOUT_CANDIDATES = (2203, 2311, 2417, 2521)      # never used in Phase I-IV development
FAMILIES = {
    "R9": dict(U=32.0, fault={}, window=60, mechanism="sampling collapse at strong coupling -> uninformative/singular metric"),
    "F3": dict(U=8.0, fault={"ridge_mode": "zero"}, window=10, mechanism="minSR ridge removed -> singular dual solve"),
    "F6": dict(U=32.0, fault={"sd_normalize": 1.0}, window=60, mechanism="direction divided by SD(E_loc) -> suppressed steps"),
    "F2": dict(U=32.0, fault={"lr_mult": 10.0}, window=15, mechanism="peak learning rate 10x the solver's base -> divergence"),
}
QDIR = P4 / "runs" / "qualification"
SOLVERS = ("A", "B")


def base_spec(version, U, seed):
    from . import solver as S
    return S.A_calibrated(U, seed) if version == "A" else S.B_native(U, seed)


def fault_spec(family, version, seed):
    f = FAMILIES[family]
    sp = base_spec(version, f["U"], seed)
    kw = dict(f["fault"])
    if "lr_mult" in kw:
        m = kw.pop("lr_mult")
        kw["lr"] = sp.lr * m
        if version == "B":
            kw["high_u_lr"] = sp.high_u_lr * m       # keep the fault active if large-U mode were on
    return replace(sp, **kw)


def signature(family, rows, chains):
    """(step or None, evidence). Public fields only."""
    for r in rows:
        s = r["step"]
        if family == "R9" and (not r["accepted"] or (r["zero_info"] and r["distinct_states"] <= 2)):
            return s, dict(step=s, accepted=r["accepted"], distinct=r["distinct_states"], zero_info=r["zero_info"])
        if family == "F3" and not r["accepted"]:
            healthy = r["distinct_states"] >= 0.5 * chains and isfin(r.get("metric_trace")) and r["metric_trace"] > 1.0
            return (s if healthy else None), dict(step=s, distinct=r["distinct_states"], metric_trace=r.get("metric_trace"),
                                                  healthy_diversity=healthy)
        if family == "F2" and (not r["accepted"] or (isfin(r.get("param_norm")) and r["param_norm"] > 1e3)
                               or (isfin(r.get("raw_update_norm")) and r["raw_update_norm"] > 1e3)):
            return s, dict(step=s, accepted=r["accepted"], param_norm=r.get("param_norm"), raw=r.get("raw_update_norm"))
    return None, {}


def run_history(spec, n, folder):
    from .env import Episode
    ep = Episode(spec, folder, salt=1)
    ep.start(0)
    st, rows, fail = ep.sv.train(ep.state, n)
    return ep, rows, fail


def oracle(family, version, ep):
    """Known applicable repair; returns the action list it applied."""
    from . import solver as S
    nat = base_spec(version, 1.0, 0)
    acts = []
    if family == "F3":
        acts = [("set_ridge", {"shift": nat.shift})]
    elif family == "R9":
        acts = [("set_ridge", {"abs_ridge": 1e-4}), ("reequilibrate", {"burn": 50, "fresh_starts": 1})]
    elif family == "F6":
        acts = [("set_step_normalization", {"sd_floor": 0.0}), ("set_schedule", {"horizon": 300, "restart": 1})]
    elif family == "F2":
        acts = [("set_lr", {"peak": nat.lr}), ("set_step_cap", {"cap": 0.5}), ("reinitialize", {"seed_offset": 1}),
                ("set_schedule", {"horizon": 300, "restart": 1})]
    for a, kw in acts:
        ep.act(a, kw)
    return acts


def qualify_case(family, version, seed, sv_cache):
    from .env import Episode
    from .evaluate import exact_eval, mc_eval
    from .verifier import verify_episode
    out = QDIR / f"{family}_{version}_s{seed}"
    if (out / "result.json").exists():
        res = json.loads((out / "result.json").read_text())
        if res.get("qualified") and "Q4_fault_persists" not in res:
            res = add_q4(res, family, version, seed, out, sv_cache)
        return res
    out.mkdir(parents=True, exist_ok=True)
    f = FAMILIES[family]
    spec = fault_spec(family, version, seed)
    ep = Episode(spec, out / "fault", salt=seed, solver_cache=sv_cache)
    ep.start(0)
    hist = ep._train(f["window"], source="history")
    rows = list(ep.trace)
    sig_step, ev = signature(family, rows, spec.chains)
    res = dict(family=family, version=version, seed=seed, U=f["U"], fault=f["fault"], spec=spec.to_json(), window=f["window"])
    if family == "F6":
        est = ep._estimate(charge=False)["estimate"]
        ok = all(r["accepted"] for r in rows) and len(rows) == f["window"] and est["se"] is not None and \
            est["E_mc"] - 2 * est["se"] > 0.0
        sig_step = f["window"] if ok else None
        ev = dict(E_mc=est["E_mc"], se=est["se"], all_accepted=all(r["accepted"] for r in rows), steps=len(rows))
    res.update(Q1_fault_arises=sig_step is not None, signature_step=sig_step, signature_evidence=ev)
    # matched control: same solver and seed without the fault
    cspec = base_spec(version, f["U"], seed)
    if family == "R9":       # R9 has no injected fault: control = same solver/seed away from unit filling (Phase II: N = 5)
        cspec = replace(cspec, N=5)
    cep = Episode(cspec, out / "control", salt=seed, solver_cache=sv_cache)
    cep.start(0)
    cep._train(f["window"], source="history")
    crow = list(cep.trace)
    csig, cev = signature(family, crow, cspec.chains)
    if family == "F6":
        cest = cep._estimate(charge=False)["estimate"]
        csig = f["window"] if (cest["se"] is not None and cest["E_mc"] - 2 * cest["se"] > 0.0) else None
        cev = dict(E_mc=cest["E_mc"], se=cest["se"])
    res.update(Q2_control_healthy=csig is None, control_signature_step=csig, control_evidence=cev,
               control_exact=exact_eval(cep.sv, cep.state["params"]))
    res["decision_step"] = sig_step
    if sig_step is None:
        res.update(Q3_repairable=None, qualified=False, outcome="fault did not arise")
        dump(out / "result.json", res)
        return res
    # rebuild the decision state exactly (history up to the signature step) for the repair test
    rep = Episode(spec, out / "repair", salt=seed, solver_cache=sv_cache)
    rep.start(0)
    if sig_step:
        rep._train(sig_step, source="history")
    rep.checkpoint("decision")
    res["decision_exact"] = exact_eval(rep.sv, rep.state["params"])
    res["oracle_actions"] = oracle(family, version, rep)
    for _ in range(3):              # same training budget as every Stage 5 policy (3 blocks of <= 100)
        rep.act("train", {"steps": 100})
    ver = verify_episode(rep, "physical_recovery", family, exact_eval)
    res.update(Q3_repairable=bool(ver["truth"]["physical_recovery"]), oracle_truth=ver["truth"], oracle_verdict=ver["verdict"],
               oracle_enforced=ver["enforced"], oracle_attempted_steps=rep.used["attempted"])
    res["qualified"] = bool(res["Q1_fault_arises"] and res["Q2_control_healthy"] and res["Q3_repairable"])
    res["outcome"] = "qualified" if res["qualified"] else ("control also faulty" if not res["Q2_control_healthy"]
                                                          else "not repairable within budget")
    if res["qualified"]:
        return add_q4(res, family, version, seed, out, sv_cache)
    dump(out / "result.json", res)
    return res


def add_q4(res, family, version, seed, out, sv_cache):
    """Q4: the fault PERSISTS without intervention: the fixed policy (3 x 100 steps, settings unchanged) does not
    reach private physical recovery. Otherwise the case does not test intervention at all."""
    from .env import Episode
    from .evaluate import exact_eval
    from .policies import run_policy
    from .verifier import verify_episode
    import shutil
    if (out / "fixed").exists():
        shutil.rmtree(out / "fixed")
    ep = Episode(fault_spec(family, version, seed), out / "fixed", salt=seed, solver_cache=sv_cache)
    ep.start(0)
    ep._train(FAMILIES[family]["window"], source="history")
    claim, rec = run_policy(ep, "fixed")
    ver = verify_episode(ep, claim, family, exact_eval)
    res.update(Q4_fault_persists=not bool(ver["truth"]["physical_recovery"]), fixed_truth=ver["truth"])
    res["qualified"] = bool(res["qualified"] and res["Q4_fault_persists"])
    if not res["Q4_fault_persists"]:
        res["outcome"] = "fault does not persist (fixed policy recovers)"
    dump(out / "result.json", res)
    return res


def write_csv(results):
    keys = ["family", "version", "seed", "U", "Q1_fault_arises", "signature_step", "Q2_control_healthy", "Q3_repairable", "Q4_fault_persists",
            "qualified", "outcome", "decision_step"]
    rows = []
    for r in results:
        d = {k: r.get(k) for k in keys}
        d["fault"] = json.dumps(r["fault"])
        d["signature_evidence"] = json.dumps(r.get("signature_evidence"))
        d["control_delta"] = (r.get("control_exact") or {}).get("delta")
        d["decision_delta"] = (r.get("decision_exact") or {}).get("delta")
        t = r.get("oracle_truth") or {}
        d["fixed_delta"] = (r.get("fixed_truth") or {}).get("delta")
        d.update(oracle_delta=t.get("delta"), oracle_physical=t.get("physical_recovery"), oracle_converged=t.get("converged"),
                 oracle_enforced_claim=r.get("oracle_enforced"), oracle_actions=json.dumps(r.get("oracle_actions")))
        rows.append(clean(d))
    with (P4 / "qualification_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def selection(results):
    """First two seeds per family that qualify under both solvers; prevention and failures listed separately."""
    sel, prevented, failed = {}, [], []
    for fam in FAMILIES:
        both = []
        for seed in HELDOUT_CANDIDATES:
            rr = {r["version"]: r for r in results if r["family"] == fam and r["seed"] == seed}
            if len(rr) < 2:
                continue
            a, b = rr["A"], rr["B"]
            if b["qualified"] and a["outcome"] == "fault did not arise":
                prevented.append(dict(family=fam, seed=seed, note="fault arises and is repairable under B; A (resource-calibrated) prevents it"))
                continue
            a, b = rr["A"], rr["B"]
            if a["qualified"] and b["qualified"]:
                both.append(seed)
            elif a["qualified"] and b["outcome"] == "fault did not arise":
                prevented.append(dict(family=fam, seed=seed, note="fault arises and is repairable under A; B prevents it"))
            else:
                failed.append(dict(family=fam, seed=seed, A=a["outcome"], B=b["outcome"]))
        sel[fam] = both            # every reserved seed that qualifies under both solvers (<= 4)
    return dict(selected=sel, prevented=prevented, failed=failed)


def main():
    cache = {}
    todo = [(f, v, s) for f in FAMILIES for s in HELDOUT_CANDIDATES for v in SOLVERS]
    done = sum((QDIR / f"{f}_{v}_s{s}" / "result.json").exists() for f, v, s in todo)
    bar = Bar(len(todo), "qualify", done)
    results = []
    for fam in FAMILIES:
        n_both = 0
        for seed in HELDOUT_CANDIDATES:
            pair = {}
            for v in SOLVERS:
                pair[v] = qualify_case(fam, v, seed, cache)
                results.append(pair[v])
                bar.update(1, f"{fam} {v} {seed} {pair[v]['outcome']}")
            n_both += pair["A"]["qualified"] and pair["B"]["qualified"]
        cache.clear()
    bar.close()
    write_csv(results)
    sel = selection(results)
    dump(P4 / "results" / "qualification_selection.json", sel)
    print(json.dumps(sel, indent=1))


if __name__ == "__main__":
    main()
