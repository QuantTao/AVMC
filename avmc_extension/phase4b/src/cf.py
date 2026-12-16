"""AVMC Phase IV-B: resource-utilization counterfactual on the 14 Phase IV agent episodes (zero model calls).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4b.src.cf provenance   # replay agent episodes, verify bit-identity, save checkpoints
    .venv/bin/python -m avmc_extension.phase4b.src.cf freeze       # write protocol.json (+ SHA-256 of this file)
    .venv/bin/python -m avmc_extension.phase4b.src.cf repro        # checkpoint reload + deterministic-continuation checks
    .venv/bin/python -m avmc_extension.phase4b.src.cf run          # primary matrix: arms B, C (14 cases each)
    .venv/bin/python -m avmc_extension.phase4b.src.cf drerun       # arm D reproducibility rerun with dense exact checkpoints
    .venv/bin/python -m avmc_extension.phase4b.src.cf sens         # optional F3 sensitivity arms S1, S2 (not primary)
    .venv/bin/python -m avmc_extension.phase4b.src.cf collect      # CSV tables

Every command is resumable (finished runs are skipped). Phase I-IV files are only read. All writes go to phase4b/.

Arms
  A  historical agent outcome (Phase IV records; replay only recovers the pre-verification state)
  B  persistence only: continue from the exact retained pre-verification agent state, nothing changed
  C  persistence + fresh cosine schedule spanning the remaining budget (peak, floor, warmup config preserved)
  D  historical deterministic reference (Phase IV records; rerun only as a reproducibility check / dense checkpoints)
  S1 (F3 sensitivity) agent weights + agent settings, but the deterministic policy's regularization (solver, ridge)
  S2 (F3 sensitivity) agent weights + the deterministic policy's complete final setting configuration and lr state
"""
import argparse
import csv
import json
import shutil
import sys
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from avmc_extension.phase4.src.common import P4, Bar, clean, dump, isfin, sha, sha_file

P4B = P4.parent / "phase4b"
OLD = P4 / "runs" / "stage5"
RUNS = P4B / "runs"
CK = P4B / "checkpoints"
CASES = [("F2", s, v) for s in (2311, 2417, 2521) for v in "AB"] + [("F3", s, v) for s in (2203, 2311, 2417, 2521) for v in "AB"]
KPTS = (0, 20, 60, 100, 200)       # continuation checkpoints (attempted steps since the retained state) + final
DENSE = 10                          # extra exact evaluations every DENSE attempted steps (figures only)
SETTING_KEYS = ("solve", "rpinv", "shift", "high_u_shift", "abs_ridge", "ridge_mode", "step_cap", "sd_normalize",
                "max_retries", "retry_shrink", "chains", "sweeps", "p_local", "lr", "high_u_lr", "max_step_norm")
TRACE_KEYS_IGNORE = {"wall"}


def cname(f, s, v):
    return f"{f}_{v}_s{s}"


def jl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def hist_result(policy, case):
    return json.loads((OLD / policy / case / "result.json").read_text())


# --------------------------------------------------------------------------- #
#  Replay of an agent episode from its logged actions (no model calls)
# --------------------------------------------------------------------------- #
def replay(f, s, v, folder):
    """Rebuild the agent episode exactly: same start as stage5.start_episode, then the logged actions in order."""
    from avmc_extension.phase4.src.env import Episode
    from avmc_extension.phase4.src.qualify import FAMILIES, fault_spec
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    ep = Episode(fault_spec(f, v, s), folder, salt=s)
    ep.start(0)
    ep._train(FAMILIES[f]["window"], source="history")
    ep.checkpoint("decision")
    n_hist = len(ep.trace)
    for e in jl(OLD / "agent" / cname(f, s, v) / "events.jsonl"):
        if e.get("event") == "action":
            ep.act(e["action"], e.get("args") or {})
    return ep, n_hist


def compare_trace(new_rows, old_rows):
    if len(new_rows) != len(old_rows):
        return dict(match=False, rows_new=len(new_rows), rows_old=len(old_rows), mismatched_fields=["row count"])
    bad, maxdiff = set(), 0.0
    for a, b in zip(new_rows, old_rows):
        a = clean(a)
        for k in set(a) | set(b):
            if k in TRACE_KEYS_IGNORE:
                continue
            x, y = a.get(k), b.get(k)
            if x == y:
                continue
            if isfin(x) and isfin(y):
                maxdiff = max(maxdiff, abs(float(x) - float(y)))
            bad.add(k)
    return dict(match=not bad, rows_new=len(new_rows), rows_old=len(old_rows), mismatched_fields=sorted(bad), max_abs_diff=maxdiff)


def shim(ep, folder):
    """Object with the attributes verify_episode reads; `folder` only seeds the verifier's fresh-chain streams."""
    return SimpleNamespace(sv=ep.sv, state=ep.state, budget=ep.budget, folder=Path(folder), trace=ep.trace,
                           reinit_count=ep.reinit_count, spec=ep.spec)


def exact_summary(ex):
    keys = ("E_full", "E0", "delta", "fidelity", "full_variance", "max_config_prob", "p_unit", "double_occ", "participation",
            "exact_nonfinite")
    return {k: ex.get(k) for k in keys}


def params_finite(ep, params):
    return all(bool(np.isfinite(np.asarray(l)).all()) for l in ep.sv.jax.tree.leaves(params))


def cmd_provenance():
    from avmc_extension.phase4.src.evaluate import exact_eval
    from avmc_extension.phase4.src.verifier import verify_episode
    rows = []
    bar = Bar(len(CASES), "provenance")
    for f, s, v in CASES:
        case = cname(f, s, v)
        out = CK / case / "provenance.json"
        if out.exists():
            rows.append(json.loads(out.read_text()))
            bar.update(1, case)
            continue
        t0 = time.perf_counter()
        H = hist_result("agent", case)
        D = hist_result("deterministic", case)
        ep, n_hist = replay(f, s, v, RUNS / "A_replay" / case)
        tcmp = compare_trace(ep.trace, jl(OLD / "agent" / case / "trace.jsonl"))
        st = ep.state
        pre_sha = ep.sv.save(st, CK / case / "pre_verification.npz")
        ex_pre = exact_eval(ep.sv, st["params"])
        # Phase IV verifier, original code, original folder string (seeds its fresh-chain streams) -> must reproduce
        ver = verify_episode(shim(ep, OLD / "agent" / case), H["claim"], f, exact_eval)
        # post-verification state: the verifier trains a COPY; redo that copy here to save it
        stc = dict(st)
        stc["sched"] = deepcopy(st["sched"])
        st2, val_rows, vfail = ep.sv.train(stc, ep.budget["validation_steps"])
        post_sha = ep.sv.save(st2, CK / case / "post_verification.npz")
        ex_post = exact_eval(ep.sv, st2["params"])
        same_pre = ep.sv.params_sha(ep.state["params"]) == pre_sha        # verification did not touch the retained state
        tr = ep.trace
        att = len(tr)
        succ = sum(1 for r in tr if r["accepted"])
        props = sum(r["attempts"] for r in tr)
        rem = D["used"]["attempted"] - ep.used["attempted"]
        rec = dict(
            case=case, family=f, solver=v, seed=s,
            weights_persisted_in_phase4=False,
            recovery_method="deterministic replay of the logged action sequence from the qualified fault spec; "
                            "bit-identity checked against the Phase IV trace and verifier outputs",
            trace_match=tcmp["match"], trace_rows=tcmp["rows_new"], trace_mismatched_fields=";".join(tcmp["mismatched_fields"]),
            trace_max_abs_diff=tcmp.get("max_abs_diff"),
            truth_match=(clean(ver["truth"]) == H["truth"]), verdict_match=(clean(ver["verdict"]) == H["verdict"]),
            history_steps_attempted=n_hist, agent_steps_attempted=att - n_hist,
            attempted_total=att, attempted_recorded=H["used"]["attempted"], successful_total=succ,
            failed_total=att - succ, proposals_total=props, retries_total=props - att,
            accepted_update_index=st["step"], lr_scale=st["lr_scale"], sched=json.dumps(clean(st["sched"])),
            next_lr=ep.sv.lr_at(st["step"], st), final_spec=json.dumps(ep.spec.to_json()),
            effective=json.dumps(clean(ep.sv.eff)), params_finite=params_finite(ep, st["params"]),
            param_norm=float(np.linalg.norm(np.asarray(ep.sv.ravel(st["params"])[0]))),
            pre_params_sha256=pre_sha, post_params_sha256=post_sha, verifier_changes_retained_state=not same_pre,
            verifier_steps=len(val_rows), verifier_failed=bool(vfail),
            optimizer_state="none: minSR is stateless; persistent retry shrink lr_scale and schedule dict are saved",
            sampler_state="chain configurations x saved", prng_state="training key saved (post-action)",
            E0=ex_pre.get("E0"), E_pre=ex_pre.get("E_full"), delta_pre=ex_pre.get("delta"), fidelity_pre=ex_pre.get("fidelity"),
            E_post=ex_post.get("E_full"), delta_post=ex_post.get("delta"), fidelity_post=ex_post.get("fidelity"),
            delta_post_recorded=H["truth"]["delta"],
            det_attempted=D["used"]["attempted"], det_reinitializations=D["reinitializations"],
            remaining_matched_budget=rem, ceiling_optimizer_steps=ep.budget["total_steps"] - ep.budget["validation_steps"],
            within_ceiling=(ep.used["attempted"] + max(rem, 0) <= ep.budget["total_steps"] - ep.budget["validation_steps"]),
            wall=time.perf_counter() - t0)
        dump(out, rec)
        rows.append(rec)
        bar.update(1, f"{case} trace={tcmp['match']} truth={rec['truth_match']}")
    bar.close()
    write_csv(P4B / "checkpoint_provenance.csv", rows)
    print(json.dumps(dict(cases=len(rows), trace_match=sum(r["trace_match"] for r in rows),
                          truth_match=sum(r["truth_match"] for r in rows), verdict_match=sum(r["verdict_match"] for r in rows)),
                     indent=1))


def write_csv(path, rows):
    rows = [clean(r) for r in rows]
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with Path(path).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
#  Counterfactual continuation
# --------------------------------------------------------------------------- #
def load_retained(f, s, v, folder):
    """Replay (for the accounting/trace context) and swap in the state LOADED from the saved checkpoint."""
    case = cname(f, s, v)
    ep, n_hist = replay(f, s, v, folder)
    prov = json.loads((CK / case / "provenance.json").read_text())
    ld = ep.sv.load(CK / case / "pre_verification.npz")
    checks = dict(params=ld["params_sha256"] == ep.sv.params_sha(ep.state["params"]) == prov["pre_params_sha256"],
                  x=bool(np.array_equal(np.asarray(ld["x"]), np.asarray(ep.state["x"]))),
                  key=bool(np.array_equal(np.asarray(ld["key"]), np.asarray(ep.state["key"]))),
                  step=ld["step"] == ep.state["step"], lr_scale=ld["lr_scale"] == ep.state["lr_scale"],
                  sched=clean(ld["sched"]) == clean(ep.state["sched"]))
    if not all(checks.values()):
        raise RuntimeError(f"{case}: loaded checkpoint differs from replayed state {checks}")
    ep.state = dict(params=ld["params"], x=ld["x"], key=ld["key"], step=ld["step"], lr_scale=ld["lr_scale"], sched=ld["sched"])
    return ep, n_hist, prov, checks


def det_final(case):
    return hist_result("deterministic", case)


def apply_arm(ep, arm, case, R):
    """Arm-specific changes BEFORE continuation. Returns a log dict. B: none."""
    log = dict(arm=arm, sched_before=clean(dict(ep.state["sched"])), lr_scale_before=ep.state["lr_scale"],
               next_lr_before=ep.sv.lr_at(ep.state["step"], ep.state), spec_before=ep.spec.to_json())
    if arm == "C":
        sc = dict(ep.state["sched"])
        sc["s0"] = ep.state["step"]
        sc["H"] = int(R)
        ep.state["sched"] = sc
        log["change"] = "fresh cosine: s0 = current accepted-update index, H = remaining matched budget; peak, floor, warmup kept"
    elif arm in ("S1", "S2"):
        D = det_final(case)
        dspec = D["final_spec"]
        if arm == "S1":
            kw = {k: dspec[k] for k in ("solve", "rpinv", "shift", "high_u_shift", "abs_ridge", "ridge_mode")}
            log["change"] = "deterministic regularization (solver, ridge mode, shift, abs ridge); all else agent's"
        else:
            kw = {k: dspec[k] for k in SETTING_KEYS}
            log["change"] = "deterministic final settings + peak lr = deterministic lr, lr_scale = 1; agent weights/chains/schedule position"
        from avmc_extension.phase4.src.solver import Spec
        kw = {k: (float(x) if x in ("inf", "-inf") else x) for k, x in kw.items()}
        new = replace(ep.spec, **kw)
        ep._switch(new, reequilibrate=False)
        if new.chains != log["spec_before"]["chains"]:
            log["warning"] = "chain count differs; chains were tiled (no re-equilibration)"
        if arm == "S2":
            ep.state["sched"] = dict(ep.state["sched"], peak=ep.sv.eff["lr"])
            ep.state["lr_scale"] = 1.0
    log.update(sched_after=clean(dict(ep.state["sched"])), lr_scale_after=ep.state["lr_scale"],
               initial_effective_lr=ep.sv.lr_at(ep.state["step"], ep.state), spec_after=ep.spec.to_json(),
               effective_after=clean(ep.sv.eff))
    return log


def mc_seed(case, k):
    return int(sha(f"phase4b|{case}|{k}".encode())[:6], 16)


def eval_point(ep, case, k, with_mc, t_start):
    from avmc_extension.phase4.src.evaluate import exact_eval, mc_eval
    st = ep.state
    fin = params_finite(ep, st["params"])
    ex = exact_eval(ep.sv, st["params"]) if fin else dict(E_full=float("nan"), exact_nonfinite=True)
    row = dict(k=k, attempted_total=ep.used["attempted"], accepted_update_index=st["step"], params_finite=fin,
               next_lr=ep.sv.lr_at(st["step"], st), lr_scale=st["lr_scale"], sampler_moves=ep.used["sampler_moves"],
               wall=time.perf_counter() - t_start, **{f"ex_{a}": b for a, b in exact_summary(ex).items()})
    if with_mc and fin:
        mc = mc_eval(ep.sv, st["params"], mc_seed(case, k))
        row.update({f"mc_{a}": mc[a] for a in ("E_mc", "se", "var_eloc", "acceptance_reported", "moved_fraction",
                                               "frozen_chains", "distinct_configs", "nonfinite_local")})
    return clean(row)


def segment_stats(rows):
    if not rows:
        return dict(seg_attempted=0)
    a = lambda k: np.array([float(r[k]) if isfin(r.get(k)) else np.nan for r in rows])
    return clean(dict(seg_attempted=len(rows), seg_successful=sum(r["accepted"] for r in rows),
                      seg_retries=sum(r["attempts"] - 1 for r in rows), seg_nonfinite=sum(not r["accepted"] for r in rows),
                      seg_cap_active=sum(1 for r in rows if isfin(r.get("cap_scale")) and r["cap_scale"] < 0.999),
                      seg_zero_info=sum(bool(r["zero_info"]) for r in rows),
                      batch_energy_last=rows[-1].get("energy"), batch_variance_mean=np.nanmean(a("variance")),
                      distinct_states_mean=np.nanmean(a("distinct_states")), moved_fraction_mean=np.nanmean(a("moved_fraction")),
                      acceptance_mean=np.nanmean(a("acceptance_reported")), lr_applied_last=rows[-1].get("lr_applied"),
                      raw_update_mean=np.nanmean(a("raw_update_norm")), applied_update_mean=np.nanmean(a("applied_update_norm"))))


def continue_arm(f, s, v, arm, tag=None):
    """Run one counterfactual arm on one case; writes runs/<arm>/<case>/result.json + checkpoints.jsonl + trace."""
    from avmc_extension.phase4.src.evaluate import exact_eval
    from avmc_extension.phase4.src.verifier import verify_episode
    from avmc_extension.phase4.src import evaluate as EV
    EV._SAMPLERS.clear()     # Phase IV caches fresh-chain samplers by id(solver); ids of freed solvers get reused (see report)
    case = cname(f, s, v)
    folder = RUNS / (tag or arm) / case
    if (folder / "result.json").exists():
        return json.loads((folder / "result.json").read_text())
    if folder.exists():
        shutil.rmtree(folder)
    ep, n_hist, prov, checks = load_retained(f, s, v, folder / "episode")
    R = int(prov["remaining_matched_budget"])
    t0 = time.perf_counter()
    used0 = dict(ep.used)
    trace0 = len(ep.trace)
    alog = apply_arm(ep, arm, case, R)
    K = sorted({k for k in KPTS if k <= R} | {R})
    dense = sorted(set(range(0, R + 1, DENSE)) | set(K))
    pts = [eval_point(ep, case, 0, True, t0) | dict(checkpoint=True)]
    k, fail = 0, None
    for nxt in dense[1:]:
        res = ep._train(nxt - k, source=f"cf_{arm}")
        k += res.get("executed", 0)
        if res.get("executed", 0) == 0 and not res.get("failure"):
            fail = dict(reason=res.get("reason", "no steps executed"), step=ep.state["step"], k=k)
            break
        seg = segment_stats(ep.trace[trace0 + (pts[-1]["attempted_total"] - used0["attempted"]):])
        pts.append(eval_point(ep, case, k, k in K, t0) | dict(checkpoint=k in K) | seg)
        if res.get("failure"):
            fail = dict(reason=res["failure"]["reason"], step=res["failure"]["step"], k=k)
            if pts[-1]["k"] not in K:
                pts[-1].update(eval_point(ep, case, k, True, t0), checkpoint=True, terminal=True)
            break
    with (folder / "checkpoints.jsonl").open("w") as fh:
        for p in pts:
            fh.write(json.dumps(clean(dict(case=case, arm=arm, **p))) + "\n")
    rows = ep.trace[trace0:]
    pre = exact_eval(ep.sv, ep.state["params"]) if params_finite(ep, ep.state["params"]) else dict(E_full=float("nan"))
    ver = verify_episode(shim(ep, folder), "abstain", f, exact_eval)
    res = dict(case=case, family=f, solver=v, seed=s, arm=arm, checkpoint_checks=checks, arm_log=alog,
               matched_budget=R, executed=len(rows), successful=sum(r["accepted"] for r in rows),
               proposals=sum(r["attempts"] for r in rows), retries=sum(r["attempts"] - 1 for r in rows),
               nonfinite_steps=sum(not r["accepted"] for r in rows),
               cap_active=sum(1 for r in rows if isfin(r.get("cap_scale")) and r["cap_scale"] < 0.999),
               zero_info_steps=sum(bool(r["zero_info"]) for r in rows), terminal_failure=fail,
               budget_unused=R - len(rows), attempted_total=ep.used["attempted"],
               within_ceiling=ep.used["attempted"] <= ep.budget["total_steps"] - ep.budget["validation_steps"],
               sampler_moves=ep.used["sampler_moves"] - used0["sampler_moves"], wall=time.perf_counter() - t0,
               pre_verification=exact_summary(pre), truth=ver["truth"], verdict=dict(highest=ver["verdict"]["highest"],
               levels=ver["verdict"]["levels"], reasons=ver["verdict"]["reasons"], estimator=ver["verdict"]["estimator"]),
               verifier_mc=ver["mc"], verifier_validation=segment_stats(ver["validation_rows"]),
               lr_applied=[r.get("lr_applied") for r in rows], lr_planned=[r.get("lr_planned") for r in rows],
               final_spec=ep.spec.to_json())
    dump(folder / "result.json", res)
    return res


def cmd_recheck():
    """Rerun two finished runs (fresh sampler cache) under tag 'recheck' and compare their result.json bit for bit."""
    out = {}
    for f, sd, v, arm in (("F3", 2203, "A", "B"), ("F3", 2311, "B", "S2"), ("F3", 2417, "A", "C")):
        case = cname(f, sd, v)
        new = continue_arm(f, sd, v, arm, tag=f"recheck_{arm}")
        old = json.loads((RUNS / arm / case / "result.json").read_text())
        drop = ("wall", "sampler_moves")
        same = {k: clean(new[k]) == clean(old[k]) for k in old if k not in drop}
        cn = [json.loads(l) for l in (RUNS / f"recheck_{arm}" / case / "checkpoints.jsonl").read_text().splitlines()]
        co = [json.loads(l) for l in (RUNS / arm / case / "checkpoints.jsonl").read_text().splitlines()]
        ck = all({k: a[k] for k in a if k != "wall"} == {k: b[k] for k in b if k != "wall"} for a, b in zip(cn, co)) and len(cn) == len(co)
        out[f"{arm}/{case}"] = dict(result_fields_identical=all(same.values()), differing=[k for k, x in same.items() if not x],
                                    checkpoints_identical=ck)
        print(arm, case, out[f"{arm}/{case}"])
    dump(P4B / "results" / "recheck.json", out)


def cmd_run(arms, families=("F2", "F3")):
    todo = [(f, s, v, a) for a in arms for (f, s, v) in CASES if f in families]
    bar = Bar(len(todo), "+".join(arms))
    for f, s, v, a in todo:
        r = continue_arm(f, s, v, a)
        bar.update(1, f"{a} {cname(f, s, v)} d={r['truth'].get('delta')}")
    bar.close()


def cmd_repro():
    """Checkpoint reload + deterministic continuation: two independent processes-worth of runs must agree bit for bit."""
    out = {}
    for f, s, v in (("F3", 2311, "A"), ("F3", 2311, "B"), ("F2", 2311, "A"), ("F2", 2311, "B")):
        case = cname(f, s, v)
        res = []
        for rep in range(2):
            ep, _, prov, checks = load_retained(f, s, v, RUNS / "repro" / f"{case}_rep{rep}")
            n0 = len(ep.trace)
            r = ep._train(20, source="repro")
            rows = ep.trace[n0:]
            res.append(dict(checks=checks, executed=r.get("executed"), failure=bool(r.get("failure")),
                            energies=[x["energy"] for x in rows], param_sha=ep.sv.params_sha(ep.state["params"])
                            if params_finite(ep, ep.state["params"]) else "nonfinite"))
        out[case] = dict(checkpoint_checks=res[0]["checks"], executed=res[0]["executed"], failure=res[0]["failure"],
                         identical=(res[0]["energies"] == res[1]["energies"] and res[0]["param_sha"] == res[1]["param_sha"]),
                         first_energies=res[0]["energies"][:5])
        print(case, out[case])
    dump(P4B / "results" / "repro_check.json", out)


# --------------------------------------------------------------------------- #
#  Arm D: reproducibility rerun of the deterministic policy with dense exact checkpoints
# --------------------------------------------------------------------------- #
def cmd_drerun():
    from avmc_extension.phase4.src.env import Episode
    from avmc_extension.phase4.src.evaluate import exact_eval
    from avmc_extension.phase4.src.policies import run_policy
    from avmc_extension.phase4.src.qualify import FAMILIES, fault_spec
    from avmc_extension.phase4.src.verifier import verify_episode

    class DEp(Episode):
        cb = None

        def _train(self, n, source="policy"):
            if source != "policy":
                r = super()._train(n, source)
                if self.cb:
                    self.cb(self)
                return r
            n = int(min(n, self.remaining()["optimizer_steps"], self.budget["block_max"]))
            tot = props = 0
            fail = None
            while tot < n:
                r = super()._train(min(5, n - tot), source)
                tot += r.get("executed", 0)
                props += r.get("proposals", 0)
                if self.cb:
                    self.cb(self)
                if r.get("failure"):
                    fail = r["failure"]
                    break
                if not r.get("executed"):
                    break
            return dict(executed=tot, proposals=props, failure=fail)

    bar = Bar(len(CASES), "D-rerun")
    for f, s, v in CASES:
        case = cname(f, s, v)
        folder = RUNS / "D_rerun" / case
        if (folder / "result.json").exists():
            bar.update(1, case)
            continue
        if folder.exists():
            shutil.rmtree(folder)
        H = hist_result("deterministic", case)
        t0 = time.perf_counter()
        pts = []

        def cb(ep):
            st = ep.state
            fin = params_finite(ep, st["params"])
            ex = exact_eval(ep.sv, st["params"]) if fin else {}
            pts.append(clean(dict(attempted_total=ep.used["attempted"], accepted_update_index=st["step"], branch=ep.reinit_count,
                                  next_lr=ep.sv.lr_at(st["step"], st), **{f"ex_{a}": b for a, b in exact_summary(ex).items()})))
        ep = DEp(fault_spec(f, v, s), folder, salt=s)
        ep.cb = cb
        ep.start(0)
        ep._train(FAMILIES[f]["window"], source="history")
        ep.checkpoint("decision")
        claim, rec = run_policy(ep, "deterministic", None)
        ep.cb = None
        tcmp = compare_trace(ep.trace, jl(OLD / "deterministic" / case / "trace.jsonl"))
        ver = verify_episode(shim(ep, OLD / "deterministic" / case), claim, f, exact_eval)
        res = dict(case=case, claim=claim, claim_recorded=H["claim"], trace_match=tcmp,
                   truth_match=clean(ver["truth"]) == H["truth"], truth=ver["truth"], truth_recorded=H["truth"],
                   attempted=ep.used["attempted"], attempted_recorded=H["used"]["attempted"], wall=time.perf_counter() - t0)
        with (folder / "checkpoints.jsonl").open("w") as fh:
            for p in pts:
                fh.write(json.dumps(p) + "\n")
        dump(folder / "result.json", res)
        bar.update(1, f"{case} trace={tcmp['match']} truth={res['truth_match']}")
    bar.close()


# --------------------------------------------------------------------------- #
def cmd_freeze():
    from avmc_extension.phase4.src.env import BUDGET
    prov = [json.loads((CK / cname(*c) / "provenance.json").read_text()) for c in CASES]
    proto = dict(
        version="p4b-protocol-1.0",
        frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        frozen_before="any counterfactual continuation step was executed (only historical replays had run)",
        code_sha256={"phase4b/src/cf.py": sha_file(Path(__file__)),
                     **{f"phase4/src/{m}.py": sha_file(P4 / "src" / f"{m}.py") for m in
                        ("env", "solver", "verifier", "evaluate", "policies", "qualify", "stage5", "common")}},
        model_calls=0,
        cases=[cname(*c) for c in CASES],
        status_note="Retrospective counterfactual evaluation of previously studied Phase IV held-out cases; not new held-out evidence.",
        retained_state=dict(
            definition="Episode state at the moment the agent declared (before the Phase IV verifier's 40-step validation copy).",
            recovery="Phase IV did not persist weights. The state is rebuilt by deterministic replay of the logged action sequence "
                     "from the qualified fault spec; accepted only if every Phase IV trace row and the verifier's truth and verdict "
                     "are reproduced exactly. The replayed state is saved (checkpoints/<case>/pre_verification.npz) and every arm "
                     "starts from the state LOADED from that file (params SHA-256, chains, key, step, lr_scale, schedule checked).",
            contents="weights, sampler chains, training PRNG key, accepted-update index, schedule dict, persistent retry shrink "
                     "lr_scale, full solver spec. minSR keeps no optimizer moments (nothing else to restore)."),
        budget=dict(
            unit="attempted optimizer steps = Phase IV env accounting: one per optimizer step row, a failed step counts, retries "
                 "inside a step are counted separately as proposals; history (fault preparation) steps included; verifier "
                 "validation steps excluded and kept separate",
            matched_budget="R(case) = deterministic attempted steps (same case) - agent attempted steps; no refunds",
            ceiling=f"total_steps - validation_steps = {BUDGET['total_steps'] - BUDGET['validation_steps']} attempted steps per episode (env enforces)",
            per_case={p["case"]: dict(agent=p["attempted_total"], deterministic=p["det_attempted"], R=p["remaining_matched_budget"])
                      for p in prov}),
        arms=dict(
            A="historical agent outcome (Phase IV result.json, post-verification); pre-verification exact energy from the replayed state",
            B="persistence only: continue the loaded retained state for R attempted steps with all agent settings, schedule dict "
              "(s0, H, peak, floor, warmup), lr_scale, retry rules, step cap, sampler config unchanged. No restart, no chain change, "
              "no rollback, no reinitialization. Native safeguards (retry-with-shrink, caps) may act and are logged.",
            C="persistence + schedule: identical start and settings as B; only the schedule dict changes: s0 = current accepted-update "
              "index, H = R (fresh cosine over the remaining budget, using the solver's own cosine form and denominator). Peak, floor, "
              "warmup configuration kept. lr_scale (persistent retry shrink, a retry-state variable, not the schedule) is kept.",
            D="historical deterministic reference (Phase IV records). Rerun once only as a reproducibility check that also records "
              "dense exact checkpoints; reported numbers are the historical ones, the rerun must reproduce them exactly.",
            S1="F3 sensitivity only (not primary): agent weights + agent settings except solver/ridge set to the deterministic "
               "policy's final regularization (solve, rpinv, shift, high_u_shift, abs_ridge, ridge_mode); schedule as B.",
            S2="F3 sensitivity only (not primary): agent weights and chains + the deterministic policy's complete final setting "
               "configuration (solver, ridge, cap, step normalization, retries, sampling, lr) with peak = deterministic lr and "
               "lr_scale = 1; schedule position as B."),
        termination="An arm stops when R attempted steps are used or at the first step whose proposals all fail (the Phase IV "
                    "block-failure condition); unused budget is recorded, never reassigned.",
        evaluation=dict(
            checkpoints=f"continuation steps {list(KPTS)} and the final allocated/terminal step: exact energy, ED gap, fidelity, "
                        "fresh-chain MC (64 chains, reserved seed per case and k, identical across arms); exact-only every "
                        f"{DENSE} steps for trajectories",
            verifier="Phase IV verify_episode p4-verifier-1.0 unchanged: 40-step validation on a copy, public verdict, private truth "
                     "(numerical, mechanism, physical, approx <= 0.01 J/site, high <= 0.001 J/site). Exact energies are reported "
                     "before and after verification.",
            exact_use="Exact/ED quantities are evaluation only; no arm makes decisions."),
        primary_analysis="per case, then by family x solver; paired finite energy-gap differences; nonfinite outcomes stay in "
                         "denominators and are never imputed; counterfactual outcomes are not agent outcomes.",
    )
    dump(P4B / "protocol.json", proto)
    print("frozen", sha_file(P4B / "protocol.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["provenance", "freeze", "repro", "run", "drerun", "sens", "recheck", "collect"])
    a = ap.parse_args()
    if a.cmd == "provenance":
        cmd_provenance()
    elif a.cmd == "freeze":
        cmd_freeze()
    elif a.cmd == "repro":
        cmd_repro()
    elif a.cmd == "run":
        cmd_run(("B", "C"))
    elif a.cmd == "drerun":
        cmd_drerun()
    elif a.cmd == "sens":
        cmd_run(("S1", "S2"), families=("F3",))
    elif a.cmd == "recheck":
        cmd_recheck()
    elif a.cmd == "collect":
        from .collect import main as cm
        cm()


if __name__ == "__main__":
    main()
