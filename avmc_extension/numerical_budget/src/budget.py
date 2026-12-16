"""AVMC Phase III numerical budget and recovery-horizon experiment (no LLM calls).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.numerical_budget.src.budget plan            # protocol.json + run_manifest.csv
    .venv/bin/python -m avmc_extension.numerical_budget.src.budget smoke           # small smoke test (runs_smoke/)
    .venv/bin/python -m avmc_extension.numerical_budget.src.budget run             # full matrix, resumable
    .venv/bin/python -m avmc_extension.numerical_budget.src.budget run --only F3   # one family

Every branch starts from a Phase II snapshot (weights, chains, PRNG key, lr scale) and is trained for up to 500
optimizer steps with the unchanged Phase II engine (faultlab minSR step + float64 diagnostics). Checkpoints at
k = 0, 20, 60, 120, 250, 500 steps after the branch start are audited with the unchanged Phase II audit
(fresh-chain evaluator 1x and 2x, exact enumeration, ED). Nonfinite failures stop the branch and are kept.
Phase II files are only read.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

EXT = Path(__file__).resolve().parents[2]
NB = EXT / "numerical_budget"
sys.path.insert(0, str(EXT.parent))

CKPTS = (0, 20, 60, 120, 250, 500)
CHAINS = (32, 256)
HORIZON = 500
SEL = NB / "agent_branch_selection.json"
SCHEDULES = {
    "ext": "extended: one cosine over the 500 continuation steps, lr(k) = lr*(0.05 + 0.95*(1+cos(pi*k/500))/2), "
           "k = steps since branch start; identical for every checkpoint of the branch",
    "short": "original short-horizon: the Phase II cosine with total T = max(60, start+20) (the total that "
             "continue_training used), lr(s) = lr*(0.05 + 0.95*(1+cos(pi*min(s,T)/T))/2) on the absolute step s, "
             "held at its floor 0.05*lr after T; reproduces a Phase II 20-step continuation exactly for k <= 20",
}


# ---------------------------------------------------------------------------- #
def load_cases():
    from avmc_extension.numerical_budget.src.records import cases
    return cases()


def last_valid_step(rows, decision):
    """Same rule as Phase II restart_from_valid_checkpoint (environment._last_valid_step)."""
    from avmc_extension.src.verification import gates
    for r in reversed(rows[:decision]):
        if gates.level_a(r)["pass"] and isinstance(r.get("distinct_states"), int) and r["distinct_states"] > 1 and \
                isinstance(r.get("applied_update_norm"), float) and r["applied_update_norm"] > 0 and r["pre_update_index"] < decision:
            return r["pre_update_index"]
    return None


def reference_arms(fam):
    """(arm, kind, start, transform, rationale). start: 'decision' | 'rollback' | 'init'."""
    lab = lambda **kw: (lambda ec: ec.with_lab(**kw))
    same = lambda ec: ec
    pinv = lambda ec: replace(ec, solve_mode="pinv")
    if fam == "R9":
        return [("untreated", "untreated", "decision", same, "continue with the case settings unchanged"),
                ("ref_abs_floor_1e-4", "reference", "decision", lab(absolute_ridge_floor=1e-4), "absolute ridge floor (R9 rule)"),
                ("ref_pinv", "reference", "decision", pinv, "eigenvalue-cutoff pseudo-inverse (Chen-Heyl)"),
                ("rollback_abs_floor_1e-4", "rollback", "rollback", lab(absolute_ridge_floor=1e-4), "floor at the last valid checkpoint"),
                ("reinit_abs_floor_1e-4", "reinit", "init", lab(absolute_ridge_floor=1e-4), "floor from the initial weights"),
                ("reinit_untreated", "reinit_untreated", "init", same, "case settings from the initial weights")]
    if fam == "F3":
        return [("untreated", "untreated", "decision", same, "zero ridge kept (fault not repaired)"),
                ("ref_trace_ridge", "reference", "decision", lab(ridge_mode="trace", shift=0.01), "restore trace-relative ridge 0.01*tr(T)/n")]
    if fam == "F6":
        return [("untreated", "untreated", "decision", same, "energy-SD step normalization kept"),
                ("ref_plain_minsr", "reference", "decision", lab(energy_sd_floor=None), "remove the SD normalization (plain minSR step)"),
                ("ref_plain_minsr_abs_floor", "reference", "decision", lab(energy_sd_floor=None, absolute_ridge_floor=1e-4),
                 "plain minSR step plus absolute ridge floor against U=32 batch collapse"),
                ("reinit_plain_minsr_abs_floor", "reinit", "init", lab(energy_sd_floor=None, absolute_ridge_floor=1e-4),
                 "corrected step from the initial weights"),
                ("reinit_untreated", "reinit_untreated", "init", same, "SD-normalized run from the initial weights")]
    if fam == "F2":
        cons = lambda ec: ec.with_lab(lr=ec.lab.lr * 0.1, norm_cap=0.5)
        return [("untreated", "untreated", "decision", same, "lr=0.1 kept"),
                ("ref_conservative", "reference", "decision", cons, "lr x0.1 and applied step |dtheta| <= 0.5 (original max_step_norm)"),
                ("rollback_conservative", "rollback", "rollback", cons, "same at the last valid checkpoint"),
                ("reinit_conservative", "reinit", "init", cons, "same from the initial weights"),
                ("reinit_untreated", "reinit_untreated", "init", same, "lr=0.1 from the initial weights")]
    raise ValueError(fam)


def canon_json(o):
    from avmc_extension.numerical_budget.src.records import canon
    return json.dumps(canon(o), sort_keys=True)


def branch_id(case, chains, schedule, start, ec):
    return hashlib.sha256(f"{case}|{chains}|{schedule}|{start}|{canon_json(ec.to_json())}".encode()).hexdigest()[:12]


def plan(cases=None):
    from avmc_extension.src.fault_lab.engine import ExtConfig
    sel = json.loads(SEL.read_text())
    cases = cases or load_cases()
    arms = []
    for cid, cs in sorted(cases.items(), key=lambda kv: (kv[1]["family"], kv[1]["seed"])):
        fam, d = cs["family"], cs["decision_step"]
        base = ExtConfig.from_json(cs["ext_config"])
        rows = [json.loads(l) for l in (Path(cs["run_folder"]) / "training.jsonl").read_text().splitlines()]
        rb = last_valid_step(rows, d)
        items = []
        for arm, kind, start, tf, why in reference_arms(fam):
            st = {"decision": d, "rollback": rb, "init": 0}[start]
            items.append(dict(arm=arm, kind=kind, start_kind=start, start_step=st, ec=tf(base), provenance=why))
        for g in sel["branches"]:
            if g["case"] != cid:
                continue
            ec = ExtConfig.from_json(g["ext_config"])
            eps = ";".join(f"{e['method']}:{'>'.join(e['actions'])}" for e in g["episodes"])
            items.append(dict(arm=f"agent_{g['signature']}", kind="agent", start_kind=g["start_kind"], start_step=g["start_step"],
                              ec=ec, provenance=f"{len(g['episodes'])} episode(s): {eps}"))
        for it in items:
            if it["start_step"] is None:
                arms.append(dict(case=cid, family=fam, seed=cs["seed"], chains=None, schedule=None, **{k: v for k, v in it.items() if k != "ec"},
                                 settings="", branch_id="", duplicate_of="", executed=False,
                                 exclusion="no valid earlier checkpoint (rollback undefined)"))
                continue
            for C in CHAINS:
                for sch in SCHEDULES:
                    if sch == "short" and it["start_kind"] == "init":
                        continue  # reinit branches use the extended schedule only (documented)
                    ec = it["ec"].with_lab(chains=C)
                    bid = branch_id(cid, C, sch, it["start_step"], ec)
                    arms.append(dict(case=cid, family=fam, seed=cs["seed"], chains=C, schedule=sch, arm=it["arm"], kind=it["kind"],
                                     start_kind=it["start_kind"], start_step=it["start_step"], provenance=it["provenance"],
                                     settings=canon_json(ec.to_json()), branch_id=bid, duplicate_of="", executed=True, exclusion=""))
    first = {}
    for a in arms:
        if not a["branch_id"]:
            continue
        if a["branch_id"] in first:
            a["duplicate_of"] = first[a["branch_id"]]; a["executed"] = False
        else:
            first[a["branch_id"]] = f"{a['family']}/{a['seed']}/{a['arm']}/{a['chains']}/{a['schedule']}"
    return arms


def write_plan(arms):
    cols = ["manifest_row", "branch_id", "case", "family", "seed", "chains", "schedule", "arm", "kind", "start_kind", "start_step",
            "duplicate_of", "executed", "exclusion", "provenance", "settings"]
    with (NB / "run_manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for i, a in enumerate(arms):
            w.writerow(dict({k: a.get(k) for k in cols}, manifest_row=i))
    sel_sha = hashlib.sha256(SEL.read_bytes()).hexdigest()
    proto = dict(
        version="phase3-budget-1.0", llm_calls=0,
        purpose="Do agent-selected interventions fail intrinsically or need more numerical resources?",
        status="follow-up on previously examined held-out cases (seeds 613, 727); not a new untouched held-out evaluation",
        cases="Phase II reserved cases R9, F3, F6, F2 on seeds 613 and 727 (runs/cases/*.json), L=N=6, BosonTransFormer width 24",
        phase2_files="read only",
        chains=list(CHAINS), horizon_steps=HORIZON, checkpoints=list(CKPTS), schedules=SCHEDULES,
        schedule_assignment="decision/rollback-start branches: both schedules; reinit (step-0) branches: extended only",
        chain_expansion=("A 256-chain branch starts from the Phase II 32-chain sampler state replicated 8 times (no new random "
                         "starts, no extra burn-in), with the same weights and PRNG key. Afterwards proposals are drawn with "
                         "arrays of size 256, so the random stream differs from the 32-chain branch after the first step "
                         "(unavoidable). Sweeps (4*L moves per step) and the minSR rule are unchanged."),
        arms={f: [dict(arm=a, kind=k, start=s, rationale=r) for a, k, s, _, r in reference_arms(f)] for f in ("R9", "F3", "F6", "F2")},
        agent_branches=dict(file=SEL.name, sha256=sel_sha,
                            rule="all distinct (case, start checkpoint, final settings) of the 48 model-agent episodes; frozen before any extended run"),
        dedup="identical (case, chains, schedule, start step, full settings) run once; every arm label kept in run_manifest.csv",
        failure_handling="nonfinite local energy/solve/direction/weights stops the branch (Phase II engine rule); the retained "
                         "pre-failure checkpoint is audited and the termination step recorded; untreated controls are never repaired",
        evaluation=("at each checkpoint: unchanged Phase II audit (16 fresh chains x 64 retained, 1x and 2x length, reserved "
                    "eval seed 30000+k... per branch), exact enumeration (E_full, variance, unit-filling probability, condensate "
                    "fraction), ED (E0), squared fidelity"),
        scores=dict(
            numerical_validity="every training step of the branch so far passes gates.level_a (finite, float64 residual <= 1e-6, cond <= 1e12)",
            mechanism_recovery="gates.level_b(family) on the last training step before the checkpoint (F6 uses the R9 informative-update rule), as in Phase II",
            physical_recovery="Phase II scientific_ok: E_full <= public trial bound AND >= 20 continuation steps AND gates.level_c_public on the last 20 steps with the fresh-chain audit",
            ground_state_convergence="Phase II energy goal: (E_full - E0)/(L|J|) <= 0.001"),
        sensitivity_analyses=dict(
            mechanism_stationary="level_b with stationary_tol: a zero update is not required for a concentrated/stationary state",
            physical_all_steps="level_c_public over all branch steps instead of the last 20",
            convergence_loose="delta <= 0.01",
            fidelity_099="squared fidelity >= 0.99"),
        work_accounting=("optimizer steps embodied in weights (start step + k); sampler proposals = chains*sweeps*L per step "
                         "plus burn-in (32 chains in the Phase II history); minSR cost proxy sum(C^2*P + C^3)"),
        frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (NB / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n")
    ex = [a for a in arms if a["executed"]]
    print(f"manifest: {len(arms)} arm rows -> {len(ex)} unique branches to execute; "
          f"{sum(1 for a in arms if a['duplicate_of'])} duplicates; {sum(1 for a in arms if a['exclusion'])} exclusions")
    return ex


# ---------------------------------------------------------------------------- #
class Budget:
    """Engine cache with a branch-specific learning-rate schedule."""

    def __init__(self):
        self.engines, self.build_seconds = {}, {}

    def engine(self, ec):
        from avmc_extension.src.fault_lab.engine import Engine
        k = canon_json(ec.to_json())
        if k not in self.engines:
            t0 = time.perf_counter()
            class E(Engine):
                sched = None
                def lr_at(self, step, total=None):
                    return self.sched(step)
            self.engines[k] = E(ec)
            self.build_seconds[k] = time.perf_counter() - t0
        return self.engines[k]


def schedule_fn(kind, lr, start):
    if kind == "ext":
        return lambda s: lr * (0.05 + 0.95 * (1 + np.cos(np.pi * (s - start) / HORIZON)) / 2)
    T = max(60, start + 20) if start > 0 else 60
    return lambda s: lr * (0.05 + 0.95 * (1 + np.cos(np.pi * min(s, T) / T)) / 2)


def start_state(B, cs, ec32, start, chains):
    import jax.numpy as jnp
    eng = B.engine(ec32)
    st = eng.load_snapshot(cs["run_folder"], start)
    x = np.asarray(st["x"])
    if chains != x.shape[0]:
        x = np.tile(x, (chains // x.shape[0], 1))
    st["x"] = jnp.asarray(x)
    return st


def save_state(path, st):
    from flax import serialization
    np.savez_compressed(path, params=np.frombuffer(serialization.to_bytes(st["params"]), np.uint8), x=np.asarray(st["x"]),
                        key=np.asarray(st["key"]), step=st["step"], lr_scale=st.get("lr_scale", 1.0))


def load_state(path, template):
    import jax.numpy as jnp
    from flax import serialization
    z = np.load(path)
    return dict(params=serialization.from_bytes(template, z["params"].tobytes()), x=jnp.asarray(z["x"]),
                key=jnp.asarray(z["key"]), step=int(z["step"]), lr_scale=float(z["lr_scale"]))


def write_k0(folder, ec, params):
    from dataclasses import asdict
    from flax import serialization
    folder.mkdir(parents=True, exist_ok=True)
    raw = serialization.to_bytes(params)
    (folder / "checkpoint.msgpack").write_bytes(raw)
    (folder / "lab_config.json").write_text(json.dumps(asdict(ec.lab), indent=2) + "\n")
    (folder / "run.json").write_text(json.dumps(dict(checkpoint=hashlib.sha256(raw).hexdigest(), failure=None,
                                                     checkpoint_is="branch start weights (no training)")) + "\n")


def _f(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def segment_stats(rows):
    from avmc_extension.src.verification import gates
    num = lambda k: [r[k] for r in rows if _f(r.get(k))]
    z = lambda k: sum(1 for r in rows if (isinstance(r.get(k), str)) or (_f(r.get(k)) and r[k] > 0))
    last = rows[-1] if rows else {}
    return dict(
        seg_steps=len(rows), seg_levelA_fail=sum(1 for r in rows if not gates.level_a(r)["pass"]),
        seg_zero_info=sum(1 for r in rows if (isinstance(r.get("distinct_states"), int) and r["distinct_states"] <= 1)
                          or (_f(r.get("applied_update_norm")) and r["applied_update_norm"] == 0)),
        seg_nonfinite_steps=sum(1 for r in rows if any(z2 for z2 in (r.get("nonfinite_local"), r.get("nonfinite_solve"),
                                                                      r.get("nonfinite_direction"), r.get("nonfinite_weights"))
                                                       if (isinstance(z2, str) or (_f(z2) and z2 > 0)))),
        seg_rejected=sum(1 for r in rows if r.get("step_rejected")),
        train_acceptance_mean=float(np.mean(num("acceptance"))) if num("acceptance") else None,
        train_distinct_min=min(num("distinct_states")) if num("distinct_states") else None,
        train_distinct_last=last.get("distinct_states"), train_energy_last=last.get("energy"),
        train_batch_variance_last=last.get("variance"), metric_trace_last=last.get("metric_trace"),
        ridge_effective_last=last.get("ridge_effective", last.get("ridge")),
        solve64_residual_max=max(num("solve64_residual_rel")) if num("solve64_residual_rel") else None,
        solve64_residual_last=last.get("solve64_residual_rel"), cond_last=last.get("cond_T_plus_ridge"),
        nonfinite_solve_last=last.get("nonfinite_solve"), raw_update_last=last.get("raw_update_norm"),
        raw_update_max=max(num("raw_update_norm")) if num("raw_update_norm") else None,
        applied_update_last=last.get("applied_update_norm"), param_norm_last=last.get("param_norm"),
        learning_rate_last=last.get("learning_rate"), double_occ_batch_last=last.get("double_occ_batch"))


def score(fam, chains, rows_all, au, trial, k, terminated):
    from avmc_extension.src.verification import gates
    pub, prv = au.get("public", {}), au.get("private", {})
    out = {}
    if k == 0 or not rows_all:
        return dict(numerical_valid=None, mechanism_recovered=None, physical_recovered=None, converged=None,
                    mechanism_stationary=None, physical_all_steps=None, converged_loose=None, fidelity_099=None)
    fb = "R9" if fam == "F6" else fam
    last = rows_all[-1]
    out["numerical_valid"] = (not terminated) and all(gates.level_a(r)["pass"] for r in rows_all)
    out["mechanism_recovered"] = gates.level_b(fb, last, chains, history=rows_all[:1])["pass"]
    out["mechanism_stationary"] = gates.level_b(fb, last, chains, history=rows_all[:1], stationary_tol=True)["pass"]
    E, E0 = prv.get("E_full"), prv.get("E0")
    audit_ok = pub and "evaluator_refused" not in pub
    lb = gates.ring_lower_bound(1.0, 6)
    win = rows_all[-20:]
    c_win = gates.level_c_public(win, pub if audit_ok else None, trial, 20, lb)["pass"] if len(rows_all) >= 20 else False
    c_all = gates.level_c_public(rows_all, pub if audit_ok else None, trial, 20, lb)["pass"] if len(rows_all) >= 20 else False
    eok = _f(E) and E <= trial
    out["physical_recovered"] = bool(eok and c_win and not terminated)
    out["physical_all_steps"] = bool(eok and c_all and not terminated)
    d = (E - E0) / 6.0 if _f(E) and _f(E0) else None
    out["converged"] = bool(d is not None and d <= 1e-3)
    out["converged_loose"] = bool(d is not None and d <= 1e-2)
    fid = prv.get("fidelity")
    out["fidelity_099"] = bool(_f(fid) and fid >= 0.99)
    return out


def run_branch(B, a, cs, out_root, ckpts=CKPTS, bar=""):
    from avmc_extension.src.fault_lab.engine import ExtConfig
    from avmc_extension.src.experiments.common import audit
    from replay.physics import trial_upper_bound
    from avmc_extension.src.verification import gates
    folder = out_root / a["branch_id"]
    done = folder / "done.json"
    if done.exists():
        return json.loads(done.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "branch.json").write_text(json.dumps({k: a[k] for k in a if k != "ec"}, indent=2, default=str) + "\n")
    ec = ExtConfig.from_json(json.loads(a["settings"]))
    ec32 = ExtConfig.from_json(cs["ext_config"])
    eng = B.engine(ec)
    eng.sched = schedule_fn(a["schedule"], ec.lab.lr, a["start_step"])
    lab = ec.lab
    trial = trial_upper_bound(lab.sites, lab.particles, lab.J, lab.U, None)
    nparams = None
    ck_file = folder / "checkpoints.jsonl"
    prev = [json.loads(l) for l in ck_file.read_text().splitlines()] if ck_file.exists() else []
    rows_all = []
    for r in prev:
        seg = folder / r["segment"] if r.get("segment") else None
        if seg and (seg / "training.jsonl").exists():
            rows_all += [json.loads(l) for l in (seg / "training.jsonl").read_text().splitlines()]
    if prev:
        st = load_state(folder / f"state_k{prev[-1]['k']:04d}.npz", B.engine(ec32).load_snapshot(cs["run_folder"], a["start_step"])["params"])
        if prev[-1].get("terminated"):
            done.write_text(json.dumps(dict(terminated=True, k=prev[-1]["k"])) + "\n"); return prev
    else:
        st = start_state(B, cs, ec32, a["start_step"], lab.chains)
    # work accounting before the branch (Phase II history used 32 chains)
    L = lab.sites
    prior_props = 32 * (lab.thermalization * L + a["start_step"] * lab.sweeps * L)
    terminated = bool(prev and prev[-1].get("terminated"))
    for k in ckpts:
        if any(r["k"] == k for r in prev) or terminated:
            continue
        kprev = max([r["k"] for r in prev], default=None)
        t0 = time.perf_counter()
        if k == 0:
            seg_name, info, rows = None, {}, []
            ckf = folder / "k0000"
            write_k0(ckf, ec, st["params"])
        else:
            seg_name = f"seg_{kprev:04d}_{k:04d}"
            ckf = folder / seg_name
            if ckf.exists():  # interrupted mid-segment: redo it from the saved state
                import shutil; shutil.rmtree(ckf)
            info, rows, final = eng.run(ckf, state=st, n_steps=k - kprev, total_steps=None, tag=a["branch_id"],
                                        snapshot_every=10**9)
            rows_all += rows
            st = final
        t_train = time.perf_counter() - t0
        failure = info.get("failure")
        if failure:
            terminated = True
        t1 = time.perf_counter()
        au = audit(eng, ckf, rows, info if rows else {"failure": None, "wall_seconds": 0.0}, eval_seed=30_000 + k)
        t_audit = time.perf_counter() - t1
        k_eff = (failure["step"] - a["start_step"]) if failure else k
        steps_done = len(rows_all)
        P = info.get("n_params") or nparams
        if P is None:
            P = int(sum(np.size(v) for v in __import__("jax").tree.leaves(st["params"])))
        nparams = P
        branch_props = lab.chains * lab.sweeps * L * steps_done
        pub, prv = au.get("public", {}), au.get("private", {})
        E, E0 = prv.get("E_full"), prv.get("E0")
        row = dict(branch_id=a["branch_id"], k=k, k_effective=k_eff, terminated=terminated,
                   termination_abs_step=failure["step"] if failure else None, segment=seg_name,
                   abs_step=a["start_step"] + k_eff, optimizer_steps_branch=steps_done,
                   optimizer_steps_cumulative=a["start_step"] + steps_done,
                   sampler_proposals_cumulative=prior_props + branch_props, sampler_proposals_branch=branch_props,
                   samples_branch=lab.chains * steps_done,
                   minsr_cost_proxy_branch=float(steps_done * (lab.chains ** 2 * P + lab.chains ** 3)), n_params=P,
                   wall_train_seconds=t_train, wall_audit_seconds=t_audit,
                   engine_build_seconds=B.build_seconds.get(canon_json(ec.to_json())),
                   segment_includes_compile=(kprev == 0), lr_scale=st.get("lr_scale", 1.0),
                   E_full=E, E0=E0, delta=((E - E0) / L) if _f(E) and _f(E0) else None,
                   gap_rel=((E - E0) / abs(E0)) if _f(E) and _f(E0) else None, trial_bound=trial,
                   E_mc=pub.get("E_mc"), se=pub.get("se"), E_mc_2x=pub.get("E_mc_2x"), se_2x=pub.get("se_2x"),
                   mc_minus_full_se=prv.get("mc_minus_full_se"), evaluator_refused=pub.get("evaluator_refused"),
                   eval_acceptance=pub.get("acceptance"), eval_distinct=pub.get("distinct_states"),
                   eval_frozen_chains=pub.get("frozen_eval_chains"), full_variance=prv.get("full_variance"),
                   fidelity=prv.get("fidelity"), p_unit_filling=prv.get("p_unit_filling"),
                   p_unit_filling_ED=prv.get("p_unit_filling_ED"), double_occ=prv.get("double_occ"),
                   condensate_fraction=prv.get("condensate_fraction"), max_config_prob=prv.get("max_config_prob"),
                   exact_nonfinite=prv.get("exact_nonfinite"), exact_error=prv.get("exact_observables_error"),
                   cum_levelA_fail=sum(1 for r_ in rows_all if not gates.level_a(r_)["pass"]),
                   cum_zero_info=None, **segment_stats(rows),
                   **score(a["family"], lab.chains, rows_all, au, trial, k, terminated))
        row["cum_zero_info"] = segment_stats(rows_all)["seg_zero_info"] if rows_all else 0
        row = {kk: (v if not isinstance(v, float) or np.isfinite(v) else repr(v)) for kk, v in row.items()}
        save_state(folder / f"state_k{k:04d}.npz", st)
        with ck_file.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        prev.append(row)
        dl = f"{row['delta']:+.4f}" if isinstance(row["delta"], float) else "n/a"
        print(f"{bar} k={k:>3} {'TERMINATED@' + str(row['termination_abs_step']) if terminated else ''} "
              f"delta={dl} distinct={row.get('train_distinct_last')} train {t_train:.1f}s audit {t_audit:.1f}s", flush=True)
    done.write_text(json.dumps(dict(terminated=terminated, k=prev[-1]["k"])) + "\n")
    return prev


def execute(arms, out_root, ckpts=CKPTS, only=None):
    cases = load_cases()
    sel_sha = hashlib.sha256(SEL.read_bytes()).hexdigest()
    proto = json.loads((NB / "protocol.json").read_text())
    if proto["agent_branches"]["sha256"] != sel_sha:
        raise SystemExit("agent_branch_selection.json changed after the protocol was frozen")
    todo = [a for a in arms if a["executed"] and (only is None or a["family"] in only)]
    B = Budget()
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, a in enumerate(todo):
        frac = i / len(todo)
        el = time.time() - t0
        eta = (el / i * (len(todo) - i) / 60) if i else float("nan")
        bar = f"[{'#' * int(30 * frac):<30}] {i + 1}/{len(todo)} ETA {eta:.0f}min {a['family']} {a['seed']} {a['arm'][:28]} C={a['chains']} {a['schedule']}"
        if (out_root / a["branch_id"] / "done.json").exists():
            continue
        print(bar, flush=True)
        run_branch(B, a, cases[a["case"]], out_root, ckpts, bar="   ")
    print(f"finished {len(todo)} branches in {(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "smoke", "run"])
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if a.cmd == "plan":
        write_plan(plan()); return
    arms = list(csv.DictReader((NB / "run_manifest.csv").open()))
    for r in arms:
        r["executed"] = r["executed"] == "True"
        r["chains"] = int(r["chains"]) if r["chains"] else None
        r["seed"] = int(r["seed"])
        r["start_step"] = int(r["start_step"]) if r["start_step"] else None
    if a.cmd == "smoke":
        want = {("R9", 613, "untreated", 32, "short"), ("R9", 613, "untreated", 256, "short"),
                ("R9", 613, "ref_abs_floor_1e-4", 256, "ext"), ("F3", 613, "untreated", 256, "ext"),
                ("F3", 613, "ref_trace_ridge", 32, "short")}
        sm = [r for r in arms if (r["family"], r["seed"], r["arm"], r["chains"], r["schedule"]) in want and r["executed"]]
        execute(sm, NB / "runs_smoke", ckpts=(0, 20))
        return
    execute(arms, NB / "runs", only=a.only)


if __name__ == "__main__":
    main()
