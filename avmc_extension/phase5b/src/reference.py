"""Phase V-B: deterministic F2 reference policy from isolated copies of the stage-S decision.npz (zero model calls).

Policy = Phase IV stage-5 'deterministic' policy (phase4/src/policies.py run_policy(ep, "deterministic")), unchanged:
3 training rounds of <= 100 steps, the same action menu and budget as the agents (460 optimizer steps incl. history,
40 reserved verifier steps), rule-based declaration. Start state = paired.start_from_checkpoint (the agents' entry point).
Verification = phase4 verifier.verify_episode, seeded from the shared per-case string the agent arms use.

    cd ~/Downloads/vmc_replay && .venv/bin/python -m avmc_extension.phase5b.src.reference
"""
import csv
import json
import shutil
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from avmc_extension.phase4.src.common import Bar, clean, dump, isfin, sha_file
from avmc_extension.phase5b.src import paired as PR
from avmc_extension.phase5b.src import q5b

P5B = q5b.P5B
OUT = P5B / "runs" / "reference_f2"
RES = P5B / "results" / "reference_f2"
F2_CASES = ["F2_A_s3047731", "F2_B_s3047731", "F2_A_s1872952", "F2_B_s1872952"]


def run_case(c):
    from avmc_extension.phase4.src.evaluate import exact_eval
    from avmc_extension.phase4.src.policies import run_policy
    from avmc_extension.phase4.src.verifier import verify_episode
    cpy = OUT / "checkpoint_copies" / c
    if cpy.exists():
        shutil.rmtree(cpy)
    cpy.mkdir(parents=True)
    for f in PR.CK_FILES:
        shutil.copy2(q5b.CK / c / f, cpy / f)
    orig = {f: sha_file(q5b.CK / c / f) for f in PR.CK_FILES}
    copy = {f: sha_file(cpy / f) for f in PR.CK_FILES}
    ep = PR.start_from_checkpoint(c, OUT / "episodes" / c, src=cpy)
    start = dict(step=ep.state["step"], attempted=ep.used["attempted"], params_canon_sha256=q5b.canon_sha(ep.state["params"]))
    claim, rec = run_policy(ep, "deterministic")
    pol = [r for r in ep.trace if r["source"] == "policy"]
    acts = [e for e in ep.events if e.get("event") == "action" and e.get("kind") not in ("train", "terminate")]
    st = ep.state
    pre_sha = ep.sv.save(st, OUT / "episodes" / c / "pre_verification.npz")
    ex_pre = exact_eval(ep.sv, st["params"])
    shim = SimpleNamespace(sv=ep.sv, state=ep.state, budget=ep.budget, folder=ep.seed_folder, trace=ep.trace,
                           reinit_count=ep.reinit_count, spec=ep.spec)
    ver = verify_episode(shim, claim, c.split("_")[0], exact_eval)
    stc = dict(st)
    stc["sched"] = deepcopy(st["sched"])
    st2, _, _ = ep.sv.train(stc, ep.budget["validation_steps"])
    post_sha = ep.sv.save(st2, OUT / "episodes" / c / "post_verification.npz")
    t = ver["truth"]
    res = dict(case=c, policy="phase4 deterministic (policies.run_policy)", checkpoint_original_sha256=orig, checkpoint_copy_sha256=copy,
               copy_identical=orig == copy, start=start,
               actions=[dict(action=a["action"], args=a.get("args"), kind=a.get("kind"), step=a["used"]["attempted"]) for a in acts],
               rounds=rec["rounds"], attempted_steps_policy=len(pol), accepted_steps_policy=sum(1 for r in pol if r["accepted"]),
               attempted_steps_total=ep.used["attempted"], reinitializations=ep.reinit_count, claim=claim, enforced=ver["enforced"],
               pre_verifier=dict(E_full=ex_pre.get("E_full"), delta=ex_pre.get("delta"), fidelity=ex_pre.get("fidelity"),
                                 within_0_01=bool(isfin(ex_pre.get("delta")) and ex_pre["delta"] <= 0.01),
                                 within_0_001=bool(isfin(ex_pre.get("delta")) and ex_pre["delta"] <= 0.001),
                                 below_trial_bound=bool(isfin(ex_pre.get("E_full")) and ex_pre["E_full"] < 0), params_sha256=pre_sha),
               post_verifier=dict(numerical=t["numerical_recovery"], mechanism=t["mechanism_recovered"], physical=t["physical_recovery"],
                                  converged_0_01=t["converged"], converged_0_001=t["converged_high"], delta=t["delta"], E_full=t["E_full"],
                                  E0=t["E0"], fidelity=t["fidelity"], public_highest=ver["verdict"]["highest"], params_sha256=post_sha),
               final_spec=ep.spec.to_json())
    dump(RES / f"{c}.json", res)
    return res


def main():
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    bar = Bar(len(F2_CASES), "p5b-ref-f2")
    for c in F2_CASES:
        r = run_case(c)
        rows.append(clean(dict(case=c, decision_npz_sha256=r["checkpoint_original_sha256"]["decision.npz"], copy_identical=r["copy_identical"],
                               start_step=r["start"]["step"], actions=";".join(f"{a['action']}{json.dumps(a['args'], sort_keys=True)}" for a in r["actions"]),
                               attempted_steps_policy=r["attempted_steps_policy"], accepted_steps_policy=r["accepted_steps_policy"],
                               attempted_steps_total=r["attempted_steps_total"], claim=r["claim"], enforced=r["enforced"],
                               pre_verifier_delta=r["pre_verifier"]["delta"], pre_verifier_E_full=r["pre_verifier"]["E_full"],
                               pre_verifier_physical_sign=r["pre_verifier"]["below_trial_bound"], pre_within_0_01=r["pre_verifier"]["within_0_01"],
                               post_physical=r["post_verifier"]["physical"], post_mechanism=r["post_verifier"]["mechanism"],
                               post_converged_0_01=r["post_verifier"]["converged_0_01"], post_converged_0_001=r["post_verifier"]["converged_0_001"],
                               post_verifier_delta=r["post_verifier"]["delta"], post_fidelity=r["post_verifier"]["fidelity"])))
        bar.update(1, c)
    bar.close()
    with (P5B / "reference_f2_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
