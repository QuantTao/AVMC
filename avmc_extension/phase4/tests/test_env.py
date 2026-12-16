"""Stage 3 environment tests (no model calls).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4.tests.test_env
"""
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from avmc_extension.phase4.src import solver as S
from avmc_extension.phase4.src.env import ActionError, Episode, ACTIONS
from avmc_extension.phase4.src.common import P4, dump

PRIVATE = ("E0", "E_full", "delta", "fidelity", "gap_rel", "ED_", "psi0", "exact")
results = {}


def check(name, cond, detail=""):
    results[name] = dict(pass_=bool(cond), detail=str(detail)[:300])
    print(("PASS " if cond else "FAIL ") + name, detail if not cond else "")


def tmp():
    return Path(tempfile.mkdtemp(prefix="p4env_"))


def main():
    cache = {}
    for ver, mk in (("A", S.A_calibrated), ("B", S.B_native)):
        spec = mk(8.0, 11, horizon=120)
        # 1. schedule continuity: 60 + 60 steps in two blocks == one 120-step run (no block-boundary reset)
        sv = S.Solver(spec)
        _, ref, _ = sv.train(sv.init_state(), 120)
        ep = Episode(spec, tmp(), solver_cache=cache)
        ep.start(0)
        ep.act("train", {"steps": 60})
        ep.act("train", {"steps": 60})
        lr_ok = [a["lr_applied"] for a in ref] == [b["lr_applied"] for b in ep.trace]
        e_ok = [a["energy"] for a in ref] == [b["energy"] for b in ep.trace]
        check(f"{ver}: two 60-step blocks reproduce one 120-step run (lr and energies)", lr_ok and e_ok)
        check(f"{ver}: lr at step 60 is mid-cosine, not at floor", ep.trace[60]["lr_applied"] > 0.4 * ep.trace[0]["lr_applied"],
              ep.trace[60]["lr_applied"])
        # 2. invalid action has no effect
        before = (ep.state["step"], json.dumps(ep.state["sched"]), ep.sv.params_sha(ep.state["params"]))
        try:
            ep.act("set_lr", {"peak": 5.0})
            raised = False
        except ActionError:
            raised = True
        after = (ep.state["step"], json.dumps(ep.state["sched"]), ep.sv.params_sha(ep.state["params"]))
        check(f"{ver}: out-of-bounds action rejected without effect", raised and before == after)
        # 3. evidence actions do not change weights, schedule, chains or key
        snap = (ep.sv.params_sha(ep.state["params"]), json.dumps(ep.state["sched"]), np.asarray(ep.state["x"]).tobytes(),
                np.asarray(ep.state["key"]).tobytes(), ep.used["attempted"])
        r1 = ep.act("probe_batch")
        r2 = ep.act("estimate_energy")
        snap2 = (ep.sv.params_sha(ep.state["params"]), json.dumps(ep.state["sched"]), np.asarray(ep.state["x"]).tobytes(),
                 np.asarray(ep.state["key"]).tobytes(), ep.used["attempted"])
        check(f"{ver}: probe/estimate are evidence-only (no parameter or state change)", snap == snap2 and r1["kind"] == "evidence")
        check(f"{ver}: evidence actions charged to the audit budget only", ep.used["audits"] == 2)
        # 4. schedule extension with restart
        ep.act("set_schedule", {"horizon": 200, "restart": 1})
        nxt = ep.sv.lr_at(ep.state["step"], ep.state)
        check(f"{ver}: restart puts the next lr back at the peak", abs(nxt - ep.state["sched"]["peak"] * ep.state["lr_scale"]) < 1e-12, nxt)
        # 5. Mott reference change is state-changing and re-equilibrates
        r = ep.act("set_mott_reference", {"c": 1.0})
        check(f"{ver}: Mott reference change recorded as target change with re-equilibration",
              r["kind"] == "target" and ep.target_changes and "reequilibrated" in r)
        # 6. rollback restores the weights; spent steps stay charged
        used = ep.used["attempted"]
        r = ep.act("rollback", {"checkpoint": "decision"})
        check(f"{ver}: rollback restores the decision weights and keeps charges",
              ep.state["step"] == 0 and ep.used["attempted"] == used and ep.sv.eff["mott_ref"] == S.resolve(ep.ckpts["decision"]["spec"])["mott_ref"]
              and ep.sv.params_sha(ep.state["params"]) == ep.sv.params_sha(ep.ckpts["decision"]["params"]))
        # 7. budget enforcement
        ep2 = Episode(spec, tmp(), budget=dict(total_steps=100, validation_steps=40), solver_cache=cache)
        ep2.start(0)
        ep2.act("train", {"steps": 100})
        check(f"{ver}: optimizer-step budget enforced (60 of 100 usable, 40 reserved)", ep2.used["attempted"] == 60, ep2.used)
        # 8. public observation has no private fields
        obs = json.dumps(ep.observe())
        leaks = [p for p in PRIVATE if f'"{p}' in obs]
        check(f"{ver}: observation contains no ED/private fields", not leaks, leaks)
        # 9. reinitialize gives new weights at step 0, keeps settings
        sha0 = ep.sv.params_sha(ep.state["params"])
        ep.act("reinitialize", {"seed_offset": 3})
        check(f"{ver}: reinitialize gives fresh weights at step 0", ep.state["step"] == 0 and ep.sv.params_sha(ep.state["params"]) != sha0)
        # 10. chain-count change re-equilibrates and keeps the schedule
        sc = json.dumps(ep.state["sched"])
        r = ep.act("set_sampling", {"chains": 512})
        check(f"{ver}: chain change re-equilibrates, keeps schedule", ep.state["x"].shape[0] == 512 and "reequilibrated" in r
              and json.dumps(ep.state["sched"]) == sc)
    nat = {k: v["native"] for k, v in ACTIONS.items()}
    dump(P4 / "results" / "env_tests.json", dict(results=results, all_pass=all(r["pass_"] for r in results.values()),
                                                 native_capabilities=nat))
    print("ALL PASS" if all(r["pass_"] for r in results.values()) else "FAILURES")


if __name__ == "__main__":
    main()
