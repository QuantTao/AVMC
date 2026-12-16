"""One real development replay. Run: python demo.py --out runs/dev-001"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.error import URLError

import numpy as np
from jsonschema import ValidationError

from replay.kernel import FrozenReplay, balance_residual, sample
from replay.physics import problem, public_report, score_private
from replay.roles import ROOT, critique, propose

MENU = {
    "audit_balance": "Measure maximum absolute forward/reverse probability-flux difference.",
    "long_resample": "Resample the same frozen state with four times as many retained draws.",
    "use_hastings": "Use the reverse/forward proposal ratio, then measure transition balance.",
    "stop": "Lock the current state and request an independent final audit."}


def measure(replay, seed, length):
    draws, movement = sample(replay.P, replay.local, seed, retained=length)
    return {**public_report(replay.p, replay.logpsi, draws), "move_fraction": movement}


def run(folder, method, seed, healthy, slots):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    if seed < 0 or not 1 <= slots <= 3:
        raise ValueError("Use a nonnegative seed and 1–3 decision slots.")
    streams = np.random.SeedSequence(seed).spawn(slots + 2)
    public_history = []
    literature = [] if method in {"pair-no-lit", "rule"} else json.loads((ROOT/"corpus/claims.json").read_text())
    p = problem()
    replay = FrozenReplay(p, corrected=healthy)
    checkpoint = hashlib.sha256(replay.logpsi.tobytes()).hexdigest()
    logfile = folder / "events.jsonl"

    def log(event, **data):
        with logfile.open("a") as stream:
            stream.write(json.dumps({"event": event, **data}, allow_nan=False) + "\n")

    t0 = time.perf_counter()
    report = measure(replay, int(streams[0].generate_state(1)[0]), 600)
    log("baseline", method=method, seed=seed, checkpoint=checkpoint, report=report,
        elapsed_s=time.perf_counter()-t0)
    final = None
    attempts = 0
    for idx in range(slots):
        attempts += 1
        context = {"task": "Audit a frozen trial state on a periodic Bose-Hubbard ring. The primary "
                   "mechanism is Monte Carlo evaluation. The distinct ground-energy goal is an error "
                   "at most 0.001 J per site. Label the initial failure, if any.",
                   "system": {"L": 6, "N": 6, "J": 1.0, "U": 8.0, "sector": 0, "basis":"momentum"},
                   "menu": MENU, "remaining_actions_including_this": slots-idx,
                   "current": report, "history": list(public_history), "literature": literature}
        request_seed = int(streams[idx+1].generate_state(1)[0])
        try:
            proposal = propose(method, context, lambda x: log("model_call", role="proposer", **x))
        except (ValueError, ValidationError, URLError, TimeoutError, KeyError, TypeError, IndexError) as error:
            log("rejected", slot=attempts, stage="proposal", error=type(error).__name__)
            public_history.append({"stage": "proposal", "outcome": "rejected"})
            continue
        action = proposal["action"]
        log("proposal", slot=attempts, message=proposal)
        before = report.copy()
        start = time.perf_counter()
        if action == "use_hastings":
            replay.restore_balance()
        if action in {"long_resample", "use_hastings"}:
            report = measure(replay, request_seed, 2400 if action == "long_resample" else 600)
        if action in {"audit_balance", "use_hastings"}:
            report = {**report, "balance_residual": balance_residual(replay.P, replay.psi)}
        log("measurement", slot=attempts, action=action, report=report, elapsed_s=time.perf_counter()-start)
        review = {"task":context["task"], "system":context["system"], "action":action,
                  "prediction":proposal["prediction"], "falsifier":proposal["falsifier"], "before":before,
                  "measurement":report, "history":list(public_history), "literature":literature}
        if method == "single":
            review["your_proposal"] = proposal
        try:
            decision = critique(method, review, lambda x: log("model_call", role="reviewer", **x))
        except (ValueError, ValidationError, URLError, TimeoutError, KeyError, TypeError, IndexError) as error:
            log("rejected", slot=attempts, stage="review", error=type(error).__name__)
            public_history.append({"action":action, "prediction":proposal["prediction"],
                                   "report":report, "outcome":"review rejected"})
            final = None
            continue
        log("review", slot=attempts, message=decision)
        public_history.append({"action":action, "prediction":proposal["prediction"],
                               "report":report, "review":decision})
        final = decision
        if decision["decision"] != "continue":
            break
    # The independent audit starts only after the policy has finished.
    independent_seed = int(streams[-1].generate_state(1)[0])
    audited = measure(replay, independent_seed, 1200)
    audit = score_private(p, replay.logpsi)
    residual = balance_residual(replay.P, replay.psi)
    mechanism_ok = residual < 1e-10
    diagnosis = "healthy" if healthy else "sampling_bias"
    score = dict(audit, case_kind="frozen analytic trial; development only", intended_class=diagnosis,
                 checkpoint=checkpoint, actions_charged=attempts, independent_seed=independent_seed,
                 independent_report=audited, balance_residual=residual, mechanism_ok=mechanism_ok,
                 last_review=final, episode_outcome=final["decision"] if final and final["decision"]!="continue"
                 else "budget_exhausted", method=method)
    if final:
        score.update(diagnosis_correct=bool(final["original_diagnosis"] == diagnosis),
                     brier_goal=(final["p_goal"] - int(audit["energy_goal_met"]))**2,
                     brier_mechanism=(final["p_mechanism_ok"] - int(mechanism_ok))**2)
    (folder/"private_score.json").write_text(json.dumps(score, indent=2, allow_nan=False)+"\n")
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=["rule","single","pair","pair-no-lit"], default="rule")
    parser.add_argument("--seed", type=int, default=81)
    parser.add_argument("--slots", type=int, default=3)
    parser.add_argument("--healthy", action="store_true", help="Start with the correct kernel (development control).")
    args = parser.parse_args()
    result = run(args.out, args.method, args.seed, args.healthy, args.slots)
    print(json.dumps({k:result[k] for k in ("method","actions_charged","episode_outcome","balance_residual",
                                           "mechanism_ok","energy_goal_met","E0","E_full")},indent=2))
