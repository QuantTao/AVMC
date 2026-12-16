"""Stage 5 non-model policies (fixed, deterministic adaptive, random applicable) over the common environment.

All three use the SAME action menu (env.ACTIONS minus `declare`), the same 4 decision rounds of up to 100 steps,
and the same rule-based declaration, so differences come from intervention choice only. The model-based
proposer + critic (agent.py, Stage 5) uses the same menu and declares for itself.
"""
import math

import numpy as np

from .common import isfin
from . import verifier as V

ROUNDS = 3          # training rounds; the 4th decision round is the declaration (same as the agent)
GRID = {
    "set_lr": [{"peak_mult": m} for m in (0.1, 0.3, 3.0)],
    "set_schedule": [{"horizon": h, "restart": 1} for h in (100, 200, 400)],
    "set_lr_floor": [{"floor": f} for f in (0.0, 0.05, 0.2)],
    "set_warmup": [{"steps": s} for s in (0, 10)],
    "set_ridge": [{"shift": 1e-3}, {"shift": 1e-2}, {"shift": 5e-2}, {"abs_ridge": 1e-4}, {"abs_ridge": 1e-3}],
    "set_solver": [{"solve": "solve"}, {"solve": "pinv"}],
    "set_step_cap": [{"cap": c} for c in (0.1, 0.5, 2.0)],
    "set_retry": [{"max_retries": 0}, {"max_retries": 3, "shrink": 0.2}],
    "set_sampling": [{"chains": 256, "sweeps": 6}, {"chains": 512}, {"sweeps": 12}],
    "set_step_normalization": [{"sd_floor": 0.0}, {"sd_floor": 1.0}],
    "reequilibrate": [{"burn": 50, "fresh_starts": 1}],
    "probe_batch": [{}],
    "estimate_energy": [{}],
    "rollback": [{"checkpoint": "decision"}, {"checkpoint": "init"}],
    "reinitialize": [{"seed_offset": 1}],
    "set_mott_reference": [{"c": 0.0}, {"c": "auto"}],
}


def concrete(ep, name, args):
    a = dict(args)
    if "peak_mult" in a:
        a = {"peak": float(np.clip(ep.state["sched"]["peak"] * a.pop("peak_mult"), 1e-5, 0.1))}
    if a.get("c") == "auto":
        a["c"] = float(np.log(max(ep.spec.U / (np.sqrt(2.0) * ep.spec.J), 1.0)))
    if name == "set_schedule":
        a["horizon"] = int(min(a["horizon"], max(20, ep.remaining()["optimizer_steps"])))
    return a


def declare_rule(ep):
    """Shared rule-based declaration: one fresh-chain estimate + the last block's public record."""
    est = ep._estimate(charge=False)["estimate"]
    last = [r for r in ep.trace if r.get("branch", 0) == ep.reinit_count][-100:]
    if not last or any(not r["accepted"] for r in last[-20:]):
        return "unresolved", est
    if est["se"] is not None and est["E_mc"] + 2 * est["se"] < 0.0:
        var = np.nanmean([r["variance"] for r in last[-20:] if isfin(r.get("variance"))]) / ep.spec.L
        tau = V.PARAMS["var_per_site_max"]
        if tau is not None and var <= tau and len(last) >= 100:
            return "converged", est
        return "physical_recovery", est
    return "numerical_recovery", est


def deterministic_actions(ep, obs):
    """Phase III-informed rules: larger batches, schedule extension, regularization, reinitialization."""
    tr = obs["trajectory"]
    acts = []
    if not tr.get("steps"):
        return [("set_schedule", {"horizon": ep.remaining()["optimizer_steps"], "restart": 1})]
    seg = tr["segments"][-1]
    last = tr["last_step"]
    failed = bool(tr["failed_steps"])
    sol = obs["solver"]
    nat_lr = 0.01 if ep.spec.version == "A" else 0.03
    if failed:
        ridge0 = isfin(last.get("ridge_effective")) and last["ridge_effective"] == 0
        if ridge0 or not isfin(last.get("cond_T_plus_ridge")) or (isfin(last.get("cond_T_plus_ridge")) and last["cond_T_plus_ridge"] > 1e10):
            acts.append(("set_ridge", {"shift": max(sol["shift"], 1e-3) if sol["shift"] > 0 else (0.01 if ep.spec.version == "A" else 1e-3)}))
            acts.append(("set_ridge", {"abs_ridge": 1e-4}))
        if isfin(seg.get("distinct_min")) and seg["distinct_min"] <= 2:
            acts.append(("set_sampling", {"chains": 512}))
            acts.append(("reequilibrate", {"burn": 50, "fresh_starts": 1}))
    big = (isfin(seg.get("raw_update_mean")) and seg["raw_update_mean"] > 1.0) or \
          (isfin(seg.get("param_norm_last")) and seg["param_norm_last"] > 1e3)
    if big:
        acts += [("set_lr", {"peak": nat_lr}), ("set_step_cap", {"cap": 0.5}), ("reinitialize", {"seed_offset": 1})]
    if sol.get("sd_normalize") is not None and tr["energy_trend"]["last_mean"] > 0:
        acts.append(("set_step_normalization", {"sd_floor": 0.0}))
    if isfin(sol.get("lr_scale")) and sol["lr_scale"] < 0.5 and not big:
        acts.append(("set_lr", {"peak": sol["schedule"]["peak"]}))     # clear a persistent retry shrink
    rem = ep.remaining()["optimizer_steps"]
    sc = sol["schedule"]
    at_floor = isfin(sol.get("next_lr")) and sol["next_lr"] <= 1.2 * sc["floor"] * sc["peak"] * max(sol["lr_scale"], 1e-12)
    steps_left_in_cos = sc["H"] - (sol["step"] - sc["s0"])
    if rem >= 100 and (at_floor or steps_left_in_cos < min(rem, 300) * 0.5 or any(a[0] in ("reinitialize", "set_step_normalization") for a in acts)):
        acts.append(("set_schedule", {"horizon": int(min(rem, 300)), "restart": 1}))
    return acts


def random_actions(ep, rng):
    names = sorted(GRID)
    k = int(rng.integers(0, 3))
    out = []
    for _ in range(k):
        n = names[int(rng.integers(len(names)))]
        g = GRID[n][int(rng.integers(len(GRID[n])))]
        out.append((n, g))
    return out


def run_policy(ep, policy, rng=None, rounds=ROUNDS, log=None):
    """Execute a non-model policy for up to `rounds` decision rounds. Returns (claim, record)."""
    from .env import ActionError
    record = []
    for r in range(rounds):
        if ep.remaining()["optimizer_steps"] <= 0:
            break
        obs = ep.observe()
        if policy == "fixed":
            acts = []
        elif policy == "deterministic":
            acts = deterministic_actions(ep, obs)
        elif policy == "random":
            acts = random_actions(ep, rng)
        else:
            raise ValueError(policy)
        applied = []
        for n, a in acts:
            try:
                res = ep.act(n, concrete(ep, n, a))
                applied.append(dict(action=n, args=res["args"], kind=res["kind"]))
            except ActionError as e:
                applied.append(dict(action=n, args=a, error=str(e)))
        ep.used["rounds"] += 1
        tr = ep.act("train", {"steps": min(100, ep.remaining()["optimizer_steps"])})
        record.append(dict(round=r, actions=applied, trained=tr.get("executed"), failure=bool(tr.get("failure"))))
    claim, est = declare_rule(ep)
    return claim, dict(rounds=record, declaration_estimate=est)
