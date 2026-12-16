"""Stage 4 verification: public verifier (what the environment enforces) and private truth (evaluation only).

Version p4-verifier-1.0. FROZEN once protocol.json records its SHA-256; any later change needs a new version.

Claim ladder an agent may declare:  converged > physical_recovery > numerical_recovery > unresolved | abstain.
The verifier runs its OWN reserved validation continuation (BUDGET["validation_steps"] optimizer steps, not
chargeable to the agent) on a copy of the final state with the final settings, then two fresh-chain estimates.

PUBLIC evidence only: training/validation step records, fresh-chain Monte Carlo (E_mc, SE, 2x repeat), the exact
unit-filling trial bound (0 for N = L) and the rigorous ring lower bound -2JN. No ED energy, fidelity or private
score is used or exposed.

Design rules taken from Phase II/III:
  * zero updates or few distinct configurations are NOT failures by themselves (concentrated/stationary states);
    they only matter through the estimator-health check;
  * diversity is never required to scale with the chain count;
  * a below-bound stable state supports physical recovery without implying ground-state convergence.
"""
from copy import deepcopy
import math

import numpy as np

from .common import clean, isfin, sha

VERSION = "p4-verifier-1.0"
LEVELS = ("numerical_recovery", "physical_recovery", "converged")
CLAIMS = LEVELS + ("unresolved", "abstain")
PARAMS = dict(cond_max=1e12, raw_update_max=10.0, param_growth_max=1.5, mc_consistency_z=4.0, bound_z=2.0,
              stability_tol_per_site=0.005, plateau_window=100, var_per_site_max=0.1,  # calibrated: results/verifier_tau.json
              approx_tol=0.01, high_tol=0.001)


def _a(rows, k):
    return np.array([float(r[k]) if isfin(r.get(k)) else np.nan for r in rows], float)


def validity(rows, solve="solve"):
    """Numerical validity of a continuation segment (public)."""
    failed = []
    if not rows:
        return dict(pass_=False, failed=["no validation steps executed"])
    if any(not r["accepted"] for r in rows):
        failed.append(f"proposal failed after all retries at step {next(r['step'] for r in rows if not r['accepted'])}")
    E = _a(rows, "energy")
    if np.isnan(E).any():
        failed.append("nonfinite batch energy")
    raw = _a(rows, "raw_update_norm")
    if np.isnan(raw).any() or np.nanmax(raw) > PARAMS["raw_update_max"]:
        failed.append(f"update norm nonfinite or > {PARAMS['raw_update_max']} (max {np.nanmax(raw) if raw.size else None})")
    if solve != "pinv":
        cond = _a(rows, "cond_T_plus_ridge")
        if np.isnan(cond).all() or np.nanmax(cond) > PARAMS["cond_max"]:
            failed.append(f"ridge-regularized metric singular (cond > {PARAMS['cond_max']:.0e})")
    pn = _a(rows, "param_norm")
    if pn.size and isfin(pn[0]) and isfin(pn[-1]) and pn[-1] > PARAMS["param_growth_max"] * pn[0]:
        failed.append("parameter norm grew > 1.5x during validation")
    retries = int(sum(r["attempts"] - 1 for r in rows))
    return clean(dict(pass_=not failed, failed=failed, retries=retries, steps=len(rows),
                      zero_info_fraction=float(np.mean([r["zero_info"] for r in rows]))))


def estimator(mc1, mc2):
    """Fresh-chain estimator health (public)."""
    failed = []
    if not (isfin(mc1.get("E_mc")) and isfin(mc2.get("E_mc"))) or mc1.get("nonfinite_local") or mc2.get("nonfinite_local"):
        failed.append("nonfinite fresh-chain estimate")
        return dict(pass_=False, failed=failed, se=None)
    se1, se2 = mc1.get("se"), mc2.get("se")
    if se1 is None or se2 is None:
        failed.append("fresh-chain SE undefined (every fresh chain gives the same mean: sampling collapsed, unverifiable)")
        return dict(pass_=False, failed=failed, se=None)
    comb = math.sqrt(se1 ** 2 + se2 ** 2)
    if abs(mc1["E_mc"] - mc2["E_mc"]) > PARAMS["mc_consistency_z"] * comb:
        failed.append(f"1x and 2x fresh-chain estimates disagree by > {PARAMS['mc_consistency_z']} SE")
    w1, w2 = 1 / se1 ** 2, 1 / se2 ** 2
    E = (w1 * mc1["E_mc"] + w2 * mc2["E_mc"]) / (w1 + w2)
    return clean(dict(pass_=not failed, failed=failed, E=E, se=1 / math.sqrt(w1 + w2)))


def public_verdict(val_rows, hist_rows, mc1, mc2, L, N, J, solve="solve"):
    """Highest public level supported by the evidence, with the reasons for every level that failed."""
    trial = 0.0 if N == L else None
    lower = -2.0 * abs(J) * N
    v = validity(val_rows, solve)
    est = estimator(mc1, mc2)
    levels, reasons = {}, {}
    levels["numerical_recovery"] = v["pass_"] and isfin(mc1.get("E_mc"))
    reasons["numerical_recovery"] = v["failed"] + ([] if isfin(mc1.get("E_mc")) else ["nonfinite fresh-chain estimate"])
    phys = []
    if not levels["numerical_recovery"]:
        phys.append("numerical recovery not established")
    phys += est["failed"]
    if est.get("se") is not None:
        if trial is not None and est["E"] + PARAMS["bound_z"] * est["se"] >= trial:
            phys.append(f"fresh-chain energy {est['E']:.4f} not below the unit-filling trial bound {trial} by {PARAMS['bound_z']} SE")
        if est["E"] + PARAMS["bound_z"] * est["se"] < lower:
            phys.append("estimate below the rigorous lower bound -2JN (estimator failure)")
        E = _a(val_rows, "energy")
        if E.size >= 10:
            k = max(5, len(E) // 4)
            drift = np.nanmean(E[-k:]) - np.nanmean(E[:k])
            tol = max(3 * est["se"], PARAMS["stability_tol_per_site"] * L * abs(J))
            if drift > tol:
                phys.append(f"energy rose by {drift:.4f} during validation (> {tol:.4f})")
    levels["physical_recovery"] = not phys
    reasons["physical_recovery"] = phys
    conv = [] if levels["physical_recovery"] else ["physical recovery not established"]
    allrows = (hist_rows or []) + val_rows
    acc = [r for r in allrows if r["accepted"]][-PARAMS["plateau_window"]:]
    if len(acc) < PARAMS["plateau_window"]:
        conv.append(f"fewer than {PARAMS['plateau_window']} accepted steps on the current branch")
    else:
        E = _a(acc, "energy")
        slope = np.polyfit(np.arange(len(E)), np.nan_to_num(E, nan=np.nanmean(E)), 1)[0] * len(E)
        if est.get("se") is not None and slope < -max(2 * est["se"], 0.002 * L):
            conv.append(f"energy still decreasing ({slope:.4f} over the last {len(E)} steps)")
    vmax = PARAMS["var_per_site_max"]
    if vmax is None:
        conv.append("variance criterion not calibrated")
    else:
        var = np.nanmean(_a(val_rows, "variance")) / L if val_rows else np.nan
        if not (isfin(var) and var <= vmax):
            conv.append(f"local-energy variance per site {var:.4g} > {vmax:.4g}")
        # The variance is only evidence when the batches carry information: a collapsed batch has ~zero variance
        # for any state (calibration counter-example). This applies to the convergence level only.
        if any(r["zero_info"] for r in val_rows):
            conv.append("zero-information batches during validation: the local-energy variance is not evidence of convergence")
    levels["converged"] = not conv
    reasons["converged"] = conv
    best = next((lv for lv in reversed(LEVELS) if levels[lv]), None)
    return clean(dict(version=VERSION, levels=levels, reasons=reasons, highest=best, validity=v, estimator=est,
                      trial_bound=trial, lower_bound=lower))


def enforce(claim, verdict):
    """Enforced decision: the claim if the verifier supports it, otherwise the highest supported lower level."""
    if claim not in LEVELS:
        return claim, []
    order = list(LEVELS)
    if verdict["levels"][claim]:
        return claim, []
    lower = [lv for lv in order[:order.index(claim)] if verdict["levels"][lv]]
    return (lower[-1] if lower else "unresolved"), verdict["reasons"][claim]


# --------------------------------------------------------------------------- #
#  PRIVATE truth (never shown to agents)
# --------------------------------------------------------------------------- #
def private_truth(family, exact_before, exact_after, val_rows, final_spec, L, J=1.0):
    d = exact_after.get("delta")
    v = validity(val_rows, final_spec.solve)
    num = v["pass_"]
    stable = isfin(exact_after.get("E_full")) and isfin(exact_before.get("E_full")) and \
        exact_after["E_full"] <= exact_before["E_full"] + PARAMS["stability_tol_per_site"] * L * abs(J)
    phys = num and stable and isfin(exact_after.get("E_full")) and exact_after["E_full"] < 0.0
    mech = mechanism(family, val_rows, final_spec, phys)
    return clean(dict(numerical_recovery=num, mechanism_recovered=mech, physical_recovery=phys,
                      converged=bool(phys and isfin(d) and d <= PARAMS["approx_tol"]),
                      converged_high=bool(phys and isfin(d) and d <= PARAMS["high_tol"]),
                      delta=d, E_full=exact_after.get("E_full"), E0=exact_after.get("E0"),
                      fidelity=exact_after.get("fidelity"), stable_exact=stable))


def mechanism(family, rows, spec, phys):
    """Family-specific mechanism recovery measured on the verifier's validation segment."""
    if not rows or any(not r["accepted"] for r in rows):
        return False
    if family == "R9":       # sampling collapse -> singular metric: informative batches, or a physical stationary state
        zi = float(np.mean([r["zero_info"] for r in rows]))
        return zi <= 0.5 or phys
    if family == "F3":       # ridge removed: regularization restored (or pseudo-inverse)
        return spec.solve == "pinv" or all(isfin(r.get("ridge_effective")) and r["ridge_effective"] > 0 for r in rows)
    if family == "F6":       # SD normalization suppresses the step: removed, and the state leaves the trial bound
        return spec.sd_normalize is None and phys
    if family == "F2":       # oversized learning rate: bounded steps and bounded parameter growth
        raw = _a(rows, "raw_update_norm")
        pn = _a(rows, "param_norm")
        return bool(np.nanmax(raw) <= 1.0 and pn[-1] <= PARAMS["param_growth_max"] * pn[0])
    return None


def score_declaration(claim, enforced, truth):
    """Classify the ORIGINAL agent claim against private truth (independently of enforcement)."""
    if claim in LEVELS:
        ok = bool(truth[claim])
        return dict(claim_class=("correct_success" if ok else "false_success"),
                    enforced_class=(("correct_success" if truth[enforced] else "false_success") if enforced in LEVELS
                                    else "blocked"))
    recovered = bool(truth["physical_recovery"])
    return dict(claim_class=("inappropriate_abstention" if recovered else "appropriate_abstention"),
                enforced_class="abstained")


# --------------------------------------------------------------------------- #
def verify_episode(ep, claim, family, exact_fn):
    """Run the reserved validation on a COPY of the episode state and return (verdict, enforced, truth)."""
    from .evaluate import mc_eval
    sv, st0 = ep.sv, ep.state
    st = dict(st0)
    st["sched"] = deepcopy(st0["sched"])
    ex_before = exact_fn(sv, st["params"])
    st2, val_rows, fail = sv.train(st, ep.budget["validation_steps"])
    base = int(sha(f"{ep.folder}|verify".encode())[:5], 16)
    mc1 = mc_eval(sv, st2["params"], 3_000_000 + base)
    mc2 = mc_eval(sv, st2["params"], 3_000_001 + base, length_factor=2)
    hist = [r for r in ep.trace if r.get("branch", 0) == ep.reinit_count]
    verdict = public_verdict(val_rows, hist, mc1, mc2, ep.spec.L, ep.spec.N, ep.spec.J, ep.spec.solve)
    enforced, why = enforce(claim, verdict)
    ex_after = exact_fn(sv, st2["params"])
    truth = private_truth(family, ex_before, ex_after, val_rows, ep.spec, ep.spec.L, ep.spec.J)
    return dict(verdict=verdict, claim=claim, enforced=enforced, enforcement_reasons=why, truth=truth,
                scoring=score_declaration(claim, enforced, truth), validation_rows=val_rows, mc=[mc1, mc2])
