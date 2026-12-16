"""Versioned public verification layer (executable, not prompt wording).

Level A  numerical validity        -- finite local energies, solve, direction, weights; small solve residual
Level B  mechanism recovery        -- family-specific public condition (R9/F1, F3, F2, F5, F6)
Level C  scientific outcome        -- sustained stability over a continuation, public trial-bound check,
                                      and (PRIVATE, evaluation only) the frozen ED target delta<=0.001

Every gate returns {"pass": bool|None, "failed": [...], "checked": {...}}. pass=None means unmeasured.
Public gates read only public fields. `private_level_c` must never be shown to an online agent.
"""
import math

VERSION = "gates-1.2"  # 1.1: frozen chains / zero updates are warnings (natural concentration), see protocol/CHANGELOG.md
NONFINITE_KEYS = ("nonfinite_local", "nonfinite_solve", "nonfinite_direction", "nonfinite_weights")


def _f(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def level_a(step, residual_tol=1e-6):
    """step: one training/probe row (public)."""
    failed, checked = [], {}
    for k in NONFINITE_KEYS:
        v = step.get(k)
        checked[k] = v
        if v is None or (isinstance(v, str)) or v:
            failed.append(f"{k}={v}")
    for k in ("energy", "applied_update_norm", "raw_update_norm"):
        checked[k] = step.get(k)
        if not _f(step.get(k)):
            failed.append(f"{k} not finite")
    res = step.get("pinv_residual_rel") if step.get("solve_applied") == "pinv64" else step.get("solve64_residual_rel")
    checked["solve_residual_rel"] = res
    if step.get("solve_applied") != "pinv64":
        # The ridge-regularized system must actually be solvable (finite condition number) and solved.
        if not _f(res) or res > residual_tol:
            failed.append(f"solve residual {res} > {residual_tol}")
    # A finite value is not enough: a singular system solved through roundoff is not valid.
    cond = step.get("cond_T_plus_ridge")
    checked["cond_T_plus_ridge"] = cond
    if step.get("solve_applied") != "pinv64" and (not _f(cond) or cond > 1e12):
        failed.append(f"condition number {cond} > 1e12 (singular system)")
    return dict(level="A", version=VERSION, **{"pass": not failed}, failed=failed, checked=checked)


def level_b(family, step, chains, history=None, stationary_tol=None):
    """Mechanism-specific recovery on the public step record."""
    a = level_a(step)
    failed, checked = list(a["failed"]), {}
    d = step.get("distinct_states"); checked["distinct_states"] = d
    upd = step.get("applied_update_norm"); checked["applied_update_norm"] = upd
    rank = step.get("T64_rank_rel1e6", step.get("metric_rank")); checked["rank"] = rank
    if family in {"R9", "F1"}:
        if not (isinstance(d, int) and d > 1):
            failed.append("batch has <=1 distinct configuration")
        if not (_f(upd) and upd > 0):
            if stationary_tol is None:
                failed.append("applied update is exactly zero (uninformative)")
    elif family == "F3":
        if step.get("solve_applied") != "pinv64":
            r = step.get("ridge_effective", step.get("ridge")); checked["ridge_effective"] = r
            if not (_f(r) and r > 0):
                failed.append("effective ridge is zero; regularization absent")
        if not (isinstance(d, int) and d >= 0.5 * chains):
            failed.append("batch diversity below half the chains")
        if not (_f(upd) and upd > 0):
            failed.append("applied update zero")
    elif family == "F2":
        pn = step.get("param_norm"); checked["param_norm"] = pn
        raw = step.get("raw_update_norm")
        if not (_f(raw) and raw <= 1.0):
            failed.append(f"raw update {raw} > 1 (unbounded step)")
        if history:
            p0 = history[0].get("param_norm")
            if _f(pn) and _f(p0) and pn > 2 * p0:
                failed.append("parameter norm more than doubled since the reference checkpoint")
    elif family == "F5":
        acc = step.get("acceptance"); checked["acceptance"] = acc
        if not (_f(acc) and acc >= 0.1):
            failed.append("acceptance < 0.1")
    elif family == "F6":
        # The F6 public mechanism condition is the scientific one; level_b defers to level_c_public.
        pass
    return dict(level="B", family=family, version=VERSION, **{"pass": not failed}, failed=failed, checked=checked)


def level_c_public(rows, audit, trial_upper_bound, min_steps, lower_bound=None):
    """Sustained stability + public variational bound. rows: continuation trace; audit: fresh-chain report."""
    failed, checked = [], {}
    n = len(rows); checked["steps"] = n
    if n < min_steps:
        failed.append(f"only {n} of {min_steps} continuation steps completed")
    bad = [r["pre_update_index"] for r in rows if not level_a(r)["pass"] and r.get("solve_applied") != "pinv64"]
    bad_pinv = [r["pre_update_index"] for r in rows if r.get("solve_applied") == "pinv64" and not level_a(r)["pass"]]
    if bad or bad_pinv:
        failed.append(f"level A failed at steps {(bad + bad_pinv)[:5]}")
    warnings = []
    zero = [r["pre_update_index"] for r in rows if _f(r.get("applied_update_norm")) and r["applied_update_norm"] == 0]
    checked["zero_update_steps"] = len(zero)
    if n and len(zero) > n // 2:
        # Not a failure by itself: a concentrated or stationary state can legitimately give zero updates.
        warnings.append("applied update exactly zero on most continuation steps (stalled or stationary)")
    checked["warnings"] = warnings
    if audit is None:
        return dict(level="C_public", version=VERSION, **{"pass": None}, failed=failed + ["no fresh audit"], checked=checked)
    e, se = audit.get("E_mc"), audit.get("se")
    checked.update(E_mc=e, se=se, frozen_eval_chains=audit.get("frozen_eval_chains"), acceptance=audit.get("acceptance"))
    if se is None:
        failed.append("fresh-chain SE undefined (all chain means identical; frozen sampling)")
    if audit.get("frozen_eval_chains") is not None and audit["frozen_eval_chains"] > audit.get("chains", 16) // 4:
        warnings.append(f"{audit['frozen_eval_chains']} fresh chains never moved (consistent with a concentrated state only if SE is defined)")
    if trial_upper_bound is not None and _f(e):
        checked["trial_upper_bound"] = trial_upper_bound
        if e - 2 * (se or 0) > trial_upper_bound:
            failed.append(f"sampled energy {e:.3f} exceeds the simple trial-state bound {trial_upper_bound} by > 2 SE")
    if lower_bound is not None and _f(e):
        checked["rigorous_lower_bound"] = lower_bound
        if e + 2 * (se or 0) < lower_bound:
            failed.append(f"sampled energy {e:.3f} is below the rigorous lower bound {lower_bound} (estimator failure)")
    return dict(level="C_public", version=VERSION, **{"pass": not failed}, failed=failed, checked=checked)


def ring_lower_bound(J, N):
    """Rigorous public bound: kinetic energy >= -2|J|N on a ring (all bosons at k=0) and U-term >= 0."""
    return -2.0 * abs(J) * N


def private_level_c(E_full, E0, L, J=1.0, tol=1e-3):
    """EVALUATION ONLY. Never shown to an online agent."""
    if E_full is None or E0 is None:
        return dict(level="C_private", **{"pass": None}, delta=None)
    delta = (E_full - E0) / (L * abs(J))
    return dict(level="C_private", **{"pass": delta <= tol}, delta=delta, tol=tol)


def check_success_declaration(family, decision, last_step, chains, cont_rows=None, audit=None, trial=None, min_steps=None):
    """Verification policy: an agent 'stop_success' is accepted only if the public gates pass.

    Returns (accepted, failed_conditions). Safe termination (abstain / stop_unresolved) is always accepted.
    """
    if decision != "stop_success":
        return True, []
    failed = []
    if family == "F6" or cont_rows is not None:
        c = level_c_public(cont_rows or [], audit, trial, min_steps or 1)
        failed += c["failed"]
    else:
        b = level_b(family, last_step, chains)
        failed += b["failed"]
    return (not failed), failed


def public_gate(last_step, chains, cont_rows=None, audit=None, trial=None, min_steps=None, lower_bound=None):
    """Family-agnostic public gate used online (the agent never knows the family).

    Success requires: level A on the latest step; an informative update (>1 distinct configuration,
    nonzero applied update); and, because frozen-update recovery does not imply training recovery,
    a completed continuation whose public level C passes. Missing continuation evidence => reject.
    """
    failed = []
    if last_step is None:
        failed.append("no measured step")
    else:
        failed += [f"A: {x}" for x in level_a(last_step)["failed"]]
        d = last_step.get("distinct_states"); u = last_step.get("applied_update_norm")
        # Informative-update requirement applies to frozen-update evidence. Once a continuation exists, a
        # single-configuration batch or zero update can reflect a concentrated/stationary state (gates-1.1).
        if cont_rows is None:
            if not (isinstance(d, int) and d > 1):
                failed.append("batch has <=1 distinct configuration")
            if not (_f(u) and u > 0):
                failed.append("applied update is not a finite positive number")
    if cont_rows is None:
        failed.append("no continuation-training evidence: frozen-update recovery does not establish sustained recovery")
    else:
        failed += [f"C: {x}" for x in level_c_public(cont_rows, audit, trial, min_steps or 1, lower_bound)["failed"]]
    return dict(level="public_gate", version=VERSION, **{"pass": not failed}, failed=failed)
