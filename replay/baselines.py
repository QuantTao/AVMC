"""Comparison policies for the planned neural episodes. Inputs contain public observations only."""
import numpy as np


def random_recipes(eligible_recipes, policy_seed):
    """Return a reproducible search order for one public configuration."""
    names = list(eligible_recipes)
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected a nonempty menu of distinct applicable recipes.")
    return np.random.default_rng(policy_seed).permutation(names).tolist()


def rate_insensitive(rows):
    """Compare at least two distinct upper rates within the same checkpoint and batch/seed."""
    for seed in {r["seed"] for r in rows}:
        ordered = sorted((r for r in rows if r["seed"] == seed), key=lambda r:r["learning_rate"])
        for lo, hi in zip(ordered, ordered[1:]):
            if (hi["learning_rate"] >= 2*lo["learning_rate"] > 0 and
                hi["raw_update_norm"] >= 1.9*lo["raw_update_norm"] > 0 and
                hi["raw_update_norm"] > 1.1*hi["applied_update_norm"] > 0 and
                np.isclose(hi["applied_update_norm"],lo["applied_update_norm"],rtol=.01,atol=0)):
                return True
    return False


def shared_plateau(report):
    """A provisional descriptive gate on both measured trajectories across starts."""
    rows = report.get("training_comparison", [])
    upper = report.get("trial_upper_bound")
    starts = {r["seed"] for r in rows}
    if report.get("basis") != "momentum" or upper is None or len(starts) < 2:
        return False
    unit = report["sites"] * abs(report["J"])
    for start in starts:
        tails = []
        for mode in ("fullsum","sampled"):
            path = sorted((r for r in rows if r["seed"]==start and r["method"]==mode),
                          key=lambda r:r["step"])
            if len(path)<4 or len({r["step"] for r in path}) != len(path):
                return False
            tail = path[-3:]
            e = [r["E_full"] for r in tail]
            if min(e)<=upper+.01*unit or np.ptp(e)>.01*unit or min(r["condensate_fraction"] for r in tail)<.8:
                return False
            tails.append(tail)
        if [r["step"] for r in tails[0]] != [r["step"] for r in tails[1]]:
            return False
        if abs(tails[0][-1]["E_full"]-tails[1][-1]["E_full"])>.02*unit:
            return False
    return True


def triage(report):
    """Draft rules on the same public measurements supplied to the model."""
    if report.get("nonfinite_solve", 0) > 0:
        return "linear_solve", "inspect_metric_and_rhs"
    if report.get("balance_residual", 0.) > 1e-10:
        return "sampling_bias", "proposal_ratio"
    if report.get("local_action_residual", 0.) > 1e-4 * max(1.,abs(report.get("J",1.))):
        return "estimator", "inspect_matrix_elements"
    se = report.get("se")
    if "E_full" in report and se is not None and abs(report["E_mc"]-report["E_full"]) > 3*se:
        return "undetermined", "balance_or_matrix_action"
    if shared_plateau(report):
        return "sampler_independent_plateau", "U_continuation"
    if rate_insensitive(report.get("lr_sweep", [])):
        return "update_scaling", "cap_relaxed"
    upper = report.get("trial_upper_bound")
    if "E_full" in report and upper is not None and report["E_full"] > upper + 1e-8:
        return "undetermined", "one_batch_lr_sweep"
    return "undetermined", "fresh_frozen_chains"
