"""Explicit, reviewed scalar prediction rubric for archived core AVMC records.

This module does not parse arbitrary scientific prose. Each recognized archived
prediction is mapped by its complete normalized text to an analyst-reviewed
profile. Unknown wording stays unmeasured. Central scalar outcome scores are
separate from vector, similarity, materiality, and future-batch claims. The
historical reviewer verdict is never used to determine these assessments.
"""
from __future__ import annotations

import math


def _normalize(text):
    return " ".join(text.lower().split())


# Full archived wording is embedded below; no repository read occurs on import.
PROFILE_TEXTS = {'a fresh batch should give a finite nonzero update.': 'finite_nonzero_update',
 'a positive floor should produce a finite update.': 'finite_update_only',
 'after resampling from diversified chains at the same frozen weights, distinct_states should increase above 1 and local_energy_sd and rhs_norm should become nonzero; the solve should then be finite more often than 0/32 if the issue was sampling collapse rather than the model.': 'resample_diverse_sd_rhs_somefinite',
 'after resampling from diversified chains at the same frozen weights, distinct_states should increase above 1 and the metric trace should become nonzero; if the singularity was only due to lack of coverage, nonfinite_solve should drop sharply and a finite update direction should appear.': 'resample_diverse_metric_reduce_finite',
 'after resampling from diversified chains at the same frozen weights, the number of distinct states should increase and the update direction should remain finite; if poor sampling is the issue, the update norm or direction may change materially while staying nonzero.': 'control_increase_distinct',
 'after setting ridge=1e-4, the solve should become finite; if the problem is only singular conditioning, the update direction should acquire a small but nonzero norm and nonfinite_solve should drop from 32 toward 0.': 'ridge_finite_nonzero',
 'if sampling or mixing is the main issue, resampling from diversified chains at the same frozen weights should noticeably change either the update direction or the update norm while keeping the solve finite.': 'control_vector_or_material',
 'if the current update is mainly driven by sampling artifacts, resampling from diversified chains should change the update direction and/or noticeably alter the update norm while keeping the solve finite.': 'control_vector_or_material',
 'if the explanation is correct, a diversified resample at the same frozen weights should preserve a finite solve and yield a comparably signed, nontrivial update direction, though its norm may shift. if sampling bias/poor mixing is present, the update norm or direction will change materially across replicas.': 'control_signed_nontrivial',
 'if the explanation is sampling bias / poor mixing, resampling from diversified chains at the same weights should increase distinct_states above 1, produce a nonzero metric trace, and make the update norm less exactly zero; the solve should remain finite with nonzero rhs-direction alignment.': 'resample_diverse_metric_update_alignment',
 'if the failure is mainly due to singularity rather than a true zero update, setting ridge to 0.0001 should produce a finite solve and a nonzero applied update norm on the same batch or a nearby batch; the nonfinite_solve count should drop sharply.': 'ridge_finite_nonzero',
 'if the issue is mainly sampling/mixing rather than an intrinsically singular estimator, a resampled diversified batch should increase distinct_states above 1, produce nonzero metric_trace and rhs_norm, and reduce the count of nonfinite solves below 32.': 'resample_diverse_metric_rhs_somefinite',
 'if the issue is poor exploration rather than the optimizer itself, a diversified resample at the same frozen weights should increase distinct_states above 1, make metric_trace positive, reduce nonfinite_solve/nonfinite_direction, and yield a finite update norm.': 'resample_diverse_metric_reduce_finite',
 'if the issue is sampling bias/poor mixing, resampling from diversified chains at the same frozen weights should increase distinct_states above 1, reduce or eliminate nonfinite_solve events, and produce a finite nonzero update norm.': 'resample_increase_reduce_nonzero',
 'if the issue is sampling-related, a diversified resample should increase distinct_states above 1 and produce finite metric/solve outputs with rhs_norm > 0 and a nonnull update norm.': 'resample_diverse_metricfinite_rhs_update',
 'if the update is being distorted by limited diversity or chain correlation, resampling from diversified chains at the same frozen weights should change the rhs/update direction or materially alter the update norm while keeping the solve finite.': 'control_vector_or_material',
 'if the update is reliable, a diversified resample should preserve a finite solve and yield a comparably nonzero update direction with similar scale; the exact direction may change modestly, but it should not collapse toward zero or become nonfinite.': 'control_comparable_nonzero',
 'resampling from diversified chains should increase the number of distinct states, raise the metric trace above zero, and produce a nonzero update direction if the current zero update is due to poor batch coverage rather than a truly flat optimum.': 'resample_increase_metric_direction',
 'setting the absolute ridge floor to 0.0001 should make the linear solve finite and produce a nonzero, bounded update direction if the issue is primarily metric singularity from the batch; the nonfinite_solve count should drop to 0 or near 0.': 'ridge_finite_nonzero_direction',
 'with ridge set to 0.0001 on the same batch, the update should remain finite and nonzero, with applied_update_norm only modestly reduced and no increase in nonfinite_direction or nonfinite_solve counts.': 'ridge_modest_reduction',
 'with ridge set to 1e-4 on the same batch, the solve should become finite and produce a small but nonzero update norm if the only issue is singular/underregularized curvature estimation.': 'ridge_finite_nonzero'}

# The controlled matched development wording test uses this additional exact sentence.
PROFILE_TEXTS["a positive floor should produce a finite, nonzero update."] = "finite_nonzero_update"


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def assess(run_id, slot, action, p, before, after):
    """Return synthesis annotations, leaving original scoring rules untouched.

    ``prediction_independent_verdict`` assesses the declared central scalar
    outcome. For an effect expressed as a vector-or-material-norm disjunction,
    the overall outcome stays unmeasured: finiteness alone cannot establish that
    requested change. ``prediction_central_numeric_verdict`` retains the result
    for observable scalar components even in that case. A false necessary
    scalar component can refute an outcome despite unknown other components.
    Conditional profiles record whether their hypothesized outcome happened,
    without treating the conditional sentence as a logical falsehood.
    """
    text = p.get("prediction", "")
    out = dict(
        prediction=text,
        prediction_assessment_scope="reviewed central scalar outcome; not all natural-language claims",
        prediction_independent_verdict=None,
        prediction_central_numeric_verdict=None,
        prediction_assessment_reason="",
        prediction_unmeasured_terms=[],
        prediction_nonzero_outcome_predicted=False,
        prediction_component_results=[],
        prediction_rubric_profile=None,
        prediction_full_claim_measured=False,
    )
    if not text or not after or "nonfinite_solve" not in after:
        out["prediction_assessment_reason"] = "Outside frozen-update numeric rubric."
        return out
    if action == "stop":
        out["prediction_independent_verdict"] = "unmeasured"
        out["prediction_central_numeric_verdict"] = "unmeasured"
        out["prediction_rubric_profile"] = "stop_no_new_observation"
        out["prediction_assessment_reason"] = "Stop returns the existing lookup row; no fresh batch or additional solve was executed."
        out["prediction_unmeasured_terms"].append("Future, repeated-solve, or fresh-batch persistence was not measured.")
        return out
    profile = PROFILE_TEXTS.get(_normalize(text))
    out["prediction_rubric_profile"] = profile
    if profile is None:
        out["prediction_independent_verdict"] = "unmeasured"
        out["prediction_central_numeric_verdict"] = "unmeasured"
        out["prediction_assessment_reason"] = "Wording has no explicit reviewed profile; no generic substring inference is applied."
        return out

    checks, notes, missing = [], [], out["prediction_unmeasured_terms"]

    def check(label, value, expected=None):
        checks.append(dict(component=label, passed=value, expected=expected))

    def finite_solve():
        check("finite solve", after.get("nonfinite_solve") == 0, "nonfinite_solve == 0")

    def finite_update():
        check("finite applied update norm", _finite(after.get("applied_update_norm")), "finite applied_update_norm; zero allowed")

    def positive(field, label):
        val = after.get(field)
        check(label, _finite(val) and val > 0, f"finite {field} > 0")
        if field in ("applied_update_norm", "direction_norm"):
            out["prediction_nonzero_outcome_predicted"] = True

    def diverse(increase=True):
        prior = before.get("distinct_states")
        target = max(1, prior) if increase and isinstance(prior, (int, float)) else 1
        check("distinct-state growth above one" if increase else "more than one distinct state",
              after.get("distinct_states", 0) > target, f"distinct_states > {target}")

    def reduced(field):
        a, b = after.get(field), before.get(field)
        check(f"reduced {field}", a < b if _finite(a) and _finite(b) else None,
              f"post-action {field} < pre-action {field}")

    def no_increase(field):
        a, b = after.get(field), before.get(field)
        check(f"no increase in {field}", a <= b if _finite(a) and _finite(b) else None,
              f"post-action {field} <= pre-action {field}")

    def rhs_positive():
        positive("rhs_norm", "positive RHS norm")
        if (before.get("rhs_norm") or 0) > 0:
            notes.append("RHS was already positive before intervention; this checks post-action positivity, not a zero-to-nonzero transition.")

    # Finite zero is explicitly a passing finite-only prediction.
    if profile == "finite_update_only":
        finite_solve(); finite_update()
    elif profile in ("finite_nonzero_update", "ridge_finite_nonzero"):
        finite_solve(); finite_update(); positive("applied_update_norm", "positive applied update norm")
        if profile == "ridge_finite_nonzero":
            notes.append("Conditional singularity hypothesis: the predicted finite-nonzero outcome did not occur when the norm is zero; no logical truth value is assigned to the conditional sentence.")
            if "small" in text.lower():
                missing.append("No numerical tolerance for a 'small' nonzero update was specified.")
    elif profile == "resample_diverse_metric_update_alignment":
        diverse(); finite_solve(); finite_update()
        positive("metric_trace", "positive metric trace")
        positive("applied_update_norm", "positive applied update norm")
        missing.append("RHS-direction alignment is not archived; only scalar norms are available.")
    elif profile == "resample_diverse_sd_rhs_somefinite":
        diverse(); positive("local_energy_sd", "positive local-energy SD"); rhs_positive()
        count = after.get("nonfinite_solve")
        check("at least one finite solve among 32", count < 32 if _finite(count) else None,
              "nonfinite_solve < 32; all-finite solve is not required by this prediction")
        if (before.get("local_energy_sd") or 0) > 0:
            notes.append("Local-energy SD was already positive; no numerical near-zero tolerance was specified.")
    elif profile == "resample_diverse_metric_rhs_somefinite":
        diverse(); positive("metric_trace", "positive metric trace"); rhs_positive()
        count = after.get("nonfinite_solve")
        check("fewer than 32 nonfinite solves", count < 32 if _finite(count) else None,
              "nonfinite_solve < 32; all-finite solve is not required by this prediction")
    elif profile == "resample_diverse_metricfinite_rhs_update":
        diverse(); finite_solve(); finite_update(); rhs_positive()
        check("finite metric trace", _finite(after.get("metric_trace")), "finite metric_trace; zero allowed")
        notes.append("Nonnull means a defined update norm, not a positive norm; zero is allowed by that wording.")
    elif profile == "ridge_modest_reduction":
        finite_solve(); finite_update(); positive("applied_update_norm", "positive applied update norm")
        a, b = after.get("applied_update_norm"), before.get("applied_update_norm")
        check("strict reduction in applied norm", a < b if _finite(a) and _finite(b) else None,
              "post-action applied_update_norm < pre-action applied_update_norm")
        no_increase("nonfinite_direction"); no_increase("nonfinite_solve")
        missing.append("No numerical threshold for 'modestly' was specified; unchanged norm nevertheless contradicts a strict reduction.")
    elif profile == "control_signed_nontrivial":
        finite_solve(); positive("direction_norm", "nontrivial direction norm")
        missing.extend(["Signed/vector-direction agreement was not archived.",
                        "No threshold for comparable direction or material replica change was specified."])
    elif profile == "control_increase_distinct":
        diverse()
        check("finite update-direction norm", _finite(after.get("direction_norm")), "finite direction_norm; zero allowed")
        positive("applied_update_norm", "nonzero applied update norm")
        missing.append("Material norm or vector-direction change is conditional and lacks a numerical tolerance/vector measurement.")
    elif profile == "control_vector_or_material":
        finite_solve()
        missing.append("Requested direction OR material-norm change is unmeasured: vectors and a materiality threshold are absent; finiteness alone does not test that disjunction.")
        if before == after:
            notes.append("The repeated request returns the identical archived scalar report and batch; this is not an independent replica. A vector change was not separately measured.")
    elif profile == "control_comparable_nonzero":
        finite_solve(); positive("direction_norm", "nonzero direction norm")
        missing.append("Comparable/similar scale and modest directional change lack a tolerance or archived vectors.")
    elif profile == "resample_diverse_metric_reduce_finite":
        diverse(); positive("metric_trace", "positive metric trace")
        reduced("nonfinite_solve")
        if "nonfinite_direction" in text:
            reduced("nonfinite_direction")
        check("finite update-direction norm", _finite(after.get("direction_norm")), "finite direction_norm; zero allowed")
        if "sharply" in text:
            missing.append("A strict nonfinite-count decrease is testable; no threshold for 'sharply' was specified.")
    elif profile == "ridge_finite_nonzero_direction":
        finite_solve(); positive("direction_norm", "positive update-direction norm")
        missing.append("No numerical upper bound for 'bounded' or tolerance for 'near zero' was specified.")
        notes.append("Conditional singularity hypothesis outcome, not a logical truth assessment.")
    elif profile == "resample_increase_metric_direction":
        diverse(); positive("metric_trace", "positive metric trace")
        positive("direction_norm", "positive update-direction norm")
    elif profile == "resample_increase_reduce_nonzero":
        diverse(); reduced("nonfinite_solve"); finite_update()
        positive("applied_update_norm", "positive applied update norm")
    else:
        raise AssertionError(f"Unimplemented reviewed profile {profile!r}")

    out["prediction_component_results"] = checks
    if any(c["passed"] is False for c in checks):
        central = "refuted"
    elif checks and all(c["passed"] is True for c in checks):
        central = "supported"
    else:
        central = "unmeasured"
    out["prediction_central_numeric_verdict"] = central
    # These control effects cannot be established from the remaining finite-only
    # or unsigned-norm components. A failed necessary scalar condition still wins.
    mixed_unmeasured = profile in {"control_vector_or_material", "control_signed_nontrivial"}
    independent = "unmeasured" if mixed_unmeasured and central != "refuted" else central
    out["prediction_independent_verdict"] = independent
    out["prediction_full_claim_measured"] = not missing and independent != "unmeasured"
    parts = [f"{c['component']}: {'pass' if c['passed'] is True else 'fail' if c['passed'] is False else 'unmeasured'}" for c in checks]
    if mixed_unmeasured and central != "refuted":
        parts.append("overall requested change unmeasured; scalar preservation is not an independent verdict on the change claim")
    parts.extend(notes)
    if "if " in text.lower() and not any("Conditional" in note or "conditional" in note for note in notes):
        parts.append("Conditional hypothesis outcome, not a logical truth assessment.")
    out["prediction_assessment_reason"] = "; ".join(parts)
    return out
