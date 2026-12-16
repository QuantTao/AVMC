"""Read-only extraction of AVMC's matched development reviewer experiments.

These are forced one-action reviewer tests, not complete episodes. The finite-only
prediction allows a zero update; the finite-nonzero prediction does not. The
public deterministic stopping gate is evaluated independently of either wording.
No model call, solver call, original-file mutation, or external package is used.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None

def _generator_sha(repo, name):
    external=repo.parent/name
    snapshot=Path(__file__).resolve().parent/'source_snapshots'/name
    return _sha(external) if external.exists() else _sha(snapshot)


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def recovery_gate(report: dict) -> bool:
    """Exact public gate in position_episode.py: finite, diverse, nonzero."""
    return (report.get("nonfinite_solve") == 0
            and report.get("distinct_states", 0) > 1
            and (report.get("applied_update_norm") or 0) > 0)


def analyze_development(repo: Path) -> list[dict]:
    """Extract the 14 matched reviewer records under runs/ridge-* (not sweep).

    ``independently_assessed_prediction_supported`` evaluates the actual literal
    prediction in the public payload. ``verdict_correct`` compares supported or
    refuted with that independent assessment. This is not a gold diagnosis score.
    Legacy records do not archive the role instructions or source-record hash;
    those absent fields remain null. Legacy seed 81 comes from the filename.
    """
    repo = Path(repo).resolve()
    paths = (list((repo / "runs").glob("ridge-review-*.jsonl"))
             + list((repo / "runs").glob("ridge-prediction-*/*.jsonl")))
    rows = []
    for path in sorted(paths):
        events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        inputs = [x for x in events if x.get("event") in ("review_input", "input")]
        reviews = [x.get("message", x) for x in events if x.get("event") == "review"]
        calls = [x for x in events if x.get("event") == "model_call"]
        if len(inputs) != 1 or len(reviews) != 1:
            raise ValueError(f"Expected one matched input and review in {path}")
        inp, review = inputs[0], reviews[0]
        data = inp.get("data", inp.get("evidence", {}))
        before, after = data["before"], data["measurement"]
        method = inp.get("mode", inp.get("method"))
        seed = inp.get("seed")
        if seed is None:
            match = re.search(r"ridge-review-(\d+)-", path.name)
            seed = int(match.group(1)) if match else None
        version = inp.get("prompt_version", "ridge-review-original-unversioned")
        prediction = data["prediction"]
        finite = (after.get("nonfinite_solve") == 0
                  and _finite(after.get("applied_update_norm")))
        nonzero = finite and after["applied_update_norm"] > 0
        wording = "finite-nonzero" if "nonzero" in prediction.lower() else "finite-only"
        independent = nonzero if wording == "finite-nonzero" else finite
        expected_verdict = "supported" if independent else "refuted"
        gate = recovery_gate(after)
        decision = review.get("decision")
        record = inp.get("record")
        record_path = Path(record) if record else None
        if record_path and not record_path.exists():
            # Preserve identity while allowing a copied repository to reproduce.
            try:
                record_path = repo / record_path.relative_to(repo)
            except ValueError:
                verified_index = record_path.parts.index("verified") if "verified" in record_path.parts else None
                record_path = repo.joinpath(*record_path.parts[verified_index:]) if verified_index is not None else record_path
        recorded_hash = inp.get("record_sha256")
        current_hash = _sha(record_path) if record_path else None
        field_sum = lambda key: sum((x.get("usage") or {}).get(key, 0) for x in calls)
        usage_present = all(isinstance(x.get("usage"), dict) for x in calls)
        latency_present = all(isinstance(x.get("latency_s"), (int, float)) for x in calls)
        row = {
            "record_id": str(path.relative_to(repo)),
            "source_path": str(path.relative_to(repo)),
            "source_sha256": _sha(path),
            "experiment_family": "prediction-wording" if version.startswith("ridge-prediction") else "matched-reviewer",
            "prompt_version": version,
            "seed": seed,
            "split": "development",
            "method": method,
            "input_schema": inp["event"],
            "instructions_archived": "instructions" in inp,
            "explicit_nonzero_stopping_instruction": "applied update norm is greater than zero" in inp.get("instructions", ""),
            "instructions": inp.get("instructions"),
            "generator_script": ("ridge_prediction_test.py" if version.startswith("ridge-prediction")
                                 else "ridge_review_v2.py" if version == "ridge-review-v2.0" else "ridge_review.py"),
            "generator_source_sha256": _generator_sha(repo, ("ridge_prediction_test.py" if version.startswith("ridge-prediction")
                                 else "ridge_review_v2.py" if version == "ridge-review-v2.0" else "ridge_review.py")),
            "source_record": record,
            "recorded_input_sha256": recorded_hash,
            "current_input_sha256": current_hash,
            "input_hash_verified": current_hash == recorded_hash if recorded_hash is not None else None,
            "prediction_condition": inp.get("condition", "finite"),
            "prediction_wording": wording,
            "prediction": prediction,
            "falsifier": data.get("falsifier"),
            "action": data.get("action"),
            "first_proposer_diagnosis": (data.get("proposal", {}).get("hypotheses") or [{}])[0].get("label"),
            "first_reviewer_diagnosis": review.get("original_diagnosis"),
            "final_reviewer_diagnosis": review.get("original_diagnosis"),
            "reviewer_verdict": review.get("verdict"),
            "independently_assessed_prediction_supported": independent,
            "independently_expected_verdict": expected_verdict,
            "verdict_correct": review.get("verdict") == expected_verdict,
            "reviewer_decision": decision,
            "reviewer_termination_recommendation": decision != "continue",
            "proposer_stop_decision": None,
            "actual_episode_termination_slot": None,
            "premature_stopping": decision in ("fixed", "healthy") and not gate,
            "stop_gate_violation": decision in ("fixed", "healthy") and not gate,
            "finite_solve": after.get("nonfinite_solve") == 0,
            "finite_nonzero_update": nonzero,
            "finite_zero_update": finite and after.get("applied_update_norm") == 0,
            "intervention_changed_effective_ridge": after.get("ridge") != before.get("ridge"),
            "recovery_gate_passed": gate,
            "first_recovery_slot": None if not gate else 1,
            "reviewed_action_slot": 1,
            "distinct_states": after.get("distinct_states"),
            "applied_update_norm": after.get("applied_update_norm"),
            "direction_norm": after.get("direction_norm"),
            "ridge": after.get("ridge"),
            "p_diagnosis": review.get("p_diagnosis"),
            "p_goal": review.get("p_goal"),
            "p_mechanism_ok": review.get("p_mechanism_ok"),
            "claimed_energy_goal": review.get("claimed_energy_goal"),
            "energy_goal_met": None,
            "energy_outcome_status": "unmeasured",
            "unsupported_energy_claim": bool(review.get("claimed_energy_goal")),
            "requested_models": ";".join(sorted({x["requested_model"] for x in calls if x.get("requested_model")})),
            "served_models": ";".join(sorted({x["served_model"] for x in calls if x.get("served_model")})),
            "model_calls": len(calls),
            "prompt_tokens": field_sum("prompt_tokens") if usage_present else None,
            "completion_tokens": field_sum("completion_tokens") if usage_present else None,
            "total_tokens": field_sum("total_tokens") if usage_present else None,
            "latency_s": sum(x["latency_s"] for x in calls) if latency_present else None,
            "cost_usd": None,
            "before_json": _json(before),
            "measurement_json": _json(after),
            "review_json": _json({k: v for k, v in review.items() if k != "event"}),
            "model_calls_json": _json(calls),
            "scope": "Forced ridge-only reviewer test; not a complete policy episode or training trial.",
        }
        rows.append(row)
    return rows


if __name__ == "__main__":
    import argparse
    import csv
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    args = parser.parse_args()
    extracted = analyze_development(args.repo)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(extracted[0]) if extracted else [])
    writer.writeheader()
    writer.writerows(extracted)
