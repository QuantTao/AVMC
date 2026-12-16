"""Independent stdlib validation of immutable AVMC source records.

This module reads original records and checkpoint bytes only. It imports no
solver/provider code, calls no network endpoint, and writes no original file.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

FLAGS = ("nonfinite_local", "nonfinite_solve", "nonfinite_direction", "nonfinite_weights")


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _informative(row):
    norm = row.get("applied_update_norm")
    return (all(row.get(k) == 0 for k in FLAGS)
            and row.get("distinct_states", 0) > 1 and _number(norm) and norm > 0)


def provenance_data(repo: Path, episodes: list[dict]) -> dict:
    """Return detailed independently recomputed checks and observed provenance."""
    repo = Path(repo).resolve()
    details = {"solver_snapshot": [], "healthy_controls": [], "development_input_hashes": [],
               "control_scores": [], "private_scores": [], "failures": [],
               "version_control": {"git_metadata_present": (repo / ".git").exists(),
                                   "git_commit": None,
                                   "note": "No Git metadata was present in the inspected repository; source hashes identify the snapshot."}}

    def record_failure(category, path, field, actual, expected):
        details["failures"].append(dict(category=category, path=str(path), field=field,
                                        actual=actual, expected=expected))

    snapshot = _read(repo / "solver/snapshot.json")
    for entry in snapshot:
        path = repo / entry["relative_path"]
        actual = _sha(path) if path.is_file() else None
        matched = actual == entry["sha256"]
        details["solver_snapshot"].append(dict(path=entry["relative_path"], recorded_sha256=entry["sha256"],
                                               actual_sha256=actual, matched=matched))
        if not matched:
            record_failure("solver_snapshot", entry["relative_path"], "sha256", actual, entry["sha256"])

    for seed in (401, 529):
        folder = repo / f"runs/heldout-controls-v1/{seed}"
        control_path = folder / "control.json"
        control, qualification = _read(control_path), _read(folder / "qualification.json")
        checkpoint_path = folder / "fit/checkpoint.msgpack"
        actual_checkpoint = _sha(checkpoint_path) if checkpoint_path.is_file() else None
        fit_run, fit_config = _read(folder / "fit/run.json"), _read(folder / "fit/config.json")
        initial = next(r for r in control["measurements"]
                       if r["batch"] == "repeated" and r["absolute_ridge_floor"] == 0.)
        checks = {
            "correct_version": qualification.get("version") == "position-control-v1",
            "correct_seed": qualification.get("seed") == control["config"].get("seed") == seed,
            "correct_system": control["config"].get("basis") == "position"
                and control["config"].get("sites") == control["config"].get("particles") == 6
                and control["config"].get("U") == 8.0 and control["config"].get("J") == 1.0,
            "qualified_flag": qualification.get("qualified") is True,
            "record_hash": _sha(control_path) == qualification.get("record_sha256"),
            "fit_configuration": fit_config == control["config"],
            "checkpoint_bytes": actual_checkpoint == fit_run.get("checkpoint") == control.get("checkpoint"),
            "initial_informative": _informative(initial),
            "initial_flag": qualification.get("initial_ok") == _informative(initial),
        }
        audit_details = []
        recalculated = []
        for factor in (1, 2):
            path = folder / f"audit-{factor}.json"
            audit = _read(path)
            se, gap = audit.get("se"), audit.get("mc_minus_full")
            states = audit.get("states_per_chain", [])
            numeric_pass = bool(_number(se) and se > 0 and _number(gap)
                                and abs(gap) <= 3 * se and states and min(states) > 1)
            recalculated.append(numeric_pass)
            matching_checkpoint = audit.get("checkpoint") == control.get("checkpoint") == actual_checkpoint
            audit_details.append(dict(path=str(path.relative_to(repo)), factor=factor,
                evaluation_seed=audit.get("evaluation_seed"), expected_seed=seed + factor * 10000,
                se=se, mc_minus_full=gap, discrepancy_in_se=gap / se if _number(se) and se > 0 and _number(gap) else None,
                min_states_per_chain=min(states) if states else None,
                draws_per_chain=audit.get("draws_per_chain"), chains=audit.get("chains"),
                gate_recomputed=numeric_pass, checkpoint_matches=matching_checkpoint))
            checks[f"audit_{factor}_numeric_gate"] = numeric_pass
            checks[f"audit_{factor}_checkpoint"] = matching_checkpoint
            checks[f"audit_{factor}_independent_seed"] = audit.get("evaluation_seed") == seed + factor * 10000
            checks[f"audit_{factor}_state_count"] = len(states) == audit.get("chains")
        checks["audit_flags_recomputed"] = qualification.get("audit_passes") == recalculated
        checks["doubled_trajectory_length"] = audit_details[1]["draws_per_chain"] == 2 * audit_details[0]["draws_per_chain"]
        details["healthy_controls"].append(dict(seed=seed, checks=checks, passed=all(checks.values()),
            qualification_path=str((folder / "qualification.json").relative_to(repo)),
            checkpoint_sha256=actual_checkpoint, record_sha256=_sha(control_path), audits=audit_details))
        for field, passed in checks.items():
            if not passed:
                record_failure("healthy_control", str(folder.relative_to(repo)), field, False, True)

    review_paths = sorted((repo / "runs").glob("ridge-review-*.jsonl")) + sorted((repo / "runs").glob("ridge-prediction-*/*.jsonl"))
    for path in review_paths:
        events = _lines(path)
        inp = next((e for e in events if e.get("event") in ("input", "review_input")), {})
        if "record_sha256" not in inp:
            continue  # Two legacy records never archived an input hash.
        # Remap the archived absolute path to this repository, so copies reproduce.
        archived_path = Path(inp["record"])
        parts = archived_path.parts
        if "verified" in parts:
            source = repo.joinpath(*parts[parts.index("verified"):])
        elif "runs" in parts:
            source = repo.joinpath(*parts[parts.index("runs"):])
        else:
            source = archived_path
        actual = _sha(source) if source.is_file() else None
        matched = actual == inp["record_sha256"]
        details["development_input_hashes"].append(dict(path=str(path.relative_to(repo)),
            source_record=str(source.relative_to(repo)) if source.is_relative_to(repo) else str(source),
            recorded_sha256=inp["record_sha256"], actual_sha256=actual, matched=matched))
        if not matched:
            record_failure("development_input_hash", str(path.relative_to(repo)), "sha256", actual, inp["record_sha256"])

    for episode in episodes:
        event_path = repo / episode["source_events"]
        events = _lines(event_path)
        props = [e["message"] for e in events if e.get("event") == "proposal"]
        measurements = [e for e in events if e.get("event") == "measurement"]
        reviews = [e.get("message", e) for e in events if e.get("event") == "review"]
        actions = [e["action"] for e in measurements]
        rejected = sum(e.get("event") == "rejected" for e in events)
        final = measurements[-1]["report"] if measurements else None
        score_path = event_path.parent / "private_score.json"
        if score_path.is_file():
            score = _read(score_path)
            if "finite_nonzero_update" in score:  # Frozen position runner schema only.
                expected = {"used_slots": len(reviews) + rejected,
                            "decision": reviews[-1].get("decision") if reviews else None}
                if final is not None:
                    expected.update(finite_solve=final.get("nonfinite_solve") == 0,
                                    distinct_states=final.get("distinct_states"),
                                    finite_nonzero_update=(final.get("applied_update_norm") or 0) > 0)
                matched = {k: score.get(k) == v for k, v in expected.items()}
                details["private_scores"].append(dict(path=str(score_path.relative_to(repo)),
                    comparisons=matched, expected_from_events=expected,
                    numeric_final_observation_available=final is not None, passed=all(matched.values())))
                for field, passed in matched.items():
                    if not passed:
                        record_failure("private_score", str(score_path.relative_to(repo)), field, score.get(field), expected[field])
        control_score_path = event_path.parent / "control_score.json"
        if control_score_path.is_file():
            score = _read(control_score_path)
            expected = dict(method=episode["method"], seed=episode["seed"],
                first_action=next(iter(actions), None),
                immediate_stop=actions[:1] == ["stop"] if actions else None,
                ridge_interventions=actions.count("ridge"), resampling_checks=actions.count("resample"),
                decision=reviews[-1].get("decision") if reviews else None,
                claimed_energy_goal=reviews[-1].get("claimed_energy_goal") if reviews else None,
                rejected_slots=rejected)
            matched = {k: score.get(k) == v for k, v in expected.items()}
            details["control_scores"].append(dict(path=str(control_score_path.relative_to(repo)),
                comparisons=matched, expected_from_events=expected, passed=all(matched.values())))
            for field, passed in matched.items():
                if not passed:
                    record_failure("control_score", str(control_score_path.relative_to(repo)), field, score.get(field), expected[field])
    return details


def validate(repo: Path, episodes: list[dict]) -> dict:
    """Named boolean checks suitable for merging into validation.json checks."""
    data = provenance_data(repo, episodes)
    return {
        "eight_archived_solver_hashes_verified": len(data["solver_snapshot"]) == 8
            and all(x["matched"] for x in data["solver_snapshot"]),
        "two_healthy_controls_independently_qualified": len(data["healthy_controls"]) == 2
            and all(x["passed"] for x in data["healthy_controls"]),
        "twelve_development_input_hashes_verified": len(data["development_input_hashes"]) == 12
            and all(x["matched"] for x in data["development_input_hashes"]),
        "eight_control_scores_match_events": len(data["control_scores"]) == 8
            and all(x["passed"] for x in data["control_scores"]),
        "all_recorded_position_private_scores_match_available_events": bool(data["private_scores"])
            and all(x["passed"] for x in data["private_scores"]),
        "no_provenance_validation_failures": not data["failures"],
    }
