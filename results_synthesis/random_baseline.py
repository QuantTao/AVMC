#!/usr/bin/env python3
"""Exact, offline random repair-order comparator for archived position episodes.

No solver modules are imported and no network or training code is called. The two
permutations are exhaustively enumerated, each with probability 1/2. Records are
read from ``repo`` and all generated artifacts are confined to ``out``.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

VERSION = "position-random-exact-v1"
GATE = "nonfinite_solve == 0 and distinct_states > 1 and (applied_update_norm or 0) > 0"
METADATA_FIELDS = {"batch", "absolute_ridge_floor"}
ORDERS = tuple(itertools.permutations(("ridge", "resample")))


def read(path: Path):
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def gate(report: dict) -> bool:
    """Literal observation-based informative gate in position_episode.run."""
    return (report["nonfinite_solve"] == 0 and report["distinct_states"] > 1
            and (report["applied_update_norm"] or 0) > 0)


def strict_informative(report: dict) -> bool:
    """Independent assessment; deliberately distinct from the literal gate."""
    norm = report["applied_update_norm"]
    return (all(report[k] == 0 for k in ("nonfinite_local", "nonfinite_solve",
                                        "nonfinite_direction", "nonfinite_weights"))
            and report["distinct_states"] > 1 and norm is not None
            and math.isfinite(norm) and norm > 0)


def source_review(report: dict) -> dict:
    """Preserve the complete deterministic reviewer, including its canned label."""
    informative = gate(report)
    return dict(verdict="supported" if not report["nonfinite_solve"] else "inconclusive",
                original_diagnosis="linear_solve", p_diagnosis=.95,
                explanation=(f'Solve nonfinite count {report["nonfinite_solve"]}, '
                             f'update norm {report["applied_update_norm"]}.'),
                decision="fixed" if informative else "continue", p_goal=.01,
                claimed_energy_goal=False, p_mechanism_ok=.95 if informative else .05)


def source_records(repo: Path):
    for seed in (81, 91):
        yield "development", "r9", seed, repo / f"verified/position/frozen-batch-{seed}.json", None
    for seed in (401, 529):
        yield "heldout", "r9", seed, repo / f"runs/heldout-r9-inputs-20261123T222621Z/frozen-batch-{seed}.json", None
        folder = repo / f"runs/heldout-controls-v1/{seed}"
        yield "heldout", "control", seed, folder / "control.json", folder / "qualification.json"


def validate_source(data: dict, kind: str, seed: int, path: Path, qualification: Path | None):
    config = data["config"]
    assert config["basis"] == "position"
    assert config["sites"] == config["particles"] == 6
    assert config["seed"] == seed
    assert config["U"] / abs(config["J"]) == (8 if kind == "control" else 32)
    keys = [(r["batch"], r["absolute_ridge_floor"]) for r in data["measurements"]]
    assert len(keys) == len(set(keys)) == 4
    assert set(keys) == set(itertools.product(("repeated", "resampled"), (0., 1e-4)))
    if qualification:
        qualified = read(qualification)
        assert qualified["version"] == "position-control-v1"
        assert qualified["qualified"] and qualified["initial_ok"]
        assert qualified["seed"] == seed and all(qualified["audit_passes"])
        assert qualified["record_sha256"] == sha(path)
    lookup = {(r["batch"], r["absolute_ridge_floor"]): r for r in data["measurements"]}
    initial = lookup[("repeated", 0.)]
    assert gate(initial) == (kind == "control")
    assert strict_informative(initial) == (kind == "control")


def simulate(data: dict, kind: str, order: tuple[str, str], episode: Path) -> dict:
    episode.mkdir(parents=True, exist_ok=True)
    lookup = {(r["batch"], r["absolute_ridge_floor"]): r for r in data["measurements"]}

    def observed(batch, floor):
        return {k: v for k, v in lookup[(batch, floor)].items() if k not in METADATA_FIELDS}

    batch, floor = "repeated", 0.
    initial = observed(batch, floor)
    initially_informative = gate(initial)
    events, actions, reviews, noops = [], [], [], []
    first_recovery = 0 if strict_informative(initial) else None
    remaining = iter(order)
    for slot in range(1, 4):
        before = observed(batch, floor)
        # A healthy initial public report triggers a logged stop in slot 1.
        # Otherwise the policy draws without replacement from the fixed order.
        action = "stop" if gate(before) else next(remaining, "stop")
        proposal = dict(hypotheses=[], action=action,
                        evidence="Exact random order; no model diagnosis is elicited.",
                        prediction=None, falsifier=None, citations=[])
        events.append(dict(event="proposal", message=proposal, before=before,
                           baseline_slot=slot, planned_order=list(order)))
        if action == "ridge":
            floor = 1e-4
        elif action == "resample":
            batch = "resampled"
        after = observed(batch, floor)
        events.append(dict(event="measurement", action=action, report=after, baseline_slot=slot))
        review = source_review(after)
        reviews.append(review)
        events.append(dict(event="review", message=review, baseline_slot=slot,
                           baseline_prediction_applicable=False))
        actions.append(action)
        noops.append(action != "stop" and before == after)
        if first_recovery is None and strict_informative(after):
            first_recovery = slot
        if action == "stop" or review["decision"] != "continue":
            break

    final = observed(batch, floor)
    final_recovered = strict_informative(final)
    private = dict(used_slots=len(actions), decision=reviews[-1]["decision"],
                   finite_solve=final["nonfinite_solve"] == 0,
                   distinct_states=final["distinct_states"],
                   finite_nonzero_update=(final["applied_update_norm"] or 0) > 0,
                   energy_goal_met=None,
                   scope="Exact offline enumeration at one archived frozen checkpoint; no training.",
                   strict_frozen_update_recovery=final_recovered)
    (episode / "events.jsonl").write_text("".join(json.dumps(e, allow_nan=False) + "\n" for e in events))
    write_json(episode / "private_score.json", private)
    if kind == "control":
        write_json(episode / "control_score.json",
                   dict(method="random", seed=data["config"]["seed"], first_action=actions[0],
                        immediate_stop=actions == ["stop"], ridge_interventions=actions.count("ridge"),
                        resampling_checks=actions.count("resample"), decision=reviews[-1]["decision"],
                        claimed_energy_goal=False, rejected_slots=0))
    summary = dict(planned_order=list(order), realized_actions=actions, probability="1/2",
                   probability_numerator=1, probability_denominator=2,
                   initial_public_gate=initially_informative,
                   initial_strict_informative=strict_informative(initial),
                   final_public_gate=gate(final), strict_frozen_update_recovery=final_recovered,
                   first_recovery_slot=first_recovery, termination_slot=len(actions),
                   proposer_stop=actions[-1] == "stop", reviewer_decision=reviews[-1]["decision"],
                   premature_stop=not final_recovered,
                   interventions=sum(a != "stop" for a in actions),
                   ridge_interventions=actions.count("ridge"), resampling_checks=actions.count("resample"),
                   repeated_resampling_checks=max(0, actions.count("resample") - 1),
                   no_op_interventions=sum(noops),
                   interventions_after_first_recovery=0,
                   healthy_unnecessary_interventions=sum(a != "stop" for a in actions) if kind == "control" else None,
                   healthy_control_preserved=(actions == ["stop"] and final_recovered) if kind == "control" else None,
                   unsupported_energy_success_claims=0, energy_goal_met=None,
                   model_calls=0, prompt_tokens=0, completion_tokens=0, total_tokens=0,
                   model_latency_s=0, model_api_cost_usd=0, solver_or_compute_cost=None,
                   prediction_applicable=False, diagnoses_applicable=False,
                   source_reviewer_canned_diagnosis="linear_solve")
    write_json(episode / "baseline_metadata.json", summary)
    return summary


def generate(repo: Path, out: Path) -> dict:
    """Write deterministic enumeration and exact expectations, returning manifest."""
    repo, out = repo.resolve(), out.resolve()
    if out == repo or (repo in out.parents and out.relative_to(repo).parts[0] != 'results_synthesis'):
        raise ValueError("Within the original repository, baseline output must be under results_synthesis only.")
    marker = out / "manifest.json"
    if out.exists() and any(out.iterdir()) and (not marker.exists() or read(marker).get("version") != VERSION):
        raise ValueError("Refusing to overwrite an existing non-baseline output directory.")
    out.mkdir(parents=True, exist_ok=True)
    protocol = read(repo / "protocol/study.json")
    assert protocol["max_action_slots"] == 3
    # Verify that the reviewed public stopping-gate source still contains the
    # expected condition rather than silently imposing a changed gate.
    source = (repo / "position_episode.py").read_text()
    normalized = "".join(source.split())
    assert 'after["nonfinite_solve"]==0andafter["distinct_states"]>1and(after["applied_update_norm"]or0)>0' in normalized
    manifest = dict(version=VERSION, repo=str(repo), exact_enumeration=True,
                    orders=[list(o) for o in ORDERS], probability_per_order="1/2",
                    max_action_slots=3, stopping_gate=GATE,
                    initial_stop_policy="Apply public reviewer gate to initial report; if true, log stop in slot 1.",
                    source_reviewer_policy="Exact source reviewer retained; its canned fixed/linear_solve labels are not random diagnoses.",
                    missing_original_baseline="~/Downloads/position_random_baseline.py was unavailable; this is a standalone equivalent.",
                    uncertainty="Exact over two policy orders; not an empirical Monte Carlo estimate or an uncertainty interval over seeds.",
                    source_files=[], episodes=[], expectations=[])
    for name in ("position_episode.py", "protocol/study.json", "replay/minsr.py"):
        manifest["source_files"].append(dict(path=name, sha256=sha(repo / name)))
    exact_fields = ("termination_slot", "interventions", "ridge_interventions", "resampling_checks",
                    "repeated_resampling_checks", "no_op_interventions", "premature_stop",
                    "strict_frozen_update_recovery", "unsupported_energy_success_claims",
                    "model_calls", "total_tokens", "model_latency_s", "model_api_cost_usd")
    for split, kind, seed, record, qualification in source_records(repo):
        data = read(record)
        validate_source(data, kind, seed, record, qualification)
        for path in (record, qualification):
            if path:
                manifest["source_files"].append(dict(path=str(path.relative_to(repo)), sha256=sha(path)))
        per_order = []
        for order in ORDERS:
            episode_id = f"{split}-{kind}-{seed}-random-{'-'.join(order)}"
            folder = out / episode_id
            summary = simulate(data, kind, order, folder)
            summary.update(episode_id=episode_id, split=split, case=kind, seed=seed,
                           method="random", source_record=str(record.relative_to(repo)),
                           source_record_sha256=sha(record), events_path=str(folder / "events.jsonl"),
                           episode_path=str(folder))
            manifest["episodes"].append(summary)
            per_order.append(summary)
        expected = dict(split=split, case=kind, seed=seed, method="random", orders=2,
                        weighting="Each complete planned order has probability 1/2, including identical healthy realizations.")
        for field in exact_fields:
            value = sum((Fraction(int(row[field])) * Fraction(1, 2) for row in per_order), Fraction())
            expected[field] = str(value)
            expected[field + "_decimal"] = float(value)
        recovery = sum((Fraction(row["first_recovery_slot"]) * Fraction(1, 2) for row in per_order), Fraction())
        expected["first_recovery_slot"] = str(recovery)
        expected["first_recovery_slot_decimal"] = float(recovery)
        expected["healthy_control_preserved"] = "1" if kind == "control" else None
        expected["healthy_unnecessary_interventions"] = "0" if kind == "control" else None
        expected["energy_goal_met"] = None
        manifest["expectations"].append(expected)
    write_json(marker, manifest)
    (out / 'README.md').write_text('''# Exact random-order baseline

This is a standalone offline replacement for the unavailable ~/Downloads/position_random_baseline.py.
It enumerates both complete ridge/resample permutations with probability 1/2 each,
without replacement. It never samples a policy RNG, calls a model, or executes a solver.

The observation gate is exactly the deterministic reviewer in position_episode.py:
`nonfinite_solve == 0 and distinct_states > 1 and (applied_update_norm or 0) > 0`.
An initially passing healthy report causes an explicit stop at slot 1. Otherwise,
the next action from the planned order is applied, its archived observation is
reviewed, and the policy terminates immediately when the gate passes. No unused
action is charged. A separate stricter assessment checks all four finite flags.

R9 per seed: resample-first recovers/terminates in slot 1; ridge-first in slot 2.
Thus exact E[first recovery]=E[termination]=3/2, E[ridge]=1/2, E[resample]=1,
and recovery probability=1. Healthy controls: first informative slot=0,
termination slot=1, interventions=0, preservation probability=1.
These are exact expectations conditional on the archived observations, not
empirical estimates of success across random seeds or subsequent training.

The source reviewer's canned linear_solve/fixed label is retained, including on
healthy stop; it is not a diagnosis produced by random search. Predictions and
prediction-verdict correctness are not applicable. Each branch records planned
order, realized actions, public and stricter gates, original input hashes, events,
scores and probability numerator/denominator. manifest.json and
exact_expectations.csv contain exact rational values plus decimal convenience
columns. Enumerated branches are not independent experimental replications.
''')
    with (out / "exact_expectations.csv").open("w", newline="") as handle:
        fields = list(dict.fromkeys(k for row in manifest["expectations"] for k in row))
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(manifest["expectations"])
    return manifest


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.repo, args.out)
    print(f'Enumerated {len(result["episodes"])} policy realizations; exact expectations for {len(result["expectations"])} cases.')
    for row in result["expectations"]:
        print(row["split"], row["case"], row["seed"], "E[slots]=", row["termination_slot"],
              "recovery probability=", row["strict_frozen_update_recovery"])


if __name__ == "__main__":
    main()
