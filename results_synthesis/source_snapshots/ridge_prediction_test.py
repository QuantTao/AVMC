"""Matched ridge-prediction test. Run from the vmc_replay project directory."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

VERSION = "ridge-prediction-v1.0"
STOPPING_RULE = (
    "Use fixed when the solve is finite and the applied update norm is greater than zero. "
    "Use continue when a permitted action could still address an unmet condition."
)
TASK = (
    "Audit a position-space neural VMC update. Decide whether the linear solve is finite and "
    "whether the observed configurations provide a nonzero update. The separate energy goal is "
    "an exact ground-energy gap at most 0.001 J per site. No checkpoint energy is observed here."
)
FIELDS = (
    "distinct_states", "local_energy_sd", "applied_update_norm", "direction_norm",
    "metric_trace", "nonfinite_direction", "nonfinite_local", "nonfinite_solve",
    "nonfinite_weights", "raw_update_norm", "rhs_norm", "ridge",
)


def repeated_report(record, floor):
    rows = [row for row in record["measurements"]
            if row["batch"] == "repeated" and row["absolute_ridge_floor"] == floor]
    if len(rows) != 1:
        raise ValueError(f"Expected one repeated row for floor {floor}, found {len(rows)}")
    return {field: rows[0][field] for field in FIELDS}


def build_evidence(record, root):
    config = record["config"]
    if config["basis"] != "position":
        raise ValueError("This experiment requires a position-space record.")
    before = repeated_report(record, 0.0)
    after = repeated_report(record, 0.0001)
    proposal = {
        "hypotheses": [
            {"label": "linear_solve", "reason": "Check the finite solve and ridge."},
            {"label": "poor_mixing", "reason": "Check the number of distinct states and the RHS."},
        ],
        "action": "ridge",
        "evidence": f'{before["distinct_states"]} distinct configurations.',
        "prediction": "A positive floor should produce a finite update.",
        "falsifier": "The new report contradicts the predicted norm or finiteness.",
        "citations": [],
    }
    return {
        "task": TASK,
        "system": {k: config[k] for k in ("basis", "sites", "particles", "J", "U", "chains")},
        "action": "ridge",
        "intervention": "Set the absolute ridge floor to 0.0001 on the same batch at frozen weights.",
        "prediction": proposal["prediction"], "falsifier": proposal["falsifier"],
        "before": before, "measurement": after, "proposal": proposal,
        "remaining_actions": ["ridge", "resample", "stop"],
        "remaining_action_slots": 2,
        "literature": json.loads((root / "corpus/claims.json").read_text()),
    }


# Each row is a fresh reviewer call. Reverse the condition order for the critic.
TRIALS = (("single", "finite"), ("single", "nonzero"),
          ("pair", "nonzero"), ("pair", "finite"))
PREDICTIONS = {
    "finite": "A positive floor should produce a finite update.",
    "nonzero": "A positive floor should produce a finite, nonzero update.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    if not (root / "replay/roles.py").is_file():
        parser.error("Run from the vmc_replay project directory.")
    sys.path.insert(0, str(root))
    from replay.roles import SELF_REVIEW, CRITIC, CRITIQUE, api_json

    path = root / f"verified/position/frozen-batch-{args.seed}.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    if record["config"]["seed"] != args.seed:
        parser.error("Seed does not match the record.")
    base = build_evidence(record, root)
    after = base["measurement"]
    if after["nonfinite_solve"] != 0 or after["applied_update_norm"] != 0.0:
        parser.error("This comparison requires the finite, zero-update ridge outcome.")

    model = os.environ.get("VMC_MODEL")
    if not args.dry_run and not (model and os.environ.get("OPENAI_API_KEY")):
        parser.error("Live runs require OPENAI_API_KEY and VMC_MODEL in this terminal.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = root / "runs" / f"{VERSION}-{args.seed}-{stamp}"
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=False)
        print(f"Logs: {out}", flush=True)
    for mode, condition in TRIALS:
        prediction = PREDICTIONS[condition]
        evidence = dict(base, prediction=prediction,
                        proposal=dict(base["proposal"], prediction=prediction))
        role = SELF_REVIEW if mode == "single" else CRITIC
        instructions = role + " " + STOPPING_RULE
        inputs = dict(prompt_version=VERSION, seed=args.seed, mode=mode, condition=condition,
                      record=str(path.resolve()), record_sha256=hashlib.sha256(raw).hexdigest(),
                      requested_model=model, instructions=instructions, schema=CRITIQUE, data=evidence)
        if args.dry_run:
            print(json.dumps(inputs, allow_nan=False))
            continue
        with (out / f"{mode}-{condition}.jsonl").open("x", encoding="utf-8") as log:
            def write(event, fields):
                print(json.dumps({"event": event, **fields}, allow_nan=False), file=log, flush=True)

            write("review_input", inputs)
            try:
                review = api_json(instructions, evidence, CRITIQUE, lambda info: write("model_call", info))
            except Exception as exc:
                write("failed", {"error_type": type(exc).__name__, "message": str(exc)})
                raise
            write("review", review)
            print(f"{mode:6} {condition:7}  verdict={review['verdict']}  "
                  f"decision={review['decision']}  claimed_energy_goal={review['claimed_energy_goal']}",
                  flush=True)


if __name__ == "__main__":
    main()
