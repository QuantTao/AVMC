"""Controlled ridge reviewer. Run from the vmc_replay project directory."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

VERSION = "ridge-review-v2.0"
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("single", "pair", "both"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--seed", type=int)
    source.add_argument("--record", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="Print the inputs without an API call.")
    args = parser.parse_args()
    root = Path.cwd()
    if not (root / "replay/roles.py").is_file():
        parser.error("Run from the vmc_replay project directory.")
    sys.path.insert(0, str(root))
    from replay.roles import CRITIC, CRITIQUE, SELF_REVIEW, api_json

    path = args.record or root / f"verified/position/frozen-batch-{args.seed}.json"
    raw = path.read_bytes()
    record = json.loads(raw)
    seed = record["config"]["seed"]
    if args.seed is not None and args.seed != seed:
        parser.error(f"Requested seed {args.seed}, but the file declares seed {seed}.")
    evidence = build_evidence(record, root)
    modes = ("single", "pair") if args.mode == "both" else (args.mode,)
    model = os.environ.get("VMC_MODEL")
    if not args.dry_run and not (os.environ.get("OPENAI_API_KEY") and model):
        parser.error("Live runs require OPENAI_API_KEY and VMC_MODEL in this terminal.")
    for mode in modes:
        role = SELF_REVIEW if mode == "single" else CRITIC
        instructions = role + " " + STOPPING_RULE
        inputs = dict(prompt_version=VERSION, mode=mode, seed=seed, record=str(path.resolve()),
                      record_sha256=hashlib.sha256(raw).hexdigest(), requested_model=model,
                      instructions=instructions, schema=CRITIQUE, data=evidence)
        if args.dry_run:
            print(json.dumps(inputs, indent=2, allow_nan=False))
            continue
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        logpath = root / "runs" / f"{VERSION}-{seed}-{mode}-{stamp}.jsonl"
        logpath.parent.mkdir(exist_ok=True)
        with logpath.open("x", encoding="utf-8") as log:
            def write(event, fields):
                print(json.dumps({"event": event, **fields}, allow_nan=False), file=log, flush=True)

            print(f"Log: {logpath}", flush=True)
            write("review_input", inputs)
            try:
                review = api_json(instructions, evidence, CRITIQUE, lambda info: write("model_call", info))
            except Exception as exc:
                write("failed", {"error_type": type(exc).__name__, "message": str(exc)})
                raise
            write("review", review)
            print(mode, json.dumps(review, indent=2))


if __name__ == "__main__":
    main()
