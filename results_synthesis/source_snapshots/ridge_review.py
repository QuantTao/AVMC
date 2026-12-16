"""Run one blinded ridge-only review from the vmc_replay project directory."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow the downloaded script to live outside the project directory.
sys.path.insert(0, str(Path.cwd()))
from replay.roles import ROOT, critique


def ridge_evidence():
    with (ROOT / "verified/position-rule/events.jsonl").open() as events:
        first = json.loads(next(events))
        second = json.loads(next(events))
    proposal = first["message"]
    if (first["event"], proposal["action"], second["event"], second["action"]) != (
        "proposal", "ridge", "measurement", "ridge"
    ):
        raise ValueError("Expected the archived ridge proposal and its measurement.")
    config = json.loads((ROOT / "verified/position/frozen-batch-81.json").read_text())["config"]
    return {
        "task": ("Audit a position-space neural VMC update. Decide whether the linear solve is finite and "
                 "whether the observed configurations provide a nonzero update. The separate energy goal is "
                 "an exact ground-energy gap at most 0.001 J per site. No checkpoint energy is observed here."),
        "system": {k: config[k] for k in ("basis", "sites", "particles", "J", "U", "chains")},
        "action": "ridge",
        "proposal": proposal,
        "prediction": proposal["prediction"],
        "falsifier": proposal["falsifier"],
        "before": first["before"],
        "measurement": second["report"],
        "literature": json.loads((ROOT / "corpus/claims.json").read_text()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("single", "pair"))
    method = parser.parse_args().method
    evidence = ridge_evidence()
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"ridge-review-81-{method}-{timestamp}.jsonl"
    print(f"Log: {path}", flush=True)
    with path.open("x") as stream:
        def log(event, **fields):
            print(json.dumps({"event": event, **fields}, allow_nan=False), file=stream, flush=True)

        log("input", method=method, evidence=evidence)
        result = critique(method, evidence, lambda fields: log("model_call", **fields))
        log("review", message=result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
