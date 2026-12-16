"""Freeze episode cases from qualified runs. Case files are named by an opaque public id.

    .venv/bin/python -m avmc_extension.src.experiments.make_cases
"""
import hashlib
import json
from pathlib import Path

from avmc_extension.src.experiments.common import ROOT
from replay.physics import trial_upper_bound

Q = ROOT / "runs" / "qualification"
OUT = ROOT / "runs" / "cases"
SPEC = {  # family -> (run subfolder, decision rule, public history)
    "R9": ("default", "failure", []),
    "F3": ("fault", "failure", []),
    "F2": ("fault", "failure_or_last", []),
    "F6": ("sd_floor_1", "last", ["An earlier attempt at this calculation stopped with a nonfinite linear solve. The run shown here was "
                                  "restarted from the same initialization with the minSR step divided by max(SD(E_loc), 1). "
                                  "It completed all 60 training steps without nonfinite values."]),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for res in sorted(Q.glob("*_s*/result.json")):
        r = json.loads(res.read_text())
        fam, seed = r["family"], r["seed"]
        if not r["qualified"]:
            index.append(dict(family=fam, seed=seed, case=None, note="not qualified; excluded")); continue
        sub, rule, hist = SPEC[fam]
        folder = res.parent / sub
        info = json.loads((folder / "run.json").read_text())
        rows = (folder / "training.jsonl").read_text().splitlines()
        if rule == "failure" or (rule == "failure_or_last" and info["failure"]):
            step = info["failure"]["step"]
        else:
            step = len(rows) - 1
        ec = json.loads((folder / "ext_config.json").read_text())
        pid = hashlib.sha256(f"avmc-case|{fam}|{seed}|{step}".encode()).hexdigest()[:10]
        lab = ec["lab"]
        case = dict(public_id=pid, ext_config=ec, run_folder=str(folder), decision_step=step, public_history=hist,
                    private=dict(family=fam, seed=seed, split=r["split"], trial=trial_upper_bound(lab["sites"], lab["particles"], lab["J"], lab["U"], None)))
        (OUT / f"{pid}.json").write_text(json.dumps(case, indent=2) + "\n")
        index.append(dict(family=fam, seed=seed, split=r["split"], case=pid, decision_step=step))
    (OUT / "PRIVATE_index.json").write_text(json.dumps(index, indent=2) + "\n")
    for i in index:
        print(i)


if __name__ == "__main__":
    main()
