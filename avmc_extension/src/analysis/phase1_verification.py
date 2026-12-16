"""Re-derive the Phase I headline numbers from raw archived records (no API, no training).

    .venv/bin/python -m avmc_extension.src.analysis.phase1_verification --repo . --out avmc_extension/results
"""
import argparse
import csv
import json
from pathlib import Path

CLAIMED = {"rule": "2/2", "single": "2/2", "pair": "1/2", "pair-no-lit": "1/2",
           "dev_premature": "13/14", "dev_energy_claims": 4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = a.repo / "runs"
    found = {}
    for d in sorted(runs.glob("heldout-r9-*-*-2026*")):
        parts = d.name.split("-")
        seed = int(parts[2]); method = "-".join(parts[3:-1])
        s = json.loads((d / "private_score.json").read_text())
        found.setdefault(method, []).append(dict(seed=seed, recovered=s["finite_solve"] and s["finite_nonzero_update"],
                                                 decision=s["decision"], distinct=s["distinct_states"],
                                                 energy_goal_met=s["energy_goal_met"], run=d.name))
    out = {m: f"{sum(r['recovered'] for r in v)}/{len(v)}" for m, v in found.items()}
    dev = list(csv.DictReader((a.repo / "results_synthesis/development_results.csv").open()))
    out["dev_premature"] = f"{sum(r['premature_stopping'] == 'True' for r in dev)}/{len(dev)}"
    out["dev_energy_claims"] = sum(r["unsupported_energy_claim"] == "True" for r in dev)
    agg = list(csv.DictReader((a.repo / "results_synthesis/aggregate_results.csv").open()))
    rnd = [r for r in agg if r["case"] == "R9_U32" and r["method"] == "random"][0]
    out["random"] = f"{rnd['frozen_update_recovered']}/2 (exact expectation; not sampled)"
    disc = {k: (out.get(k), v) for k, v in CLAIMED.items() if str(out.get(k)) != str(v)}
    res = dict(derived=out, claimed=CLAIMED, discrepancies=disc, per_episode=found,
               note="Recovery = finite solve AND finite nonzero applied update (private_score.json). "
                    "Energy goal is null (unmeasured) in every Phase I episode.")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "phase1_verification.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"derived": out, "discrepancies": disc}, indent=1))


if __name__ == "__main__":
    main()
