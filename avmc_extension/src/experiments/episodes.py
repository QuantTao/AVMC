"""Batch episode driver (serial, resumable, budgeted).

Offline baselines on development cases (no model calls):
    .venv/bin/python -m avmc_extension.src.experiments.episodes --split development --methods rule random --policy-seeds 0 1 2 3

Live pilot (<=24 model calls total, including retries and reviewers):
    .venv/bin/python -m avmc_extension.src.experiments.episodes --split development --seeds 81 \
        --methods pair-lit-v2-gate --budget-calls 24 --slots 4

Each episode goes to runs/<split>/<case>_<method>_p<policy>_t<trial>/. Existing episodes are skipped.
"""
import argparse
import json
from pathlib import Path

from avmc_extension.src.agents import roles_v2 as R
from avmc_extension.src.agents.run_episode import run

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "runs" / "cases"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["development", "reserved"], required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--families", nargs="*", default=["R9", "F3", "F6", "F2"])
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--policy-seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--budget-calls", type=int, default=0)
    ap.add_argument("--slots", type=int, default=4)
    a = ap.parse_args()
    index = json.loads((CASES / "PRIVATE_index.json").read_text())
    outdir = ROOT / "runs" / ("development" if a.split == "development" else "heldout")
    todo = [i for i in index if i["case"] and i["split"] == a.split and i["family"] in a.families and (not a.seeds or i["seed"] in a.seeds)]
    for i in todo:
        for m in a.methods:
            for ps in (a.policy_seeds if m == "random" else [0]):
                for t in range(a.trials if m not in {"rule", "random"} else 1):
                    out = outdir / f"{i['case']}_{m}_p{ps}_t{t}"
                    if (out / "private_score.json").exists():
                        continue
                    if out.exists():
                        print("incomplete episode folder kept for audit, skipping:", out.name); continue
                    if m not in {"rule", "random"} and R.calls_used() >= a.budget_calls:
                        print("call budget reached:", R.calls_used(), ">=", a.budget_calls); return
                    s = run(CASES / f"{i['case']}.json", m, out, a.budget_calls, a.slots, ps, t)
                    print(i["family"], i["seed"], m, ps, t, s["outcome"], "actions", s["actions"], "rejected", s["success_declarations_rejected"],
                          "sci_ok", s["scientific_ok_private"], "calls_used", R.calls_used(), flush=True)


if __name__ == "__main__":
    main()
