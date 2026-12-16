"""Aggregate post-unblinding study rows. The required fields are documented in README.md."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(rows):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        ident = r["case"], r["seed"], r["method"]
        if ident in seen:
            raise ValueError(f"Duplicate episode {ident}")
        seen.add(ident)
        groups[r["case"], r["method"]].append(r)

    for (case, method), episodes in sorted(groups.items()):
        diagnoses, class_briers, fix_briers, energy_briers, capped_times = [], [], [], [], []
        n_claimed = n_false = n_pass = n_alarms = n_at_risk = n_mech = n_mech_pass = 0
        n_goal_claims = n_false_goals = n_mech_hits = 0
        mech_times = []
        for e in episodes:
            times = sorted(e["audited_candidates"], key=lambda v: v["solver_minutes"])
            budget = e["solver_budget_minutes"]
            if budget <= 0 or any(not 0 <= v["solver_minutes"] <= budget + 1e-8 for v in times):
                raise ValueError("Candidate cost outside budget.")
            hits = [v["solver_minutes"] for v in times if v["energy_goal_met"]]
            n_pass += bool(hits)
            capped_times.append(hits[0] if hits else budget)
            if e["accepted_diagnoses"] and e["diagnostic_policy"]:
                correct = e["original_diagnosis"] in e["accepted_diagnoses"]
                diagnoses.append(correct)
                if e["p_diagnosis"] is not None:
                    class_briers.append(brier(e["p_diagnosis"], correct))
            if e["p_goal"] is not None:
                energy_briers.append(brier(e["p_goal"], e["final_energy_goal_met"]))
            if e["declared_goal"] is True:
                n_goal_claims += 1
                n_false_goals += not e["final_energy_goal_met"]
            if e["mechanism_ok"] is not None:
                mhits = [v["solver_minutes"] for v in times if v.get("mechanism_ok") is True]
                n_mech_hits += bool(mhits)
                mech_times.append(mhits[0] if mhits else budget)
                n_mech += 1
                n_mech_pass += bool(e["mechanism_ok"])
                if e["p_mechanism_ok"] is not None:
                    fix_briers.append(brier(e["p_mechanism_ok"], e["mechanism_ok"]))
                if e["decision"] == "fixed":
                    n_claimed += 1
                    n_false += not e["mechanism_ok"]
            if e["healthy_control"]:
                n_at_risk += 1
                n_alarms += bool(e["repair_attempted"])
        yield dict(case=case, method=method, episodes=len(episodes),
                   diagnoses_correct=sum(diagnoses), diagnoses_scored=len(diagnoses),
                   mechanisms_restored=n_mech_pass, mechanisms_assessed=n_mech,
                   false_fixes=n_false, claimed_fixes=n_claimed, false_alarms=n_alarms, controls=n_at_risk,
                   energy_hits=n_pass, false_energy_claims=n_false_goals, energy_claims=n_goal_claims,
                   mean_budget_capped_energy_minutes=mean(capped_times),
                   mechanism_hits=n_mech_hits, mean_budget_capped_mechanism_minutes=mean(mech_times) if mech_times else None,
                   brier_diagnosis=mean(class_briers) if class_briers else None,
                   brier_mechanism=mean(fix_briers) if fix_briers else None,
                   brier_energy=mean(energy_briers) if energy_briers else None)


def brier(p, event):
    if not 0 <= p <= 1 or not isinstance(event, (bool,int)):
        raise ValueError("Invalid probability or event label.")
    return (p-int(event))**2


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("unblinded_jsonl",type=Path); ap.add_argument("out_csv",type=Path)
    args=ap.parse_args()
    with args.unblinded_jsonl.open() as source:
        results=list(summarize(json.loads(s) for s in source if s.strip()))
    if not results:
        raise SystemExit("Empty study file.")
    with args.out_csv.open("x",newline="") as out:
        writer=csv.DictWriter(out, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
