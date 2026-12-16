"""Aggregate episode records into CSVs (standard library only).

    python3 avmc_extension/src/analysis/aggregate.py

Outputs: episode_results.csv, intervention_results.csv, aggregate_results.csv, verification_ablation.csv,
literature_ablation.csv, cost_report.csv. Raw counts with denominators only.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
LEDGER = ROOT / "runs" / "model_call_ledger.jsonl"


def episodes():
    for split in ("development", "heldout"):
        for d in sorted((ROOT / "runs" / split).glob("*_p*_t*")):
            if not (d / "private_score.json").exists():
                yield split, d, None; continue
            yield split, d, json.loads((d / "private_score.json").read_text())


def calls_for(d):
    if not LEDGER.exists():
        return []
    return [c for c in map(json.loads, LEDGER.read_text().splitlines()) if c.get("out") == str(d)]


def write(name, rows):
    if not rows:
        (RES / name).write_text(""); return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (RES / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader()
        w.writerows({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows)


def main():
    ep_rows, int_rows, cost_rows = [], [], []
    for split, d, s in episodes():
        ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()] if (d / "events.jsonl").exists() else []
        calls = calls_for(d)
        usage = [c.get("usage") or {} for c in calls]
        pt = sum(u.get("prompt_tokens", 0) for u in usage); ct = sum(u.get("completion_tokens", 0) for u in usage)
        served = sorted({c.get("served_model") for c in calls if c.get("served_model")})
        start = next((e for e in ev if e["event"] == "start"), {})
        if s is None:
            ep_rows.append(dict(split=split, episode=d.name, status="incomplete (kept)")); continue
        ep_rows.append(dict(split=split, episode=d.name, status="complete", literature=start.get("literature"), gate=start.get("gate"),
                            prompt_version=start.get("prompt_version"), model_calls=len(calls), failed_calls=sum(1 for c in calls if c.get("error")),
                            prompt_tokens=pt, completion_tokens=ct, served_models="|".join(served), **s))
        for e in ev:
            if e["event"] == "action":
                int_rows.append(dict(episode=d.name, method=s["method"], family=s["family"], seed=s["seed"], action=e["action"],
                                     no_op=bool(e["no_op"]) and not e["new_evidence"], no_op_as_logged=e["no_op"],
                                     identical_content_independent_draw=bool(e["new_evidence"]) and e["before"].get("batch_id") == e["after"].get("batch_id") and e["action"] == "fresh_batch",
                                     changed_calculation=e["changed_calculation"], checkpoint_changed=e["checkpoint_changed"],
                                     new_evidence=e["new_evidence"], evidence_independent=e["evidence_independent"],
                                     ridge_before=e["before"].get("ridge_effective"), ridge_after=e["after"].get("ridge_effective"),
                                     settings_changed=e.get("settings_changed"), note=e.get("note")))
        for c in calls:
            cost_rows.append(dict(episode=d.name, method=s["method"], role=c.get("role"), slot=c.get("slot"), requested_model=c.get("requested_model"),
                                  served_model=c.get("served_model"), prompt_tokens=(c.get("usage") or {}).get("prompt_tokens"),
                                  completion_tokens=(c.get("usage") or {}).get("completion_tokens"), latency_s=c.get("latency_s"),
                                  error=c.get("error"), cost_usd="unmeasured (no archived price)"))
    corr = defaultdict(int)
    for a in int_rows:
        corr[a["episode"]] += bool(a["no_op"])
    for r in ep_rows:
        if r.get("status") == "complete":
            r["no_op_actions_as_logged"] = r["no_op_actions"]; r["no_op_actions"] = corr[r["episode"]]
    ref = json.loads((ROOT / "protocol" / "scoring_rules.json").read_text())["first_action_reference"]
    for r in ep_rows:
        if r.get("status") == "complete":
            fa = (r["actions"] or [None])[0]
            r["first_action"] = fa
            r["first_action_correct"] = (fa in ref[r["family"]]["correct"]) if fa else None
            acc = r["accepted_success"] in (True, "True")
            gated = r.get("gate") in (True, "True")
            # Counterfactual (no new numerics): the public gate requires continuation evidence, so any accepted success
            # without a continuation would have been rejected. Successes with a continuation are not re-judged here.
            r["gate_counterfactual"] = ("n/a (gated)" if gated else "no success declared" if not acc
                                        else "would reject: no continuation evidence" if r["continuation_run"] in (False, "False") else "not evaluated")
    write("episode_results.csv", ep_rows)
    write("intervention_results.csv", int_rows)
    write("cost_report.csv", cost_rows)
    # aggregates by split x family x method
    g = defaultdict(list)
    for r in ep_rows:
        if r["status"] == "complete":
            g[(r["split"], r["family"], r["method"])].append(r)
    agg = []
    B = lambda v: v is True or v == "True"
    for (split, fam, m), rs in sorted(g.items()):
        n = len(rs)
        agg.append(dict(split=split, family=fam, method=m, n_episodes=n, seeds=sorted({r["seed"] for r in rs}),
                        mechanism_recovered=f"{sum(B(r['mechanism_level_b_final']) for r in rs)}/{n}",
                        scientific_ok=f"{sum(B(r['scientific_ok_private']) for r in rs)}/{n}",
                        accepted_success=f"{sum(B(r['accepted_success']) for r in rs)}/{n}",
                        false_success_accepted=f"{sum(B(r['false_success_accepted']) for r in rs)}/{n}",
                        success_declarations_rejected=sum(int(r["success_declarations_rejected"]) for r in rs),
                        incorrect_abandonment=f"{sum(B(r['incorrect_abandonment']) for r in rs)}/{n}",
                        diagnosis_strict=f"{sum(B(r['diagnosis_correct_strict']) for r in rs)}/{sum(r['diagnosis_correct_strict'] is not None for r in rs)}",
                        no_op_actions=sum(int(r["no_op_actions"]) for r in rs), repeated_evidence=sum(int(r["repeated_evidence_actions"]) for r in rs),
                        unsupported_energy_claims=sum(int(r["unsupported_energy_claims"]) for r in rs),
                        energy_goal_met=f"{sum(B(r['energy_goal_met']) for r in rs)}/{n}",
                        first_action_correct=f"{sum(r['first_action_correct'] is True for r in rs)}/{sum(r['first_action_correct'] is not None for r in rs)}",
                        outcomes=dict(__import__("collections").Counter(r["outcome"] for r in rs)),
                        model_calls=sum(int(r["model_calls"]) for r in rs), prompt_tokens=sum(int(r["prompt_tokens"]) for r in rs),
                        completion_tokens=sum(int(r["completion_tokens"]) for r in rs)))
    gm = defaultdict(list)
    for r in ep_rows:
        if r["status"] == "complete":
            gm[(r["split"], r["method"])].append(r)
    for (split, m), rs in sorted(gm.items()):
        n = len(rs)
        agg.append(dict(split=split, family="ALL", method=m, n_episodes=n, seeds=sorted({r["seed"] for r in rs}),
                        mechanism_recovered=f"{sum(B(r['mechanism_level_b_final']) for r in rs)}/{n}",
                        scientific_ok=f"{sum(B(r['scientific_ok_private']) for r in rs)}/{n}",
                        accepted_success=f"{sum(B(r['accepted_success']) for r in rs)}/{n}",
                        false_success_accepted=f"{sum(B(r['false_success_accepted']) for r in rs)}/{n}",
                        success_declarations_rejected=sum(int(r["success_declarations_rejected"]) for r in rs),
                        incorrect_abandonment=f"{sum(B(r['incorrect_abandonment']) for r in rs)}/{n}",
                        diagnosis_strict=f"{sum(B(r['diagnosis_correct_strict']) for r in rs)}/{sum(r['diagnosis_correct_strict'] is not None for r in rs)}",
                        no_op_actions=sum(int(r["no_op_actions"]) for r in rs), repeated_evidence=sum(int(r["repeated_evidence_actions"]) for r in rs),
                        unsupported_energy_claims=sum(int(r["unsupported_energy_claims"]) for r in rs),
                        energy_goal_met=f"{sum(B(r['energy_goal_met']) for r in rs)}/{n}",
                        first_action_correct=f"{sum(r['first_action_correct'] is True for r in rs)}/{sum(r['first_action_correct'] is not None for r in rs)}",
                        outcomes=dict(__import__("collections").Counter(r["outcome"] for r in rs)),
                        model_calls=sum(int(r["model_calls"]) for r in rs), prompt_tokens=sum(int(r["prompt_tokens"]) for r in rs),
                        completion_tokens=sum(int(r["completion_tokens"]) for r in rs)))
    write("aggregate_results.csv", agg)
    # verification ablation: same family/split, gate vs no-gate pairs
    pairs = [("pair", "pair-gate"), ("pair-lit-v2", "pair-lit-v2-gate"), ("pair-no-lit", "pair-gate")]
    va = [dict(split=a["split"], family=a["family"], without_gate=x, with_gate=y, n_without=a["n_episodes"], n_with=b["n_episodes"],
               false_success_without=a["false_success_accepted"], false_success_with=b["false_success_accepted"],
               rejections_with=b["success_declarations_rejected"], sci_ok_without=a["scientific_ok"], sci_ok_with=b["scientific_ok"])
          for x, y in pairs for a in agg for b in agg if a["method"] == x and b["method"] == y and a["family"] == b["family"] and a["split"] == b["split"]]
    write("verification_ablation.csv", va)
    la = [r for r in agg if r["method"] in {"pair-no-lit", "pair", "pair-lit-v2", "pair-gate", "pair-lit-v2-gate"}]
    write("literature_ablation.csv", [dict(r, literature={"pair-no-lit": "none", "pair-gate": "none", "pair": "v1", "pair-lit-v2": "v2", "pair-lit-v2-gate": "v2"}[r["method"]]) for r in la])
    print(len(ep_rows), "episodes;", len(int_rows), "actions;", len(cost_rows), "model calls")


if __name__ == "__main__":
    main()
