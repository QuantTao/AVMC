"""Phase IV-B tables: run_manifest, checkpoint_results, episode_results, paired_results, aggregate_results (+ progress.json).

    cd ~/Downloads/vmc_replay
    python3 avmc_extension/phase4b/src/collect.py
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

P4B = Path(__file__).resolve().parents[1]
P4 = P4B.parent / "phase4"
OLD = P4 / "runs" / "stage5"
RUNS = P4B / "runs"
CASES = [f"F2_{v}_s{s}" for s in (2311, 2417, 2521) for v in "AB"] + [f"F3_{v}_s{s}" for s in (2203, 2311, 2417, 2521) for v in "AB"]
ARMS = ("A", "B", "C", "D", "S1", "S2")
LABEL = {"A": "historical agent", "B": "persistence only (counterfactual)", "C": "persistence + fresh cosine schedule (counterfactual, external)",
         "D": "historical deterministic reference", "S1": "F3 sensitivity: deterministic regularization",
         "S2": "F3 sensitivity: deterministic full settings"}


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def write(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def parts(case):
    f, v, s = case.split("_")
    return f, v, int(s[1:])


def main():
    prov = {r["case"]: r for r in csv.DictReader(open(P4B / "checkpoint_provenance.csv"))}
    drer = {c: json.loads((RUNS / "D_rerun" / c / "result.json").read_text()) for c in CASES if (RUNS / "D_rerun" / c / "result.json").exists()}
    dpts = {c: jl(RUNS / "D_rerun" / c / "checkpoints.jsonl") for c in CASES}
    episodes, ckrows, manifest = [], [], []
    for c in CASES:
        f, v, s = parts(c)
        p = prov[c]
        H = json.loads((OLD / "agent" / c / "result.json").read_text())
        D = json.loads((OLD / "deterministic" / c / "result.json").read_text())
        R = int(p["remaining_matched_budget"])
        base = dict(case=c, family=f, solver=v, seed=s)
        # ---- A: historical agent
        t = H["truth"]
        episodes.append(dict(base, arm="A", arm_label=LABEL["A"], source="Phase IV record (post-verification) + replay (pre)",
                             attempted_total=H["used"]["attempted"], attempted_cont=0, successful_cont=None, matched_budget=0,
                             terminal_failure_k=None, delta_pre=fnum(p["delta_pre"]), E_pre=fnum(p["E_pre"]), delta_post=fnum(t["delta"]),
                             E_post=fnum(t["E_full"]), fidelity_post=fnum(t["fidelity"]), verdict_highest=H["verdict"]["highest"],
                             numerical=t["numerical_recovery"], mechanism=t["mechanism_recovered"], physical=t["physical_recovery"],
                             converged_001=t["converged"], converged_0001=t["converged_high"], claim=H["claim"],
                             lr_scale=fnum(p["lr_scale"]), initial_effective_lr=fnum(p["next_lr"])))
        # ---- D: historical deterministic
        t = D["truth"]
        dp = [x for x in dpts[c] if x.get("ex_delta") is not None]
        episodes.append(dict(base, arm="D", arm_label=LABEL["D"], source="Phase IV record; rerun reproduces it" if drer.get(c, {}).get("truth_match") else "Phase IV record (rerun mismatch or not run)",
                             attempted_total=D["used"]["attempted"], attempted_cont=None, matched_budget=None,
                             delta_pre=fnum(dp[-1]["ex_delta"]) if dp else None, E_pre=fnum(dp[-1]["ex_E_full"]) if dp else None,
                             delta_post=fnum(t["delta"]), E_post=fnum(t["E_full"]), fidelity_post=fnum(t["fidelity"]),
                             verdict_highest=D["verdict"]["highest"], numerical=t["numerical_recovery"], mechanism=t["mechanism_recovered"],
                             physical=t["physical_recovery"], converged_001=t["converged"], converged_0001=t["converged_high"],
                             claim=D["claim"], reinitializations=D["reinitializations"],
                             rerun_trace_match=drer.get(c, {}).get("trace_match", {}).get("match"), rerun_truth_match=drer.get(c, {}).get("truth_match")))
        for arm in ("B", "C", "S1", "S2"):
            fp = RUNS / arm / c / "result.json"
            if not fp.exists():
                continue
            r = json.loads(fp.read_text())
            t = r["truth"]
            tf = r["terminal_failure"]
            lr = [fnum(x) for x in r["lr_applied"]]
            episodes.append(dict(base, arm=arm, arm_label=LABEL[arm], source="Phase IV-B counterfactual run",
                                 attempted_total=r["attempted_total"], attempted_cont=r["executed"], successful_cont=r["successful"],
                                 matched_budget=r["matched_budget"], budget_unused=r["budget_unused"],
                                 terminal_failure_k=(tf or {}).get("k"), terminal_failure_reason=(tf or {}).get("reason"),
                                 proposals=r["proposals"], retries=r["retries"], nonfinite_steps=r["nonfinite_steps"],
                                 cap_active=r["cap_active"], zero_info_steps=r["zero_info_steps"], sampler_moves=r["sampler_moves"],
                                 wall_s=r["wall"], within_ceiling=r["within_ceiling"],
                                 delta_pre=fnum(r["pre_verification"].get("delta")), E_pre=fnum(r["pre_verification"].get("E_full")),
                                 delta_post=fnum(t.get("delta")), E_post=fnum(t.get("E_full")), fidelity_post=fnum(t.get("fidelity")),
                                 verdict_highest=r["verdict"]["highest"], numerical=t["numerical_recovery"], mechanism=t["mechanism_recovered"],
                                 physical=t["physical_recovery"], converged_001=t["converged"], converged_0001=t["converged_high"],
                                 lr_scale=r["arm_log"]["lr_scale_after"], initial_effective_lr=r["arm_log"]["initial_effective_lr"],
                                 final_effective_lr=next((x for x in reversed(lr) if x is not None), None),
                                 schedule_after=json.dumps(r["arm_log"]["sched_after"]), arm_change=r["arm_log"].get("change", "none")))
            manifest.append(dict(base, arm=arm, folder=str(fp.parent.relative_to(P4B)), matched_budget=r["matched_budget"],
                                 executed=r["executed"], wall_s=round(r["wall"], 1), checkpoint_reload_checks=all(r["checkpoint_checks"].values()),
                                 terminal=bool(tf), model_calls=0))
            dmap = {int(x["attempted_total"]): x for x in dpts[c]}
            for x in jl(fp.parent / "checkpoints.jsonl"):
                at = int(x["attempted_total"])
                near = min(dmap, key=lambda a: abs(a - at)) if dmap else None
                row = dict(base, arm=arm, **{k: x.get(k) for k in x if k not in ("case", "arm")})
                if near is not None:
                    row.update(det_matched_attempted=near, det_matched_delta=dmap[near].get("ex_delta"),
                               det_matched_branch=dmap[near].get("branch"))
                ckrows.append(row)
        for x in dpts[c]:
            ckrows.append(dict(base, arm="D_rerun", k=None, checkpoint=False, **x))
        manifest.append(dict(base, arm="D_rerun", folder=f"runs/D_rerun/{c}", executed=drer.get(c, {}).get("attempted"),
                             wall_s=round(drer.get(c, {}).get("wall", 0), 1), model_calls=0,
                             reproduces_phase4=drer.get(c, {}).get("truth_match")))
    write(P4B / "episode_results.csv", episodes)
    write(P4B / "checkpoint_results.csv", ckrows)
    write(P4B / "run_manifest.csv", manifest)

    # ---- paired
    E = {(e["case"], e["arm"]): e for e in episodes}
    paired = []
    for c in CASES:
        f, v, s = parts(c)
        d = {a: (E.get((c, a)) or {}).get("delta_post") for a in ARMS}
        row = dict(case=c, family=f, solver=v, seed=s, **{f"delta_{a}": d[a] for a in ARMS})
        for x, y in (("B", "A"), ("C", "A"), ("C", "B"), ("B", "D"), ("C", "D"), ("A", "D"), ("S1", "B"), ("S2", "B"), ("S2", "D")):
            row[f"diff_{x}_minus_{y}"] = (d[x] - d[y]) if d[x] is not None and d[y] is not None else None
        for x in ("B", "C"):
            if d["A"] is not None and d["D"] is not None and d[x] is not None and d["A"] > d["D"]:
                row[f"gap_closed_{x}"] = (d["A"] - d[x]) / (d["A"] - d["D"])
            else:
                row[f"gap_closed_{x}"] = None
        row["pre_to_post_verifier_gain_A"] = (E[(c, "A")]["delta_pre"] - d["A"]) if d["A"] is not None and E[(c, "A")]["delta_pre"] is not None else None
        paired.append(row)
    write(P4B / "paired_results.csv", paired)

    # ---- aggregate
    agg = []
    for arm in ARMS:
        for fam in ("F2", "F3", "all"):
            for sol in ("A", "B", "all"):
                rr = [e for e in episodes if e["arm"] == arm and (fam == "all" or e["family"] == fam) and (sol == "all" or e["solver"] == sol)]
                if not rr:
                    continue
                n = len(rr)
                dd = [e["delta_post"] for e in rr if e["delta_post"] is not None]
                dpre = [e["delta_pre"] for e in rr if e["delta_pre"] is not None]
                agg.append(dict(arm=arm, arm_label=LABEL[arm], family=fam, solver=sol, n=n,
                                numerical=f"{sum(bool(e['numerical']) for e in rr)}/{n}", mechanism=f"{sum(bool(e['mechanism']) for e in rr)}/{n}",
                                physical=f"{sum(bool(e['physical']) for e in rr)}/{n}", converged_001=f"{sum(bool(e['converged_001']) for e in rr)}/{n}",
                                converged_0001=f"{sum(bool(e['converged_0001']) for e in rr)}/{n}",
                                pre_verification_le_001=f"{sum(1 for e in rr if e['delta_pre'] is not None and e['delta_pre'] <= 0.01)}/{n}",
                                pre_verification_below_trial=f"{sum(1 for e in rr if e['E_pre'] is not None and e['E_pre'] < 0)}/{n}",
                                finite_delta=f"{len(dd)}/{n}", median_delta_post=float(np.median(dd)) if dd else None,
                                median_delta_pre=float(np.median(dpre)) if dpre else None,
                                mean_attempted_total=float(np.mean([e["attempted_total"] for e in rr if e.get("attempted_total") is not None])),
                                mean_attempted_cont=(float(np.mean([e["attempted_cont"] for e in rr if e.get("attempted_cont") is not None]))
                                                     if any(e.get("attempted_cont") is not None for e in rr) else None)))
    write(P4B / "aggregate_results.csv", agg)
    done = {a: sum((RUNS / a / c / "result.json").exists() for c in CASES) for a in ("B", "C", "S1", "S2", "D_rerun")}
    (P4B / "progress.json").write_text(json.dumps(dict(updated=__import__("time").strftime("%Y-%m-%d %H:%M"), model_calls=0,
                                                         provenance=f"{len(prov)}/14", runs_done=done,
                                                         expected=dict(B=14, C=14, S1=8, S2=8, D_rerun=14)), indent=1) + "\n")
    for a in agg:
        if a["solver"] == "all":
            print({k: a[k] for k in ("arm", "family", "n", "mechanism", "physical", "converged_001", "converged_0001", "pre_verification_le_001", "median_delta_post")})


if __name__ == "__main__":
    main()
