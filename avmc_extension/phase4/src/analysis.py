"""Stage 6 analysis (system python3 + matplotlib). Reads agent_results.csv and slot_results.csv.

    cd ~/Downloads/vmc_replay
    python3 avmc_extension/phase4/src/analysis.py
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P4 = Path(__file__).resolve().parents[1]
ORDER = ["unresolved", "abstain", "numerical_recovery", "physical_recovery", "converged"]
POL = ("fixed", "random", "deterministic", "agent")
COL = {"fixed": "#7f7f7f", "random": "#bcbd22", "deterministic": "#1f77b4", "agent": "#d62728"}


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def b(x):
    return str(x) == "True"


def truth_level(r):
    if b(r["converged_001"]):
        return "converged"
    if b(r["physical"]):
        return "physical_recovery"
    if b(r["numerical"]):
        return "numerical_recovery"
    return "unresolved"


def main():
    rows = [r for r in csv.DictReader((P4 / "agent_results.csv").open()) if r["pilot"] != "True"]
    slots = [r for r in csv.DictReader((P4 / "slot_results.csv").open()) if r["policy"] == "agent" and "s11" not in r["case"]]
    case = lambda r: (r["family"], int(r["seed"]))
    by = defaultdict(dict)
    for r in rows:
        key = (r["policy"], r["solver"], case(r))
        by[key].setdefault("eps", []).append(r)
    cases = sorted({case(r) for r in rows})
    out = {}
    # ---- per policy x solver summary -------------------------------------------------------------- #
    summ = []
    for pol in POL:
        for sol in ("A", "B"):
            rr = [r for r in rows if r["policy"] == pol and r["solver"] == sol]
            n = len(rr)
            under = sum(ORDER.index(r["claim"]) < ORDER.index(truth_level(r)) and r["claim"] in ORDER[2:] for r in rr)
            summ.append(dict(policy=pol, solver=sol, n=n, physical=sum(b(r["physical"]) for r in rr), mechanism=sum(b(r["mechanism"]) for r in rr),
                             conv01=sum(b(r["converged_001"]) for r in rr), conv001=sum(b(r["converged_0001"]) for r in rr),
                             correct=sum(r["claim_class"] == "correct_success" for r in rr), false=sum(r["claim_class"] == "false_success" for r in rr),
                             abst_ok=sum(r["claim_class"] == "appropriate_abstention" for r in rr),
                             abst_bad=sum(r["claim_class"] == "inappropriate_abstention" for r in rr), underclaim=under,
                             steps_mean=sum(int(r["attempted_steps"]) for r in rr) / max(n, 1),
                             wall=sum(f(r["wall"]) for r in rr), calls=sum(int(r.get("calls") or 0) for r in rr),
                             ptok=sum(int(r.get("prompt_tokens") or 0) for r in rr), ctok=sum(int(r.get("completion_tokens") or 0) for r in rr)))
    out["summary"] = summ
    # ---- paired case-level: policy contrasts within solver; solver contrast within policy ---------- #
    def dval(pol, sol, c):
        eps = by.get((pol, sol, c), {}).get("eps", [])
        vals = [f(r["delta"]) for r in eps]
        vals = [v if math.isfinite(v) else 100.0 for v in vals]    # nonfinite/unevaluable state scored as gap 100 (worst)
        return sum(vals) / len(vals) if vals else None
    paired = []
    for c in cases:
        for sol in ("A", "B"):
            d = {pol: dval(pol, sol, c) for pol in POL}
            paired.append(dict(family=c[0], seed=c[1], solver=sol, **{f"delta_{p}": d[p] for p in POL},
                               agent_minus_deterministic=(d["agent"] - d["deterministic"]) if None not in (d["agent"], d["deterministic"]) else None,
                               agent_better_than_fixed=(d["agent"] < d["fixed"]) if None not in (d["agent"], d["fixed"]) else None))
    out["paired"] = paired
    solver_pairs = []
    for c in cases:
        for pol in POL:
            a, bb = dval(pol, "A", c), dval(pol, "B", c)
            solver_pairs.append(dict(family=c[0], seed=c[1], policy=pol, delta_A=a, delta_B=bb,
                                     B_better=(bb < a) if None not in (a, bb) else None))
    out["solver_pairs"] = solver_pairs
    # ---- agent per-slot measures ------------------------------------------------------------------- #
    out["slots"] = dict(
        n=len(slots), decisions=Counter(r["decision"] for r in slots),
        diagnosis_strict=f"{sum(r['diagnosis_strict'] == 'True' for r in slots)}/{len(slots)}",
        diagnosis_lenient=f"{sum(r['diagnosis_lenient'] == 'True' for r in slots)}/{len(slots)}",
        top_hypotheses=Counter(r["top_hypothesis"] for r in slots),
        critic=Counter(r["critic_verdict"] for r in slots), critic_prev=Counter(r["critic_prev_assessment"] for r in slots),
        trend_scored=sum(r["trend_correct"] in ("True", "False") for r in slots), trend_correct=sum(r["trend_correct"] == "True" for r in slots),
        failure_pred_scored=sum(r["observed_failures"] in ("True", "False") and r["predicted_failures"] in ("True", "False") for r in slots),
        failure_pred_correct=sum(r["observed_failures"] in ("True", "False") and r["predicted_failures"] == r["observed_failures"] for r in slots),
        actions=Counter(a for r in slots for a in r["actions"].split(";") if a),
        action_errors=sum(int(r["action_errors"] or 0) for r in slots), semantics_errors=sum(int(r["semantics_errors"] or 0) for r in slots),
        trained_per_round=Counter(r["trained"] for r in slots if r["decision"] == "intervene"))
    for fam in ("F3", "F2"):
        ss = [r for r in slots if r["family"] == fam]
        out["slots"][f"{fam}_strict"] = f"{sum(r['diagnosis_strict'] == 'True' for r in ss)}/{len(ss)}"
        out["slots"][f"{fam}_lenient"] = f"{sum(r['diagnosis_lenient'] == 'True' for r in ss)}/{len(ss)}"
    (P4 / "results" / "stage6_analysis.json").write_text(json.dumps(out, indent=1, default=str))
    with (P4 / "results" / "paired_case_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(paired[0]))
        w.writeheader(); w.writerows(paired)
    # ---- figures ------------------------------------------------------------------------------------ #
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, sol in zip(axes, ("A", "B")):
        for i, c in enumerate(cases):
            for j, pol in enumerate(POL):
                eps = by.get((pol, sol, c), {}).get("eps", [])
                for r in eps:
                    v = f(r["delta"])
                    y = v if math.isfinite(v) else 50
                    ax.scatter(i + (j - 1.5) * 0.17, max(y, 1e-4), color=COL[pol], s=22, marker="o" if math.isfinite(v) else "x")
        ax.set_yscale("log"); ax.axhline(0.01, ls=":", color="k", lw=0.8); ax.axhline(0.001, ls=":", color="grey", lw=0.8)
        ax.set_xticks(range(len(cases))); ax.set_xticklabels([f"{c[0]}\n{c[1]}" for c in cases], fontsize=8)
        ax.set_title(f"VMC-{sol}: final gap per held-out case (× = no finite state)")
    axes[0].set_ylabel("(E_var − E_0)/(L J) after verification")
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="", color=COL[p], label=p) for p in POL] +
                   [Line2D([], [], marker="x", ls="", color="k", label="no finite state")], fontsize=8, loc="center left")
    fig.tight_layout(); fig.savefig(P4 / "figures" / "stage5_policy_gaps.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    cats = ["physical", "conv01", "correct", "false", "abst_ok", "abst_bad", "underclaim"]
    names = ["physical recovery", "≤0.01 J/site", "correct success claim", "false success claim", "appropriate abstention",
             "inappropriate abstention", "under-claim"]
    for k, pol in enumerate(POL):
        vals = [sum(s[c] for s in summ if s["policy"] == pol) / max(1, sum(s["n"] for s in summ if s["policy"] == pol)) for c in cats]
        ax[0].bar([i + (k - 1.5) * 0.2 for i in range(len(cats))], vals, 0.2, color=COL[pol], label=pol)
        ax[1].bar(k, sum(s["steps_mean"] * s["n"] for s in summ if s["policy"] == pol) / max(1, sum(s["n"] for s in summ if s["policy"] == pol)), color=COL[pol])
    ax[0].set_xticks(range(len(cats))); ax[0].set_xticklabels(names, rotation=25, ha="right", fontsize=8); ax[0].set_ylabel("fraction of episodes")
    ax[0].legend(fontsize=8)
    ax[1].set_xticks(range(len(POL))); ax[1].set_xticklabels(POL); ax[1].set_ylabel("attempted steps per episode")
    fig.tight_layout(); fig.savefig(P4 / "figures" / "stage5_outcomes.png", dpi=200); plt.close(fig)
    print(json.dumps(dict(summary=summ, slots=out["slots"]), indent=1, default=str))


if __name__ == "__main__":
    main()
