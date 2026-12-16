"""Phase IV-B figures (system python3 + matplotlib). Colors follow Phase IV (agent red, deterministic blue).

    cd ~/Downloads/vmc_replay
    python3 avmc_extension/phase4b/src/figures.py
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P4B = Path(__file__).resolve().parents[1]
P4 = P4B.parent / "phase4"
RUNS = P4B / "runs"
FIG = P4B / "figures"
COL = {"A": "#d62728", "B": "#ff7f0e", "C": "#9467bd", "D": "#1f77b4", "S1": "#2ca02c", "S2": "#8c564b"}
LAB = {"A": "A: agent (historical)", "B": "B: persistence only", "C": "C: persistence + fresh schedule", "D": "D: deterministic (historical)",
       "S1": "S1: det. regularization", "S2": "S2: det. settings"}
CASES = [f"F2_{v}_s{s}" for s in (2311, 2417, 2521) for v in "AB"] + [f"F3_{v}_s{s}" for s in (2203, 2311, 2417, 2521) for v in "AB"]
TOP = 20.0          # plotting ceiling for gaps; nonfinite states are drawn as x at the ceiling
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def jl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def thresholds(ax):
    ax.axhline(0.01, ls=":", color="k", lw=0.8)
    ax.axhline(0.001, ls=":", color="grey", lw=0.8)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def ep():
    return list(csv.DictReader(open(P4B / "episode_results.csv")))


def fig1():
    prov = {r["case"]: r for r in csv.DictReader(open(P4B / "checkpoint_provenance.csv"))}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for i, fam in enumerate(("F3", "F2")):
        for j, sol in enumerate("AB"):
            ax = axes[i, j]
            for c in [c for c in CASES if c.startswith(f"{fam}_{sol}_")]:
                start = int(prov[c]["attempted_total"])
                d = [x for x in jl(RUNS / "D_rerun" / c / "checkpoints.jsonl")]
                xs = [x["attempted_total"] for x in d if fnum(x.get("ex_delta")) is not None]
                ys = [x["ex_delta"] for x in d if fnum(x.get("ex_delta")) is not None]
                if xs:
                    ax.plot(xs, ys, color=COL["D"], lw=1, alpha=0.8)
                bad = [x["attempted_total"] for x in d if fnum(x.get("ex_delta")) is None]
                if bad:
                    ax.plot(bad[:1], [TOP], "x", color=COL["D"], ms=6)
                for arm, ls in (("B", "--"), ("C", "-")):
                    pts = jl(RUNS / arm / c / "checkpoints.jsonl")
                    xs = [x["attempted_total"] for x in pts if fnum(x.get("ex_delta")) is not None]
                    ys = [x["ex_delta"] for x in pts if fnum(x.get("ex_delta")) is not None]
                    if xs:
                        ax.plot(xs, ys, ls, color=COL[arm], lw=1.2)
                    r = RUNS / arm / c / "result.json"
                    if r.exists():
                        rr = json.loads(r.read_text())
                        if rr["terminal_failure"] or not xs:
                            ax.plot([start + (rr["terminal_failure"] or {}).get("k", 0)], [TOP], "x", color=COL[arm], ms=8, mew=2)
                pre = fnum(prov[c]["delta_pre"])
                post = fnum(prov[c]["delta_post"])
                ax.plot([start], [pre if pre is not None else TOP], "o" if pre is not None else "X", color=COL["A"], ms=6, mfc="none" if pre is not None else COL["A"])
                if post is not None:
                    ax.plot([start], [post], "o", color=COL["A"], ms=5)
            thresholds(ax)
            ax.set_yscale("log")
            ax.set_ylim(5e-4, TOP * 1.6)
            ax.set_title(f"{fam} ({'U/J = 8, ridge removed' if fam == 'F3' else 'U/J = 32, lr x10'}), VMC-{sol}")
            ax.set_xlabel("attempted optimizer steps (episode total, verifier excluded)")
            if j == 0:
                ax.set_ylabel("exact energy gap (E - E0)/(L J)")
    hs = [Line2D([], [], color=COL["D"], label=LAB["D"] + " (rerun, identical)"), Line2D([], [], color=COL["B"], ls="--", label=LAB["B"]),
          Line2D([], [], color=COL["C"], label=LAB["C"]),
          Line2D([], [], marker="o", mfc="none", ls="", color=COL["A"], label="agent retained state, before verifier"),
          Line2D([], [], marker="o", ls="", color=COL["A"], label="agent, after Phase IV verifier (+40 steps)"),
          Line2D([], [], marker="x", ls="", color="k", mew=2, label="nonfinite / failed (drawn at top)"),
          Line2D([], [], ls=":", color="k", label="0.01 J/site"), Line2D([], [], ls=":", color="grey", label="0.001 J/site")]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "fig1_gap_trajectories")


def fig2():
    E = ep()
    fams = ("F3", "F2")
    arms = ("A", "B", "C", "D")
    mets = (("physical", "physical recovery"), ("converged_001", "<= 0.01 J/site"), ("converged_0001", "<= 0.001 J/site"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, fam in zip(axes, fams):
        for k, arm in enumerate(arms):
            rr = [e for e in E if e["arm"] == arm and e["family"] == fam]
            n = len(rr) or 1
            vals = [sum(e[m] == "True" for e in rr) / n for m, _ in mets]
            xs = [i + (k - 1.5) * 0.2 for i in range(len(mets))]
            ax.bar(xs, vals, 0.2, color=COL[arm], label=LAB[arm])
            for x, val in zip(xs, vals):
                ax.text(x, val + 0.02, f"{round(val * n)}/{len(rr)}", ha="center", fontsize=6.5)
        ax.set_xticks(range(len(mets)))
        ax.set_xticklabels([m[1] for m in mets])
        ax.set_title(f"{fam} ({len([e for e in E if e['arm'] == 'A' and e['family'] == fam])} episodes)")
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("fraction of episodes (post-verification)")
    axes[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    save(fig, "fig2_convergence_rates")


def fig3():
    E = {(e["case"], e["arm"]): e for e in ep()}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, c in enumerate(CASES):
        ys = []
        for k, arm in enumerate(("A", "B", "C", "D")):
            e = E.get((c, arm))
            if not e:
                continue
            d = fnum(e["delta_post"])
            x = i + (k - 1.5) * 0.17
            ax.scatter(x, d if d is not None else TOP, color=COL[arm], marker="o" if d is not None else "x", s=24 if d is not None else 40)
            ys.append((x, d if d is not None else TOP))
        ax.plot([p[0] for p in ys], [p[1] for p in ys], color="lightgrey", lw=0.6, zorder=0)
    thresholds(ax)
    ax.set_yscale("log")
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([c.replace("_s", "\n") for c in CASES], fontsize=7)
    ax.set_ylabel("final exact gap (J/site), post-verification")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=COL[a], label=LAB[a]) for a in "ABCD"] +
              [Line2D([], [], marker="x", ls="", color="k", label="no finite state")], fontsize=7, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, 1.15), frameon=False)
    save(fig, "fig3_paired_final_gaps")


def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, sol in zip(axes, "AB"):
        for c in [c for c in CASES if c.startswith(f"F3_{sol}_")]:
            for arm, ls in (("B", "--"), ("C", "-")):
                r = RUNS / arm / c / "result.json"
                if r.exists():
                    lr = [fnum(x) for x in json.loads(r.read_text())["lr_applied"]]
                    ax.plot(range(len(lr)), [x if x is not None else float("nan") for x in lr], ls, color=COL[arm], lw=1)
            tr = [x for x in jl(P4 / "runs/stage5/deterministic" / c / "trace.jsonl") if x.get("source") == "policy"]
            ax.plot(range(len(tr)), [fnum(x.get("lr_applied")) or float("nan") for x in tr], color=COL["D"], lw=1, alpha=0.7)
        ax.set_yscale("log")
        ax.set_title(f"F3, VMC-{sol}: applied learning rate")
        ax.set_xlabel("continuation step (B, C) / policy step (D)")
    axes[0].set_ylabel("applied lr (incl. persistent retry shrink)")
    axes[1].legend(handles=[Line2D([], [], color=COL["B"], ls="--", label=LAB["B"]), Line2D([], [], color=COL["C"], label=LAB["C"]),
                            Line2D([], [], color=COL["D"], label=LAB["D"])], fontsize=7)
    fig.tight_layout()
    save(fig, "fig4_effective_lr")


def fig5():
    prov = {r["case"]: r for r in csv.DictReader(open(P4B / "checkpoint_provenance.csv"))}
    E = {(e["case"], e["arm"]): e for e in ep()}
    fig, ax = plt.subplots(figsize=(11, 4))
    w = 0.38
    for i, c in enumerate(CASES):
        p = prov[c]
        h, a = int(p["history_steps_attempted"]), int(p["agent_steps_attempted"])
        aok = int(p["successful_total"])
        bc = E.get((c, "B"), {})
        succ = int(fnum(bc.get("successful_cont")) or 0)
        att = int(fnum(bc.get("attempted_cont")) or 0)
        unused = int(fnum(bc.get("budget_unused")) or 0)
        x = i - w / 2
        bottom = 0
        for val, col, hatch in ((h, "#bbbbbb", ""), (a, COL["A"], ""), (succ, COL["B"], ""), (att - succ, "k", ""), (unused, "white", "//"),
                                (40, "white", "..")):
            ax.bar(x, val, w, bottom=bottom, color=col, edgecolor="grey" if col == "white" else col, hatch=hatch, lw=0.5)
            bottom += val
        d = E[(c, "D")]
        ax.bar(i + w / 2, int(d["attempted_total"]), w, color=COL["D"])
        ax.bar(i + w / 2, 40, w, bottom=int(d["attempted_total"]), color="white", edgecolor="grey", hatch="..", lw=0.5)
        if aok < h + a:
            ax.text(x, h + a + 3, f"{h + a - aok} failed", fontsize=5.5, ha="center", rotation=90)
    ax.set_xticks(range(len(CASES)))
    ax.set_xticklabels([c.replace("_s", "\n") for c in CASES], fontsize=7)
    ax.set_ylabel("attempted optimizer steps")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#bbbbbb", label="fault history"), Patch(color=COL["A"], label="agent training (historical)"),
                       Patch(color=COL["B"], label="arm B continuation, successful"), Patch(color="k", label="continuation step failed"),
                       Patch(facecolor="white", edgecolor="grey", hatch="//", label="matched budget left unused (terminal failure)"),
                       Patch(facecolor="white", edgecolor="grey", hatch="..", label="verifier validation (40, not charged)"),
                       Patch(color=COL["D"], label="deterministic (historical)")], fontsize=7, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, 1.2), frameon=False)
    save(fig, "fig5_step_accounting")


def main():
    FIG.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()
        print("ok", f.__name__)


if __name__ == "__main__":
    main()
