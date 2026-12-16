"""Paper v3 Figure 1 from phase5b CSVs. Run with system python3 (matplotlib)."""
import csv, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
P5B = HERE.parent / "phase5b"
R = {(r["case"], r["arm"]): r for r in csv.DictReader((P5B / "paired_agent_results.csv").open())}
REF = {r["case"]: r for r in csv.DictReader((P5B / "reference_f2_results.csv").open())}
CASES = ["F2_A_s3047731", "F2_B_s3047731", "F2_A_s1872952", "F2_B_s1872952",
         "F3_A_s3047731", "F3_B_s3047731", "F3_A_s1872952", "F3_B_s1872952"]
LAB = {c: f"{c[:2]}/{c[3]}  S{1 if c.endswith('3047731') else 2}" for c in CASES}
COL = dict(mini="#8a8f98", astra="#1f5fbf", ref="#d9480f")
XMIN, XMAX, NF = 5e-4, 12, 2.2e-4


def num(v):
    try:
        x = float(v); return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def pts(case, col):
    if col == "ref":
        r = REF.get(case)
        return None if r is None else (num(r["pre_verifier_delta"]), num(r["post_verifier_delta"]))
    r = R[(case, col)]
    return num(r["pre_verification_delta"]), num(r["post_verification_delta"])


plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.titlesize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0, "xtick.major.size": 2.5, "xtick.minor.size": 1.5})
fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.55), sharey=True, gridspec_kw=dict(wspace=0.08))
ys = {c: len(CASES) - 1 - i + (0.0 if i < 4 else -0.6) for i, c in enumerate(CASES)}
for ax, (col, title) in zip(axes, [("mini", "gpt-5.4-mini"), ("astra", "gpt-6.2-astra (high)"), ("ref", "F2 reference policy")]):
    ax.set_xscale("log")
    ax.set_xlim(1.25e-4, XMAX)
    ax.axvspan(1.25e-4, 3.6e-4, color="#f1f1f1", lw=0)
    ax.axvspan(3.6e-4, 0.01, color="#2f9e44", alpha=0.07, lw=0)
    ax.axvline(0.01, color="#333", lw=0.7, ls="--", zorder=1)
    ax.axvline(0.001, color="#333", lw=0.7, ls=":", zorder=1)
    for c in CASES:
        y = ys[c]
        ax.axhline(y, color="#eeeeee", lw=0.5, zorder=0)
        p = pts(c, col)
        if p is None:
            ax.text(0.3, y, "not run on F3", color="#aaaaaa", fontsize=6.3, ha="center", va="center",
                    style="italic")
            continue
        a, b = p
        if a is None and b is None:
            ax.plot([NF], [y], marker="x", color="#b3261e", ms=4.5, mew=1.1, zorder=4)
            continue
        if a is not None and b is not None and abs(math.log10(a) - math.log10(b)) > 0.06:
            ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle="-|>", color=COL[col], lw=0.8,
                        shrinkA=2.8, shrinkB=2.8, mutation_scale=6), zorder=2)
        if a is not None:
            ax.plot([a], [y], "o", mfc="none", mec=COL[col], mew=1.0, ms=4.6, zorder=4)
        if b is not None:
            ax.plot([b], [y], "s", color=COL[col], alpha=0.85, ms=3.4, zorder=3)
    ax.set_title(title, color=COL[col], fontweight="bold", pad=3)
    ax.set_xticks([NF, 1e-3, 1e-2, 1e-1, 1])
    ax.set_xticklabels(["n/f", "0.001", "0.01", "0.1", "1"])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].text(0.09, sum(ys[c] for c in CASES[:4]) / 4, "nonfinite at\ndeclaration and\nafter verification", color="#b3261e",
             fontsize=6.4, ha="center", va="center", linespacing=1.1)
axes[0].set_yticks([ys[c] for c in CASES], [LAB[c] for c in CASES])
axes[0].set_ylim(min(ys.values()) - 0.7, max(ys.values()) + 0.6)
fig.supxlabel(r"Exact energy gap per site $\delta$ (J), log scale", fontsize=7.5, y=0.075)
leg = [Line2D([], [], marker="o", ls="", mfc="white", mec="#444", ms=4.4, label="at declaration"),
       Line2D([], [], marker="s", ls="", color="#444", ms=3.6, label="after verification"),
       Line2D([], [], marker="x", ls="", color="#b3261e", ms=4.5, label="nonfinite at both")]
fig.legend(handles=leg, loc="lower center", ncol=3, frameon=False, fontsize=6.8, bbox_to_anchor=(0.55, -0.015),
           handletextpad=0.3, columnspacing=1.4)
fig.subplots_adjust(left=0.105, right=0.99, top=0.91, bottom=0.25)
fig.savefig(HERE / "figures" / "fig1_paired_gaps.pdf")
fig.savefig(HERE / "figures" / "fig1_paired_gaps.png", dpi=220)
print("ok")
