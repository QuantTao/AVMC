"""Paper v2 figures, read only from phase5b CSVs. Run with system python3 (matplotlib)."""
import csv, math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
P5B = HERE.parent / "phase5b"
R = {(r["case"], r["arm"]): r for r in csv.DictReader((P5B / "paired_agent_results.csv").open())}
REF = {r["case"]: r for r in csv.DictReader((P5B / "reference_f2_results.csv").open())}
CASES = ["F2_A_s3047731", "F2_B_s3047731", "F2_A_s1872952", "F2_B_s1872952",
         "F3_A_s3047731", "F3_B_s3047731", "F3_A_s1872952", "F3_B_s1872952"]
LAB = [c.replace("_s3047731", "\nseed 1").replace("_s1872952", "\nseed 2").replace("_A", "/A").replace("_B", "/B") for c in CASES]
ARMS = [("mini", "gpt-5.4-mini", "#9a9a9a"), ("astra", "gpt-6.2-astra (high)", "#2a6fdb")]


def num(v):
    try:
        x = float(v); return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8.5})
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75), sharey=True)
w = 0.38
for ax, key, rkey, title in ((axes[0], "pre_verification_delta", "pre_verifier_delta", "(a) at the agent's declaration"),
                             (axes[1], "post_verification_delta", "post_verifier_delta", "(b) after 40 verifier steps")):
    for i, (arm, label, col) in enumerate(ARMS):
        xs = [j + (i - 0.5) * w for j in range(len(CASES))]
        ys = [num(R[(c, arm)][key]) for c in CASES]
        ax.bar(xs, [y if y is not None else float("nan") for y in ys], w, color=col, label=label)
        for x, y in zip(xs, ys):
            if y is None:
                ax.text(x, 0.30, "nonfinite", rotation=90, ha="center", va="bottom", fontsize=6, color="#555",
                        transform=ax.get_xaxis_transform())
    rx = [j for j, c in enumerate(CASES) if c in REF]
    ax.scatter(rx, [num(REF[CASES[j]][rkey]) for j in rx], marker="_", s=170, color="#d9480f", linewidths=1.8, zorder=5,
               label="F2 reference policy")
    ax.axhline(0.01, color="#333", lw=0.7, ls="--")
    ax.axhline(0.001, color="#333", lw=0.7, ls=":")
    ax.axvline(3.5, color="#ccc", lw=0.6)
    ax.set_yscale("log")
    ax.set_ylim(7e-4, 30)
    ax.set_xticks(range(len(CASES)), LAB, fontsize=6.2)
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(r"exact gap $\delta$ (J/site)")
axes[0].text(7.45, 0.0112, "0.01", fontsize=6, ha="right", va="bottom")
axes[0].text(7.45, 0.00112, "0.001", fontsize=6, ha="right", va="bottom")
axes[0].legend(fontsize=6.3, frameon=False, loc="upper left")
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(HERE / "figures" / "fig1_paired_gaps.pdf")
fig.savefig(HERE / "figures" / "fig1_paired_gaps.png", dpi=200)
print("ok")
