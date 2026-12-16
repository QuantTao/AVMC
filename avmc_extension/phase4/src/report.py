"""Stage 2 tables and figures from checkpoint_results.csv (system python3 with matplotlib; no JAX needed).

    cd ~/Downloads/vmc_replay
    python3 avmc_extension/phase4/src/report.py
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P4 = Path(__file__).resolve().parents[1]
FIG = P4 / "figures"
COL = {"A_runner": "#9467bd", "A_cal": "#1f77b4", "B_native": "#d62728", "B_hu32": "#ff7f0e", "A_matched": "#2ca02c"}
LAB = {"A_runner": "VMC-A, original runner script", "A_cal": "VMC-A, resource-calibrated AVMC", "B_native": "VMC-B, native (threshold 50)",
       "B_hu32": "VMC-B, high-U from U/J = 32", "A_matched": "VMC-A code, B network + hyperparameters"}


def f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def load(groups=("main",)):
    rows = [r for r in csv.DictReader((P4 / "checkpoint_results.csv").open()) if r["group"] in groups]
    return rows


def final(rows):
    """Last checkpoint per run (k = 500, or the terminal state of a failed run)."""
    by = defaultdict(list)
    for r in rows:
        by[r["run_id"]].append(r)
    out = {}
    for rid, rr in by.items():
        rr.sort(key=lambda r: (int(r["k"]), r["terminal"] == "True"))
        out[rid] = rr[-1]
    return out


def fig_convergence(rows):
    Us = sorted({f(r["U"]) for r in rows})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for ax, U in zip(axes.flat, Us):
        for cfg in ("A_runner", "A_cal", "B_native", "B_hu32"):
            for seed, ls in ((11, "-"), (23, "--")):
                rr = sorted([r for r in rows if r["config"] == cfg and f(r["U"]) == U and int(r["seed"]) == seed],
                            key=lambda r: int(r["k"]))
                if not rr:
                    continue
                if cfg == "B_hu32" and all(r["executed_as"] != r["run_id"] for r in rr):
                    continue  # identical to B_native at this U
                k = [max(int(r["k"]), 1) for r in rr]
                d = [max(f(r["delta_per_site"]), 1e-5) for r in rr]
                ax.plot(k, d, ls, color=COL[cfg], marker="o", ms=3, lw=1.3)
                if any(r["terminal"] == "True" for r in rr) or f(rr[-1]["delta_per_site"]) > 30 or not math.isfinite(f(rr[-1]["delta_per_site"])):
                    ax.plot([k[-1]], [min(max(f(rr[-1]["delta_per_site"]), 1e-4), 20) if math.isfinite(f(rr[-1]["delta_per_site"])) else 20],
                            "x", color=COL[cfg], ms=9, mew=2)
        ax.axhline(0.01, color="k", lw=0.8, ls=":")
        ax.axhline(0.001, color="grey", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"U/J = {U:g}")
        ax.set_ylim(1e-4, 30)
    for ax in axes[1]:
        ax.set_xlabel("optimizer step k (k=0 plotted at 1)")
    for ax in axes[:, 0]:
        ax.set_ylabel("(E_var − E_0)/(L J)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=COL[c], marker="o", ms=3, label=LAB[c]) for c in ("A_runner", "A_cal", "B_native", "B_hu32")]
    hs.append(Line2D([], [], color="k", marker="x", ls="", label="run stopped: nonfinite step (or gap > 30, off scale)"))
    fig.legend(handles=hs, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle("L = N = 6, 256 chains, 500 steps. Solid seed 11, dashed seed 23. Dotted lines: 0.01 and 0.001 J/site", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / "stage2_convergence.png", dpi=200)
    plt.close(fig)


def fig_final(fin):
    Us = sorted({f(r["U"]) for r in fin.values()})
    cfgs = ("A_runner", "A_cal", "B_native", "B_hu32")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    w = 0.2
    for i, cfg in enumerate(cfgs):
        for j, U in enumerate(Us):
            vals = [f(r["delta_per_site"]) for r in fin.values() if r["config"] == cfg and f(r["U"]) == U]
            if not vals:
                continue
            x = j + (i - 1.5) * w
            ax[0].scatter([x] * len(vals), [max(v, 1e-5) for v in vals], color=COL[cfg], s=18, label=LAB[cfg] if j == 0 else None)
            fid = [f(r["fidelity"]) for r in fin.values() if r["config"] == cfg and f(r["U"]) == U]
            ax[1].scatter([x] * len(fid), [max(1 - v, 1e-6) for v in fid], color=COL[cfg], s=18)
    for a, yl in ((ax[0], "final (E_var − E_0)/(L J)"), (ax[1], "1 − squared fidelity")):
        a.set_yscale("log"); a.set_xticks(range(len(Us))); a.set_xticklabels([f"{u:g}" for u in Us]); a.set_xlabel("U/J"); a.set_ylabel(yl)
    ax[0].axhline(0.01, color="k", lw=0.8, ls=":"); ax[0].axhline(0.001, color="grey", lw=0.8, ls=":")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "stage2_final_gap_fidelity.png", dpi=200)
    plt.close(fig)


def fig_sampling(rows):
    Us = sorted({f(r["U"]) for r in rows})
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for cfg in ("A_runner", "A_cal", "B_native", "B_hu32"):
        xs, acc, mov, zi, cc = [], [], [], [], []
        for U in Us:
            rr = [r for r in rows if r["config"] == cfg and f(r["U"]) == U and int(r["k"]) > 0 and r["terminal"] != "True"]
            if not rr:
                continue
            xs.append(U)
            acc.append(sum(f(r["train_acc_reported"]) for r in rr) / len(rr))
            mov.append(sum(f(r["train_moved"]) for r in rr) / len(rr))
            zi.append(sum(f(r["zero_info_freq"]) for r in rr) / len(rr))
            cc.append(sum(f(r["train_distinct_mean"]) for r in rr) / len(rr))
        ax[0].plot(xs, acc, "-o", color=COL[cfg], ms=3, label=LAB[cfg] + " reported")
        ax[0].plot(xs, mov, ":s", color=COL[cfg], ms=3, label="actual moves")
        ax[1].plot(xs, cc, "-o", color=COL[cfg], ms=3)
        ax[2].plot(xs, zi, "-o", color=COL[cfg], ms=3)
    ax[0].set_ylabel("per-proposal fraction"); ax[0].set_yscale("log"); ax[0].legend(fontsize=6)
    ax[1].set_ylabel("distinct configurations per 256-chain batch"); ax[1].set_yscale("log")
    ax[2].set_ylabel("zero-information step fraction")
    for a in ax:
        a.set_xlabel("U/J")
    fig.tight_layout()
    fig.savefig(FIG / "stage2_sampling.png", dpi=200)
    plt.close(fig)


def table(fin, rows):
    Us = sorted({f(r["U"]) for r in fin.values()})
    lines = ["| U/J | config | seed 11 gap/site @500 | seed 23 gap/site @500 | fidelity (11, 23) | ≤0.01 | ≤0.001 | failed | retries | zero-info frac | moved / reported acc | max p(config) vs ED |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for U in Us:
        for cfg in ("A_runner", "A_cal", "A_matched", "B_native", "B_hu32"):
            rr = sorted([r for r in fin.values() if r["config"] == cfg and f(r["U"]) == U], key=lambda r: int(r["seed"]))
            if not rr:
                continue
            if cfg == "B_hu32" and all(r["executed_as"] != r["run_id"] for r in rr):
                continue
            d = [f(r["delta_per_site"]) for r in rr]
            fi = [f(r["fidelity"]) for r in rr]
            allk = [r for r in rows if r["run_id"] in {x["run_id"] for x in rr} and int(r["k"]) > 0]
            zi = sum(f(r["zero_info_freq"]) * int(r["steps_in_window"]) for r in allk) / max(1, sum(int(r["steps_in_window"]) for r in allk))
            mv = sum(f(r["train_moved"]) * int(r["steps_in_window"]) for r in allk) / max(1, sum(int(r["steps_in_window"]) for r in allk))
            ac = sum(f(r["train_acc_reported"]) * int(r["steps_in_window"]) for r in allk) / max(1, sum(int(r["steps_in_window"]) for r in allk))
            lines.append(f"| {U:g} | {cfg} | {d[0]:.4f} | {d[1] if len(d) > 1 else float('nan'):.4f} | {fi[0]:.4f}, {fi[-1]:.4f} | "
                         f"{sum(x <= 0.01 for x in d)}/{len(d)} | {sum(x <= 0.001 for x in d)}/{len(d)} | "
                         f"{sum(r['failed_at'] not in ('', 'None') for r in rr)} | {sum(int(r['retries_cum']) for r in rr)} | {zi:.3f} | "
                         f"{mv:.3f} / {ac:.3f} | {f(rr[0]['max_config_prob']):.3f} vs {f(rr[0]['ED_max_config_prob']):.3f} |")
    return "\n".join(lines)


def ablation_table():
    rows = load(("main", "ablation"))
    fin = final(rows)
    by = defaultdict(dict)
    for r in fin.values():
        by[(r["config"], f(r["U"]))][int(r["seed"])] = r
    out = ["| U/J | variant | gap/site s11 | gap/site s23 | zero-info steps (s11, s23) | max p(config) s11 (ED) |", "|---|---|---|---|---|---|"]
    for U in (8.0, 32.0, 64.0):
        for cfg in ("A_runner", "A_cal", "A_matched", "abl_A_matched_corrected_sampler", "B_native", "abl_B_old_sampler", "abl_B_denom_T",
                    "B_hu32", "abl_B_hu_no_mott", "abl_B_hu_no_warmup", "abl_B_hu_no_cap", "abl_B_hu_ridge_native", "abl_B_hu_lr_native",
                    "abl_B_hu_no_retry", "abl_B_hu_old_sampler"):
            v = by.get((cfg, U))
            if not v or 11 not in v:
                continue
            a, b = v[11], v.get(23, v[11])
            fl = lambda r: (" (failed @%s)" % r["failed_at"]) if r["failed_at"] not in ("", "None") else ""
            out.append(f"| {U:g} | {cfg} | {f(a['delta_per_site']):.4f}{fl(a)} | {f(b['delta_per_site']):.4f}{fl(b)} | "
                       f"{a['zero_info_cum']}, {b['zero_info_cum']} | {f(a['max_config_prob']):.3f} ({f(a['ED_max_config_prob']):.3f}) |")
    return "\n".join(out)


def main():
    FIG.mkdir(exist_ok=True)
    (P4 / "results" / "ablation_table.md").write_text(ablation_table() + "\n")
    rows = load()
    fin = final(rows)
    fig_convergence(rows)
    fig_final(fin)
    fig_sampling(rows)
    t = table(fin, rows)
    (P4 / "results" / "stage2_table.md").write_text(t + "\n")
    print(t)


if __name__ == "__main__":
    main()
