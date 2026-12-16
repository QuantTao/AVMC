"""Reproducible figures (PDF with embedded TrueType fonts + 300 dpi PNG). Pure numpy/matplotlib; no JAX.

    python3 avmc_extension/src/analysis/figures.py          (system python with matplotlib 3.9.3)

Small samples: raw observations are plotted; no error bars are inferred from 2-3 seeds.
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES, FIG, RUNS = ROOT / "results", ROOT / "results" / "figures", ROOT / "runs"
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = {"blue": "#2b6cb0", "orange": "#dd6b20", "green": "#2f855a", "red": "#c53030", "gray": "#718096", "purple": "#6b46c1", "teal": "#2c7a7b"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf"); fig.savefig(FIG / f"{name}.png", dpi=300); plt.close(fig)
    print("wrote", name)


def rows_of(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def fnum(v):
    try:
        x = float(v); return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def fig1_incidence():
    inv = list(csv.DictReader((RES / "sweep_inventory.csv").open()))
    Us = [1, 3.3, 8, 12, 16, 20, 24, 32]; Ls = [4, 6, 8]
    M = np.zeros((3, 8)); Nn = np.zeros((3, 8))
    for r in inv:
        if not r["run"].startswith("ctl_"):
            continue
        i, j = Ls.index(int(r["L"])), Us.index(float(r["U_over_J"]) if float(r["U_over_J"]) != 3.3 else 3.3)
        Nn[i, j] += 1; M[i, j] += r["final_status"] == "nonfinite_stop"
    fig, ax = plt.subplots(figsize=(5.2, 2.0))
    ax.imshow(M / np.maximum(Nn, 1), cmap="Reds", vmin=0, vmax=1, aspect="auto")
    for i in range(3):
        for j in range(8):
            ax.text(j, i, f"{int(M[i,j])}/{int(Nn[i,j])}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(8), [f"{u:g}" for u in Us]); ax.set_yticks(range(3), [f"L=N={l}" for l in Ls])
    ax.set_xlabel("U/J"); ax.set_title("Nonfinite stops at historical defaults (60 steps, 32 chains); counts are runs, not rates")
    save(fig, "fig1_failure_incidence")


def fig2_f1_vs_f3():
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for seed in (81, 91, 101, 613, 727):
        r9 = rows_of(RUNS / f"qualification/R9_s{seed}/default/training.jsonl")
        f3 = rows_of(RUNS / f"qualification/F3_s{seed}/fault/training.jsonl")
        axs[0].plot([r["pre_update_index"] for r in r9], [r["distinct_states"] for r in r9], color=C["blue"], lw=1, alpha=.8)
        axs[0].scatter([f3[-1]["pre_update_index"]], [f3[-1]["distinct_states"]], color=C["red"], marker="x", zorder=3)
        tr = lambda rr: fnum(rr.get("T64_trace")) if fnum(rr.get("T64_trace")) is not None else fnum(rr.get("metric_trace"))
        axs[1].scatter([r9[-1]["distinct_states"]], [max(tr(r9[-1]) or 0, 1e-12)], color=C["blue"], label="R9/F1 at failure" if seed == 81 else None)
        axs[1].scatter([f3[-1]["distinct_states"]], [tr(f3[-1])], color=C["red"], marker="x", label="F3 at failure" if seed == 81 else None)
    axs[0].set_xlabel("training step"); axs[0].set_ylabel("distinct configurations in batch")
    axs[0].set_title("R9: batches collapse; F3 (x): fails at step 0-1", fontsize=8)
    axs[1].set_yscale("log"); axs[1].set_xlabel("distinct configurations at failing step"); axs[1].set_ylabel("metric trace (0 drawn at 1e-12)")
    axs[1].legend(frameon=False, loc="center"); axs[1].set_title("Same NaN, opposite diversity evidence", fontsize=8)
    save(fig, "fig2_F1_vs_F3")


def fig3_f2():
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for seed in (81, 91, 101, 613, 727):
        f = rows_of(RUNS / f"qualification/F2_s{seed}/fault/training.jsonl")
        c = rows_of(RUNS / f"qualification/F2_s{seed}/control/training.jsonl")
        for rows, col, lab in ((f, C["red"], "lr=0.1"), (c, C["blue"], "lr=0.01")):
            x = [r["pre_update_index"] for r in rows]
            axs[0].plot(x, [fnum(r["param_norm"]) for r in rows], color=col, lw=1, label=lab if seed == 81 else None)
            axs[1].plot(x, [fnum(r["raw_update_norm"]) for r in rows], color=col, lw=1, label=lab if seed == 81 else None)
    for a, t in zip(axs, ("parameter norm", "raw update norm lr·|d|")):
        a.set_yscale("log"); a.set_xlabel("training step"); a.set_ylabel(t); a.legend(frameon=False)
    axs[0].set_title("F2 at U/J=32: 5 seeds")
    save(fig, "fig3_F2_norms")


def fig4_estimator():
    inv = list(csv.DictReader((RES / "sweep_inventory.csv").open()))
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    cols = {"F2": C["red"], "F5": C["orange"], "F4": C["purple"], "F6": C["teal"], "none_detected": C["gray"], "F1": C["blue"]}
    for r in inv:
        e, f, se = fnum(r["E_mc"]), fnum(r["E_full"]), fnum(r["se"])
        if e is None or f is None:
            continue
        m = r["candidate_mechanism"]
        ax.scatter(f, e, s=8, color=cols.get(m, C["green"]), alpha=.7, marker="o" if se else "^")
    ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1)
    lim = [-20, 400]; ax.plot(lim, lim, color="k", lw=.5)
    ax.set_xlabel("exact energy of checkpoint E_full (J)"); ax.set_ylabel("fresh-chain E_mc (J)")
    ax.set_title("Sweep audits (triangles: SE undefined)")
    for m, c in cols.items():
        ax.scatter([], [], color=c, label=m, s=8)
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig4_sampling_estimator")


def fig5_architecture():
    p = RES / "architecture_results.csv"
    if not p.exists():
        return
    rows = list(csv.DictReader(p.open()))
    arms = ["historical", "small_attention", "mlp_no_attention", "jastrow_reference", "continuous_embedding", "out_init_1e-3"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for k, U in enumerate(("1.0", "8.0", "32.0")):
        ax = axs[k]
        for i, a in enumerate(arms):
            for r in rows:
                if r["arm"] == a and r["U"] == U:
                    d = fnum(r["delta"]); fs = r["mode"] == "fullsum"
                    if d is None:
                        continue
                    ax.scatter(i + (0.2 if fs else 0), max(d, 1e-5), color=C["orange"] if fs else (C["red"] if r["failure_step"] not in ("", "None") else C["blue"]),
                               marker="s" if fs else "o", s=14)
        ax.axhline(1e-3, color="k", lw=.5, ls="--"); ax.set_yscale("log"); ax.set_title(f"U/J={float(U):g}")
        ax.set_xticks(range(len(arms)), ["hist", "small", "MLP", "Jastrow", "cont.emb", "init1e-3"], rotation=60, fontsize=7)
    axs[0].set_ylabel("delta = (E_full-E0)/L")
    axs[2].scatter([], [], color=C["blue"], label="sampled, finished"); axs[2].scatter([], [], color=C["red"], label="sampled, NaN stop")
    axs[2].scatter([], [], color=C["orange"], marker="s", label="full-sum"); axs[2].legend(frameon=False, fontsize=6)
    save(fig, "fig5_architecture")


def fig9_live():
    sel = [("F3_s81_T60", ["unmodified", "restore_trace_ridge", "abs_floor_1e-4", "pinv", "rediversify_only"], "F3 s81, from step 1", (-3, 20)),
           ("R9_s81_T60", ["abs_floor_1e-4", "pinv", "rediversify", "rediversify+floor"], "R9 s81, from collapse (step 16)", (-1.6, 1.3)),
           ("F2_s91_T60", ["unmodified", "reduce_lr_0.01", "trust_region", "norm_cap_0.01"], "F2 s91, from pre-jump ckpt", (-2, 340))]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
    cyc = [C["gray"], C["blue"], C["green"], C["orange"], C["red"]]
    for ax, (case, arms, title, ylim) in zip(axs, sel):
        for col, a in zip(cyc, arms):
            f = RUNS / "live_training" / case / a / "run" / "training.jsonl"
            if not f.exists():
                continue
            rr = rows_of(f)
            ax.plot([r["pre_update_index"] for r in rr], [fnum(r["energy"]) for r in rr], color=col, lw=1, label=a)
            res = json.loads((RUNS / "live_training" / case / a / "result.json").read_text())
            if res.get("E_full") is not None:
                ax.scatter([60], [res["E_full"]], color=col, marker="D", s=12)
            e0 = res.get("E0")
        ax.axhline(e0, color="k", lw=.5, ls="--"); ax.axhline(0, color=C["gray"], lw=.5, ls=":")
        ax.set_ylim(*ylim); ax.set_title(title, fontsize=8); ax.set_xlabel("step"); ax.legend(frameon=False, fontsize=6)
    axs[0].set_ylabel("batch energy (J)\n(diamond: exact E_full; dashed: E0)")
    save(fig, "fig9_live_repair_trajectories")


def agent_figs():
    p = RES / "episode_results.csv"
    if not p.exists():
        return
    rows = [r for r in csv.DictReader(p.open()) if r.get("split") == "heldout" and r.get("status") == "complete"]
    methods = ["rule", "random", "single", "pair", "pair-no-lit", "pair-lit-v2", "pair-gate", "pair-lit-v2-gate"]
    methods = [m for m in methods if any(r["method"] == m for r in rows)]
    fams = ["R9", "F3", "F6", "F2"]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for k, (key, title) in enumerate((("mechanism_level_b_final", "mechanism recovered (private)"), ("scientific_ok_private", "scientific outcome OK (private)"))):
        ax = axs[k]
        for i, m in enumerate(methods):
            for j, f in enumerate(fams):
                sub = [r for r in rows if r["method"] == m and r["family"] == f]
                if sub:
                    n = len(sub); s = sum(r[key] == "True" for r in sub)
                    xx = j + 0.1 * i - 0.35
                    ax.bar(xx, s / n, 0.09, color=plt.cm.tab10(i), label=m if j == 0 else None)
                    ax.text(xx, s / n + 0.03, f"{s}/{n}", fontsize=4.5, ha="center", rotation=90)
        ax.set_xticks(range(4), fams); ax.set_ylim(0, 1.25); ax.set_title(title + " - held-out", fontsize=8); ax.set_ylabel("fraction (label: count/n)")
    axs[1].legend(frameon=False, fontsize=5, ncol=2, loc="upper right")
    save(fig, "fig6_agent_recovery_stopping")
    # cost vs verified success
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        calls = np.mean([float(r.get("model_calls") or 0) for r in sub]); succ = sum(r["scientific_ok_private"] == "True" and r["accepted_success"] == "True" for r in sub)
        ax.scatter(calls, succ / len(sub), label=f"{m} (n={len(sub)})")
    ax.set_xlabel("mean model calls per episode"); ax.set_ylabel("verified scientific success fraction"); ax.legend(frameon=False, fontsize=6)
    save(fig, "fig10_cost_vs_success")
    # fig7: verification, observed gated pilot + counterfactual gate on ungated rule successes
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    labels, a, b = [], [], []
    for m in methods:
        sub = [r for r in rows if r["method"] == m]
        labels.append(f"{m}\n(n={len(sub)})")
        a.append(sum(r["false_success_accepted"] == "True" for r in sub))
        b.append(sum(r["false_success_accepted"] == "True" and not r.get("gate_counterfactual", "").startswith("would reject") for r in sub))
    x = np.arange(len(methods))
    ax.bar(x - 0.18, a, 0.36, color=C["red"], label="false successes as run")
    ax.bar(x + 0.18, b, 0.36, color=C["blue"], label="if the public gate were applied")
    ax.set_xticks(x, labels, fontsize=6); ax.set_ylabel("episodes (count)"); ax.legend(frameon=False, fontsize=6)
    ax.set_title("Accepted unverified successes (held-out, seeds 613/727)", fontsize=8)
    save(fig, "fig7_verification_effect")
    # fig8: literature ablation (pair architecture, no gate)
    lit = [("pair-no-lit", "none"), ("pair", "v1 (5 cards)"), ("pair-lit-v2", "v2 (36 cards)")]
    keys = [("mechanism_level_b_final", "mechanism recovered"), ("scientific_ok_private", "stable & below trial bound"),
            ("diagnosis_correct_strict", "strict diagnosis"), ("incorrect_abandonment", "incorrect abandonment")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[3, 1]))
    w = 0.25
    for i, (m, lab) in enumerate(lit):
        sub = [r for r in rows if r["method"] == m]
        vals = [sum(r[k] == "True" for r in sub) for k, _ in keys]
        axs[0].bar(np.arange(len(keys)) + (i - 1) * w, vals, w, label=f"{lab}, n={len(sub)}")
        axs[1].bar(i, sum(float(r["prompt_tokens"] or 0) for r in sub) / 1e3)
    axs[0].set_xticks(range(len(keys)), [k[1] for k in keys], fontsize=7); axs[0].set_ylabel("episodes (count, of 8)")
    axs[0].legend(frameon=False, fontsize=6); axs[0].set_title("Literature ablation, paired agents, no gate", fontsize=8)
    axs[1].set_xticks(range(3), [l for _, l in lit], fontsize=6, rotation=30); axs[1].set_ylabel("prompt tokens (thousands)")
    save(fig, "fig8_literature_ablation")


if __name__ == "__main__":
    fig1_incidence(); fig2_f1_vs_f3(); fig3_f2(); fig4_estimator(); fig5_architecture(); fig9_live(); agent_figs()
