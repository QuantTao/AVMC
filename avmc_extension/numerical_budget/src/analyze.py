"""Phase III tables, figures and progress files (reads runs/, writes results/, figures/, *.csv).

    cd ~/Downloads/vmc_replay
    python3 -m avmc_extension.numerical_budget.src.analyze

Uses only numpy / matplotlib / csv (system python3). Never touches Phase II files.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

NB = Path(__file__).resolve().parents[1]
RUNS = NB / "runs"
FIG = NB / "figures"
CK = (0, 20, 60, 120, 250, 500)
COL = {"untreated": "#7a7974", "agent": "#2a78d6", "reference": "#eb6834", "rollback": "#1baf7a",
       "reinit": "#eda100", "reinit_untreated": "#e87ba4"}
SCORES = ["numerical_valid", "mechanism_recovered", "physical_recovered", "converged",
          "mechanism_stationary", "physical_all_steps", "converged_loose", "fidelity_099"]


def fnum(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def load():
    arms = list(csv.DictReader((NB / "run_manifest.csv").open()))
    labels = defaultdict(list)
    for a in arms:
        if a["branch_id"]:
            labels[a["branch_id"]].append(a)
    rows = []
    for bid, al in labels.items():
        f = RUNS / bid / "checkpoints.jsonl"
        if not f.exists():
            continue
        main = next(a for a in al if a["executed"] == "True")
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows.append(dict(family=main["family"], seed=main["seed"], chains=main["chains"], schedule=main["schedule"],
                             arm=main["arm"], kind=main["kind"], start_kind=main["start_kind"], start_step=main["start_step"],
                             arm_labels="|".join(sorted({a["arm"] for a in al})), **r))
    return arms, labels, rows


def write_csv(path, rows, cols=None):
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def summarize(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["branch_id"]].append(r)
    out = []
    for bid, rr in by.items():
        rr.sort(key=lambda r: r["k"])
        last = rr[-1]
        at = {r["k"]: r for r in rr}
        s = dict(branch_id=bid, family=last["family"], seed=last["seed"], chains=last["chains"], schedule=last["schedule"],
                 arm=last["arm"], kind=last["kind"], arm_labels=last["arm_labels"], start_step=last["start_step"],
                 last_k=last["k"], complete=last["k"] == 500 or bool(last["terminated"]),
                 terminated=bool(last["terminated"]), termination_abs_step=last.get("termination_abs_step"),
                 E0=last.get("E0"), trial_bound=last.get("trial_bound"))
        for k in (0, 20, 60, 120, 250, 500):
            r = at.get(k)
            s[f"delta_k{k}"] = r.get("delta") if r else None
            if k in (20, 500):
                s[f"E_full_k{k}"] = r.get("E_full") if r else None
                s[f"fidelity_k{k}"] = r.get("fidelity") if r else None
                s[f"physical_k{k}"] = r.get("physical_recovered") if r else None
                s[f"mechanism_k{k}"] = r.get("mechanism_recovered") if r else None
                s[f"converged_k{k}"] = r.get("converged") if r else None
        fin = [r for r in rr if fnum(r.get("delta")) is not None]
        s["delta_final_retained"] = fin[-1]["delta"] if fin else None
        s["delta_best"] = min((r["delta"] for r in fin), default=None)
        for sc in SCORES:
            ks = [r["k"] for r in rr if r.get(sc) is True]
            s[f"first_k_{sc}"] = min(ks) if ks else None
            s[f"{sc}_final"] = last.get(sc)
            fk = s[f"first_k_{sc}"]
            s[f"proposals_to_{sc}"] = at[fk]["sampler_proposals_branch"] if fk is not None else None
        s["cum_levelA_fail"] = last.get("cum_levelA_fail")
        s["cum_zero_info"] = last.get("cum_zero_info")
        s["optimizer_steps_branch"] = last.get("optimizer_steps_branch")
        s["sampler_proposals_branch"] = last.get("sampler_proposals_branch")
        s["minsr_cost_proxy_branch"] = last.get("minsr_cost_proxy_branch")
        s["wall_train_seconds"] = sum(fnum(r.get("wall_train_seconds")) or 0 for r in rr)
        s["wall_audit_seconds"] = sum(fnum(r.get("wall_audit_seconds")) or 0 for r in rr)
        s["engine_build_seconds"] = rr[0].get("engine_build_seconds")
        out.append(s)
    out.sort(key=lambda s: (s["family"], s["seed"], s["kind"], s["arm"], int(s["chains"]), s["schedule"]))
    return out


def counterfactuals(summ):
    sel = json.loads((NB / "agent_branch_selection.json").read_text())
    audit = {r["episode"]: r for r in csv.DictReader((NB / "results" / "episode_budget_audit.csv").open())}
    arms = list(csv.DictReader((NB / "run_manifest.csv").open()))
    sb = {s["branch_id"]: s for s in summ}
    out = []
    for g in sel["branches"]:
        for e in g["episodes"]:
            a = audit[e["episode"]]
            row = dict(episode=e["episode"], method=e["method"], family=g["family"], seed=g["seed"], actions=" > ".join(e["actions"]),
                       phase2_outcome=e["outcome"], phase2_optimizer_steps=e["phase2_optimizer_steps"],
                       phase2_E_full_retained=a["phase2_E_full_retained"], phase2_delta=a["phase2_delta"],
                       phase2_scientific_ok=a["phase2_scientific_ok"], agent_signature=g["signature"],
                       start_step=g["start_step"], settings_changed=";".join(g["settings_changed_vs_case"]) or "none")
            for C in ("32", "256"):
                for sch in ("short", "ext"):
                    m = [x for x in arms if x["arm"] == f"agent_{g['signature']}" and x["chains"] == C and x["schedule"] == sch]
                    if not m:
                        continue
                    bid = m[0]["branch_id"]
                    s = sb.get(bid, {})
                    tag = f"C{C}_{sch}"
                    row[f"{tag}_branch"] = bid
                    row[f"{tag}_same_as"] = m[0]["duplicate_of"] or "executed"
                    for k in ("delta_k20", "delta_k120", "delta_k500", "physical_k20", "physical_k500", "converged_k500", "terminated",
                              "termination_abs_step"):
                        row[f"{tag}_{k}"] = s.get(k)
                    # comparators in the same case / chains / schedule
                    for kind in ("untreated", "reference"):
                        cand = [x for x in summ if x["family"] == g["family"] and x["seed"] == str(g["seed"]) and x["chains"] == C
                                and x["schedule"] == sch and (x["arm"] == "untreated" if kind == "untreated" else x["kind"] == "reference")]
                        vals = [x["delta_k500"] for x in cand if fnum(x.get("delta_k500")) is not None]
                        row[f"{tag}_{kind}_best_delta_k500"] = min(vals) if vals else None
            out.append(row)
    return out


# ---------------------------------------------------------------------------- figures
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
                         "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "lines.linewidth": 2,
                         "savefig.dpi": 200, "figure.facecolor": "white", "legend.frameon": False})
    return plt


def fig_convergence(rows, schedule="ext"):
    plt = _style()
    fams = ["R9", "F3", "F6", "F2"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharex=True)
    for j, fam in enumerate(fams):
        for i, seed in enumerate(("613", "727")):
            ax = axes[i, j]
            br = defaultdict(list)
            for r in rows:
                if r["family"] == fam and r["seed"] == seed and r["schedule"] == schedule:
                    br[r["branch_id"]].append(r)
            for bid, rr in br.items():
                rr.sort(key=lambda r: r["k"])
                kind, C = rr[0]["kind"], int(rr[0]["chains"])
                pts = [(r["k_effective"], r["delta"]) for r in rr if fnum(r.get("delta")) is not None]
                if not pts:
                    continue
                x, y = zip(*pts)
                ax.plot(x, [max(v, 1e-5) for v in y], color=COL[kind], ls="-" if C == 256 else (0, (3, 2)),
                        lw=2 if C == 256 else 1.4, marker="o", ms=3.5, alpha=0.95)
                if rr[-1]["terminated"]:
                    ax.plot(x[-1], max(y[-1], 1e-5), marker="X", ms=9, color=COL[kind], mec="white", mew=1)
            ax.axhline(1e-3, color="#0b0b0b", lw=0.8, ls=":")
            ax.set_yscale("log"); ax.set_xscale("symlog", linthresh=20); ax.set_xlim(-1, 520)
            ax.set_xticks([0, 20, 60, 120, 250, 500]); ax.set_xticklabels(["0", "20", "60", "120", "250", "500"])
            ax.set_title(f"{fam}, seed {seed}", fontsize=10, loc="left")
            if j == 0:
                ax.set_ylabel("(E_full − E0) / L   [J]")
            if i == 1:
                ax.set_xlabel("optimizer steps after branch start")
    from matplotlib.lines import Line2D
    hand = [Line2D([], [], color=COL[k], lw=2, label=lab) for k, lab in
            [("untreated", "untreated continuation"), ("agent", "agent-selected settings"), ("reference", "physics reference"),
             ("rollback", "reference at last valid checkpoint"), ("reinit", "reference from initial weights"),
             ("reinit_untreated", "case settings from initial weights")]]
    hand += [Line2D([], [], color="#52514e", lw=2, label="256 chains"), Line2D([], [], color="#52514e", lw=1.4, ls=(0, (3, 2)), label="32 chains"),
             Line2D([], [], color="#52514e", marker="X", ls="", ms=8, label="nonfinite stop (retained weights)"),
             Line2D([], [], color="#0b0b0b", lw=0.8, ls=":", label="energy goal 0.001 J/site")]
    fig.legend(handles=hand, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.01))
    sname = "extended cosine over 500 steps" if schedule == "ext" else "original short-horizon schedule (held at floor)"
    fig.suptitle(f"Variational energy gap vs training horizon: {sname}", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"convergence_{schedule}.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_horizon(summ):
    """Gap at the Phase II horizon (k=20) vs at k=500, one point per branch (extended schedule)."""
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, sharex=True)
    for ax, C in zip(axes, ("32", "256")):
        for s in summ:
            if s["chains"] != C or s["schedule"] != "ext":
                continue
            a, b = fnum(s.get("delta_k20")), fnum(s.get("delta_final_retained"))
            if a is None or b is None:
                continue
            ax.scatter(max(a, 1e-5), max(b, 1e-5), s=46, color=COL[s["kind"]], edgecolor="white", linewidth=1,
                       marker="X" if s["terminated"] else "o", zorder=3)
        lim = (1e-4, 300)
        ax.plot(lim, lim, color="#52514e", lw=0.8, ls="--"); ax.text(2e-4, 4e-4, "no change", color="#52514e", fontsize=8, rotation=35)
        ax.axhline(1e-3, color="#0b0b0b", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_title(f"{C} chains", loc="left", fontsize=10)
        ax.set_xlabel("gap after 20 steps (Phase II horizon)  [J/site]")
    axes[0].set_ylabel("gap at 500 steps or at nonfinite stop  [J/site]")
    from matplotlib.lines import Line2D
    hand = [Line2D([], [], color=COL[k], marker="o", ls="", ms=7, label=k.replace("_", " ")) for k in COL]
    fig.legend(handles=hand, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Does a longer horizon change the verdict? (below the diagonal = improved)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"horizon_k20_vs_k500.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_work(rows):
    """Gap vs cumulative sampler proposals for reference/agent branches, 32 vs 256 chains."""
    plt = _style()
    fams = ["R9", "F3", "F6", "F2"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    for ax, fam in zip(axes, fams):
        br = defaultdict(list)
        for r in rows:
            if r["family"] == fam and r["schedule"] == "ext" and r["kind"] in ("reference", "agent", "untreated"):
                br[r["branch_id"]].append(r)
        for bid, rr in br.items():
            rr.sort(key=lambda r: r["k"])
            C = int(rr[0]["chains"])
            pts = [(r["sampler_proposals_cumulative"], r["delta"]) for r in rr if fnum(r.get("delta")) is not None]
            if len(pts) < 2:
                continue
            x, y = zip(*pts)
            ax.plot(x, [max(v, 1e-5) for v in y], color=COL[rr[0]["kind"]], ls="-" if C == 256 else (0, (3, 2)),
                    lw=1.8 if C == 256 else 1.3, alpha=0.9)
        ax.axhline(1e-3, color="#0b0b0b", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(fam, loc="left", fontsize=10)
        ax.set_xlabel("cumulative sampler proposals")
    axes[0].set_ylabel("(E_full − E0)/L  [J]")
    from matplotlib.lines import Line2D
    hand = [Line2D([], [], color=COL[k], lw=2, label=k) for k in ("untreated", "agent", "reference")] + \
           [Line2D([], [], color="#52514e", lw=1.8, label="256 chains"), Line2D([], [], color="#52514e", lw=1.3, ls=(0, (3, 2)), label="32 chains")]
    fig.legend(handles=hand, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Gap against sampling work (extended schedule)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"gap_vs_work.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_reproduction():
    res = NB / "reproduction" / "results"
    if not (res / "summary_A.json").exists():
        return
    plt = _style()
    fig, ax = plt.subplots(figsize=(6.4, 4))
    E0 = None
    for env, col in (("A", "#2a78d6"), ("B", "#eb6834")):
        f = res / f"summary_{env}.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        E0 = s["runner_final"]["E_ed"]
        tr = [(r["it"], r["E_exact"]) for r in s["trace"] if "E_exact" in r]
        ax.plot([t[0] for t in tr], [t[1] - E0 for t in tr], color=col, lw=1.6, label=f"env {env}: exact energy of weights")
        ind = s["independent"]
        ks = sorted(int(k) for k in ind)
        ax.errorbar([k for k in ks if k > 0], [ind[str(k)]["E_mc"] - E0 for k in ks if k > 0],
                    yerr=[2 * ind[str(k)]["se_replica"] for k in ks if k > 0], fmt="o", ms=4, color=col, mfc="white",
                    capsize=2, lw=1, label=f"env {env}: fresh-chain MC ± 2 SE")
    ax.axhline(7 * 1e-3, color="#0b0b0b", lw=0.8, ls=":")
    ax.text(505, 7e-3, "0.001 J/site", fontsize=8, va="bottom", ha="right")
    ax.set_yscale("symlog", linthresh=1e-2); ax.set_xlabel("optimizer step"); ax.set_ylabel("E − E0  [J]  (E0 = −3.09478855)")
    ax.set_title("Original runner, L = N = 7, U = 9, 256 chains, 500 steps", loc="left", fontsize=10)
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"reproduction_L7_U9.{ext}", bbox_inches="tight")
    plt.close(fig)


def progress(arms, summ):
    ex = [a for a in arms if a["executed"] == "True"]
    done = sum(1 for a in ex if (RUNS / a["branch_id"] / "done.json").exists())
    started = sum(1 for a in ex if (RUNS / a["branch_id"] / "checkpoints.jsonl").exists())
    repro = {e: (NB / "reproduction" / "results" / f"summary_{e}.json").exists() for e in ("A", "B")}
    p = dict(stage1_audit=(NB / "implementation_audit.md").exists(), stage2_reproduction=repro,
             agent_selection_frozen=(NB / "agent_branch_selection.json").exists(),
             smoke_test=(NB / "runs_smoke").exists() and any((NB / "runs_smoke").glob("*/done.json")),
             branches_total=len(ex), branches_done=done, branches_started=started,
             terminated_branches=sum(1 for s in summ if s["terminated"]), llm_calls=0)
    (NB / "progress.json").write_text(json.dumps(p, indent=2) + "\n")
    lines = ["# Phase III progress", "", "Regenerate: `python3 -m avmc_extension.numerical_budget.src.analyze`", "",
             "| Item | Status |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in p.items()]
    (NB / "PROGRESS.md").write_text("\n".join(lines) + "\n")
    return p


def main():
    FIG.mkdir(exist_ok=True)
    arms, labels, rows = load()
    keep = ["branch_id", "arm", "arm_labels", "kind", "family", "seed", "chains", "schedule", "start_kind", "start_step", "k",
            "k_effective", "abs_step", "terminated", "termination_abs_step", "optimizer_steps_branch", "optimizer_steps_cumulative",
            "samples_branch", "sampler_proposals_branch", "sampler_proposals_cumulative", "minsr_cost_proxy_branch",
            "E_full", "E0", "delta", "gap_rel", "trial_bound", "E_mc", "se", "E_mc_2x", "se_2x", "mc_minus_full_se",
            "evaluator_refused", "full_variance", "train_batch_variance_last", "fidelity", "p_unit_filling", "p_unit_filling_ED",
            "double_occ", "condensate_fraction", "max_config_prob", "eval_acceptance", "eval_distinct", "eval_frozen_chains",
            "train_acceptance_mean", "train_distinct_min", "train_distinct_last", "seg_zero_info", "cum_zero_info",
            "metric_trace_last", "ridge_effective_last", "solve64_residual_max", "solve64_residual_last", "cond_last",
            "seg_nonfinite_steps", "nonfinite_solve_last", "seg_levelA_fail", "cum_levelA_fail", "seg_rejected",
            "raw_update_last", "raw_update_max", "applied_update_last", "param_norm_last", "learning_rate_last", "lr_scale",
            "n_params", "wall_train_seconds", "wall_audit_seconds", "engine_build_seconds", "segment_includes_compile",
            "exact_nonfinite", "exact_error"] + SCORES
    rows.sort(key=lambda r: (r["family"], r["seed"], r["kind"], r["arm"], int(r["chains"]), r["schedule"], r["k"]))
    write_csv(NB / "checkpoint_results.csv", rows, keep)
    summ = summarize(rows)
    write_csv(NB / "recovery_summary.csv", summ)
    cf = counterfactuals(summ)
    write_csv(NB / "agent_counterfactuals.csv", cf)
    if rows:
        fig_convergence(rows, "ext"); fig_convergence(rows, "short"); fig_horizon(summ); fig_work(rows)
    fig_reproduction()
    p = progress(arms, summ)
    print(json.dumps(p, indent=2))
    print(f"{len(rows)} checkpoint rows, {len(summ)} branches summarized, {len(cf)} agent episodes")


if __name__ == "__main__":
    main()
