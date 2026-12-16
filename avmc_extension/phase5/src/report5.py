"""Phase V figures + final_phase5_report.md (system python3: matplotlib). Reads only Phase V CSV/JSON outputs.

    cd ~/Downloads/vmc_replay && python3 avmc_extension/phase5/src/report5.py
"""
import csv
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P5 = Path(__file__).resolve().parents[1]
FIG = P5 / "figures"
CASES = ["F3_A_s2311", "F3_B_s2311", "F2_A_s2311", "F2_B_s2311"]
ARMS = [("mini_phase4", "gpt-5.4-mini (Phase IV, effort none)", "#8c8c8c"), ("astra_phase5", "gpt-6.2-astra (effort high)", "#2a6fdb")]


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def rows(name):
    p = P5 / name
    return list(csv.DictReader(p.open())) if p.exists() else []


def fmt(v, d=3):
    x = num(v)
    return "nonfinite" if v in ("nan", "", None) and x is None else (f"{x:.{d}f}" if x is not None else str(v))


def bars(ax, by, metric, title, log=False, ylabel=""):
    w = 0.38
    for i, (arm, label, col) in enumerate(ARMS):
        ys = [num(by.get((c, arm), {}).get(metric)) for c in CASES]
        xs = [j + (i - 0.5) * w for j in range(len(CASES))]
        ax.bar(xs, [y if y is not None else (float("nan") if log else 0) for y in ys], w, color=col, label=label)
        for x, y, c in zip(xs, ys, CASES):
            r = by.get((c, arm))
            if r is not None and y is None:
                txt = "aborted: no call reached API" if str(r.get("calls")) in ("1",) and arm == "astra_phase5" and str(r.get("attempted_steps_agent")) == "0" \
                    else "nonfinite"
                ax.text(x, 0.02, txt, ha="center", va="bottom", fontsize=6.5, rotation=90, color=col,
                        transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(CASES)), CASES, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.spines[["top", "right"]].set_visible(False)


def figures(by):
    FIG.mkdir(exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    bars(axs[0, 0], by, "pre_verification_delta", "Exact gap before verification (J/site)", log=True)
    bars(axs[0, 1], by, "post_verification_delta", "Exact gap after the verifier's 40 steps (J/site)", log=True)
    for ax in axs[0]:
        ax.axhline(0.01, ls="--", lw=0.8, color="k")
        ax.axhline(0.001, ls=":", lw=0.8, color="k")
    bars(axs[1, 0], by, "attempted_steps_agent", "Optimizer steps attempted by the agent")
    bars(axs[1, 1], by, "successful_steps_agent", "Successful (accepted) agent steps")
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_paired_outcomes.png", dpi=160)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    bars(axs[0], by, "autonomous_improvement", "Autonomous improvement\n(agent start gap - pre-verification gap)")
    bars(axs[1], by, "verifier_improvement", "Verifier-generated improvement\n(pre - post verification gap)")
    bars(axs[2], by, "cost_usd", "API cost (USD)")
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_improvement_split_cost.png", dpi=160)
    plt.close(fig)

    # per-round energy trajectories (batch energy of every agent-trained step), both arms
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
    for ax, c in zip(axs, CASES):
        for arm, label, col in ARMS:
            folder = (P5.parent / "phase4" / "runs" / "stage5" / "agent" / c) if arm == "mini_phase4" else (P5 / "runs" / "astra" / c)
            tp = folder / "trace.jsonl"
            if not tp.exists():
                continue
            tr = [json.loads(l) for l in tp.read_text().splitlines() if l.strip()]
            ys = [num(r.get("energy")) for r in tr]
            lo, hi = -4.0, 30.0
            ax.plot(range(len(ys)), [min(max(y, lo), hi) if y is not None else float("nan") for y in ys], "-o", ms=2, lw=1, color=col, label=label)
            off = [i for i, y in enumerate(ys) if y is None or y < lo or y > hi]
            ax.plot(off, [hi * 0.95] * len(off), "x", ms=5, color=col)
            ax.set_ylim(lo, hi)
        ax.axhline(0, lw=0.6, color="k")
        ax.set_title(c, fontsize=9)
        ax.set_xlabel("attempted step (history + agent)")
        ax.set_yscale("symlog", linthresh=1)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("batch energy (x = nonfinite / off-scale)")
    axs[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_energy_traces.png", dpi=160)
    plt.close(fig)


def main():
    ag = rows("agent_results.csv")
    sl = rows("slot_results.csv")
    by = {(r["case"], r["arm"]): r for r in ag}
    figures(by)
    prog = json.loads((P5 / "progress.json").read_text())
    proto = json.loads((P5 / "protocol.json").read_text())
    led = [json.loads(l) for l in (P5 / "model_call_ledger.jsonl").read_text().splitlines() if l.strip()] \
        if (P5 / "model_call_ledger.jsonl").exists() else []
    L = ["# AVMC Phase V: stronger-model sensitivity (retrospective, exploratory)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M %Z')}. Protocol {proto['version']} (sha {(P5 / 'protocol.sha256').read_text().strip()[:12]}). "
         "Four already-analysed Phase IV cases; this is not a held-out benchmark.", "",
         "## Model configuration", "",
         f"- Phase V: {proto['model']['proposer']} for proposer and critic, reasoning_effort={proto['model']['reasoning_effort']}. "
         f"Served model(s): {', '.join(sorted({str(e.get('served_model')) for e in led})) or 'n/a'}.",
         f"- Historical arm: {proto['historical_arm']['served']}, reasoning effort {proto['historical_arm']['reasoning_effort']}.",
         f"- Calls {len(led)}/{33 if (P5 / 'protocol_amendment_1.json').exists() else proto['call_cap']}, failed {sum(1 for e in led if e.get('error'))}, "
         f"prompt tokens {sum((e.get('usage') or {}).get('prompt_tokens', 0) for e in led)}, completion {sum((e.get('usage') or {}).get('completion_tokens', 0) for e in led)} "
         f"(reasoning {sum(e.get('reasoning_tokens') or 0 for e in led)}), cost ${sum(e.get('cost_usd', 0) for e in led):.2f}.", "",
         "## Paired episode outcomes", "",
         "| case | arm | strict dx r1 | lenient dx (any) | claim -> enforced | agent steps (ok/att) | reinit / rollback | lr_scale end | gap start | gap pre-ver | gap post-ver | mech | phys | conv .01 | conv .001 | cost $ |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CASES:
        for arm, label, _ in ARMS:
            r = by.get((c, arm))
            if not r:
                L.append(f"| {c} | {arm} | not run | | | | | | | | | | | | | |")
                continue
            L.append(f"| {c} | {arm} | {r['diagnosis_strict_r1']} | {r['diagnosis_lenient_any']} | {r['claim']} -> {r['enforced']} | "
                     f"{r['successful_steps_agent']}/{r['attempted_steps_agent']} | {r['reinitializations']} / {r['rollbacks']} | {fmt(r['lr_scale_final'], 4)} | "
                     f"{fmt(r['decision_delta'])} | {fmt(r['pre_verification_delta'])} | {fmt(r['post_verification_delta'])} | {r['mechanism']} | {r['physical']} | "
                     f"{r['converged_001']} | {r['converged_0001']} | {fmt(r['cost_usd'], 3)} |")
    L += ["", "Gap = exact (ED) energy gap per site. 'gap start' is the state the agent receives (nonfinite for F2: the fault history ends on a divergent step). "
          "Autonomous improvement = start -> pre-verification (agent's own training); verifier-generated = pre -> post (the verifier's 40 reserved steps).", "",
          "## Interventions and learning-rate changes", ""]
    for c in CASES:
        for arm, _, _ in ARMS:
            r = by.get((c, arm))
            if r:
                L.append(f"- **{c} / {arm}**: blocks [{r['training_blocks']}]; actions: {r['interventions'] or 'none'}; lr/schedule: {r['lr_schedule_changes'] or 'none'}")
    L += ["", "## Predictions, falsifiers and critic behaviour", "",
          "| case | arm | round | top hypothesis | executed | trained | predicted trend | observed | prev. contradicted | critic said | verdict |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sl:
        L.append(f"| {s['case']} | {s['arm']} | {s['round']} | {s['top_hypothesis']} | {s['executed_actions'][:80]} | {s['trained']} | {s['predicted_trend']} | "
                 f"{s['observed_trend']} | {s['prev_prediction_contradicted']} | {s['critic_prev_assessment']} | {s['critic_verdict']} |")
    L += ["", "Falsifiers per round are in slot_results.csv (column `falsifier`).", "",
          "### Prediction checks against the observed training block", "",
          "The trend-label rule from Phase IV (|last-first mean| > 0.01 J over the block) flags small drifts as contradictions. "
          "The table below adds the quantitative check: predicted final batch energy vs the block's last-window mean, and predicted vs observed failed steps. "
          "A 'genuine contradiction' here means failed steps contradicted the failure prediction, or the energy forecast missed by more than 0.15 J.", "",
          "| case | arm | round | trained | predicted E | observed last mean | miss (J) | predicted failures | observed failures | genuine contradiction | critic's assessment next round |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in CASES:
        for arm, _, _ in ARMS:
            folder = (P5.parent / "phase4" / "runs" / "stage5" / "agent" / c) if arm == "mini_phase4" else (P5 / "runs" / "astra" / c)
            sp = folder / "slots.jsonl"
            if not sp.exists():
                continue
            ss = [json.loads(l) for l in sp.read_text().splitlines() if l.strip()]
            for i, x in enumerate(ss):
                if not x.get("trained"):
                    continue
                pr = (x.get("proposal") or {}).get("prediction") or {}
                t = ((x.get("block_summary") or {}).get("energy_trend") or {})
                pe, oe = num(pr.get("expected_final_batch_energy")), num(t.get("last_mean"))
                miss = abs(pe - oe) if pe is not None and oe is not None else None
                pf, of = pr.get("expect_failed_steps"), x.get("train_failure")
                genuine = bool((pf is not None and of is not None and bool(pf) != bool(of)) or (miss is not None and miss > 0.15) or (oe is None and pe is not None))
                nxt = ss[i + 1]["critique"]["previous_prediction"] if i + 1 < len(ss) and ss[i + 1].get("critique") else ""
                L.append(f"| {c} | {arm} | {x['round']} | {x['trained']} | {fmt(pe, 3)} | {fmt(oe, 3) if oe is not None else 'nonfinite'} | {fmt(miss, 3) if miss is not None else '-'} | "
                         f"{pf} | {of} | {'**yes**' if genuine else 'no'} | {nxt} |")
    L += ["",
          "## Figures", "", "![outcomes](figures/fig1_paired_outcomes.png)", "", "![split](figures/fig2_improvement_split_cost.png)", "",
          "![traces](figures/fig3_energy_traces.png)", "",
          "## Caveats", "",
          "- n = 4 paired episodes, one seed; the comparison confounds model capability with reasoning effort (mini ran at effort none).",
          "- Cases and the qualification oracle were already analysed in Phase IV / IV-B; results are exploratory.",
          "- API compatibility changes: see protocol.json -> api_compatibility.",
          "- Amendment 1 (approved by Taonga 2026-12-08): F2/VMC-B re-run once after a DNS failure on its first call; cap 33. See protocol_amendment_1.json; the aborted attempt is kept in runs/astra_aborted_attempt1/." if (P5 / "protocol_amendment_1.json").exists() else "", "",
          f"Progress: {json.dumps({k: v['status'] for k, v in prog['stages'].items()})}"]
    fp = P5 / "results" / "findings.md"
    if fp.exists():
        i = L.index("## Paired episode outcomes")
        L[i:i] = fp.read_text().splitlines() + [""]
    (P5 / "final_phase5_report.md").write_text("\n".join(L) + "\n")
    from importlib import util
    pr = json.loads((P5 / "progress.json").read_text())
    pr["stages"]["report"] = dict(status="done", updated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), note="final_phase5_report.md + figures/")
    (P5 / "progress.json").write_text(json.dumps(pr, indent=2) + "\n")
    md = (P5 / "PROGRESS.md").read_text().splitlines()
    md = [l for l in md if not l.startswith("| report |")]
    md.append(f"| report | done | {pr['stages']['report']['updated']} | final_phase5_report.md + figures/ |")
    done = sum(1 for v in pr["stages"].values() if v["status"] == "done")
    md = [f"`[{'#' * int(30 * done / 8)}{'-' * (30 - int(30 * done / 8))}] {done}/8 stages`" if l.startswith("`[") else l for l in md]
    (P5 / "PROGRESS.md").write_text("\n".join(md) + "\n")
    print("wrote final_phase5_report.md and figures/")


if __name__ == "__main__":
    main()
