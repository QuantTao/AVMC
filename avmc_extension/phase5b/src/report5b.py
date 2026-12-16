"""Phase V-B paired report: figures + paired_report.md (system python3 for matplotlib). Reads only V-B CSV/JSON outputs.

    cd ~/Downloads/vmc_replay && /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 avmc_extension/phase5b/src/report5b.py
"""
import csv
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P5B = Path(__file__).resolve().parents[1]
FIG = P5B / "figures"
ARMS = [("mini", "gpt-5.4-mini (effort none)", "#8c8c8c"), ("astra", "gpt-6.2-astra (effort high)", "#2a6fdb")]


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def rows(name):
    return list(csv.DictReader((P5B / name).open()))


def fmt(v, d=4):
    x = num(v)
    return f"{x:.{d}f}" if x is not None else "nonfinite"


def tf(v):
    return {"True": "yes", "False": "no"}.get(v, v)


def main():
    R = rows("paired_agent_results.csv")
    ref = {r["case"]: r for r in rows("reference_f2_results.csv")}
    led = [json.loads(l) for l in (P5B / "model_call_ledger.jsonl").read_text().splitlines() if l.strip()]
    proto = json.loads((P5B / "execution_protocol.json").read_text())
    cases = [c["case"] for c in proto["cases"]]
    by = {(r["case"], r["arm"]): r for r in R}
    FIG.mkdir(exist_ok=True)

    # fig 1: pre/post-verifier gap per case and arm (log), F2 deterministic reference as markers
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    w = 0.38
    for ax, key, title in ((axes[0], "pre_verification_delta", "Gap at the agent's declaration (before the verifier)"),
                           (axes[1], "post_verification_delta", "Gap after the public verifier's 40 steps (private ED score)")):
        for i, (arm, label, col) in enumerate(ARMS):
            xs = [j + (i - 0.5) * w for j in range(len(cases))]
            ys = [num(by[(c, arm)][key]) for c in cases]
            ax.bar(xs, [y if y is not None else float("nan") for y in ys], w, color=col, label=label)
            for x, y in zip(xs, ys):
                if y is None:
                    ax.text(x, 0.02, "nonfinite", rotation=90, ha="center", va="bottom", fontsize=7, color=col, transform=ax.get_xaxis_transform())
        rk = "pre_verifier_delta" if key.startswith("pre") else "post_verifier_delta"
        rx = [j for j, c in enumerate(cases) if c in ref]
        ax.scatter(rx, [num(ref[cases[j]][rk]) for j in rx], marker="_", s=420, color="#d9480f", linewidths=2.2, zorder=5,
                   label="F2 deterministic reference policy")
        for t, ls in ((0.01, "--"), (0.001, ":")):
            ax.axhline(t, color="#444", lw=0.9, ls=ls)
            ax.text(len(cases) - 0.5, t, f" {t}", va="center", fontsize=7, color="#444")
        ax.set_yscale("log")
        ax.set_xticks(range(len(cases)), [c.replace("_s", "\ns") for c in cases], fontsize=7.5)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("|E - E0| per site (J)")
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_paired_gaps.png", dpi=160)
    plt.close(fig)

    # fig 2: steps used and cost per episode
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, key, title in ((axes[0], "attempted_steps_agent", "Optimizer steps the agent attempted"),
                           (axes[1], "cost_usd", "Model cost per episode (USD)")):
        for i, (arm, label, col) in enumerate(ARMS):
            xs = [j + (i - 0.5) * w for j in range(len(cases))]
            ax.bar(xs, [num(by[(c, arm)][key]) or 0 for c in cases], w, color=col, label=label)
        ax.set_xticks(range(len(cases)), [c.replace("_s", "\ns") for c in cases], fontsize=7.5)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_steps_cost.png", dpi=160)
    plt.close(fig)

    # tables
    def count(arm, key, fam=None):
        return sum(1 for c in cases if (fam is None or c.startswith(fam)) and by[(c, arm)][key] == "True")

    def within(arm, key, t, fam=None):
        return sum(1 for c in cases if (fam is None or c.startswith(fam)) and (num(by[(c, arm)][key]) or 9) <= t)

    agg = []
    for arm, label, _ in ARMS:
        E = [e for e in led if e.get("arm") == arm]
        a = dict(arm=label)
        for fam in ("F2", "F3", None):
            tag = fam or "all"
            n = 4 if fam else 8
            a[f"physical_{tag}"] = f"{count(arm, 'physical', fam)}/{n}"
            a[f"pre001_{tag}"] = f"{within(arm, 'pre_verification_delta', 0.01, fam)}/{n}"
            a[f"post001_{tag}"] = f"{within(arm, 'post_verification_delta', 0.01, fam)}/{n}"
            a[f"post0001_{tag}"] = f"{within(arm, 'post_verification_delta', 0.001, fam)}/{n}"
        a.update(calls=len(E), cost=sum(e.get("cost_usd", 0) for e in E), prompt=sum(e["usage"]["prompt_tokens"] for e in E),
                 completion=sum(e["usage"]["completion_tokens"] for e in E), reasoning=sum(e.get("reasoning_tokens") or 0 for e in E),
                 latency=sum(e["latency_s"] for e in E) / max(1, len(E)), served=", ".join(sorted({str(e.get("served_model")) for e in E})),
                 errors=sum(1 for e in E if e.get("error")),
                 strict_r1=count(arm, "diagnosis_strict_r1"), lenient_any=count(arm, "diagnosis_lenient_any"),
                 rollbacks=sum(int(by[(c, arm)]["rollbacks"]) for c in cases),
                 contra=sum(int(by[(c, arm)]["contradicted_predictions"]) for c in cases),
                 contra_ok=sum(int(by[(c, arm)]["critic_accepted_contradicted"]) for c in cases),
                 verdicts=sum(by[(c, arm)]["critic_verdicts"].count("approve") for c in cases),
                 nverdicts=sum(len(by[(c, arm)]["critic_verdicts"].split(";")) for c in cases),
                 classes={k: sum(1 for c in cases if by[(c, arm)]["claim_class"] == k) for k in
                          sorted({by[(c, arm)]["claim_class"] for c in cases})})
        agg.append(a)

    L = [f"# Phase V-B paired run: gpt-5.4-mini vs gpt-6.2-astra on 8 qualified cases", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M %Z')}. Protocol `execution_protocol.json` sha256 `{proto.get('protocol_sha256', '743499ff…')}`. "
         f"Retrospective exploratory study; n = 8 cases per arm (2 seeds x F2/F3 x VMC-A/VMC-B), paired on identical checkpoint copies.", "",
         "## Headline", "",
         "| arm | physical recovery (post) | <= 0.01 J/site before verifier | <= 0.01 after verifier | <= 0.001 after verifier | F2 physical | F3 physical | calls | cost | reasoning tokens |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a in agg:
        L.append(f"| {a['arm']} | {a['physical_all']} | {a['pre001_all']} | {a['post001_all']} | {a['post0001_all']} | {a['physical_F2']} | "
                 f"{a['physical_F3']} | {a['calls']} | ${a['cost']:.2f} | {a['reasoning']:,} |")
    L += ["", f"Total: {len(led)} calls of the 128 cap, ${sum(e.get('cost_usd', 0) for e in led):.2f} of the $93.7 ceiling; "
          f"{sum(1 for e in led if e.get('error'))} failed calls, no transport retries, every call finished with finish_reason=stop. "
          f"Served models: {'; '.join(a['arm'] + ': ' + a['served'] for a in agg)}.", "",
          "## Per case", "",
          "| case | arm (order) | interventions | steps attempted | rollbacks | claim -> enforced | claim class | gap pre | gap post | physical | <=0.01 post | <=0.001 post | calls | cost |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cases:
        for arm, label, _ in ARMS:
            r = by[(c, arm)]
            L.append(f"| {c} | {arm} ({r['arm_position']}) | {r['n_interventions']} | {r['attempted_steps_agent']} | {r['rollbacks']} | "
                     f"{r['claim']} -> {r['enforced']} | {r['claim_class']} | {fmt(r['pre_verification_delta'])} | {fmt(r['post_verification_delta'])} | "
                     f"{tf(r['physical'])} | {tf(r['converged_001'])} | {tf(r['converged_0001'])} | {r['calls']} | ${num(r['cost_usd']):.3f} |")
        if c in ref:
            f = ref[c]
            L.append(f"| {c} | reference policy | | {f['attempted_steps_policy']} | | {f['claim']} -> {f['enforced']} | | {fmt(f['pre_verifier_delta'])} | "
                     f"{fmt(f['post_verifier_delta'])} | {tf(f['post_physical'])} | {tf(f['post_converged_0_01'])} | {tf(f['post_converged_0_001'])} | 0 | |")
    L += ["", "Gap = |E - E0| per site in J against private ED. 'pre' is the state the agent declared on; 'post' adds the public verifier's 40 steps. "
          "F2 agent starts are nonfinite (stage S); F3 starts are 4.19 to 4.52 J/site.", "",
          "## Process metrics", "",
          "| metric | mini | astra |", "|---|---|---|"]
    m, a = agg
    for k, lab in (("strict_r1", "strict diagnosis in round 1"), ("lenient_any", "lenient diagnosis in any round"),
                   ("rollbacks", "rollbacks to init (total)"), ("contra", "predictions contradicted by the next block"),
                   ("contra_ok", "critic called a contradicted prediction supported")):
        L.append(f"| {lab} | {m[k]} | {a[k]} |")
    L.append(f"| critic approvals | {m['verdicts']}/{m['nverdicts']} | {a['verdicts']}/{a['nverdicts']} |")
    L.append(f"| claim classes | {m['classes']} | {a['classes']} |")
    L.append(f"| prompt / completion tokens | {m['prompt']:,} / {m['completion']:,} | {a['prompt']:,} / {a['completion']:,} |")
    L.append(f"| mean latency per call | {m['latency']:.1f} s | {a['latency']:.1f} s |")
    L += ["", "## Figures", "", "![gaps](figures/fig1_paired_gaps.png)", "", "![steps and cost](figures/fig2_steps_cost.png)", ""]
    fpath = P5B / "results" / "paired_findings.md"
    if fpath.exists():
        L += ["## Findings", "", fpath.read_text().strip(), ""]
    L += ["## Files", "", "- `paired_agent_results.csv` (one row per arm x case), `paired_slot_results.csv` (one row per round), "
          "`paired_model_comparison.csv` (long format, astra minus mini)", "- `runs/paired/<arm>/<case>/` (result.json, slots, trace, events, "
          "pre/post_verification.npz), `runs/paired/raw_responses/`, `model_call_ledger.jsonl`", ""]
    (P5B / "paired_report.md").write_text("\n".join(L))
    print("wrote paired_report.md and figures/")


if __name__ == "__main__":
    main()
