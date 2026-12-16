"""Inventory and reconcile the faultlab position-space sweep (development/discovery evidence only).

Usage (from vmc_replay/):
    .venv/bin/python -m avmc_extension.src.analysis.sweep_inventory \
        --archive avmc_extension/runs/sweep_archive/lab \
        --csv ~/Downloads/results.csv --out avmc_extension/results

Reads only archived files. Writes sweep_inventory.csv and sweep_reconciliation.json.
Mechanism labels are *candidate* labels from a stated rule applied to raw measurements;
they are not ground truth, and the rule is printed into the output.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import faultlab.sweep as S
from faultlab.lab import LabConfig
from dataclasses import asdict

DEFAULT = asdict(LabConfig())
ARCH = ["width", "depth", "heads", "mlp", "activation", "out_init_std", "param_scale", "embed_mode", "layernorm"]
OPT = ["lr", "schedule", "shift", "ridge_mode", "ridge_value", "absolute_ridge_floor", "energy_sd_floor", "norm_cap", "center"]
SAMP = ["chains", "sweeps", "thermalization", "p_local", "chain_init", "key_reuse"]
PHYS = {"sites", "particles", "U", "J", "seed", "steps"}

RULE = (
    "Candidate mechanism rule (first match): "
    "ridge_mode=zero & nonfinite_solve -> F3; "
    "nonfinite_local or local_abs_max>1e6 or param_norm>1e4 with lr>=0.03 -> F2; "
    "param_scale<1 & HUGE_STEP -> F4; (out_init_std>0.1 or param_scale>1) -> F5; "
    "key_reuse!=none or center=False or chains>=128 at U>=24 without NaN -> F7 (concealment candidate); "
    "energy_sd_floor or norm_cap set & ABOVE_TRIAL_BOUND -> F6 if U>=16 else undertraining_step_limiter; lr<0.01 & ABOVE_TRIAL_BOUND -> undertraining_low_lr; "
    "nonfinite_solve & train_distinct_min<=2 -> F1; "
    "remaining NONFINITE -> unclassified_nonfinite; ABOVE_TRIAL_BOUND -> above_trial_bound_unclassified; "
    "ZERO_UPDATE or EVAL_CHAINS_FROZEN -> frozen_or_zero_update; else none_detected. "
    "Labels are heuristic; a high E_full at a short budget is not by itself a failure.")


def chash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def unaudited_summary(f, run, jrow):
    """Training-trace-only summary for runs whose unchanged evaluator refused the checkpoint."""
    rows = [json.loads(l) for l in (f / "training.jsonl").read_text().splitlines()]
    num = lambda k: [r[k] for r in rows if not isinstance(r.get(k), str)]
    fail = run.get("failure")
    nf = {k: v for k, v in (fail or {}).get("measurements", {}).items()
          if (k.startswith("nonfinite_") and v) or isinstance(v, str)}
    flags = (["NONFINITE@%d" % fail["step"]] if fail else []) + ["EVALUATOR_REFUSED"]
    return dict(flags=flags, nonfinite=nf, failure_step=fail["step"] if fail else None, E0=None, E_full=None,
                err_per_site=None, trial_upper_bound=None, E_mc=None, se=None, mc_minus_full_se=None,
                eval_acceptance=None, frozen_eval_chains=None, train_distinct_min=min(num("distinct_states")),
                trace_min=min(num("metric_trace")), rank_min=min(num("metric_rank")), ridge_min=min(num("ridge")),
                raw_update_max=max(num("raw_update_norm")), applied_update_last=rows[-1]["applied_update_norm"],
                param_norm_last=rows[-1]["param_norm"], local_action_residual=None,
                local_abs_max=max(num("local_abs_max") or [0]))


def classify(cfg, s):
    flags = set(s["flags"])
    nf = s.get("nonfinite") or {}
    nonfinite = any(f.startswith("NONFINITE") for f in flags)
    if cfg["ridge_mode"] == "zero" and nf.get("nonfinite_solve"):
        return "F3"
    big = (s.get("local_abs_max") or 0) > 1e6 or (s.get("param_norm_last") or 0) > 1e4
    if cfg["lr"] >= 0.03 and (nf.get("nonfinite_local") or big):
        return "F2"
    if cfg["param_scale"] < 1 and "HUGE_STEP" in flags:
        return "F4"
    if cfg["out_init_std"] > 0.1 or cfg["param_scale"] > 1:
        return "F5"
    if (cfg["key_reuse"] != "none" or not cfg["center"] or cfg["chains"] >= 128) and cfg["U"] >= 24 and not nonfinite:
        return "F7"
    if (cfg["energy_sd_floor"] is not None or cfg["norm_cap"] is not None) and "ABOVE_TRIAL_BOUND" in flags:
        # A step limiter is a 'repair' only where there was a failure to repair (F1 regime, U>=16).
        return "F6" if cfg["U"] >= 16 else "undertraining_step_limiter"
    if cfg["lr"] < 0.01 and "ABOVE_TRIAL_BOUND" in flags:
        return "undertraining_low_lr"
    if nf.get("nonfinite_solve") and s["train_distinct_min"] <= 2:
        return "F1"
    if nonfinite:
        return "unclassified_nonfinite"
    if "ABOVE_TRIAL_BOUND" in flags:
        return "above_trial_bound_unclassified"
    if "ZERO_UPDATE" in flags or "EVAL_CHAINS_FROZEN" in flags:
        return "frozen_or_zero_update"
    return "none_detected"


def evidence(label, cfg, perturbed):
    if label == "F1":
        return ("strong: natural at historical defaults; non-unit-filling control removes it; ED p_Mott known",
                "seed counts 2-3 per cell; onset depends on 60-step budget")
    if label == "F3":
        return ("strong: single injected knob; matched default run is finite; rank=distinct-1 by construction",
                "injected, not naturally occurring")
    if label == "F2":
        return ("moderate: single knob (lr) with matched lr=0.01 control; float32 precision path not isolated",
                "three seed-dependent signatures from one cause; downstream estimator failure confounded")
    if label in {"F4", "F5"}:
        return ("moderate: single init knob with matched default", "compound sampling+optimization effects")
    if label == "F6":
        return ("strong for 'worse than trial state': exact E_full vs Mott bound",
                "repair forks are historical, not agent-chosen")
    if label == "F7":
        return ("weak-moderate: absence of NaN shown, concealment inferred from frozen eval chains",
                "good final energies in some arms complicate 'harm' claims")
    if label == "none_detected":
        return ("n/a", "healthy means numerically/statistically sound only; not converged" if not perturbed else
                "perturbation produced no detected failure in this budget")
    return ("weak: heuristic label only", "requires inspection")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    planned = {p: S.plan(p) for p in ("controls", "perturb", "followup")}
    names = {p: [n for n, _ in r] for p, r in planned.items()}
    all_planned = [n for p in names for n in names[p]]
    overlap = sorted(set(names["perturb"]) & set(names["followup"]))
    over_ctl = sorted(set(names["controls"]) & set(names["followup"]))
    unique_planned = set(all_planned)

    dirs = sorted(d.name for d in a.archive.iterdir() if d.is_dir())
    csv_rows = list(csv.DictReader(a.csv.open()))
    csv_names = [r["run"] for r in csv_rows]
    jl = [json.loads(l) for l in (a.archive / "results.jsonl").read_text().splitlines() if l.strip()]
    jl_names = Counter(r["name"] for r in jl)

    jl_by_name = {r["name"]: r for r in jl}
    inv, cfg_hashes = [], Counter()
    for d in dirs:
        f = a.archive / d
        cfg = json.loads((f / "lab_config.json").read_text())
        run = json.loads((f / "run.json").read_text())
        if (f / "summary.json").exists():
            s = json.loads((f / "summary.json").read_text())["summary"]; audited = True
        else:
            s = unaudited_summary(f, run, jl_by_name.get(d)); audited = False
        h = chash(cfg); cfg_hashes[h] += 1
        diff = {k: v for k, v in cfg.items() if k not in PHYS and DEFAULT.get(k) != v}
        label = classify(cfg, s)
        strength, limits = evidence(label, cfg, bool(diff))
        cat = [p for p in names if d in names[p]]
        nf = s.get("nonfinite") or {}
        inv.append(dict(
            run=d, plan_membership="+".join(cat) or "unplanned", config_sha256=h, checkpoint_sha256=run["checkpoint"],
            checkpoint_is=run.get("checkpoint_is"), audited=audited, harness_error=(jl_by_name.get(d) or {}).get("harness_error", ""), seed=cfg["seed"], L=cfg["sites"], N=cfg["particles"],
            filling=round(cfg["particles"] / cfg["sites"], 4), U_over_J=cfg["U"] / cfg["J"],
            architecture=json.dumps({k: cfg[k] for k in ARCH}), n_params=run.get("n_params"),
            optimizer=json.dumps({k: cfg[k] for k in OPT}), sampling=json.dumps({k: cfg[k] for k in SAMP}),
            steps=cfg["steps"], perturbation=json.dumps(diff) if diff else "",
            first_failure_step=s["failure_step"], first_failure_kind=",".join(k for k in nf if k.startswith("nonfinite_")) or ("string_nonfinite" if nf else ""),
            final_status=("nonfinite_stop" if s["failure_step"] is not None else "completed"),
            E0=s["E0"], E_full=s["E_full"], err_per_site=s["err_per_site"], trial_upper_bound=s["trial_upper_bound"],
            E_mc=s["E_mc"], se=s["se"], mc_minus_full_se=s["mc_minus_full_se"], eval_acceptance=s["eval_acceptance"],
            frozen_eval_chains=s["frozen_eval_chains"], train_distinct_min=s["train_distinct_min"],
            trace_min=s["trace_min"], rank_min=s["rank_min"], ridge_min=s["ridge_min"], raw_update_max=s["raw_update_max"],
            applied_update_last=s["applied_update_last"], param_norm_last=s["param_norm_last"],
            local_action_residual=s["local_action_residual"], flags=" ".join(s["flags"]),
            candidate_mechanism=label, causal_evidence_strength=strength, causal_evidence_limitations=limits))
    keys = list(inv[0])
    with (a.out / "sweep_inventory.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(inv)

    dup_cfg = {h: n for h, n in cfg_hashes.items() if n > 1}
    dup_cfg_runs = {h: [r["run"] for r in inv if r["config_sha256"] == h] for h in dup_cfg}
    rec = dict(
        stated_total=382, stated_categories=dict(controls=36, perturb=264, followup=86),
        stated_category_sum=36 + 264 + 86,
        planned_counts={p: len(v) for p, v in names.items()},
        planned_total_with_overlap=len(all_planned), planned_unique_names=len(unique_planned),
        perturb_followup_name_overlap=overlap, controls_followup_name_overlap=over_ctl,
        followup_unique_after_overlap=len(set(names["followup"]) - set(names["perturb"]) - set(names["controls"])),
        archive_run_dirs=len(dirs), csv_rows=len(csv_rows), csv_duplicate_names=len(csv_names) - len(set(csv_names)),
        csv_equals_archive=sorted(csv_names) == dirs,
        results_jsonl_lines=len(jl), results_jsonl_unique_names=len(jl_names),
        results_jsonl_repeated_names={k: v for k, v in jl_names.items() if v > 1},
        harness_errors=[r["name"] for r in jl if "harness_error" in r],
        unique_config_hashes=len(cfg_hashes), duplicate_config_groups=dup_cfg_runs,
        audited_runs=sum(r["audited"] for r in inv), unaudited_runs=[r["run"] for r in inv if not r["audited"]],
        mechanism_counts=dict(Counter(r["candidate_mechanism"] for r in inv)),
        classification_rule=RULE,
        status_note="All sweep cases are development/discovery evidence, not held-out validation.")
    (a.out / "sweep_reconciliation.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k not in {"duplicate_config_groups", "results_jsonl_repeated_names"}}, indent=1))
    print("duplicate config groups:", len(dup_cfg_runs), "repeated jsonl names:", len(rec["results_jsonl_repeated_names"]))


if __name__ == "__main__":
    main()
