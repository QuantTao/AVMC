"""Phase V-B collect: per-arm episode/slot tables and the paired mini-vs-astra comparison (zero model calls).

Reuses the Phase V metric definitions unchanged (phase5/src/p5.episode_rows, read-only import), applied to the
Phase V-B paired outputs and ledger, filtered per arm.

    cd ~/Downloads/vmc_replay && .venv/bin/python -m avmc_extension.phase5b.src.collect5b
"""
import csv
import json

from avmc_extension.phase4.src.common import clean, isfin
from avmc_extension.phase5.src import p5
from avmc_extension.phase5b.src import paired_run as RUN
from avmc_extension.phase5b.src import q5b

P5B = q5b.P5B
OUT = RUN.OUT
METRICS = ["diagnosis_strict_r1", "diagnosis_lenient_r1", "diagnosis_strict_any", "diagnosis_lenient_any", "n_interventions",
           "interventions", "training_blocks", "attempted_steps_agent", "successful_steps_agent", "attempted_steps_total",
           "audits", "reinitializations", "rollbacks", "lr_schedule_changes", "lr_scale_final", "lr_scale_min_during", "predictions",
           "trend_predictions_correct", "contradicted_predictions", "critic_accepted_contradicted", "critic_verdicts", "target_changes",
           "claim", "enforced", "claim_class", "decision_delta", "pre_verification_delta", "post_verification_delta",
           "autonomous_improvement", "verifier_improvement", "pre_within_0_01", "pre_within_0_001", "mechanism", "physical",
           "converged_001", "converged_0001", "calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cost_usd", "served_model"]


def write(name, data, keys=None):
    keys = keys or (list(data[0]) + sorted({k for d in data for k in d} - set(data[0])))
    with (P5B / name).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(data)


def main():
    led = RUN.ledger()
    start = {d["case"]: d["exact_delta"] for d in json.loads((q5b.RES / "restore_checks.json").read_text())}
    order = {c["case"]: c["arm_order"] for c in json.loads(RUN.PROTO.read_text())["cases"]}
    rows, srows = [], []
    for c in RUN.cases():
        for arm in ("mini", "astra"):
            folder = OUT / arm / c
            if not (folder / "result.json").exists():
                continue
            model = RUN.ARMS[arm]["model"]
            row, sr = p5.episode_rows(arm, model, folder, [e for e in led if e.get("arm") == arm], {})
            r = json.loads((folder / "result.json").read_text())
            d0 = start[c]
            row["decision_delta"] = d0 if d0 is not None else float("nan")    # stage S: nonfinite for F2
            dp, dq = row["pre_verification_delta"], row["post_verification_delta"]
            row["autonomous_improvement"] = d0 - dp if isfin(d0) and isfin(dp) else None
            row["verifier_improvement"] = dp - dq if isfin(dp) and isfin(dq) else None
            row["pre_within_0_01"] = bool(isfin(dp) and dp <= 0.01)
            row["pre_within_0_001"] = bool(isfin(dp) and dp <= 0.001)
            row["target_changes"] = json.dumps(r.get("target_changes") or [])
            row["arm_position"] = order[c].index(arm) + 1
            rows.append(clean(row))
            srows += sr
    write("paired_agent_results.csv", rows)
    write("paired_slot_results.csv", srows)
    by = {(r["case"], r["arm"]): r for r in rows}
    paired = []
    for c in RUN.cases():
        m, a = by.get((c, "mini"), {}), by.get((c, "astra"), {})
        for k in METRICS:
            mv, av = m.get(k), a.get(k)
            diff = av - mv if isfin(av) and isfin(mv) and not isinstance(av, bool) else None
            paired.append(clean(dict(case=c, metric=k, mini=mv, astra=av, astra_minus_mini=diff)))
    write("paired_model_comparison.csv", paired, ["case", "metric", "mini", "astra", "astra_minus_mini"])
    print(f"{len(rows)} episode rows, {len(srows)} slot rows, ledger {len(led)} entries, {RUN.api_calls()} API calls, "
          f"${sum(e.get('cost_usd', 0) for e in led):.2f}")


if __name__ == "__main__":
    main()
