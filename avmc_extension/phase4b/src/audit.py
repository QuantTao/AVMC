"""Phase IV-B publication audit of existing Phase II-IV raw records (read-only; system python3 is enough).

    cd ~/Downloads/vmc_replay
    python3 avmc_extension/phase4b/src/audit.py        # -> phase4b/results/publication_audit.json

Nothing historical is modified. Each item records what the record says, what was claimed, and any discrepancy.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

P4B = Path(__file__).resolve().parents[1]
EXT = P4B.parent
P3 = EXT / "numerical_budget"
P4 = EXT / "phase4"


def rd(p):
    return list(csv.DictReader(open(p)))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def phase3():
    ag = rd(P3 / "agent_counterfactuals.csv")
    rs = rd(P3 / "recovery_summary.csv")
    ck = rd(P3 / "checkpoint_results.csv")
    out = {}
    cfgs = ["C32_short", "C32_ext", "C256_short", "C256_ext"]
    per = {}
    for c in cfgs:
        phys = [r for r in ag if r[f"{c}_physical_k500"] == "True"]
        loose = [r for r in ag if fl(r[f"{c}_delta_k500"]) is not None and fl(r[f"{c}_delta_k500"]) <= 0.01]
        per[c] = dict(physical_k500=f"{len(phys)}/{len(ag)}", physical_by_family=dict(Counter(r["family"] for r in phys)),
                      delta_le_001_k500=f"{len(loose)}/{len(ag)}", loose_by_family=dict(Counter(r["family"] for r in loose)),
                      distinct_branches_behind_physical=len({r[f"{c}_branch"] for r in phys}),
                      distinct_branches_behind_loose=len({r[f"{c}_branch"] for r in loose}),
                      loose_branches=sorted({r[f"{c}_branch"] for r in loose}))
    out["agent_counterfactual_aggregation"] = dict(
        claim="provisional 34/48 counterfactual aggregation",
        records=per,
        any_config_physical=f"{sum(any(r[f'{c}_physical_k500'] == 'True' for c in cfgs) for r in ag)}/{len(ag)}",
        finding="No Phase III file contains 34/48. The raw per-episode record gives 36/48 physical recovery at k = 500 "
                "(256 chains, extended schedule: F3 12, F6 12, R9 12, F2 0) and 12/48 at <= 0.01 J/site (all F3). These are "
                "episode-level counts: the 36 episodes collapse onto a few distinct trajectories (see distinct_branches_*), "
                "because 8 of the 15 agent branches were identical to the untreated continuation.",
        discrepancy="34/48 cannot be reproduced from the records; use 36/48 (episodes) and report the distinct-trajectory count")
    reach = [r for r in rs if r["first_k_converged_loose"] not in ("", "None")]
    loose_ck = [r for r in ck if fl(r["delta"]) is not None and fl(r["delta"]) <= 0.01]
    out["distinct_trajectories_reaching_001"] = dict(
        branches=len(reach), of=len(rs), by_family_kind={f"{a}/{b}": n for (a, b), n in Counter((r["family"], r["kind"]) for r in reach).items()},
        by_chains_schedule={f"{a}/{b}": n for (a, b), n in Counter((r["chains"], r["schedule"]) for r in reach).items()},
        branch_checkpoints_le_001=len(loose_ck),
        branch_checkpoints_le_001_branches=len({r["branch_id"] for r in loose_ck}),
        note="A branch is a distinct (start checkpoint, settings, chains, schedule) trajectory after deduplication.")
    out["denominators"] = dict(
        arm_labels_before_dedup=180, unique_branches=len(rs), by_chains_schedule={f"{a}/{b}": n for (a, b), n in
                                                                                  Counter((r["chains"], r["schedule"]) for r in rs).items()},
        checkpoint_rows=len(ck), checkpoint_rows_by_k=dict(sorted(Counter(r["k"] for r in ck).items(), key=lambda t: int(t[0]))),
        terminated_branches=sum(r["terminated"] == "True" for r in rs),
        agent_episodes=len(ag), agent_episode_branches=len({r["C256_ext_branch"] for r in ag}),
        note="Checkpoint denominators shrink with k because short-schedule branches end early and terminated branches stop.")
    return out


def f6_definitions():
    return dict(
        phase2="gates.level_b('F6') is a pass-through: the F6 mechanism condition defers to level_c_public (sustained stability "
               "below the public trial bound), i.e. mechanism == public physical recovery (src/verification/gates.py:82-84).",
        phase3="numerical_budget/src/budget.py:298-301 scores F6 with the R9 informative-update rule (fb = 'R9'): last batch has >1 "
               "distinct configuration and a nonzero applied update. It does NOT require the SD normalization to be removed "
               "or the energy to fall below the bound (protocol text: 'F6 uses the R9 informative-update rule').",
        phase4="phase4/src/verifier.py mechanism(): F6 recovered iff sd_normalize is None AND private physical recovery.",
        discrepancy="Three different F6 mechanism definitions across phases. Phase III's is the weakest (an untreated F6 branch "
                    "that still normalizes by SD can count as mechanism-recovered); Phase II's and IV's both require physical "
                    "recovery. F6 failed Phase IV qualification, so the Phase IV definition never entered a reported count.")


def phase2_f2():
    rows = [r for r in rd(EXT / "results" / "episode_results.csv") if r["split"] == "heldout"]
    f2 = [r for r in rows if r["family"] == "F2"]
    model = [r for r in f2 if r["method"] not in ("rule", "random")]
    rnd = [r for r in f2 if r["method"] == "random"]
    rule = [r for r in f2 if r["method"] == "rule"]
    ok = lambda rr: sum(r["scientific_ok_private"] == "True" for r in rr)
    return dict(
        claim="reports/extension_results.md finding 6: 'F2 was unrecoverable for everyone (0/48 model, 0/16 random, 0/8 rule)'",
        records=dict(model=f"{ok(model)}/{len(model)}", random=f"{ok(rnd)}/{len(rnd)}", rule=f"{ok(rule)}/{len(rule)}"),
        discrepancy="The model (48) and rule (8) denominators are the all-family totals. F2 alone had 2 held-out cases: "
                    f"{len(model)} model, {len(rnd)} random and {len(rule)} rule episodes. The conclusion (0 recoveries) is unchanged.")


def phase4_accounting():
    ag = [json.loads((p / "result.json").read_text()) for p in sorted((P4 / "runs/stage5/agent").iterdir())]
    de = [json.loads((p / "result.json").read_text()) for p in sorted((P4 / "runs/stage5/deterministic").iterdir())]
    prov = {r["case"]: r for r in rd(P4B / "checkpoint_provenance.csv")} if (P4B / "checkpoint_provenance.csv").exists() else {}
    agent = dict(mean_attempted=sum(r["used"]["attempted"] for r in ag) / len(ag),
                 attempted_per_case={r["case"]: r["used"]["attempted"] for r in ag},
                 history_included={c: int(p["history_steps_attempted"]) for c, p in prov.items()},
                 agent_training_only_mean=(sum(int(p["agent_steps_attempted"]) for p in prov.values()) / len(prov)) if prov else None,
                 successful_mean=(sum(int(p["successful_total"]) for p in prov.values()) / len(prov)) if prov else None,
                 used_steps_counter_always_zero=all(r["used"]["steps"] == 0 for r in ag))
    det = dict(mean_attempted=sum(r["used"]["attempted"] for r in de) / len(de))
    pre_post = {c: dict(delta_pre=fl(p["delta_pre"]), delta_post=fl(p["delta_post"]), E_pre=fl(p["E_pre"]), E_post=fl(p["E_post"]))
                for c, p in prov.items() if fl(p["delta_post"]) is not None}
    return dict(
        definitions="env.used['attempted'] counts optimizer-step rows (a failed step counts once; retries inside a step are "
                    "separate 'attempts'); it INCLUDES the fault-history steps (F3: 1, F2: 3) and EXCLUDES the verifier's 40 "
                    "validation steps. used['steps'] is never incremented (always 0) and must not be cited.",
        agent=agent, deterministic=det, verifier_steps_per_episode=40,
        verifier_effect_agent=pre_post,
        finding="Every Phase IV truth value (delta, physical, converged, mechanism) is measured AFTER the verifier's own 40-step "
                "continuation, which is more training than the agent did itself (mean 18 attempted steps incl. history). For the "
                "agent this matters: see verifier_effect_agent (exact energies before vs after verification).")


def critic():
    rows = [r for r in rd(P4 / "slot_results.csv") if r["policy"] == "agent" and not r["case"].endswith("_s11")]
    by = defaultdict(list)
    for r in rows:
        by[r["case"]].append(r)
    c = Counter()
    wrong = []
    for case, rr in by.items():
        rr.sort(key=lambda r: int(r["round"]))
        for a, b in zip(rr, rr[1:]):
            if a["trained"] in ("", "0"):
                continue
            fw = a["predicted_failures"] not in ("",) and a["observed_failures"] not in ("",) and a["predicted_failures"] != a["observed_failures"]
            tw = a["trend_correct"] == "False"
            k = "prediction_wrong" if (fw or tw) else "prediction_correct"
            c[(k, b["critic_prev_assessment"])] += 1
            if fw or tw:
                wrong.append(dict(case=case, round=int(a["round"]), predicted_failures=a["predicted_failures"],
                                  observed_failures=a["observed_failures"], next_round_critic=b["critic_prev_assessment"]))
    return dict(held_out_rounds=len(rows), assessments=dict(Counter(r["critic_prev_assessment"] for r in rows)),
                cross_tab={f"{a}|{b}": n for (a, b), n in c.items()}, demonstrably_failed=wrong,
                finding=f"The critic marked the previous prediction 'supported' in {c[('prediction_wrong', 'supported')]} of "
                        f"{sum(n for (a, _), n in c.items() if a == 'prediction_wrong')} rounds where that prediction was demonstrably "
                        "wrong (all F2: predicted no failed steps, the block failed at its first step). It never answered 'refuted'.")


def recipe_dependency():
    return dict(
        qualification_Q3="phase4/src/qualify.py oracle(): a case qualifies only if a known repair reaches private physical recovery "
                         "within 3 x 100 steps. F2 oracle = set_lr(native) + set_step_cap(0.5) + reinitialize + set_schedule(300, "
                         "restart); F3 oracle = set_ridge(native shift).",
        deterministic_policy="phase4/src/policies.py deterministic_actions(): on F2 it applies set_lr(native) + set_step_cap(0.5) + "
                             "reinitialize + set_schedule(300, restart) (identical to the F2 oracle); on F3 it applies set_ridge(shift) "
                             "+ set_ridge(abs_ridge 1e-4) (the F3 oracle plus an absolute floor).",
        finding="Case qualification selected exactly the cases that the deterministic recipe (or a near-identical one) can solve. "
                "The deterministic policy's 14/14 is therefore partly guaranteed by construction and is an upper reference, "
                "not an independent competitor. The agent was not given this recipe.")


def main():
    out = dict(phase3=phase3(), f6_mechanism_definitions=f6_definitions(), phase2_f2_denominator=phase2_f2(),
               phase4_step_accounting=phase4_accounting(), critic_vs_failed_predictions=critic(),
               recipe_qualification_dependency=recipe_dependency(),
               sweep_count_note="Earlier open item: 36+264+86 = 386 runs vs reported 382; results/sweep_reconciliation.json "
                                "records 386 archive dirs/CSV rows and 382 audited (unchanged here).")
    (P4B / "results").mkdir(exist_ok=True)
    (P4B / "results" / "publication_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
