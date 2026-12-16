"""Read-only extraction from Phase II records (no numerics, no model calls).

    .venv/bin/python -m avmc_extension.numerical_budget.src.records

Writes
  results/episode_budget_audit.csv     every held-out episode: actions, optimizer steps actually run, restarts
  agent_branch_selection.json          frozen BEFORE any extended run: the settings each model agent ended with,
                                       the checkpoint it would continue from, deduplicated with provenance
Phase II files are only read. The selection file records its own SHA-256 and creation time; budget.py refuses
to run if the selection file changes afterwards.
"""
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path

EXT = Path(__file__).resolve().parents[2]
NB = EXT / "numerical_budget"
HELD = EXT / "runs" / "heldout"
CASES = EXT / "runs" / "cases"
MODEL_METHODS = {"single", "pair", "pair-gate", "pair-no-lit", "pair-lit-v2", "pair-lit-v2-gate"}
SETTING_ACTIONS = {"restore_trace_ridge", "absolute_ridge_floor", "pinv_solve", "reduce_learning_rate", "trust_region",
                   "revert_step_normalization"}


def canon(o):
    if isinstance(o, float):
        return float(f"{o:.12g}")
    if isinstance(o, dict):
        return {k: canon(v) for k, v in sorted(o.items())}
    if isinstance(o, list):
        return [canon(v) for v in o]
    return o


def cases():
    idx = json.loads((CASES / "PRIVATE_index.json").read_text())
    out = {}
    for r in idx:
        if r.get("case") and r["split"] == "reserved":
            c = json.loads((CASES / f"{r['case']}.json").read_text())
            out[r["case"]] = dict(case=r["case"], family=r["family"], seed=r["seed"], decision_step=c["decision_step"],
                                  ext_config=c["ext_config"], run_folder=c["run_folder"])
    return out


def episode(folder, case):
    ev = [json.loads(l) for l in (folder / "events.jsonl").read_text().splitlines()]
    start = ev[0]
    end = [e for e in ev if e["event"] == "end"]
    acts = [e for e in ev if e["event"] == "action"]
    seq, restarts, conts, settings_after_cont = [], [], [], False
    step_now = case["decision_step"]
    for a in acts:
        seq.append(a["action"])
        note = a.get("note") or ""
        if a["action"] == "restart_from_valid_checkpoint" and note.startswith("restored checkpoint of step"):
            step_now = int(note.split("step")[1].split(";")[0])
            restarts.append(step_now)
        if a["action"] == "continue_training":
            conts.append(note)
        if a["action"] in SETTING_ACTIONS and conts:
            settings_after_cont = True
    cont_steps = []
    for d in sorted(folder.glob("cont_*")):
        info = json.loads((d / "run.json").read_text())
        cont_steps.append(dict(folder=d.name, start_step=info["start_step"], executed=info["steps_executed"],
                               failure_step=(info["failure"] or {}).get("step")))
    final_ec = json.loads((folder / "final_ext_config.json").read_text())
    final_state = json.loads((folder / "final_state.json").read_text())
    score = json.loads((folder / "private_score.json").read_text())
    return dict(episode=folder.name, case=case["case"], family=case["family"], seed=case["seed"], method=start["method"],
                literature=start.get("literature"), gate=start.get("gate"), actions=seq,
                outcome=(end[0].get("outcome") if end else None), restarts=restarts, continuation_runs=cont_steps,
                optimizer_steps_in_episode=sum(c["executed"] for c in cont_steps),
                pre_decision_steps=case["decision_step"],
                # steps ever executed on this trajectory (pre-decision fit + every continuation, incl. discarded ones)
                cumulative_optimizer_steps=case["decision_step"] + sum(c["executed"] for c in cont_steps),
                final_step=final_state["step"], settings_changed_after_continuation=settings_after_cont,
                final_ext_config=final_ec, phase2_E_full_retained=score.get("E_full_retained"),
                phase2_delta=score.get("delta"), phase2_scientific_ok=score.get("scientific_ok_private"),
                phase2_mechanism_b=score.get("mechanism_level_b_final"), phase2_accepted_success=score.get("accepted_success"))


def main():
    cs = cases()
    eps = []
    for folder in sorted(HELD.glob("*_t0")):
        cid = folder.name.split("_")[0]
        if cid in cs:
            eps.append(episode(folder, cs[cid]))
    # ---- Stage 1 table: every held-out episode ----
    out = NB / "results" / "episode_budget_audit.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["episode", "family", "seed", "method", "outcome", "actions", "pre_decision_steps", "restarts",
            "optimizer_steps_in_episode", "cumulative_optimizer_steps", "final_step",  # final_step = steps embodied in retained weights
            "continuation_runs",
            "settings_changed_after_continuation", "phase2_E_full_retained", "phase2_delta", "phase2_scientific_ok"]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for e in eps:
            w.writerow({k: (json.dumps(e[k]) if isinstance(e[k], (list, dict)) else e[k]) for k in cols})
    print(f"wrote {out} ({len(eps)} episodes)")
    # ---- Agent branch selection (model agents only), frozen before extended outcomes exist ----
    sel_file = NB / "agent_branch_selection.json"
    if sel_file.exists():
        print(f"{sel_file.name} already frozen; not rewritten"); return
    groups = {}
    for e in eps:
        if e["method"] not in MODEL_METHODS:
            continue
        start = e["restarts"][-1] if e["restarts"] else cs[e["case"]]["decision_step"]
        ec = canon(e["final_ext_config"])
        sig = hashlib.sha256(json.dumps(dict(case=e["case"], start=start, ec=ec), sort_keys=True).encode()).hexdigest()[:12]
        base = canon(dict(dict(arch="bosontransformer", rediversify=False), **cs[e["case"]]["ext_config"]))  # Phase II defaults for keys added after the case files were frozen
        changed = sorted({f"lab.{k}" for k in ec["lab"] if ec["lab"][k] != base["lab"].get(k)} |
                         {k for k in ec if k != "lab" and ec[k] != base.get(k)})
        g = groups.setdefault(sig, dict(signature=sig, case=e["case"], family=e["family"], seed=e["seed"], start_step=start,
                                        start_kind="restart_checkpoint" if e["restarts"] else "decision_checkpoint",
                                        settings_changed_vs_case=changed, ext_config=ec, episodes=[]))
        g["episodes"].append(dict(episode=e["episode"], method=e["method"], actions=e["actions"], outcome=e["outcome"],
                                  phase2_optimizer_steps=e["optimizer_steps_in_episode"],
                                  settings_changed_after_continuation=e["settings_changed_after_continuation"]))
    body = dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                rule=("Every held-out model-agent episode (methods single, pair, pair-gate, pair-no-lit, pair-lit-v2, "
                      "pair-lit-v2-gate; 48 episodes) is mapped to the settings it ended with (final_ext_config.json) and "
                      "the checkpoint it would continue from (its last restart_from_valid_checkpoint target, else the case "
                      "decision checkpoint). Identical (case, start checkpoint, settings) are one branch; all source "
                      "episodes are kept as provenance. All distinct branches are selected (none dropped), so no "
                      "outcome-dependent choice is possible. Built only from Phase II records before any Phase III "
                      "extended run. Deterministic and random baselines are not 'agent' branches."),
                n_episodes=sum(len(g["episodes"]) for g in groups.values()), n_branches=len(groups),
                branches=sorted(groups.values(), key=lambda g: (g["family"], g["seed"], g["signature"])))
    raw = json.dumps(body, indent=2, sort_keys=True)
    body["sha256_of_body"] = hashlib.sha256(raw.encode()).hexdigest()
    sel_file.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    print(f"froze {sel_file.name}: {body['n_episodes']} episodes -> {body['n_branches']} distinct branches")
    for g in body["branches"]:
        print(f"  {g['family']} {g['seed']} start={g['start_step']:>2} changed={g['settings_changed_vs_case']} "
              f"n={len(g['episodes'])} {[x['method'] for x in g['episodes']]}")


if __name__ == "__main__":
    main()
