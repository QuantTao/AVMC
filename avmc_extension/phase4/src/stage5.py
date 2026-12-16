"""Stage 5 matched policy comparison (approved 2026-11-28 by Taonga: cap 120 calls = 8 pilot + 112 main).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4.src.stage5 policies          # fixed, deterministic, random x3 (no model calls)
    .venv/bin/python -m avmc_extension.phase4.src.stage5 agent --pilot     # 1 development episode (F3, B, seed 11), <= 8 calls
    .venv/bin/python -m avmc_extension.phase4.src.stage5 agent             # 14 held-out episodes, <= 112 calls
    .venv/bin/python -m avmc_extension.phase4.src.stage5 collect           # agent_results.csv, slot_results.csv, aggregate_results.csv

Every episode folder runs/stage5/<policy>/<case>/ holds events.jsonl, trace.jsonl, slots.jsonl (per decision round) and
result.json. Finished episodes are skipped (resumable). A failed model call aborts that episode (recorded), never retried.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from .common import P4, Bar, clean, dump, isfin

OUT = P4 / "runs" / "stage5"
CAP = 120
FAMS = ("R9", "F3", "F6", "F2")


def cases():
    sel = json.loads((P4 / "results" / "qualification_selection.json").read_text())["selected"]
    return [(f, s, v) for f in FAMS for s in sel.get(f, []) for v in ("A", "B")]


def start_episode(family, seed, version, folder, cache=None):
    from .env import Episode
    from .qualify import FAMILIES, fault_spec
    import shutil
    if folder.exists():
        shutil.rmtree(folder)          # an unfinished episode restarts from scratch (deterministic)
    ep = Episode(fault_spec(family, version, seed), folder, salt=seed, solver_cache=cache)
    ep.start(0)
    ep._train(FAMILIES[family]["window"], source="history")
    ep.checkpoint("decision")
    return ep


def finish(ep, family, claim, record, folder, policy, case):
    from .evaluate import exact_eval
    from .verifier import verify_episode
    ver = verify_episode(ep, claim, family, exact_eval)
    res = dict(policy=policy, case=case, family=family, version=ep.spec0.version, seed=ep.spec0.seed, claim=claim,
               enforced=ver["enforced"], enforcement_reasons=ver["enforcement_reasons"], verdict=ver["verdict"],
               truth=ver["truth"], scoring=ver["scoring"], used=ep.used, record=record,
               n_actions=sum(1 for e in ep.events if e.get("event") == "action" and e.get("kind") not in ("train", "terminate")),
               final_spec=ep.spec.to_json(), target_changes=ep.target_changes, reinitializations=ep.reinit_count)
    dump(folder / "result.json", res)
    return res


def run_policies():
    from .policies import run_policy
    todo = []
    for i, (f, s, v) in enumerate(cases()):
        todo += [("fixed", f, s, v, None), ("deterministic", f, s, v, None)] + [("random", f, s, v, d) for d in range(3)]
    bar = Bar(len(todo), "stage5-policies")
    cache = {}
    for p, f, s, v, d in todo:
        name = f"{f}_{v}_s{s}" + ("" if d is None else f"_d{d}")
        folder = OUT / p / name
        if (folder / "result.json").exists():
            bar.update(1, name)
            continue
        ep = start_episode(f, s, v, folder, cache)
        rng = np.random.default_rng(s * 100 + FAMS.index(f) * 10 + ("AB".index(v)) * 3 + (d or 0)) if p == "random" else None
        claim, rec = run_policy(ep, p, rng)
        finish(ep, f, claim, rec, folder, p, name)
        bar.update(1, name)
    bar.close()


# --------------------------------------------------------------------------- #
def run_agent_episode(family, seed, version, folder, pilot=False):
    from . import agent as AG
    from .env import ActionError
    ep = start_episode(family, seed, version, folder)
    history, slots = [], []
    claim_prop = claim_final = None
    meta0 = dict(episode=folder.name, pilot=pilot)
    for r in range(AG.ROUNDS):
        obs_before = ep.observe()
        payload = AG.build_payload(ep, r, history)
        try:
            prop, e1 = AG.call("proposer", payload, AG.PROPOSAL, dict(meta0, round=r + 1), CAP)
            crit, e2 = AG.call("critic", AG.build_payload(ep, r, history, proposal=prop), AG.CRITIQUE, dict(meta0, round=r + 1), CAP)
        except Exception as exc:  # noqa: BLE001
            slots.append(dict(round=r + 1, error=f"{type(exc).__name__}: {exc}"[:400]))
            _write_slots(folder, slots)
            return finish(ep, family, "unresolved", dict(aborted=str(exc)[:400], slots=len(slots)), folder, "agent", folder.name) | {"aborted": True}
        slot = dict(round=r + 1, proposal=prop, critique=crit, usage=[e1.get("usage"), e2.get("usage")],
                    served_model=e1.get("served_model"), obs_step=obs_before["solver"]["step"],
                    remaining_before=obs_before["remaining"])
        last = r == AG.ROUNDS - 1
        if prop["decision"] == "declare" or last:
            claim_prop = prop["claim"] if prop["claim"] != "none" else "unresolved"
            cd = crit["claim_decision"]
            claim_final = claim_prop if cd == "continue" else cd
            order = ["unresolved", "abstain", "numerical_recovery", "physical_recovery", "converged"]
            if claim_final in order and claim_prop in order and order.index(claim_final) > order.index(claim_prop):
                claim_final = claim_prop          # the critic may lower a claim, never raise it
            slot.update(declaration=dict(proposer=claim_prop, critic=cd, final=claim_final))
            slots.append(slot)
            break
        if crit["verdict"] == "approve":
            acts, steps = prop["actions"], prop["train_steps"]
        elif crit["verdict"] == "revise":
            acts, steps = crit["revised_actions"], crit["revised_train_steps"]
        else:
            acts, steps = [], 0
        executed = []
        for a in acts:
            try:
                res = ep.act(a["name"], a.get("args") or {})
                executed.append(dict(action=a["name"], args=res["args"], kind=res["kind"], stated_semantics=a["semantics"],
                                     semantics_correct=(a["semantics"] == res["kind"]), native=res["native_to_solver"],
                                     result={k: v for k, v in res.items() if k in ("probe", "estimate", "reequilibrated", "spec_changes",
                                                                                   "state_changing", "rolled_back_to", "refused", "schedule")}))
            except (ActionError, TypeError, KeyError, ValueError) as exc:
                executed.append(dict(action=a["name"], args=a.get("args"), error=str(exc), stated_semantics=a["semantics"]))
        ep.used["rounds"] += 1
        tr = ep.act("train", {"steps": int(min(steps, max(ep.remaining()["optimizer_steps"], 0)))}) if steps and ep.remaining()["optimizer_steps"] > 0 else dict(executed=0)
        from .env import summarize
        block = [x for x in ep.trace if x["source"] == "policy"][-(tr.get("executed") or 0):] if tr.get("executed") else []
        slot.update(verdict=crit["verdict"], executed_actions=executed, trained=tr.get("executed", 0),
                    train_failure=bool(tr.get("failure")), block_summary=summarize(block) if block else None)
        slots.append(slot)
        history.append(clean(dict(round=r + 1, proposal=prop, critique=crit, executed_actions=executed,
                                  trained_steps=tr.get("executed", 0), training_failed=bool(tr.get("failure")))))
        _write_slots(folder, slots)
    _write_slots(folder, slots)
    res = finish(ep, family, claim_final or "unresolved", dict(slots=len(slots), proposer_claim=claim_prop), folder, "agent", folder.name)
    return res


def _write_slots(folder, slots):
    with (folder / "slots.jsonl").open("w") as f:
        for s in slots:
            f.write(json.dumps(clean(s), default=str) + "\n")


def run_agent(pilot):
    from . import agent as AG
    if pilot:
        todo = [("F3", 11, "B")]
        base = OUT / "agent_pilot"
    else:
        todo = cases()
        base = OUT / "agent"
    bar = Bar(len(todo), "stage5-agent")
    for f, s, v in todo:
        folder = base / f"{f}_{v}_s{s}"
        if (folder / "result.json").exists():
            bar.update(1, folder.name)
            continue
        need = 2 * AG.ROUNDS
        if AG.calls_used() + need > CAP:
            print(f"\nstop: {AG.calls_used()} calls used; another episode could exceed the approved cap {CAP}")
            break
        run_agent_episode(f, s, v, folder, pilot)
        bar.update(1, f"{folder.name} calls={AG.calls_used()}")
    bar.close()
    print(f"ledger: {AG.calls_used()} calls (cap {CAP})")


# --------------------------------------------------------------------------- #
def collect():
    from .agent import GOLD
    rows, slot_rows = [], []
    for p in sorted(OUT.glob("*/*/result.json")):
        r = json.loads(p.read_text())
        t, sc = r["truth"], r["scoring"]
        row = dict(policy=r["policy"], case=r["case"], family=r["family"], solver=r["version"], seed=r["seed"],
                   claim=r["claim"], enforced=r["enforced"], claim_class=sc["claim_class"], enforced_class=sc["enforced_class"],
                   public_highest=r["verdict"]["highest"], numerical=t["numerical_recovery"], mechanism=t["mechanism_recovered"],
                   physical=t["physical_recovery"], converged_001=t["converged"], converged_0001=t["converged_high"],
                   delta=t["delta"], E_full=t["E_full"], fidelity=t["fidelity"], attempted_steps=r["used"]["attempted"],
                   audits=r["used"]["audits"], sampler_moves=r["used"]["sampler_moves"], wall=r["used"]["wall"],
                   rounds=r["used"]["rounds"], n_actions=r["n_actions"], reinitializations=r["reinitializations"],
                   target_changes=len(r["target_changes"]), pilot=("pilot" in str(p)))
        slots = p.parent / "slots.jsonl"
        if slots.exists():
            ss = [json.loads(l) for l in slots.read_text().splitlines()]
            calls = ptok = ctok = 0
            for s in ss:
                for u in s.get("usage") or []:
                    if u:
                        calls += 1; ptok += u.get("prompt_tokens", 0); ctok += u.get("completion_tokens", 0)
                prop = s.get("proposal") or {}
                hyp = sorted(prop.get("hypotheses", []), key=lambda h: -h["probability"])
                g = GOLD.get(r["family"], {})
                top = hyp[0]["label"] if hyp else None
                ex = s.get("executed_actions") or []
                bs = s.get("block_summary") or {}
                trend = bs.get("energy_trend") or {}
                obs_dir = None
                if trend and isfin(trend.get("first_mean")) and isfin(trend.get("last_mean")):
                    dE = trend["last_mean"] - trend["first_mean"]
                    obs_dir = "decrease" if dE < -0.01 else "increase" if dE > 0.01 else "flat"
                pr = (prop.get("prediction") or {})
                slot_rows.append(clean(dict(
                    case=r["case"], policy=r["policy"], family=r["family"], solver=r["version"], seed=r["seed"], round=s["round"],
                    error=s.get("error"), decision=prop.get("decision"), top_hypothesis=top,
                    diagnosis_strict=(top in g.get("strict", ())) if top else None,
                    diagnosis_lenient=any(h["label"] in g.get("lenient", ()) and h["probability"] >= 0.2 for h in hyp) if hyp else None,
                    critic_verdict=s.get("critique", {}).get("verdict"), critic_prev_assessment=s.get("critique", {}).get("previous_prediction"),
                    actions=";".join(a["action"] for a in ex), action_errors=sum(1 for a in ex if a.get("error")),
                    semantics_errors=sum(1 for a in ex if a.get("semantics_correct") is False),
                    predicted_trend=pr.get("energy_trend"), observed_trend=obs_dir,
                    trend_correct=(pr.get("energy_trend") == obs_dir) if obs_dir and pr.get("energy_trend") not in (None, "unknown") else None,
                    predicted_failures=pr.get("expect_failed_steps"), observed_failures=s.get("train_failure"),
                    trained=s.get("trained"), declaration=json.dumps(s.get("declaration")) if s.get("declaration") else "",
                    prompt_tokens=sum((u or {}).get("prompt_tokens", 0) for u in s.get("usage") or []),
                    completion_tokens=sum((u or {}).get("completion_tokens", 0) for u in s.get("usage") or []))))
            row.update(calls=calls, prompt_tokens=ptok, completion_tokens=ctok)
        rows.append(clean(row))
    for name, data in (("agent_results.csv", rows), ("slot_results.csv", slot_rows)):
        if data:
            keys = sorted({k for d in data for k in d}, key=lambda k: list(data[0]).index(k) if k in data[0] else 999)
            with (P4 / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(data)
    agg = []
    main = [r for r in rows if not r["pilot"]]
    for pol in ("fixed", "deterministic", "random", "agent"):
        for sol in ("A", "B", "all"):
            rr = [r for r in main if r["policy"] == pol and (sol == "all" or r["solver"] == sol)]
            if not rr:
                continue
            n = len(rr)
            d = [r["delta"] for r in rr if isfin(r["delta"])]
            agg.append(dict(policy=pol, solver=sol, episodes=n,
                            physical=f"{sum(r['physical'] for r in rr)}/{n}", converged_001=f"{sum(r['converged_001'] for r in rr)}/{n}",
                            converged_0001=f"{sum(r['converged_0001'] for r in rr)}/{n}", mechanism=f"{sum(bool(r['mechanism']) for r in rr)}/{n}",
                            median_delta=float(np.median(d)) if d else None, finite_delta=f"{len(d)}/{n}",
                            correct_success=sum(r["claim_class"] == "correct_success" for r in rr),
                            false_success=sum(r["claim_class"] == "false_success" for r in rr),
                            appropriate_abstention=sum(r["claim_class"] == "appropriate_abstention" for r in rr),
                            inappropriate_abstention=sum(r["claim_class"] == "inappropriate_abstention" for r in rr),
                            attempted_steps=int(sum(r["attempted_steps"] for r in rr)), wall=float(sum(r["wall"] for r in rr)),
                            calls=int(sum(r.get("calls", 0) or 0 for r in rr)), prompt_tokens=int(sum(r.get("prompt_tokens", 0) or 0 for r in rr)),
                            completion_tokens=int(sum(r.get("completion_tokens", 0) or 0 for r in rr))))
    if agg:
        with (P4 / "aggregate_results.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(agg[0]))
            w.writeheader()
            w.writerows(agg)
    print(json.dumps(agg, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["policies", "agent", "collect"])
    ap.add_argument("--pilot", action="store_true")
    a = ap.parse_args()
    if a.cmd == "policies":
        run_policies()
    elif a.cmd == "agent":
        run_agent(a.pilot)
    else:
        collect()


if __name__ == "__main__":
    main()
