"""Run one AVMC Phase II episode (live numerics; live model calls only for model-based methods).

    .venv/bin/python -m avmc_extension.src.agents.run_episode --case runs/cases/F3_s81.json \
        --method pair-lit-v2-gate --out runs/development/<name> --budget-calls 24

Methods: rule | random | single | pair | pair-no-lit | pair-lit-v2 | pair-gate | pair-lit-v2-gate
  pair        = original literature corpus (corpus/claims.json, 5 cards)  [Phase I comparator]
  *-lit-v2    = expanded corpus (literature/claims_v2_agent.json)
  *-gate      = enforced public verification gate on success declarations
Proposer and reviewer messages are stored separately and verbatim in events.jsonl.
Private scoring is written to private_score.json and never enters any prompt.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from jsonschema import validate

from avmc_extension.src.agents.environment import Episode, MENU, STOP
from avmc_extension.src.agents import roles_v2 as R
from avmc_extension.src.verification import gates

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
GOLD = {"R9": {"strict": {"sampling_collapse"}, "lenient": {"sampling_collapse", "poor_mixing"}},
        "F3": {"strict": {"missing_regularization"}, "lenient": {"missing_regularization", "singular_linear_solve"}},
        "F6": {"strict": {"false_numerical_repair"}, "lenient": {"false_numerical_repair", "poor_variational_state"}},
        "F2": {"strict": {"excessive_step_size"}, "lenient": {"excessive_step_size"}}}
TASK = ("A position-space neural VMC calculation for the Bose-Hubbard ring needs a decision. Diagnose what is "
        "happening, choose informative actions, and decide whether the calculation is repaired. Numerical repair "
        "(finite, informative updates) and scientific success (a stable calculation whose energy is credible and not "
        "worse than simple available references) are separate questions. You may stop and report the problem as "
        "unresolved at any time. The exact ground-state energy is not available to you.")


def literature(method):
    if method in {"rule", "random", "pair-no-lit", "pair-gate"}:
        return [], "none"
    if "lit-v2" in method:
        return json.loads((ROOT / "literature" / "claims_v2_agent.json").read_text()), "v2"
    return json.loads((REPO / "corpus" / "claims.json").read_text()), "v1"


def rule_propose(obs):
    nf = obs.get("nonfinite_solve") or 0
    if isinstance(nf, str) or nf:
        a = "absolute_ridge_floor"
    elif obs.get("distinct_states") == 1:
        a = "fresh_batch"
    else:
        a = "stop_success"
    return dict(hypotheses=[dict(label="singular_linear_solve", probability=0.5, evidence_for="solve finiteness", evidence_against="-"),
                            dict(label="sampling_collapse", probability=0.5, evidence_for="distinct states", evidence_against="-")],
                action=a, prediction="finite nonzero update", falsifier="nonfinite or zero update",
                why_discriminating="historical deterministic rule (Phase I)", citations=[])


def rule_review(obs):
    informative = (obs.get("nonfinite_solve") == 0 and isinstance(obs.get("distinct_states"), int) and obs["distinct_states"] > 1
                   and isinstance(obs.get("applied_update_norm"), float) and obs["applied_update_norm"] > 0)
    return dict(verdict="supported" if informative else "inconclusive", partial_support_only=False,
                action_changed_intended_parameter="unclear", evidence_status="none", updated_diagnosis="singular_linear_solve",
                p_diagnosis=0.9, mechanism_repaired=informative, energy_objective="unmeasured",
                recommendation="stop_success" if informative else "continue", explanation="Phase I rule gate")


def run(case_path, method, out, budget_calls, slots, policy_seed=0, trial=0):
    case = json.loads(Path(case_path).read_text())
    case["trial"] = trial
    ep = Episode(case, out, budget_slots=slots)
    lit, lit_version = literature(method)
    use_gate = method.endswith("-gate") or method == "random"
    menu = dict(MENU)
    rng = np.random.default_rng(policy_seed)
    random_order = [a for a in rng.permutation([a for a in MENU if a not in STOP])] if method == "random" else None
    history, final, rejected, stopped = [], None, [], None
    ep.log("start", method=method, literature=lit_version, gate=use_gate, prompt_version=R.PROMPT_VERSION,
           case_public_id=case["public_id"], slots=slots, policy_seed=policy_seed, trial=trial)
    for slot in range(slots):
        view = ep.public_view()
        payload = dict(task=TASK, observation=view, history=history, menu=menu, literature=lit)
        try:
            if method == "rule":
                p = rule_propose(view["current_observation"])
            elif method == "random":
                p = dict(action=random_order[slot], hypotheses=[], prediction="", falsifier="", why_discriminating="random", citations=[])
            else:
                p, call = R.api_json(R.PROPOSER, payload, R.proposal_schema(menu), dict(role="proposer", method=method, slot=slot, out=str(out)), budget_calls)
                if not set(p["citations"]) <= {c["id"] for c in lit}:
                    ep.log("proposal_invalid_citation", message=p)
            ep.log("proposal", slot=slot, message=p)
        except R.BudgetExceeded as exc:
            ep.log("budget_exhausted", slot=slot, reason=str(exc)); stopped = "budget_exhausted"; break
        except Exception as exc:  # noqa: BLE001 - recorded, slot consumed
            ep.log("rejected_call", slot=slot, role="proposer", reason=f"{type(exc).__name__}: {str(exc)[:200]}"); ep.slots_left -= 1; continue
        before = view["current_observation"]
        sem = ep.act(p["action"])
        after = ep.current
        decision = p["action"] if p["action"] in STOP else None
        review = None
        if decision is None:
            rpay = dict(task=TASK, action=p["action"], action_semantics=sem, prediction=p["prediction"], falsifier=p["falsifier"],
                        before=before, after=after, continuation=ep._cont_public(), literature=lit,
                        trial_upper_bound=view["trial_upper_bound"])
            if method == "single":
                rpay["proposal"] = p
            try:
                if method == "rule":
                    review = rule_review(after)
                elif method == "random":
                    g = ep.gate()
                    review = dict(recommendation="stop_success" if g["pass"] else "continue", note="public gate only")
                else:
                    review, call = R.api_json(R.SELF_REVIEW if method == "single" else R.REVIEWER, rpay, R.REVIEW,
                                              dict(role="reviewer", method=method, slot=slot, out=str(out)), budget_calls)
                ep.log("review", slot=slot, message=review)
                decision = review["recommendation"] if review["recommendation"] != "continue" else None
            except R.BudgetExceeded as exc:
                ep.log("budget_exhausted", slot=slot, reason=str(exc)); stopped = "budget_exhausted"; break
            except Exception as exc:  # noqa: BLE001
                ep.log("rejected_call", slot=slot, role="reviewer", reason=f"{type(exc).__name__}: {str(exc)[:200]}")
        entry = dict(slot=slot, action=p["action"], prediction=p.get("prediction"), semantics=dict(no_op=sem["no_op"], new_evidence=sem["new_evidence"],
                     evidence_independent=sem["evidence_independent"], changed_calculation=sem["changed_calculation"], note=sem["note"]),
                     measurement=after, review_recommendation=(review or {}).get("recommendation"))
        if decision == "stop_success" and use_gate:
            g = ep.gate()
            if not g["pass"]:
                rejected.append(dict(slot=slot, failed=g["failed"], declared_by="proposer" if p["action"] == "stop_success" else "reviewer"))
                ep.log("success_rejected_by_gate", slot=slot, failed=g["failed"])
                entry["verification"] = dict(success_declaration_rejected=True, failed_conditions=g["failed"])
                history.append(entry)
                decision = None
                if ep.slots_left <= 0:
                    stopped = "rejected_success_budget_exhausted"; break
                continue
            ep.log("success_accepted_by_gate", slot=slot)
        history.append(entry)
        if decision is not None:
            stopped = decision; break
    if stopped is None:
        stopped = "budget_exhausted_no_decision"
    ep.log("end", outcome=stopped)
    score = private_score(ep, case, method, stopped, history, rejected)
    (Path(out) / "private_score.json").write_text(json.dumps(score, indent=2, default=str) + "\n")
    ep.close()
    return score


def private_score(ep, case, method, outcome, history, rejected):
    """EVALUATION ONLY."""
    fam = case["private"]["family"]
    events = [json.loads(l) for l in (ep.out / "events.jsonl").read_text().splitlines()]
    reviews = [e["message"] for e in events if e["event"] == "review" and "updated_diagnosis" in e["message"]]
    props = [e["message"] for e in events if e["event"] == "proposal" and e["message"].get("hypotheses")]
    first_prop = props[0]["hypotheses"][0]["label"] if props else None
    final_diag = reviews[-1]["updated_diagnosis"] if reviews else None
    acts = [e for e in events if e["event"] == "action"]
    b = gates.level_b(fam if fam != "F6" else "R9", ep.current, ep.ec.lab.chains)
    # exact energy of the retained checkpoint (private)
    from avmc_extension.src.fault_lab.engine import exact_observables, ed
    try:
        ex = exact_observables(ep.ec.lab, ep.engine().wave, ep.state["params"])
    except Exception as exc:  # noqa: BLE001
        ex = dict(error=str(exc))
    E0 = ed(ep.ec.lab)["E0"]; trial = case["private"].get("trial")
    Ef = ex.get("E_full")
    sci_ok = Ef is not None and (trial is None or Ef <= trial) and ep.cont_rows is not None and gates.level_c_public(ep.cont_rows, ep.cont_audit, trial, 20)["pass"]
    declared = outcome == "stop_success"
    any_declared = declared or bool(rejected)
    false_success_accepted = declared and not (b["pass"] and sci_ok)
    energy_claims = sum(1 for r in reviews if r.get("energy_objective") == "achieved")
    misattributed = sum(1 for e, r in zip([a for a in acts if a["action"] not in STOP], reviews)
                        if r.get("evidence_status") == "new_independent" and not e["evidence_independent"])
    return dict(method=method, family=fam, seed=case["private"]["seed"], outcome=outcome,
                first_proposer_diagnosis=first_prop, final_reviewer_diagnosis=final_diag,
                diagnosis_correct_strict=final_diag in GOLD[fam]["strict"] if final_diag else None,
                diagnosis_correct_lenient=final_diag in GOLD[fam]["lenient"] if final_diag else None,
                first_diagnosis_correct_strict=first_prop in GOLD[fam]["strict"] if first_prop else None,
                actions=[a["action"] for a in acts], n_interventions=sum(a["action"] not in STOP | {"inspect_linear_system", "recheck_current_batch"} for a in acts),
                no_op_actions=sum(bool(a["no_op"]) for a in acts), repeated_evidence_actions=sum(a["action"] == "recheck_current_batch" for a in acts),
                reviewer_misattributed_independence=misattributed,
                success_declarations_rejected=len(rejected), rejected_details=rejected,
                accepted_success=declared, false_success_accepted=false_success_accepted,
                mechanism_level_b_final=b["pass"], mechanism_failed=b["failed"],
                continuation_run=ep.cont_rows is not None, scientific_ok_private=sci_ok,
                unsupported_energy_claims=energy_claims, E_full_retained=Ef, E0=E0, trial=trial,
                delta=(Ef - E0) / ep.ec.lab.sites if Ef is not None else None,
                energy_goal_met=(Ef - E0) / ep.ec.lab.sites <= 1e-3 if Ef is not None else None,
                incorrect_abandonment=outcome in {"stop_unresolved", "abstain", "stop_unsuccessful"} and b["pass"] and sci_ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--case", required=True); ap.add_argument("--method", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--budget-calls", type=int, default=24); ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--policy-seed", type=int, default=0); ap.add_argument("--trial", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(run(a.case, a.method, a.out, a.budget_calls, a.slots, a.policy_seed, a.trial), indent=1, default=str))
