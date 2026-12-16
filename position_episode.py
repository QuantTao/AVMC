"""Position-space development episode on archived neural measurements. No retraining required."""
import argparse
import json
from pathlib import Path
from urllib.error import URLError

from jsonschema import ValidationError, validate
from replay.roles import ROOT, propose, critique, CRITIQUE, proposal_schema
from replay.train import write_json

MENU={"ridge":"Set the absolute ridge floor to 0.0001 on the current batch.",
      "resample":"Replace the batch with observations from diversified chains at the same frozen weights.",
      "stop":"Lock the current assessment."}


def run(record, out, method):
    out.mkdir(parents=True,exist_ok=False)
    data=json.loads(record.read_text())
    lookup={(r["batch"],r["absolute_ridge_floor"]):r for r in data["measurements"]}
    def observed(batch,floor):
        return {k:v for k,v in lookup[(batch,floor)].items() if k not in {"batch","absolute_ridge_floor"}}
    system={k:data["config"][k] for k in ("basis","sites","particles","J","U","chains")}
    task=("Audit a position-space neural VMC update. Decide whether the linear solve is finite and "
          "whether the observed configurations provide a nonzero update. The separate energy goal is "
          "an exact ground-energy gap at most 0.001 J per site. No checkpoint energy is observed here.")
    papers=[] if method in {"rule","pair-no-lit"} else json.loads((ROOT/"corpus/claims.json").read_text())
    batch,floor="repeated",0.
    attempts,history,final=0,[],None
    with (out/"events.jsonl").open("x") as f:
        def log(event,**fields):
            f.write(json.dumps(dict(event=event,**fields),allow_nan=False)+"\n")
        for slot in range(3):
            attempts+=1
            before=observed(batch,floor)
            context=dict(task=task,system=system,current=before,history=history,menu=MENU,
                         remaining_actions_including_this=3-slot,literature=papers)
            try:
                if method=="rule":
                    action="ridge" if before["nonfinite_solve"] else "resample" if before["distinct_states"]==1 else "stop"
                    p=dict(hypotheses=[dict(label="linear_solve",reason="Check the finite solve and ridge."),
                                       dict(label="poor_mixing",reason="Check the number of distinct states and the RHS.")],
                           action=action,evidence=f'{before["distinct_states"]} distinct configurations.',
                           prediction=("A positive floor should produce a finite update." if action=="ridge"
                                       else "A fresh batch should give a finite nonzero update."),
                           falsifier="The new report contradicts the predicted norm or finiteness.",citations=[])
                else:
                    p=propose(method,context,lambda x:log("model_call",role="proposer",**x))
                validate(p,proposal_schema(MENU))
                action=p["action"]
                log("proposal",message=p,before=before)
                if action=="ridge":
                    floor=.0001
                if action=="resample":
                    batch="resampled"
                after=observed(batch,floor)
                log("measurement",action=action,report=after)
                evidence=dict(task=task,system=system,action=action,prediction=p["prediction"],
                              falsifier=p["falsifier"],before=before,measurement=after,literature=papers)
                if method=="single":
                    evidence["proposal"]=p
                if method=="rule":
                    informative=(after["nonfinite_solve"]==0 and after["distinct_states"]>1 and
                                 (after["applied_update_norm"] or 0)>0)
                    review=dict(verdict="supported" if not after["nonfinite_solve"] else "inconclusive",
                                original_diagnosis="linear_solve",p_diagnosis=.95,
                                explanation=f'Solve nonfinite count {after["nonfinite_solve"]}, update norm {after["applied_update_norm"]}.',
                                decision="fixed" if informative else "continue",
                                p_goal=.01,claimed_energy_goal=False,p_mechanism_ok=.95 if informative else .05)
                else:
                    review=critique(method,evidence,lambda x:log("model_call",role="reviewer",**x))
                validate(review,CRITIQUE)
                final=review
                log("review",message=review)
                history.append(dict(action=action,prediction=p["prediction"],measurement=after,
                                    decision=review["decision"]))
                if action=="stop" or review["decision"]!="continue":
                    break
            except (ValueError,KeyError,IndexError,TypeError,TimeoutError,URLError,ValidationError) as exc:
                log("rejected",reason=type(exc).__name__)
    end=observed(batch,floor)
    write_json(out/"private_score.json",dict(used_slots=attempts,decision=final["decision"] if final else None,
                finite_solve=end["nonfinite_solve"]==0,distinct_states=end["distinct_states"],
                finite_nonzero_update=(end["applied_update_norm"] or 0)>0,
                energy_goal_met=None,scope="One frozen neural checkpoint; development reconstruction only."))


if __name__=="__main__":
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--record",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--method",choices=["rule","pair","single","pair-no-lit"],default="rule")
    args=ap.parse_args()
    run(args.record,args.out,args.method)
