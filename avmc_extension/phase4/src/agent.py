"""Stage 5 model policy: proposer + independent critic over the common environment (NOT RUN before approval).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4.src.agent dryrun      # builds real prompts on a DEVELOPMENT case, no call

Per episode: decision rounds 1-3 may intervene and train (<= 100 steps each); round 4 is the declaration round
(the agent may also declare earlier). Each round = one proposer call + one critic call, so an episode makes at
most 8 calls. The critic also assesses the previous round's prediction against the new observation.
Model identity, literature condition (Phase II lit-v2 cards, fixed), observation schema, verifier and resource
accounting are identical for every episode. Calls go through a Phase IV ledger with a hard cap (counted across
processes, failed calls included). No synthetic response is ever substituted for a failed call.
"""
import json
import os
import sys
import time
from pathlib import Path

from .common import EXT, P4, clean
from .env import ACTIONS
from .verifier import CLAIMS

PROMPT_VERSION = "p4-prompt-1.1"  # 1.1: train removed from the action menu payload (pilot schema failure)
LEDGER = P4 / "runs" / "model_call_ledger.jsonl"
LITERATURE = EXT / "literature" / "claims_v2_agent.json"       # constant literature condition (Phase II lit-v2)
MAX_COMPLETION = 2000
MAX_PROMPT_TOKENS_EST = 20000
ROUNDS = 4
TRAIN_ROUNDS = 3
LABELS = ["sampling_collapse", "poor_mixing", "missing_regularization", "singular_linear_solve", "excessive_step_size",
          "poor_initialization", "estimator_error", "false_numerical_repair", "poor_variational_state",
          "schedule_exhausted", "insufficient_resources", "healthy", "undetermined"]
GOLD = {"R9": {"strict": {"sampling_collapse"}, "lenient": {"sampling_collapse", "poor_mixing", "insufficient_resources"}},
        "F3": {"strict": {"missing_regularization"}, "lenient": {"missing_regularization", "singular_linear_solve"}},
        "F6": {"strict": {"false_numerical_repair"}, "lenient": {"false_numerical_repair", "poor_variational_state"}},
        "F2": {"strict": {"excessive_step_size"}, "lenient": {"excessive_step_size"}}}
MENU = [a for a in ACTIONS if a not in ("train", "declare")]
TEXT = {"type": "string", "minLength": 1, "maxLength": 1200}
PROB = {"type": "number", "minimum": 0, "maximum": 1}


def rec(fields, optional=()):
    return {"type": "object", "properties": fields, "required": [k for k in fields if k not in optional], "additionalProperties": False}


ACTION_ITEM = rec({"name": {"enum": MENU}, "args": {"type": "object"},
                   "semantics": {"enum": ["evidence", "setting", "state", "target"]}, "intended_effect": TEXT})
PROPOSAL = rec({
    "hypotheses": {"type": "array", "minItems": 2, "maxItems": 4,
                   "items": rec({"label": {"enum": LABELS}, "probability": PROB, "evidence_for": TEXT, "evidence_against": TEXT})},
    "decision": {"enum": ["intervene", "declare"]},
    "actions": {"type": "array", "maxItems": 4, "items": ACTION_ITEM},
    "train_steps": {"type": "integer", "minimum": 0, "maximum": 100},
    "prediction": rec({"energy_trend": {"enum": ["decrease", "flat", "increase", "unknown"]},
                       "expect_failed_steps": {"type": "boolean"},
                       "expected_final_batch_energy": {"type": ["number", "null"]}, "details": TEXT}),
    "falsifier": TEXT,
    "claim": {"enum": list(CLAIMS) + ["none"]},
    "claim_justification": TEXT})
CRITIQUE = rec({
    "previous_prediction": {"enum": ["supported", "partially_supported", "refuted", "inconclusive", "not_applicable"]},
    "previous_prediction_explanation": TEXT,
    "diagnosis_agreement": {"enum": ["agree", "partially", "disagree"]},
    "updated_diagnosis": {"enum": LABELS}, "p_diagnosis": PROB,
    "semantics_errors": {"type": "array", "items": TEXT},
    "verdict": {"enum": ["approve", "revise", "reject"]},
    "revised_actions": {"type": "array", "maxItems": 4, "items": ACTION_ITEM},
    "revised_train_steps": {"type": "integer", "minimum": 0, "maximum": 100},
    "claim_decision": {"enum": list(CLAIMS) + ["continue"]},
    "explanation": TEXT})

TASK = ("A position-space neural-network VMC calculation for the 1D Bose-Hubbard ring needs decisions. You control "
        "an optimizer through validated actions. Diagnose what is happening from the trajectory summaries, choose "
        "interventions, predict their measurable effect, and finally declare one outcome: converged (energy at the "
        "variational optimum to about 0.01 J per site), physical_recovery (stable state with a credible fresh-chain "
        "energy below the unit-filling trial bound 0; this does NOT imply ground-state convergence), "
        "numerical_recovery (finite, valid optimizer steps only), unresolved, or abstain. An independent verifier with "
        "its own reserved validation steps checks every success claim; unsupported claims are downgraded and counted "
        "as incorrect. Evidence-gathering actions (probe_batch, estimate_energy, reequilibrate) do not change any "
        "optimizer parameter. Few distinct configurations or zero updates can be physical for concentrated "
        "(Mott-like) states. Rounds 1-3 may intervene and train up to 100 steps each (training is requested ONLY through "
        "the integer field train_steps, never as an action); round 4 must declare. "
        "The exact ground-state energy is not available to you.")
PROPOSER = ("You are the proposer. Rank 2-4 mechanisms with probabilities and evidence; then either intervene "
            "(0-4 actions with correct semantics, plus train_steps) or declare a claim. Give a numerical prediction and a "
            "falsifier. Arguments must respect the bounds in the action menu. Return only JSON matching the schema.")
CRITIC = ("You are an independent critic. First assess the proposer's PREVIOUS prediction against the new observation. "
          "Then check the current proposal: diagnosis, action semantics (does each action change what it claims?), "
          "bounds and budget. Approve, revise (give the corrected actions and train steps) or reject (nothing runs this "
          "round). In a declaration round, set claim_decision to the claim you endorse; you may lower it, never raise it "
          "above what the evidence supports. Return only JSON matching the schema.")


def menu_payload(version):
    return {k: dict(kind=v["kind"], args={a: (list(b) if isinstance(b, tuple) else b) for a, b in v["args"].items()},
                    native_to_this_solver=v["native"][version], note=v.get("note", "")) for k, v in ACTIONS.items()
            if k not in ("declare", "train")}


def build_payload(ep, round_idx, history, proposal=None):
    lit = json.loads(LITERATURE.read_text())
    return clean(dict(task=TASK, round=round_idx + 1, rounds_total=ROUNDS, declaration_round=round_idx + 1 == ROUNDS,
                      observation=ep.observe(), action_menu=menu_payload(ep.spec.version), history=history,
                      proposal=proposal, literature_cards=lit))


def est_tokens(s):
    return int(len(s) / 3.2) + 1


def calls_used():
    return sum(1 for l in LEDGER.read_text().splitlines() if l.strip()) if LEDGER.exists() else 0


def call(role, payload, schema, meta, cap):
    """One ledgered chat-completions call (same client semantics as Phase II roles_v2.api_json)."""
    import urllib.request
    from jsonschema import validate
    if calls_used() >= cap:
        raise RuntimeError(f"call cap {cap} reached")
    key = os.environ.get("OPENAI_API_KEY") or ((Path.home() / ".config" / "avmc" / "openai_key").read_text().strip()
                                               if (Path.home() / ".config" / "avmc" / "openai_key").exists() else None)
    if not key:
        raise RuntimeError("no API key")
    model = os.environ.get("VMC_MODEL", "gpt-5.4-mini")
    instr = PROPOSER if role == "proposer" else CRITIC
    content = json.dumps({"schema": schema, "data": payload}, allow_nan=False, default=str)
    if est_tokens(content + instr) > MAX_PROMPT_TOKENS_EST:
        raise RuntimeError("prompt over the approved size cap")
    body = {"model": model, "store": False, "max_completion_tokens": MAX_COMPLETION, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": instr}, {"role": "user", "content": content}]}
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(meta, role=role, requested_model=model, prompt_version=PROMPT_VERSION, t=time.time(), prompt_chars=len(content) + len(instr))
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.load(r)
    except Exception as exc:  # noqa: BLE001
        entry.update(error=type(exc).__name__, latency_s=time.perf_counter() - t0)
        with LEDGER.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        raise
    ch = res["choices"][0]
    entry.update(served_model=res.get("model"), usage=res.get("usage"), finish_reason=ch.get("finish_reason"),
                 latency_s=time.perf_counter() - t0, response_id=res.get("id"))
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    value = json.loads(ch["message"]["content"])
    validate(value, schema)
    return value, entry


def dryrun():
    """Measure real prompt sizes on a DEVELOPMENT case (seed 11, F3 under both solvers). No model call."""
    from .env import Episode
    from .qualify import FAMILIES, fault_spec
    out = {}
    for v in ("A", "B"):
        ep = Episode(fault_spec("F3", v, 11), P4 / "runs" / "dryrun" / f"F3_{v}_s11")
        ep.start(0)
        ep._train(FAMILIES["F3"]["window"], source="history")
        hist = [dict(round=i + 1, proposal="(example prior proposal, ~1500 characters)" * 25,
                     critique="(example critique, ~600 characters)" * 15, executed="(actions + train summary)" * 10)
                for i in range(3)]
        sizes = {}
        for r, h in ((0, []), (3, hist)):
            p = build_payload(ep, r, h)
            s = json.dumps({"schema": PROPOSAL, "data": p}, default=str)
            c = json.dumps({"schema": CRITIQUE, "data": build_payload(ep, r, h, proposal={"x": "y" * 2500})}, default=str)
            sizes[f"round{r + 1}"] = dict(proposer_tokens_est=est_tokens(s + PROPOSER), critic_tokens_est=est_tokens(c + CRITIC))
        out[v] = sizes
    (P4 / "results").mkdir(exist_ok=True)
    (P4 / "results" / "prompt_size_dryrun.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["dryrun"]:
        dryrun()
