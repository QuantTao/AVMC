"""Structured role messages. Only explicit, public JSON is sent to the model."""
import json
import os
from pathlib import Path
import time
import urllib.request

from jsonschema import validate

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["sampling_bias", "poor_mixing", "estimator", "update_scaling", "linear_solve",
           "sampler_independent_plateau", "representation_capacity", "wrong_sector", "healthy", "undetermined"]
PROB = {"type": "number", "minimum": 0, "maximum": 1}
TEXT = {"type": "string", "minLength": 1}
LABEL = {"enum": CLASSES}


def record(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def proposal_schema(actions):
    return record({
        "hypotheses": {"type": "array", "minItems": 2, "maxItems": 3,
                       "items": record({"label": LABEL, "reason": TEXT})},
        "action": {"enum": list(actions)}, "evidence": TEXT, "prediction": TEXT, "falsifier": TEXT,
        "citations": {"type": "array", "items": {"type": "string"}, "uniqueItems": True}})


CRITIQUE = record({"verdict": {"enum": ["supported", "refuted", "inconclusive"]},
                   "original_diagnosis": LABEL, "p_diagnosis": PROB, "explanation": TEXT,
                   "decision": {"enum": ["continue", "fixed", "healthy", "unresolved"]},
                   "p_goal": PROB, "claimed_energy_goal": {"type":"boolean"}, "p_mechanism_ok": PROB})
PROPOSER = ("You investigate a Bose-Hubbard variational calculation. Rank distinct explanations for the "
            "initial observation. Pick one permitted action. Record the expected measurement and an outcome "
            "that would weaken your explanation. Cite only relevant claim IDs provided to you. Return JSON.")
CRITIC = ("Review the public measurements as an independent scientific critic. Assess the predicted "
          "change, alternative explanations and uncertainty. Classify the original issue. Give separate "
          "probabilities for the final energy goal and for correct numerical operation. A fixed decision "
          "refers to the mechanism under test. Return JSON.")
SELF_REVIEW = ("Continue as the original proposer. Review your prediction against the measurements, "
               "classify the initial issue and specify whether to continue. Assess the final energy "
               "goal separately from the mechanism under test. Return JSON.")


class CompletionTruncated(ValueError):
    """Provider stopped at the completion-token limit before a validated decision."""


def api_json(instructions, payload, schema, log_call):
    key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("VMC_MODEL")
    if not key or not model:
        raise RuntimeError("Set OPENAI_API_KEY and VMC_MODEL for a live episode.")
    token_limit = int(os.environ.get("VMC_MAX_COMPLETION_TOKENS", "4096"))
    if token_limit < 1:
        raise ValueError("VMC_MAX_COMPLETION_TOKENS must be positive.")
    body = {"model": model, "store": False, "max_completion_tokens": token_limit,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": instructions},
                         {"role": "user", "content": json.dumps({"schema": schema, "data": payload}, allow_nan=False)}]}
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions",
                                 data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type":"application/json", "Authorization":"Bearer "+key})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            result = json.load(response)
    except Exception as exc:
        log_call({"requested_model": model, "latency_s": time.perf_counter() - start, "max_completion_tokens": token_limit, "error": type(exc).__name__})
        raise
    choice = result["choices"][0]
    reason = choice.get("finish_reason")
    log_call({"finish_reason": reason, "max_completion_tokens": token_limit,
              "requested_model": model, "served_model": result.get("model"), "usage": result.get("usage"),
              "latency_s": time.perf_counter() - start, "response_id": result.get("id")})
    if reason == "length":
        raise CompletionTruncated("Completion-token budget exhausted.")
    value = json.loads(choice["message"]["content"],
                       parse_constant=lambda value: reject_nonfinite(value))
    validate(value, schema)
    return value


def reject_nonfinite(value):
    raise ValueError("Nonfinite JSON value " + value)


def rules(report):
    balance = report.get("balance_residual")
    se = report["se"]
    gap = report["mc_minus_full"]
    if balance is not None and balance > 1e-10:
        return "use_hastings", "sampling_bias", "Measured imbalance under the target distribution."
    if balance is not None:
        return "stop", "healthy", "Transition flux passed the balance check."
    if se is not None and abs(gap) > 3 * se:
        return "audit_balance", "sampling_bias", "The sampled and full-sum energies disagree."
    return "audit_balance", "healthy", "Check proposal flux before interpreting the energy agreement."


def propose(method, payload, log_call):
    if method == "rule":
        action, label, evidence = rules(payload["current"])
        expected = {"audit_balance": "A biased reversible kernel may show unequal forward and reverse flux.",
                    "use_hastings": "The target flux residual should fall below 1e-10.",
                    "stop": "Fresh chains should remain compatible with the full-sum energy."}
        return dict(hypotheses=[dict(label=label, reason=evidence),
                                dict(label="estimator", reason="An incorrect local energy can bias the mean.")],
                    action=action, evidence=evidence, prediction=expected[action],
                    falsifier="Flux and independent-chain results contradict the prediction.", citations=[])
    p = api_json(PROPOSER, payload, proposal_schema(payload["menu"]), log_call)
    labels = [row["label"] for row in p["hypotheses"]]
    if len(set(labels)) != len(labels):
        raise ValueError("Hypotheses must be distinct.")
    if not set(p["citations"]) <= {x["id"] for x in payload["literature"]}:
        raise ValueError("Unrecognized citation.")
    return p


def critique(method, payload, log_call):
    if method == "rule":
        residual = payload["measurement"].get("balance_residual")
        passed = residual is not None and residual <= 1e-10
        intervened = payload["action"] == "use_hastings"
        diagnosis = "sampling_bias" if intervened or (residual is not None and not passed) else "healthy"
        return dict(verdict="supported" if residual is not None else "inconclusive",
                    original_diagnosis=diagnosis, p_diagnosis=0.99 if residual is not None else 0.5,
                    decision=("fixed" if intervened else "healthy") if passed else "continue",
                    p_goal=0.02, claimed_energy_goal=False, p_mechanism_ok=0.99 if passed else 0.05,
                    explanation="Assess reversibility using the measured flux residual.")
    system = SELF_REVIEW if method == "single" else CRITIC
    return api_json(system, payload, CRITIQUE, log_call)
