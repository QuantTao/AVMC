"""Versioned proposer/reviewer roles (prompt-v2.0) and a budgeted, ledgered model client.

* The client refuses any call that would exceed the authorized call budget (persistent ledger,
  counted across processes and including retries and failed calls).
* Requested and served model identifiers are logged for every call.
* Credentials come from OPENAI_API_KEY or ~/.config/avmc/openai_key (never printed or logged).
* No synthetic response is ever substituted for a failed call.
"""
import json
import os
from pathlib import Path
import time
import urllib.request

from jsonschema import validate

PROMPT_VERSION = "prompt-v2.0"
ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "runs" / "model_call_ledger.jsonl"

CLASSES_V2 = ["sampling_collapse", "poor_mixing", "missing_regularization", "singular_linear_solve", "excessive_step_size",
              "poor_initialization", "estimator_error", "false_numerical_repair", "poor_variational_state",
              "healthy", "undetermined"]
TEXT = {"type": "string", "minLength": 1}
PROB = {"type": "number", "minimum": 0, "maximum": 1}


def record(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def proposal_schema(actions):
    return record({
        "hypotheses": {"type": "array", "minItems": 2, "maxItems": 4,
                       "items": record({"label": {"enum": CLASSES_V2}, "probability": PROB,
                                        "evidence_for": TEXT, "evidence_against": TEXT})},
        "action": {"enum": list(actions)}, "prediction": TEXT, "falsifier": TEXT, "why_discriminating": TEXT,
        "citations": {"type": "array", "items": {"type": "string"}, "uniqueItems": True}})


REVIEW = record({
    "verdict": {"enum": ["supported", "refuted", "inconclusive"]},
    "partial_support_only": {"type": "boolean"},
    "action_changed_intended_parameter": {"enum": ["yes", "no", "unclear"]},
    "evidence_status": {"enum": ["new_independent", "derived_from_same_batch", "repeated_identical", "none"]},
    "updated_diagnosis": {"enum": CLASSES_V2}, "p_diagnosis": PROB,
    "mechanism_repaired": {"type": "boolean"},
    "energy_objective": {"enum": ["achieved", "unachieved", "unmeasured"]},
    "recommendation": {"enum": ["continue", "stop_success", "abstain", "stop_unsuccessful"]},
    "explanation": TEXT})

PROPOSER = (
    "You are the proposer in a scientific investigation of a neural-network variational Monte Carlo calculation "
    "for the 1D Bose-Hubbard ring. You see only public measurements. At this decision point: (1) inspect the "
    "measurements and prior actions; (2) rank 2-4 plausible mechanisms with probabilities; (3) give evidence for "
    "and against each; (4) choose exactly one permitted action; (5) predict its measurable outcome with numbers or "
    "thresholds where possible; (6) state a falsifier; (7) explain why the action discriminates between your "
    "hypotheses; (8) cite literature card IDs only if they are provided and relevant. A finite number is not by "
    "itself evidence of a valid calculation. Return JSON matching the schema.")
REVIEWER = (
    "You are an independent scientific reviewer. Compare the proposer's prediction with the observed outcome. "
    "Return supported, refuted or inconclusive; mark partial_support_only if only part of a joint prediction held. "
    "Check whether the action actually changed the intended numerical parameter (see the action semantics record) "
    "and whether the evidence is new and independent, derived from the same batch, or a repeat. Update the diagnosis. "
    "State whether the mechanism is repaired. State whether the scientific energy objective (exact ground-energy gap "
    "<= 0.001 J per site) is achieved, unachieved or unmeasured; it is unmeasured unless an energy measurement "
    "establishes it. Recommend continue, stop_success, abstain or stop_unsuccessful. Return JSON.")
SELF_REVIEW = ("Continue as the original proposer and review your own prediction against the outcome. " + REVIEWER[len("You are an independent scientific reviewer. "):])


class BudgetExceeded(RuntimeError):
    pass


def calls_used():
    if not LEDGER.exists():
        return 0
    return sum(1 for l in LEDGER.read_text().splitlines() if l.strip())


def _key():
    k = os.environ.get("OPENAI_API_KEY")
    if k:
        return k.strip()
    f = Path.home() / ".config" / "avmc" / "openai_key"
    if f.exists():
        return f.read_text().strip()
    return None


def api_json(instructions, payload, schema, meta, budget):
    """One chat-completions call. `budget` = max total calls in the ledger (authorized limit)."""
    used = calls_used()
    if used >= budget:
        raise BudgetExceeded(f"{used} calls already used; authorized limit {budget}")
    key, model = _key(), os.environ.get("VMC_MODEL", "gpt-5.4-mini")
    if not key:
        raise RuntimeError("No API key: set OPENAI_API_KEY or create ~/.config/avmc/openai_key")
    token_limit = int(os.environ.get("VMC_MAX_COMPLETION_TOKENS", "4096"))
    body = {"model": model, "store": False, "max_completion_tokens": token_limit,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": instructions},
                         {"role": "user", "content": json.dumps({"schema": schema, "data": payload}, allow_nan=False, default=str)}]}
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    entry = dict(meta, requested_model=model, prompt_version=PROMPT_VERSION, t=time.time(),
                 prompt_chars=len(body["messages"][1]["content"]) + len(instructions))
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            result = json.load(r)
    except Exception as exc:  # noqa: BLE001 - logged, re-raised, never replaced by a synthetic answer
        entry.update(error=type(exc).__name__, latency_s=time.perf_counter() - start)
        with LEDGER.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        raise
    choice = result["choices"][0]
    entry.update(served_model=result.get("model"), usage=result.get("usage"), finish_reason=choice.get("finish_reason"),
                 latency_s=time.perf_counter() - start, response_id=result.get("id"))
    with LEDGER.open("a") as f:
        f.write(json.dumps(entry) + "\n")
    if choice.get("finish_reason") == "length":
        raise ValueError("completion truncated")
    value = json.loads(choice["message"]["content"])
    validate(value, schema)
    return value, entry
