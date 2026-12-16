"""AVMC Phase V: stronger-model sensitivity experiment (retrospective, exploratory).

Re-runs the Phase IV proposer + critic agent on the four matched seed-2311 cases (F3/F2 x VMC-A/VMC-B) with
gpt-6.2-astra (reasoning_effort=high) for BOTH roles. Everything else is the Phase IV protocol, imported read-only
from avmc_extension/phase4/src (prompts, schemas, literature v2 cards, solver presets, action menu, budgets,
verifier, private ED scoring, thresholds). Phase V only writes under avmc_extension/phase5/.

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase5.src.p5 audit       # historical mini reasoning-effort audit (no calls)
    .venv/bin/python -m avmc_extension.phase5.src.p5 repro       # reproduce the 4 qualified fault states (no calls)
    .venv/bin/python -m avmc_extension.phase5.src.p5 freeze      # write protocol.json (+ sha) and the cost estimate
    .venv/bin/python -m avmc_extension.phase5.src.p5 check       # FREE: GET /v1/models/gpt-6.2-astra (needs the key)
    .venv/bin/python -m avmc_extension.phase5.src.p5 run --approved   # PAID: <= 32 calls; refuses without approval
    .venv/bin/python -m avmc_extension.phase5.src.p5 collect     # CSVs + paired comparison (no calls)
    python3 avmc_extension/phase5/src/report5.py                 # figures + final_phase5_report.md (system python)
"""
import argparse
import csv
import json
import os
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from avmc_extension.phase4.src import agent as AG
from avmc_extension.phase4.src import stage5 as S5
from avmc_extension.phase4.src.common import EXT, P4, ROOT, Bar, clean, dump, isfin, sha, sha_file, verify_sources

P5 = EXT / "phase5"
RUNS = P5 / "runs"
CK = P5 / "checkpoints"
RES = P5 / "results"
LEDGER = P5 / "model_call_ledger.jsonl"
RAW = RUNS / "raw_responses"
OLD = P4 / "runs" / "stage5" / "agent"           # historical mini episodes (read only)
P4B = EXT / "phase4b"

CASES = [("F3", 2311, "A"), ("F3", 2311, "B"), ("F2", 2311, "A"), ("F2", 2311, "B")]
CAP = 32

MODEL = "gpt-6.2-astra"
EFFORT = "high"
# Compatibility changes (documented in protocol.json -> api_compatibility):
MAX_COMPLETION_P5 = 32000     # Phase IV used 2000; with reasoning, max_completion_tokens also bounds hidden reasoning tokens
TIMEOUT_P5 = 600              # Phase IV used 180 s; high-effort reasoning calls take longer
PRICES = {  # USD per 1M tokens, standard tier (OpenAI pricing pages, checked 2026-12-07)
    "gpt-6.2-astra": dict(input=8.00, cached=0.40, output=40.00),
    "gpt-5.4-mini": dict(input=0.75, cached=0.075, output=4.50)}

# Phase IV files whose bytes define the controlled protocol (hashes frozen in protocol.json)
FROZEN_FILES = ["phase4/src/agent.py", "phase4/src/env.py", "phase4/src/stage5.py", "phase4/src/verifier.py",
                "phase4/src/evaluate.py", "phase4/src/solver.py", "phase4/src/qualify.py", "phase4/src/common.py",
                "phase4/src/policies.py", "literature/claims_v2_agent.json", "phase4/results/qualification_selection.json",
                "phase4/results/verifier_tau.json", "phase4/protocol.json"]


def cname(f, s, v):
    return f"{f}_{v}_s{s}"


def jl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def cost(model, usage):
    if not usage:
        return 0.0
    pr = PRICES[model.split("-20")[0] if model not in PRICES else model]
    p = usage.get("prompt_tokens", 0)
    c = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    o = usage.get("completion_tokens", 0)
    return ((p - c) * pr["input"] + c * pr["cached"] + o * pr["output"]) / 1e6


# --------------------------------------------------------------------------- progress
STAGES = ["audit", "repro", "freeze", "check", "approval", "run", "collect", "report"]


def progress(stage, status, **info):
    p = P5 / "progress.json"
    d = json.loads(p.read_text()) if p.exists() else dict(phase="AVMC Phase V", stages={s: dict(status="pending") for s in STAGES})
    d["stages"][stage] = dict(status=status, updated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), **info)
    d["calls_used"] = calls_used()
    d["call_cap"] = CAP
    d["cost_usd"] = round(sum(e.get("cost_usd", 0) for e in jl(LEDGER)), 4)
    dump(p, d)
    done = sum(1 for s in STAGES if d["stages"][s]["status"] == "done")
    bar = "#" * int(30 * done / len(STAGES)) + "-" * (30 - int(30 * done / len(STAGES)))
    lines = ["# AVMC Phase V progress", "", f"`[{bar}] {done}/{len(STAGES)} stages`", "",
             f"Model calls: {d['calls_used']}/{CAP}  ·  cost so far: ${d['cost_usd']:.2f}", "",
             "| stage | status | updated | notes |", "|---|---|---|---|"]
    for s in STAGES:
        st = d["stages"][s]
        note = "; ".join(f"{k}={v}" for k, v in st.items() if k not in ("status", "updated"))
        lines.append(f"| {s} | {st['status']} | {st.get('updated', '')} | {note[:200]} |")
    (P5 / "PROGRESS.md").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- audit
def audit():
    """What reasoning effort did the historical gpt-5.4-mini agent actually run at?"""
    led = jl(P4 / "runs" / "model_call_ledger.jsonl")
    src = (P4 / "src" / "agent.py").read_text()
    rt = [((e.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") for e in led]
    per_case = {}
    for f, s, v in CASES:
        c = cname(f, s, v)
        es = [e for e in led if e.get("episode") == c and not e.get("pilot")]
        per_case[c] = dict(calls=len(es), prompt_tokens=sum(e["usage"]["prompt_tokens"] for e in es if e.get("usage")),
                           completion_tokens=sum(e["usage"]["completion_tokens"] for e in es if e.get("usage")),
                           reasoning_tokens=sum(((e.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) for e in es),
                           cost_usd=round(sum(cost("gpt-5.4-mini", e.get("usage")) for e in es), 4))
    out = dict(
        historical_requested_model=sorted({e.get("requested_model") for e in led}),
        historical_served_model=sorted({str(e.get("served_model")) for e in led}),
        reasoning_effort_parameter_sent=("reasoning" in src.split("body = ")[1].split("\n")[0]),
        request_body_fields=["model", "store", "max_completion_tokens", "response_format", "messages"],
        endpoint="v1/chat/completions",
        max_completion_tokens=AG.MAX_COMPLETION,
        calls=len(led), reasoning_tokens_reported=dict(zero=sum(1 for x in rt if x == 0), nonzero=sum(1 for x in rt if x), missing=sum(1 for x in rt if x is None)),
        finish_reasons=sorted({str(e.get("finish_reason")) for e in led}),
        documented_default="gpt-5.4-mini: reasoning.effort supports none (default), low, medium, high, xhigh (OpenAI model page)",
        conclusion=("Phase IV never set reasoning_effort, so gpt-5.4-mini ran at its API default (none). All 87 ledgered calls "
                    "report 0 reasoning tokens, consistent with no hidden reasoning. The historical comparison arm is therefore "
                    "'mini, effort=none' and Phase V changes TWO things at once: model capability and reasoning effort."),
        matched_cases=per_case)
    dump(RES / "mini_reasoning_audit.json", out)
    progress("audit", "done", reasoning_tokens_nonzero=out["reasoning_tokens_reported"]["nonzero"])
    print(json.dumps(out, indent=1))


# --------------------------------------------------------------------------- episode plumbing
def make_episode_class():
    from avmc_extension.phase4.src.env import Episode

    class P5Episode(Episode):
        """Phase IV Episode, unchanged in semantics. Additions: (1) every in-memory checkpoint and every post-action state
        is also written to disk (weights, chains, PRNG key, schedule/lr_scale = complete optimizer state, spec);
        (2) the fresh-chain evidence stream is keyed to the Phase IV episode path, so estimates use the same seeds."""
        seed_folder = None
        n_saved = 0

        def checkpoint(self, name=None):
            name = super().checkpoint(name)
            self.persist(f"ckpt_{name}")
            return name

        def persist(self, tag):
            if self.state is None:
                return None
            self.n_saved += 1
            p = CK / self.folder.parent.name / self.folder.name / f"{self.n_saved:03d}_{tag}.npz"
            h = self.sv.save(self.state, p)
            with (self.folder / "checkpoints.jsonl").open("a") as f:
                f.write(json.dumps(clean(dict(tag=tag, path=os.path.relpath(p, P5), params_sha256=h, step=self.state["step"],
                                              used=dict(self.used), reinit_count=self.reinit_count))) + "\n")
            return h

        def act(self, name, args=None):
            res = super().act(name, args)
            if res.get("kind") in ("train", "state", "target", "setting"):
                self.persist(f"after_{name}")
            return res

        def _estimate(self, length_factor=1, charge=True):
            real = self.folder
            self.folder = self.seed_folder or real
            try:
                return super()._estimate(length_factor, charge)
            finally:
                self.folder = real

    return P5Episode


def start_episode(family, seed, version, folder, cache=None):
    """Same as Phase IV stage5.start_episode (init + fault history + 'decision' checkpoint), persisted to disk."""
    import shutil
    from avmc_extension.phase4.src.qualify import FAMILIES, fault_spec
    if folder.exists():
        shutil.rmtree(folder)
    if (CK / folder.parent.name / folder.name).exists():
        shutil.rmtree(CK / folder.parent.name / folder.name)
    E = make_episode_class()
    ep = E(fault_spec(family, version, seed), folder, salt=seed, solver_cache=cache)
    ep.seed_folder = OLD / folder.name
    ep.start(0)
    ep._train(FAMILIES[family]["window"], source="history")
    ep.checkpoint("decision")
    return ep


def finish(ep, family, claim, record, folder, policy, case):
    """Phase IV stage5.finish + pre/post-verification checkpoints and exact pre-verification gap."""
    from avmc_extension.phase4.src.evaluate import exact_eval
    from avmc_extension.phase4.src.verifier import verify_episode
    st = ep.state
    pre_sha = ep.sv.save(st, CK / folder.parent.name / folder.name / "pre_verification.npz")
    ex_pre = exact_eval(ep.sv, st["params"])
    shim = SimpleNamespace(sv=ep.sv, state=ep.state, budget=ep.budget, folder=OLD / folder.name, trace=ep.trace,
                           reinit_count=ep.reinit_count, spec=ep.spec)
    ver = verify_episode(shim, claim, family, exact_eval)
    stc = dict(st)
    stc["sched"] = deepcopy(st["sched"])
    st2, _, _ = ep.sv.train(stc, ep.budget["validation_steps"])
    post_sha = ep.sv.save(st2, CK / folder.parent.name / folder.name / "post_verification.npz")
    res = dict(policy=policy, case=case, family=family, version=ep.spec0.version, seed=ep.spec0.seed, claim=claim,
               enforced=ver["enforced"], enforcement_reasons=ver["enforcement_reasons"], verdict=ver["verdict"],
               truth=ver["truth"], scoring=ver["scoring"], used=ep.used, record=record,
               n_actions=sum(1 for e in ep.events if e.get("event") == "action" and e.get("kind") not in ("train", "terminate")),
               final_spec=ep.spec.to_json(), target_changes=ep.target_changes, reinitializations=ep.reinit_count,
               pre_verification=dict(delta=ex_pre.get("delta"), E_full=ex_pre.get("E_full"), fidelity=ex_pre.get("fidelity"),
                                     params_sha256=pre_sha, lr_scale=st["lr_scale"], sched=st["sched"], step=st["step"]),
               post_verification=dict(params_sha256=post_sha), model=MODEL, reasoning_effort=EFFORT)
    dump(folder / "result.json", res)
    return res


# --------------------------------------------------------------------------- model call
def calls_used():
    return len(jl(LEDGER))


def p5_call(role, payload, schema, meta, cap=None):
    """Phase IV agent.call with only the API-compatibility changes. Same instructions, same JSON payload, same
    response_format and schema validation. `cap` from Phase IV (120) is ignored: the Phase V cap is 32."""
    import urllib.request
    from jsonschema import validate
    if calls_used() >= CAP:
        raise RuntimeError(f"Phase V call cap {CAP} reached")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("no API key")
    instr = AG.PROPOSER if role == "proposer" else AG.CRITIC
    content = json.dumps({"schema": schema, "data": payload}, allow_nan=False, default=str)
    if AG.est_tokens(content + instr) > AG.MAX_PROMPT_TOKENS_EST:
        raise RuntimeError("prompt over the approved size cap")
    body = {"model": MODEL, "store": False, "reasoning_effort": EFFORT, "max_completion_tokens": MAX_COMPLETION_P5,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": instr}, {"role": "user", "content": content}]}
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    n = calls_used() + 1
    entry = dict(meta, call=n, role=role, requested_model=MODEL, reasoning_effort=EFFORT, max_completion_tokens=MAX_COMPLETION_P5,
                 prompt_version=AG.PROMPT_VERSION, t=time.time(), prompt_chars=len(content) + len(instr),
                 prompt_sha256=sha((instr + content).encode()))
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_P5) as r:
            res = json.load(r)
    except Exception as exc:  # noqa: BLE001
        detail = ""
        if hasattr(exc, "read"):
            try:
                detail = exc.read().decode()[:2000]
            except Exception:  # noqa: BLE001
                pass
        entry.update(error=type(exc).__name__, error_detail=detail, latency_s=time.perf_counter() - t0, cost_usd=0.0)
        with LEDGER.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        raise
    ch = res["choices"][0]
    u = res.get("usage") or {}
    entry.update(served_model=res.get("model"), usage=u, finish_reason=ch.get("finish_reason"),
                 reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                 service_tier=res.get("service_tier"), system_fingerprint=res.get("system_fingerprint"),
                 latency_s=time.perf_counter() - t0, response_id=res.get("id"), cost_usd=round(cost(MODEL, u), 6))
    RAW.mkdir(parents=True, exist_ok=True)
    dump(RAW / f"{n:02d}_{meta.get('episode')}_r{meta.get('round')}_{role}.json", res)
    with LEDGER.open("a") as f:
        f.write(json.dumps(clean(entry)) + "\n")
    value = json.loads(ch["message"]["content"])
    validate(value, schema)
    return value, entry


# --------------------------------------------------------------------------- repro
def repro():
    """Reproduce the four qualified fault states and their historical diagnostics (no model calls)."""
    from avmc_extension.phase4.src.evaluate import exact_eval
    verify_sources()
    qual = {(r["family"], r["version"], int(r["seed"])): r for r in csv.DictReader((P4 / "qualification_results.csv").open())}
    led = jl(P4 / "runs" / "model_call_ledger.jsonl")
    out = []
    bar = Bar(len(CASES), "phase5-repro")
    for f, s, v in CASES:
        c = cname(f, s, v)
        ep = start_episode(f, s, v, RUNS / "repro" / c)
        new = [r for r in ep.trace if r["source"] == "history"]
        old = [r for r in jl(OLD / c / "trace.jsonl") if r["source"] == "history"]
        mism = []
        for a, b in zip(new, old):
            for k in set(a) | set(b):
                if k == "wall":
                    continue
                if json.dumps(clean(a.get(k))) != json.dumps(b.get(k)):
                    mism.append(dict(step=a.get("step"), field=k, new=clean(a.get(k)), old=b.get(k)))
        q = qual[(f, v, s)]
        sig_old = json.loads(q["signature_evidence"])
        fail = [r for r in new if not r["accepted"]]
        if f == "F3":
            r0 = fail[0]
            sig_new = dict(step=r0["step"], distinct=r0["distinct_states"], metric_trace=r0["metric_trace"])
            sig_keys = ("step", "distinct", "metric_trace")
        else:
            r1 = [r for r in new if r["step"] == sig_old["step"]][0]
            sig_new = dict(step=r1["step"], accepted=r1["accepted"], param_norm=r1["param_norm"], raw=r1["raw_update_norm"])
            sig_keys = ("step", "accepted", "param_norm", "raw")
        sig_match = all(json.dumps(clean(sig_new[k])) == json.dumps(sig_old[k]) for k in sig_keys)
        ex = exact_eval(ep.sv, ep.state["params"])      # agent start state (after the full fault-history window)
        # qualification decision state = history up to the signature step (Phase IV qualify.py); its exact gap is the
        # historical diagnostic. For F3 (signature step 0) it equals the agent start state; for F2 it is one step earlier.
        from avmc_extension.phase4.src.env import Episode
        from avmc_extension.phase4.src.qualify import fault_spec
        qep = Episode(fault_spec(f, v, s), RUNS / "repro_qualification" / c, salt=s)
        qep.start(0)
        if int(q["decision_step"]):
            qep._train(int(q["decision_step"]), source="history")
        exq = exact_eval(qep.sv, qep.state["params"])
        dd_old = float(q["decision_delta"])
        # round-1 proposer prompt: same characters as the historical call?
        payload = AG.build_payload(ep, 0, [])
        chars = len(json.dumps({"schema": AG.PROPOSAL, "data": payload}, allow_nan=False, default=str)) + len(AG.PROPOSER)
        hist_chars = [e["prompt_chars"] for e in led if e.get("episode") == c and e.get("round") == 1 and e.get("role") == "proposer"]
        obs = ep.observe()
        rec = dict(case=c, family=f, solver=v, seed=s, history_rows=len(new), history_rows_historical=len(old),
                   trace_bit_identical=(len(new) == len(old) and not mism), trace_mismatches=mism[:10],
                   failed_steps=[r["step"] for r in fail], signature_historical=sig_old, signature_reproduced=clean(sig_new),
                   signature_match=sig_match, qualification_decision_step=int(q["decision_step"]),
                   decision_delta=exq.get("delta"), decision_delta_historical=dd_old,
                   decision_delta_match=bool(isfin(exq.get("delta")) and abs(exq["delta"] - dd_old) < 1e-9),
                   agent_start_delta=ex.get("delta"), agent_start_E_full=ex.get("E_full"), agent_start_fidelity=ex.get("fidelity"),
                   agent_start_exact_finite=isfin(ex.get("E_full")),
                   decision_params_sha256=ep.sv.params_sha(ep.state["params"]),
                   round1_prompt_chars=chars, round1_prompt_chars_historical=hist_chars,
                   round1_prompt_match=(hist_chars == [chars]), lr_scale=obs["solver"]["lr_scale"],
                   next_lr=obs["solver"]["next_lr"], remaining=obs["remaining"], step=obs["solver"]["step"])
        rec["reproduced"] = bool(rec["trace_bit_identical"] and sig_match and rec["decision_delta_match"] and rec["round1_prompt_match"])
        out.append(clean(rec))
        bar.update(1, c)
    bar.close()
    dump(RES / "initial_state_repro.json", out)
    with (RES / "initial_state_repro.csv").open("w", newline="") as fh:
        keys = ["case", "reproduced", "trace_bit_identical", "history_rows", "failed_steps", "signature_match", "decision_delta",
                "decision_delta_historical", "decision_delta_match", "agent_start_delta", "round1_prompt_chars", "round1_prompt_chars_historical",
                "round1_prompt_match", "decision_params_sha256"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    ok = sum(r["reproduced"] for r in out)
    progress("repro", "done" if ok == 4 else "failed", reproduced=f"{ok}/4")
    for r in out:
        print(r["case"], "reproduced" if r["reproduced"] else "MISMATCH", "delta", r["decision_delta"], "prompt", r["round1_prompt_chars"], r["round1_prompt_chars_historical"])


# --------------------------------------------------------------------------- estimate + freeze
def estimate():
    led = [e for e in jl(P4 / "runs" / "model_call_ledger.jsonl") if e.get("episode") in {cname(*c) for c in CASES}]
    pt = [e["usage"]["prompt_tokens"] for e in led]
    ct = [e["usage"]["completion_tokens"] for e in led]
    mean_p, max_p = float(np.mean(pt)), max(pt)
    vis = float(np.mean(ct))
    pr = PRICES[MODEL]
    scen = {}
    for name, reason in (("low_reasoning_3k", 3000), ("expected_8k", 8000), ("heavy_16k", 16000)):
        per = (mean_p * 1.15 * pr["input"] + (vis + reason) * pr["output"]) / 1e6   # +15% prompt for longer Astra history
        scen[name] = dict(reasoning_tokens_per_call=reason, usd_per_call=round(per, 3), usd_32_calls=round(32 * per, 2))
    ceiling = 32 * (AG.MAX_PROMPT_TOKENS_EST * pr["input"] + MAX_COMPLETION_P5 * pr["output"]) / 1e6
    mini_cost = sum(cost("gpt-5.4-mini", e["usage"]) for e in led)
    out = dict(model=MODEL, effort=EFFORT, prices_per_1M=pr, call_cap=CAP,
               historical_mini_matched=dict(calls=len(led), mean_prompt_tokens=round(mean_p), max_prompt_tokens=max_p,
                                            mean_completion_tokens=round(vis), cost_usd=round(mini_cost, 4)),
               scenarios=scen, hard_ceiling_usd=round(ceiling, 2),
               ceiling_basis=f"32 calls x ({AG.MAX_PROMPT_TOKENS_EST} prompt tokens [Phase IV size cap] + {MAX_COMPLETION_P5} completion tokens [max_completion_tokens])",
               note="Astra uses a different tokenizer; prompt counts are scaled from mini's measured usage. Reasoning tokens are billed as output.")
    dump(RES / "cost_estimate.json", out)
    return out


def freeze():
    verify_sources()
    rp = json.loads((RES / "initial_state_repro.json").read_text())
    if not all(r["reproduced"] for r in rp):
        sys.exit("refusing to freeze: initial states did not all reproduce")
    aud = json.loads((RES / "mini_reasoning_audit.json").read_text())
    est = estimate()
    p4 = json.loads((P4 / "protocol.json").read_text())
    proto = dict(
        version="p5-protocol-1.0",
        status="FROZEN 2026-12-07, awaiting Taonga's approval. No Phase V model call has been made.",
        framing="Retrospective exploratory model-capability sensitivity study on 4 already-analysed cases; NOT a held-out benchmark.",
        objective="Do the Phase IV gpt-5.4-mini failure modes persist with a substantially stronger reasoning model?",
        model=dict(proposer=MODEL, critic=MODEL, reasoning_effort=EFFORT, endpoint="v1/chat/completions",
                   recorded_per_call=["served_model", "usage (prompt/cached/completion/reasoning tokens)", "cost_usd",
                                      "finish_reason", "latency_s", "response_id", "system_fingerprint", "service_tier"]),
        historical_arm=dict(model="gpt-5.4-mini", served="gpt-5.4-mini-2026-03-17", reasoning_effort="not sent -> API default 'none'",
                            evidence="results/mini_reasoning_audit.json", episodes=[f"phase4/runs/stage5/agent/{cname(*c)}" for c in CASES]),
        cases=[dict(family=f, seed=s, solver=v, case=cname(f, s, v)) for f, s, v in CASES],
        case_start=p4["case_start"] + " Reproduced bit-identically (results/initial_state_repro.json); NOT the terminal agent checkpoints.",
        controls_preserved=dict(prompts=f"phase4 agent.py TASK/PROPOSER/CRITIC, prompt_version {AG.PROMPT_VERSION}, schemas PROPOSAL/CRITIQUE",
                                literature="literature/claims_v2_agent.json (Phase II lit-v2 cards)",
                                solvers=p4["solvers"], families={k: p4["families"][k] for k in ("F3", "F2")},
                                action_menu="phase4 env.ACTIONS (train via train_steps only; declare via claim)",
                                budget=p4["budget"], rounds=AG.ROUNDS, verifier="phase4 verifier.verify_episode, unchanged",
                                scoring="phase4 private ED truth (verifier.private_truth), approx_tol 0.01, high_tol 0.001 J/site",
                                gold_labels={k: {kk: sorted(vv) for kk, vv in v.items()} for k, v in AG.GOLD.items()}),
        information_withheld="No Phase IV-B findings, prior agent decisions, deterministic recipes or Phase V intermediate results enter any prompt; the payload is built by the unchanged Phase IV build_payload.",
        api_compatibility=[
            dict(change="model gpt-5.4-mini -> gpt-6.2-astra for both roles", why="experimental variable"),
            dict(change="add reasoning_effort='high'", why="specified; historical calls sent none (API default none)"),
            dict(change=f"max_completion_tokens {AG.MAX_COMPLETION} -> {MAX_COMPLETION_P5}",
                 why="for reasoning models this bound includes hidden reasoning tokens; 2000 would truncate high-effort calls (finish_reason=length, empty JSON) and abort episodes. Visible-output limit is unchanged in practice."),
            dict(change=f"HTTP timeout 180 -> {TIMEOUT_P5} s", why="high-effort latency"),
            dict(change="separate Phase V ledger with cap 32 (Phase IV ledger untouched)", why="budget isolation"),
            dict(change="checkpoints written to disk after every state-relevant action, plus pre/post verification",
                 why="reproducibility requirement; no effect on dynamics (save is read-only)"),
            dict(change="fresh-chain seed strings keyed to the Phase IV episode path", why="estimate_energy / verifier MC streams identical to the matched mini episodes (pairing)"),
            dict(change="raw responses saved under runs/raw_responses", why="audit")],
        unchanged_request_fields=dict(store=False, response_format="json_object", messages="system=role instruction, user=JSON {schema, data}"),
        call_cap=CAP, calls_per_episode_max=2 * AG.ROUNDS, failed_calls="count toward the cap; a failed call aborts its episode as 'unresolved' and is never retried (Phase IV rule)",
        evaluation=["strict/lenient diagnosis (GOLD)", "selected interventions", "training-block sizes", "attempted/successful optimizer steps",
                    "resource utilization", "reinitialization/rollback decisions", "lr and schedule adjustments", "persistent retry scale lr_scale",
                    "predictions and falsifiers", "critic verdicts when the previous prediction is contradicted by the observed block",
                    "pre-verification exact gap", "post-verification exact gap", "mechanism/physical recovery, convergence 0.01 and 0.001",
                    "tokens and cost", "autonomous improvement (decision -> pre-verification) vs verifier-generated (pre -> post)"],
        stopping_rule="Run the 4 episodes once in the fixed order above; no extra cases, re-runs or protocol changes without authorization.",
        cost_estimate=est,
        file_sha256={k: sha_file(EXT / k) for k in FROZEN_FILES},
        phase5_code_sha256={"phase5/src/p5.py": sha_file(Path(__file__))},
        mini_audit_conclusion=aud["conclusion"])
    dump(P5 / "protocol.json", proto)
    (P5 / "protocol.sha256").write_text(sha_file(P5 / "protocol.json") + "\n")
    progress("freeze", "done", protocol_sha=sha_file(P5 / "protocol.json")[:12], est_usd=est["scenarios"]["expected_8k"]["usd_32_calls"],
             ceiling_usd=est["hard_ceiling_usd"])
    print(json.dumps(est, indent=1))


def check_frozen():
    pj = P5 / "protocol.json"
    if not pj.exists() or sha_file(pj) != (P5 / "protocol.sha256").read_text().strip():
        sys.exit("protocol.json missing or changed since freeze")
    proto = json.loads(pj.read_text())
    bad = {k: v for k, v in proto["file_sha256"].items() if sha_file(EXT / k) != v}
    if sha_file(Path(__file__)) != proto["phase5_code_sha256"]["phase5/src/p5.py"]:
        bad["phase5/src/p5.py"] = "changed"
    if bad:
        sys.exit(f"frozen files changed: {bad}")
    verify_sources()
    return proto


# --------------------------------------------------------------------------- check (free)
def check():
    """GET /v1/models/{model}: free, confirms the key can see the model. Does not test request parameters."""
    import urllib.request
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY not set in this shell")
    req = urllib.request.Request(f"https://api.openai.com/v1/models/{MODEL}", headers={"Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            res = json.load(r)
        ok = res.get("id") == MODEL
    except Exception as exc:  # noqa: BLE001
        res, ok = dict(error=type(exc).__name__, detail=getattr(exc, "read", lambda: b"")().decode()[:500]), False
    dump(RES / "model_check.json", dict(model=MODEL, ok=ok, response=res, t=time.strftime("%Y-%m-%d %H:%M:%S %Z")))
    progress("check", "done" if ok else "failed", model_visible=ok)
    print(json.dumps(res, indent=1), "\nOK" if ok else "\nNOT AVAILABLE")


# --------------------------------------------------------------------------- run (paid)
def run(approved):
    proto = check_frozen()
    if not approved:
        sys.exit("refusing: pass --approved only after Taonga approves the frozen protocol and cost")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set")
    S5.start_episode = start_episode      # route the UNCHANGED Phase IV episode loop through Phase V plumbing
    S5.finish = finish
    AG.call = p5_call
    progress("approval", "done", note="run started with --approved")
    progress("run", "running")
    bar = Bar(len(CASES), "phase5-astra")
    for f, s, v in CASES:
        folder = RUNS / "astra" / cname(f, s, v)
        mark = RUNS / "astra_started" / f"{folder.name}.json"
        if (folder / "result.json").exists() or mark.exists():
            bar.update(1, folder.name + " (done/started: not re-run)")
            continue
        if calls_used() + 2 * AG.ROUNDS > CAP:
            print(f"\nstop: {calls_used()} calls used; another episode could exceed the cap {CAP}")
            break
        dump(mark, dict(t=time.time(), calls_before=calls_used()))   # an interrupted episode is never silently re-run
        res = S5.run_agent_episode(f, s, v, folder, pilot=False)
        bar.update(1, f"{folder.name} calls={calls_used()}")
        progress("run", "running", episodes_done=len(list((RUNS / "astra").glob("*/result.json"))), last=folder.name,
                 last_claim=res.get("claim"))
    bar.close()
    n = len(list((RUNS / "astra").glob("*/result.json")))
    progress("run", "done" if n == len(CASES) else "partial", episodes_done=n)
    print(f"ledger: {calls_used()} calls (cap {CAP}), cost ${sum(e.get('cost_usd', 0) for e in jl(LEDGER)):.2f}")


# --------------------------------------------------------------------------- collect
CHANGE_ACTIONS = ("set_lr", "set_schedule", "set_lr_floor", "set_warmup")


def obs_trend(bs):
    trend = (bs or {}).get("energy_trend") or {}
    if trend and isfin(trend.get("first_mean")) and isfin(trend.get("last_mean")):
        dE = trend["last_mean"] - trend["first_mean"]
        return "decrease" if dE < -0.01 else "increase" if dE > 0.01 else "flat"
    return None


def episode_rows(arm, model, folder, led, prov):
    from avmc_extension.phase4.src.agent import GOLD
    r = json.loads((folder / "result.json").read_text())
    c, fam = r["case"], r["family"]
    g = GOLD[fam]
    trace = jl(folder / "trace.jsonl")
    pol = [x for x in trace if x["source"] == "policy"]
    slots = jl(folder / "slots.jsonl")
    calls = [e for e in led if e.get("episode") == c and not e.get("pilot")]
    srows = []
    prev_pred = None
    for s in slots:
        prop, crit = s.get("proposal") or {}, s.get("critique") or {}
        hyp = sorted(prop.get("hypotheses", []), key=lambda h: -h["probability"])
        top = hyp[0]["label"] if hyp else None
        ex = s.get("executed_actions") or []
        pr = prop.get("prediction") or {}
        # was the PREVIOUS round's prediction contradicted by what the previous block showed?
        contra = None
        if prev_pred is not None:
            pt, ot, pf, of = prev_pred
            bad_trend = ot is not None and pt not in (None, "unknown") and pt != ot
            bad_fail = pf is not None and of is not None and bool(pf) != bool(of)
            contra = bool(bad_trend or bad_fail)
        srows.append(clean(dict(
            arm=arm, model=model, case=c, family=fam, solver=r["version"], round=s["round"], error=s.get("error"),
            decision=prop.get("decision"), top_hypothesis=top,
            hypotheses=";".join(f"{h['label']}:{h['probability']:.2f}" for h in hyp),
            diagnosis_strict=(top in g["strict"]) if top else None,
            diagnosis_lenient=any(h["label"] in g["lenient"] and h["probability"] >= 0.2 for h in hyp) if hyp else None,
            proposed_actions=";".join(f"{a['name']}{json.dumps(a.get('args') or {}, sort_keys=True)}" for a in prop.get("actions", [])),
            proposed_train_steps=prop.get("train_steps"), critic_verdict=crit.get("verdict"),
            critic_updated_diagnosis=crit.get("updated_diagnosis"), critic_prev_assessment=crit.get("previous_prediction"),
            prev_prediction_contradicted=contra,
            critic_accepts_contradicted=(crit.get("previous_prediction") in ("supported", "partially_supported")) if contra else None,
            executed_actions=";".join(f"{a['action']}{json.dumps(a.get('args') or {}, sort_keys=True)}" for a in ex),
            action_errors=sum(1 for a in ex if a.get("error")), semantics_errors=sum(1 for a in ex if a.get("semantics_correct") is False),
            trained=s.get("trained"), train_failure=s.get("train_failure"),
            predicted_trend=pr.get("energy_trend"), observed_trend=obs_trend(s.get("block_summary")),
            predicted_failures=pr.get("expect_failed_steps"), predicted_energy=pr.get("expected_final_batch_energy"),
            prediction_details=(pr.get("details") or "")[:400], falsifier=(prop.get("falsifier") or "")[:400],
            claim=prop.get("claim"), critic_claim_decision=crit.get("claim_decision"),
            declaration=json.dumps(s.get("declaration")) if s.get("declaration") else "",
            served_model=s.get("served_model"),
            prompt_tokens=sum((u or {}).get("prompt_tokens", 0) for u in s.get("usage") or []),
            completion_tokens=sum((u or {}).get("completion_tokens", 0) for u in s.get("usage") or []),
            reasoning_tokens=sum(((u or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for u in s.get("usage") or []))))
        prev_pred = (pr.get("energy_trend"), obs_trend(s.get("block_summary")), pr.get("expect_failed_steps"), s.get("train_failure")) \
            if s.get("trained") else None
    acts = [e for e in jl(folder / "events.jsonl") if e.get("event") == "action" and e.get("kind") not in ("train", "terminate")]
    t, sc = r["truth"], r["scoring"]
    pre = r.get("pre_verification") or {}
    pv = prov.get(c, {})
    d_pre = pre.get("delta", pv.get("delta_pre"))
    d_pre = float(d_pre) if d_pre not in (None, "", "nan") else float("nan")
    lr_scales = [x.get("lr_scale") for x in pol]
    first = srows[0] if srows else {}
    row = dict(
        arm=arm, model=model, case=c, family=fam, solver=r["version"], seed=r["seed"],
        diagnosis_strict_r1=first.get("diagnosis_strict"), diagnosis_lenient_r1=first.get("diagnosis_lenient"),
        diagnosis_strict_any=any(x.get("diagnosis_strict") for x in srows), diagnosis_lenient_any=any(x.get("diagnosis_lenient") for x in srows),
        interventions=";".join(f"{a['action']}{json.dumps(a.get('args') or {}, sort_keys=True)}" for a in acts),
        n_interventions=len(acts), training_blocks=";".join(str(x.get("trained") or 0) for x in srows if x.get("decision") == "intervene"),
        attempted_steps_agent=len(pol), successful_steps_agent=sum(1 for x in pol if x["accepted"]),
        attempted_steps_total=r["used"]["attempted"], step_budget_used_frac=r["used"]["attempted"] / 460,
        audits=r["used"]["audits"], sampler_moves=r["used"]["sampler_moves"], rounds=r["used"]["rounds"], wall_s=r["used"]["wall"],
        reinitializations=sum(1 for a in acts if a["action"] == "reinitialize"), rollbacks=sum(1 for a in acts if a["action"] == "rollback"),
        lr_schedule_changes=";".join(f"{a['action']}{json.dumps(a.get('args') or {}, sort_keys=True)}" for a in acts if a["action"] in CHANGE_ACTIONS),
        lr_scale_final=(pre.get("lr_scale") if pre else (lr_scales[-1] if lr_scales else pv.get("lr_scale"))),
        lr_scale_min_during=min([x for x in lr_scales if isfin(x)], default=None),
        predictions=len([x for x in srows if x.get("predicted_trend")]),
        trend_predictions_correct=sum(1 for x in srows if x.get("observed_trend") and x.get("predicted_trend") == x.get("observed_trend")),
        contradicted_predictions=sum(1 for x in srows if x.get("prev_prediction_contradicted")),
        critic_accepted_contradicted=sum(1 for x in srows if x.get("critic_accepts_contradicted")),
        critic_verdicts=";".join(str(x.get("critic_verdict")) for x in srows),
        claim=r["claim"], enforced=r["enforced"], claim_class=sc["claim_class"],
        decision_delta=None, pre_verification_delta=d_pre, post_verification_delta=t["delta"],
        numerical=t["numerical_recovery"], mechanism=bool(t["mechanism_recovered"]), physical=t["physical_recovery"],
        converged_001=t["converged"], converged_0001=t["converged_high"], fidelity_post=t["fidelity"],
        calls=len(calls), failed_calls=sum(1 for e in calls if e.get("error")),
        prompt_tokens=sum((e.get("usage") or {}).get("prompt_tokens", 0) for e in calls),
        completion_tokens=sum((e.get("usage") or {}).get("completion_tokens", 0) for e in calls),
        reasoning_tokens=sum(((e.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for e in calls),
        cost_usd=sum(cost(model, e.get("usage")) for e in calls),
        served_model=";".join(sorted({str(e.get("served_model")) for e in calls})))
    return row, srows


def collect():
    rp = {r["case"]: r for r in json.loads((RES / "initial_state_repro.json").read_text())}
    prov = {r["case"]: r for r in csv.DictReader((P4B / "checkpoint_provenance.csv").open())}
    led_old = jl(P4 / "runs" / "model_call_ledger.jsonl")
    led_new = jl(LEDGER)
    rows, srows = [], []
    for f, s, v in CASES:
        c = cname(f, s, v)
        for arm, model, folder, led in (("mini_phase4", "gpt-5.4-mini", OLD / c, led_old),
                                        ("astra_phase5", MODEL, RUNS / "astra" / c, led_new)):
            if not (folder / "result.json").exists():
                continue
            row, sr = episode_rows(arm, model, folder, led, prov if arm == "mini_phase4" else {})
            row["decision_delta"] = rp[c]["agent_start_delta"]          # exact gap of the state the agent starts from (nan: nonfinite)
            row["qualification_decision_delta"] = rp[c]["decision_delta"]
            dd, dp, dq = row["decision_delta"], row["pre_verification_delta"], row["post_verification_delta"]
            row["autonomous_improvement"] = dd - dp if isfin(dd) and isfin(dp) else None
            row["verifier_improvement"] = dp - dq if isfin(dp) and isfin(dq) else None
            rows.append(clean(row))
            srows += sr
    for name, data in (("agent_results.csv", rows), ("slot_results.csv", srows)):
        if data:
            keys = list(data[0]) + sorted({k for d in data for k in d} - set(data[0]))
            with (P5 / name).open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(data)
    paired = []
    metrics = ["diagnosis_strict_r1", "diagnosis_lenient_r1", "diagnosis_strict_any", "diagnosis_lenient_any", "n_interventions",
               "interventions", "training_blocks", "attempted_steps_agent", "successful_steps_agent", "attempted_steps_total",
               "audits", "reinitializations", "rollbacks", "lr_schedule_changes", "lr_scale_final", "contradicted_predictions",
               "critic_accepted_contradicted", "claim", "enforced", "claim_class", "decision_delta", "pre_verification_delta",
               "post_verification_delta", "autonomous_improvement", "verifier_improvement", "mechanism", "physical",
               "converged_001", "converged_0001", "calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cost_usd"]
    by = {(r["case"], r["arm"]): r for r in rows}
    for f, s, v in CASES:
        c = cname(f, s, v)
        m, a = by.get((c, "mini_phase4")), by.get((c, "astra_phase5"))
        for k in metrics:
            mv, av = (m or {}).get(k), (a or {}).get(k)
            diff = (av - mv) if isfin(av) and isfin(mv) and not isinstance(av, bool) else None
            paired.append(clean(dict(case=c, metric=k, mini=mv, astra=av, astra_minus_mini=diff)))
    with (P5 / "paired_model_comparison.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "metric", "mini", "astra", "astra_minus_mini"])
        w.writeheader()
        w.writerows(paired)
    n_astra = sum(1 for r in rows if r["arm"] == "astra_phase5")
    progress("collect", "done" if n_astra == 4 else "partial", astra_episodes=n_astra, mini_episodes=len(rows) - n_astra)
    print(f"{len(rows)} episode rows ({n_astra} astra), {len(srows)} slot rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["audit", "repro", "freeze", "estimate", "check", "run", "collect"])
    ap.add_argument("--approved", action="store_true")
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    {"audit": audit, "repro": repro, "freeze": freeze, "estimate": lambda: print(json.dumps(estimate(), indent=1)),
     "check": check, "run": lambda: run(a.approved), "collect": collect}[a.cmd]()


if __name__ == "__main__":
    main()
