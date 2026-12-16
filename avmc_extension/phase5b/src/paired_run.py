"""Phase V-B paired agent runs: gpt-5.4-mini arm vs gpt-6.2-astra arm on the 8 qualified cases (PAID; gated).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase5b.src.paired_run protocol          # write + freeze execution_protocol.json (no calls)
    .venv/bin/python -m avmc_extension.phase5b.src.paired_run stubtest          # whole pipeline with a stub model, network blocked
    .venv/bin/python -m avmc_extension.phase5b.src.paired_run run --approved    # PAID: refuses unless the protocol is frozen and approved

Each arm episode: isolated copy of checkpoints/<case> -> paired.start_from_checkpoint -> the UNCHANGED Phase IV episode
loop (phase4 stage5.run_agent_episode: prompts p4-prompt-1.1, literature v2, menu, budgets) -> Phase IV verifier seeded
from the shared per-case string. Only the request envelope differs between arms.
"""
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from avmc_extension.phase4.src import agent as AG
from avmc_extension.phase4.src import stage5 as S5
from avmc_extension.phase4.src.common import Bar, clean, dump, isfin, sha, sha_file, verify_sources
from avmc_extension.phase5b.src import paired as PR
from avmc_extension.phase5b.src import q5b

P5B = q5b.P5B
OUT = P5B / "runs" / "paired"
LEDGER = P5B / "model_call_ledger.jsonl"
PROTO = P5B / "execution_protocol.json"

ARMS = {
    "mini": dict(model="gpt-5.4-mini", reasoning_effort=None, max_completion_tokens=2000, timeout_s=180,
                 note="historical Phase IV request exactly: no reasoning_effort field (API default 'none'); served snapshot "
                      "historically gpt-5.4-mini-2026-03-17"),
    "astra": dict(model="gpt-6.2-astra", reasoning_effort="high", max_completion_tokens=32000, timeout_s=600,
                  note="Phase V request exactly (protocol p5-protocol-1.0 api_compatibility)"),
}
PRICES = {"gpt-6.2-astra": dict(input=8.00, cached=0.40, output=40.00), "gpt-5.4-mini": dict(input=0.75, cached=0.075, output=4.50)}
CALLS_PER_EPISODE = 2 * AG.ROUNDS
TRANSPORT_RETRIES = 2
BACKOFF_S = (5, 20)


def cases():
    sel = json.loads((q5b.RES / "selection.json").read_text())["qualified_seeds"]
    return [q5b.cname(f, s, v) for s in sel for f in q5b.FAMS for v in q5b.SOLVERS]


def arm_order():
    """Counterbalanced, fixed before any call: ABBA over the 4 cases of the first seed, reversed (BAAB) for the second."""
    out = {}
    for i, c in enumerate(cases()):
        first_mini = [True, False, False, True, False, True, True, False][i]
        out[c] = ["mini", "astra"] if first_mini else ["astra", "mini"]
    return out


def cost(model, u):
    if not u:
        return 0.0
    pr = PRICES[model]
    p, o = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    c = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return ((p - c) * pr["input"] + c * pr["cached"] + o * pr["output"]) / 1e6


def ledger():
    return [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()] if LEDGER.exists() else []


def api_calls():
    """Calls that count toward the cap: every attempt that may have reached the API (all but pre-send transport failures)."""
    return sum(1 for e in ledger() if not e.get("transport_failure_before_send"))


# --------------------------------------------------------------------------- protocol
def protocol():
    verify_sources()
    if PROTO.exists():
        sys.exit("execution_protocol.json already frozen")
    cs = cases()
    ref = {r["case"]: r for r in (json.loads(p.read_text()) for p in (P5B / "results" / "reference_f2").glob("*.json"))}
    p5 = json.loads((q5b.EXT / "phase5" / "protocol.json").read_text())
    led5 = [json.loads(l) for l in (q5b.EXT / "phase5" / "model_call_ledger.jsonl").read_text().splitlines() if l.strip()]
    ok5 = [e for e in led5 if not e.get("error")]
    astra_ep = sum(e["cost_usd"] for e in ok5) / 4
    led4 = [json.loads(l) for l in (q5b.P4 / "runs" / "model_call_ledger.jsonl").read_text().splitlines() if l.strip()]
    m4 = [e for e in led4 if e.get("episode", "").endswith("s2311")]
    mini_ep = sum(cost("gpt-5.4-mini", e["usage"]) for e in m4) / 4
    n_ep = len(cs)
    ceil_call = {a: (AG.MAX_PROMPT_TOKENS_EST * PRICES[v["model"]]["input"] + v["max_completion_tokens"] * PRICES[v["model"]]["output"]) / 1e6
                 for a, v in ARMS.items()}
    body = dict(
        version="p5b-exec-1.0", status="FROZEN, awaiting Taonga's budget confirmation. No Phase V-B model call has been made.",
        framing="Paired model comparison on 8 newly qualified cases (2 unused seeds x F2/F3 x VMC-A/VMC-B).",
        arms={a: dict(requested_model=v["model"], reasoning_effort=v["reasoning_effort"] or "not sent (API default none)",
                      max_completion_tokens=v["max_completion_tokens"], http_timeout_s=v["timeout_s"], response_format="json_object",
                      store=False, roles="proposer and critic", note=v["note"]) for a, v in ARMS.items()},
        served_model_rule="served model id is recorded for every call; a mini call served by a snapshot other than gpt-5.4-mini-2026-03-17 is flagged in the report (not retried)",
        cases=[dict(case=c, decision_npz_sha256=sha_file(q5b.CK / c / "decision.npz"), init_npz_sha256=sha_file(q5b.CK / c / "init.npz"),
                    episode_meta_sha256=sha_file(q5b.CK / c / "episode_meta.json"), arm_order=arm_order()[c]) for c in cs],
        execution_order="cases in the order above (seed 3047731 then 1872952; F2-A, F2-B, F3-A, F3-B); within a case the two arms run in the listed arm_order",
        start_state="each arm episode starts from its own byte-identical copy of checkpoints/<case>/{decision,init}.npz + episode_meta.json via paired.start_from_checkpoint (stage S, observation step 2 for F2, step 1 for F3)",
        controls=dict(prompts=f"phase4 agent.py TASK/PROPOSER/CRITIC, {AG.PROMPT_VERSION}", literature="literature/claims_v2_agent.json",
                      episode_loop="phase4 stage5.run_agent_episode (unchanged)", budget=dict(rounds=AG.ROUNDS, train_rounds=AG.TRAIN_ROUNDS,
                      block_max=100, total_steps=500, validation_steps=40, audit_evals=6),
                      verifier="phase4 verifier.verify_episode, fresh-chain streams seeded from episode_meta.folder_for_seeding (shared by both arms)",
                      scoring="phase4 private ED truth; approx 0.01 and high-precision 0.001 J/site"),
        retry_rule=dict(
            transport_before_send=f"a call that fails before any byte reaches the API (DNS, connection refused, TLS handshake: urllib URLError with no HTTP response) is retried up to {TRANSPORT_RETRIES} times after {BACKOFF_S} s; these attempts are ledgered with transport_failure_before_send=true and do not count toward the cap",
            any_other_failure="HTTP error, timeout after sending, invalid JSON, schema failure or finish_reason=length: the call counts, the episode is aborted as 'unresolved' (Phase IV rule) and is NOT re-run without authorization",
            episode_reruns="none without Taonga's authorization"),
        call_cap=dict(per_episode=CALLS_PER_EPISODE, total=n_ep * 2 * CALLS_PER_EPISODE, rule="an episode starts only if the remaining cap covers its 8 calls"),
        cost_estimate=dict(
            basis="Phase V observed: Astra $%.3f per episode (4 episodes, 32 billed calls); mini $%.3f per episode (Phase IV seed-2311 episodes)" % (astra_ep, mini_ep),
            astra_expected_usd=round(astra_ep * n_ep, 2), mini_expected_usd=round(mini_ep * n_ep, 2), total_expected_usd=round((astra_ep + mini_ep) * n_ep, 2),
            total_range_usd=[round((astra_ep + mini_ep) * n_ep * 0.7, 2), round((astra_ep * 3 + mini_ep * 1.5) * n_ep, 2)],
            range_basis="low = 70% of expected; high = 3x Astra (if it reasons more than in Phase V) + 1.5x mini",
            hard_ceiling_usd=round(n_ep * CALLS_PER_EPISODE * (ceil_call["astra"] + ceil_call["mini"]), 2),
            ceiling_basis="every call at the Phase IV prompt cap (20000 tokens) and its arm's max_completion_tokens"),
        reference_f2=dict(policy="phase4 deterministic policy from the same stage-S checkpoints",
                          results={c: dict(pre_verifier_delta=r["pre_verifier"]["delta"], post_physical=r["post_verifier"]["physical"],
                                           post_delta=r["post_verifier"]["delta"]) for c, r in sorted(ref.items())}),
        frozen_code_sha256={k: sha_file(q5b.EXT / k) for k in ("phase5b/src/paired.py", "phase5b/src/paired_run.py", "phase5b/src/q5b.py",
                                                                 "phase4/src/agent.py", "phase4/src/stage5.py", "phase4/src/env.py",
                                                                 "phase4/src/verifier.py", "phase4/src/evaluate.py", "phase4/src/policies.py",
                                                                 "literature/claims_v2_agent.json")},
        phase5_protocol_sha256=sha_file(q5b.EXT / "phase5" / "protocol.json"),
        seed_manifest_sha256=(P5B / "seed_manifest.sha256").read_text().strip())
    dump(PROTO, body)
    (P5B / "execution_protocol.sha256").write_text(sha_file(PROTO) + "\n")
    print(json.dumps(body["cost_estimate"], indent=1))


def check_frozen():
    if sha_file(PROTO) != (P5B / "execution_protocol.sha256").read_text().strip():
        sys.exit("execution_protocol.json changed after freezing")
    p = json.loads(PROTO.read_text())
    bad = [k for k, v in p["frozen_code_sha256"].items() if sha_file(q5b.EXT / k) != v]
    bad += [c["case"] for c in p["cases"] if sha_file(q5b.CK / c["case"] / "decision.npz") != c["decision_npz_sha256"]]
    if bad:
        sys.exit(f"frozen inputs changed: {bad}")
    return p


# --------------------------------------------------------------------------- calls
def make_call(arm, stub=None):
    cfg = ARMS[arm]

    def call(role, payload, schema, meta, cap=None):
        from jsonschema import validate
        p = json.loads(PROTO.read_text()) if PROTO.exists() else None
        total_cap = p["call_cap"]["total"] if p else 128
        if api_calls() >= total_cap:
            raise RuntimeError(f"Phase V-B call cap {total_cap} reached")
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("no API key")
        instr = AG.PROPOSER if role == "proposer" else AG.CRITIC
        content = json.dumps({"schema": schema, "data": payload}, allow_nan=False, default=str)
        if AG.est_tokens(content + instr) > AG.MAX_PROMPT_TOKENS_EST:
            raise RuntimeError("prompt over the approved size cap")
        body = {"model": cfg["model"], "store": False, "max_completion_tokens": cfg["max_completion_tokens"],
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": instr}, {"role": "user", "content": content}]}
        if cfg["reasoning_effort"]:
            body["reasoning_effort"] = cfg["reasoning_effort"]
        for attempt in range(TRANSPORT_RETRIES + 1):
            entry = dict(meta, arm=arm, role=role, attempt=attempt, requested_model=cfg["model"], reasoning_effort=cfg["reasoning_effort"],
                         max_completion_tokens=cfg["max_completion_tokens"], prompt_version=AG.PROMPT_VERSION, t=time.time(),
                         prompt_chars=len(content) + len(instr), prompt_sha256=sha((instr + content).encode()))
            t0 = time.perf_counter()
            try:
                if stub:
                    res = stub(role, payload, schema, meta, body)
                else:
                    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
                    with urllib.request.urlopen(req, timeout=cfg["timeout_s"]) as r:
                        res = json.load(r)
            except urllib.error.URLError as exc:
                pre_send = not isinstance(exc, urllib.error.HTTPError) and not isinstance(getattr(exc, "reason", None), TimeoutError)
                detail = exc.read().decode()[:2000] if hasattr(exc, "read") else str(getattr(exc, "reason", ""))[:500]
                entry.update(error=type(exc).__name__, error_detail=detail, latency_s=time.perf_counter() - t0, cost_usd=0.0,
                             transport_failure_before_send=pre_send)
                with LEDGER.open("a") as f:
                    f.write(json.dumps(clean(entry)) + "\n")
                if pre_send and attempt < TRANSPORT_RETRIES:
                    time.sleep(BACKOFF_S[attempt])
                    continue
                raise
            except Exception as exc:  # noqa: BLE001
                entry.update(error=type(exc).__name__, error_detail=str(exc)[:500], latency_s=time.perf_counter() - t0, cost_usd=0.0)
                with LEDGER.open("a") as f:
                    f.write(json.dumps(clean(entry)) + "\n")
                raise
            ch = res["choices"][0]
            u = res.get("usage") or {}
            entry.update(served_model=res.get("model"), usage=u, finish_reason=ch.get("finish_reason"),
                         reasoning_tokens=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                         system_fingerprint=res.get("system_fingerprint"), latency_s=time.perf_counter() - t0, response_id=res.get("id"),
                         cost_usd=round(cost(cfg["model"], u), 6) if not stub else 0.0, stub=bool(stub),
                         served_snapshot_flag=(arm == "mini" and res.get("model") not in (None, "gpt-5.4-mini-2026-03-17")) if not stub else None)
            raw = OUT / "raw_responses"
            raw.mkdir(parents=True, exist_ok=True)
            dump(raw / f"{len(ledger()) + 1:03d}_{meta.get('episode')}_r{meta.get('round')}_{role}.json", res)
            with LEDGER.open("a") as f:
                f.write(json.dumps(clean(entry)) + "\n")
            value = json.loads(ch["message"]["content"])
            validate(value, schema)
            return value, entry

    return call


# --------------------------------------------------------------------------- episode
def run_arm(case, arm, base, stub=None):
    from avmc_extension.phase4.src.evaluate import exact_eval
    from avmc_extension.phase4.src.verifier import verify_episode
    folder = base / arm / case
    cpy = base / arm / "checkpoint_copies" / case
    if cpy.exists():
        shutil.rmtree(cpy)
    cpy.mkdir(parents=True)
    for f in PR.CK_FILES:
        shutil.copy2(q5b.CK / case / f, cpy / f)
    copy_sha = {f: sha_file(cpy / f) for f in PR.CK_FILES}

    def start(family, seed, version, fold, cache=None):
        return PR.start_from_checkpoint(case, folder, src=cpy)

    def finish(ep, family, claim, record, fold, policy, cname):
        st = ep.state
        pre_sha = ep.sv.save(st, folder / "pre_verification.npz")
        ex_pre = exact_eval(ep.sv, st["params"])
        shim = SimpleNamespace(sv=ep.sv, state=ep.state, budget=ep.budget, folder=ep.seed_folder, trace=ep.trace,
                               reinit_count=ep.reinit_count, spec=ep.spec)
        ver = verify_episode(shim, claim, family, exact_eval)
        stc = dict(st)
        stc["sched"] = deepcopy(st["sched"])
        st2, _, _ = ep.sv.train(stc, ep.budget["validation_steps"])
        post_sha = ep.sv.save(st2, folder / "post_verification.npz")
        res = dict(policy=f"agent_{arm}", arm=arm, case=case, family=family, version=ep.spec0.version, seed=ep.spec0.seed, claim=claim,
                   enforced=ver["enforced"], enforcement_reasons=ver["enforcement_reasons"], verdict=ver["verdict"], truth=ver["truth"],
                   scoring=ver["scoring"], used=ep.used, record=record,
                   n_actions=sum(1 for e in ep.events if e.get("event") == "action" and e.get("kind") not in ("train", "terminate")),
                   final_spec=ep.spec.to_json(), target_changes=ep.target_changes, reinitializations=ep.reinit_count,
                   checkpoint_copy_sha256=copy_sha,
                   pre_verification=dict(delta=ex_pre.get("delta"), E_full=ex_pre.get("E_full"), fidelity=ex_pre.get("fidelity"),
                                         params_sha256=pre_sha, lr_scale=st["lr_scale"], step=st["step"]),
                   post_verification=dict(params_sha256=post_sha), arm_config=ARMS[arm])
        dump(folder / "result.json", res)
        return res

    saved = (S5.start_episode, S5.finish, AG.call)
    S5.start_episode, S5.finish, AG.call = start, finish, make_call(arm, stub)
    try:
        return S5.run_agent_episode(*_split(case), folder)
    finally:
        S5.start_episode, S5.finish, AG.call = saved


def _split(c):
    return c.split("_")[0], int(c.split("_s")[1]), c.split("_")[1]


def run(approved):
    p = check_frozen()
    if not approved:
        sys.exit("refusing: pass --approved only after Taonga confirms the budget")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY not set")
    todo = [(c["case"], a) for c in p["cases"] for a in c["arm_order"]]
    bar = Bar(len(todo), "p5b-paired")
    for c, a in todo:
        mark = OUT / "started" / f"{a}_{c}.json"
        if (OUT / a / c / "result.json").exists() or mark.exists():
            bar.update(1, f"{a} {c} (done/started)")
            continue
        if api_calls() + CALLS_PER_EPISODE > p["call_cap"]["total"]:
            print(f"\nstop: {api_calls()} calls used; next episode could exceed the cap")
            break
        dump(mark, dict(t=time.time(), calls_before=api_calls()))
        run_arm(c, a, OUT)
        bar.update(1, f"{a} {c} calls={api_calls()}")
    bar.close()
    print(f"calls {api_calls()}/{p['call_cap']['total']}, cost ${sum(e.get('cost_usd', 0) for e in ledger()):.2f}")


def stubtest():
    """Whole pipeline on one F2 case per arm with a canned schema-valid model and the network blocked."""
    global LEDGER
    real = LEDGER
    LEDGER = P5B / "runs" / "stubtest" / "stub_ledger.jsonl"
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    if LEDGER.exists():
        LEDGER.unlink()

    def blocked(*a, **k):
        raise AssertionError("network used in stub test")

    def stub(role, payload, schema, meta, body):
        r = meta["round"]
        if role == "proposer":
            v = dict(hypotheses=[dict(label="excessive_step_size", probability=0.8, evidence_for="x", evidence_against="y"),
                                 dict(label="healthy", probability=0.2, evidence_for="x", evidence_against="y")],
                     decision="intervene" if r < 3 else "declare",
                     actions=[dict(name="set_lr", args={"peak": 0.005}, semantics="setting", intended_effect="z")] if r == 1 else [],
                     train_steps=10 if r < 3 else 0,
                     prediction=dict(energy_trend="decrease", expect_failed_steps=False, expected_final_batch_energy=-0.5, details="d"),
                     falsifier="f", claim="none" if r < 3 else "unresolved", claim_justification="j")
        else:
            v = dict(previous_prediction="not_applicable", previous_prediction_explanation="e", diagnosis_agreement="agree",
                     updated_diagnosis="excessive_step_size", p_diagnosis=0.8, semantics_errors=[], verdict="approve", revised_actions=[],
                     revised_train_steps=0, claim_decision="continue", explanation="e")
        return dict(model=body["model"] + "-stub", id="stub", choices=[dict(finish_reason="stop", message=dict(content=json.dumps(v)))],
                    usage=dict(prompt_tokens=1, completion_tokens=1))

    saved = urllib.request.urlopen
    urllib.request.urlopen = blocked
    os.environ.setdefault("OPENAI_API_KEY", "stub-no-network")
    out = {}
    try:
        for a in ("mini", "astra"):
            r = run_arm("F2_A_s3047731", a, P5B / "runs" / "stubtest", stub=stub)
            out[a] = dict(claim=r["claim"], enforced=r["enforced"], attempted=r["used"]["attempted"], delta=r["truth"]["delta"])
    finally:
        urllib.request.urlopen = saved
        LEDGER = real
    led = [json.loads(l) for l in (P5B / "runs" / "stubtest" / "stub_ledger.jsonl").read_text().splitlines()]
    out["stub_calls"] = len(led)
    out["models_in_requests"] = sorted({e["requested_model"] for e in led})
    out["real_ledger_exists"] = real.exists()
    dump(P5B / "results" / "stubtest.json", out)
    print(json.dumps(out, indent=1))


def main():
    cmd = sys.argv[1]
    if cmd == "protocol":
        protocol()
    elif cmd == "stubtest":
        stubtest()
    elif cmd == "run":
        run("--approved" in sys.argv)


if __name__ == "__main__":
    main()
