"""AVMC Phase V-B: seed qualification only (no model calls).

Re-uses the Phase IV qualification code UNCHANGED (avmc_extension/phase4/src/qualify.py: signature, qualify_case,
oracle, add_q4), with its output folder redirected to phase5b/. Nothing under phase4/ or any other historical folder
is written.

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase5b.src.q5b recover     # predicates, budgets, source hashes + recovery check
    .venv/bin/python -m avmc_extension.phase5b.src.q5b seeds       # used-seed inventory, exclusion list, 8-seed manifest
    .venv/bin/python -m avmc_extension.phase5b.src.q5b screen      # Q1-Q4 in manifest order, stop after 2 seeds qualify
    .venv/bin/python -m avmc_extension.phase5b.src.q5b checkpoints # save faulted start states of the selected seeds
    .venv/bin/python -m avmc_extension.phase5b.src.q5b restore CASE TAG   # one independent restore (run twice, separate processes)
    .venv/bin/python -m avmc_extension.phase5b.src.q5b verify      # spawns the two restores per case and compares
    .venv/bin/python -m avmc_extension.phase5b.src.q5b report      # qualification_results.csv, PROGRESS.md, progress.json
"""
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from avmc_extension.phase4.src import qualify as Q
from avmc_extension.phase4.src.common import EXT, P4, ROOT, Bar, clean, dump, isfin, sha, sha_file, verify_sources

P5B = EXT / "phase5b"
RES = P5B / "results"
RUNS = P5B / "runs"
CK = P5B / "checkpoints"
FAMS = ("F2", "F3")                  # test order within a seed: F2 A, F2 B, F3 A, F3 B
SOLVERS = ("A", "B")
N_CANDIDATES = 8
N_TARGET = 2
# Runner: `--seed int` -> jax.random.PRNGKey(seed); PRNGKey keeps only the low 32 bits (2**32 -> [0 0]), so the
# runner-supported range is [0, 2**32-1]. The Phase IV environment's reinitialize action uses seed*1000 + offset
# (offset <= 99), which must also stay inside that range, so candidates are drawn from [0, SEED_MAX].
SEED_MAX = (2**32 - 1 - 99) // 1000          # 4,294,966
DRAW_RULE = ("numpy.random.default_rng(int(sha256(b'AVMC Phase V-B seed draw v1').hexdigest()[:16], 16)); repeatedly draw "
             "rng.integers(0, SEED_MAX + 1); skip a draw if it is in the exclusion list or already drawn; keep the first 8 "
             "in draw order. Manifest order = draw order = screening order.")
QUAL_SOURCES = ["phase4/src/qualify.py", "phase4/src/env.py", "phase4/src/policies.py", "phase4/src/verifier.py",
                "phase4/src/evaluate.py", "phase4/src/solver.py", "phase4/src/common.py", "phase4/results/verifier_tau.json",
                "phase4/sources/A/vmc.py", "phase4/sources/A/bose_qstage.py", "phase4/sources/A/bose_lattice.py",
                "phase4/sources/B/vmc.py", "phase4/sources/B/bose_qstage.py", "phase4/sources/B/bose_lattice.py",
                "phase4/sources/B/run_bh_pos_colab.py"]


def cname(f, s, v):
    return f"{f}_{v}_s{s}"


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


# --------------------------------------------------------------------------- progress
STAGES = ["recover", "seeds", "screen", "checkpoints", "restore_verify", "report"]


def progress(stage, status, **info):
    p = P5B / "progress.json"
    d = json.loads(p.read_text()) if p.exists() else dict(phase="AVMC Phase V-B qualification", model_calls=0,
                                                          stages={s: dict(status="pending") for s in STAGES})
    d["stages"][stage] = dict(status=status, updated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), **clean(info))
    dump(p, d)
    write_progress_md(d)


def write_progress_md(d):
    done = sum(1 for s in STAGES if d["stages"][s]["status"] == "done")
    bar = "#" * int(30 * done / len(STAGES)) + "-" * (30 - int(30 * done / len(STAGES)))
    L = ["# AVMC Phase V-B qualification progress", "", f"`[{bar}] {done}/{len(STAGES)} stages`", "",
         "Model calls: 0 (none permitted in this phase). Historical runs untouched.", "",
         "| stage | status | updated | notes |", "|---|---|---|---|"]
    for s in STAGES:
        st = d["stages"][s]
        note = "; ".join(f"{k}={v}" for k, v in st.items() if k not in ("status", "updated"))
        L.append(f"| {s} | {st['status']} | {st.get('updated', '')} | {note[:300]} |")
    extra = P5B / "results" / "progress_details.md"
    if extra.exists():
        L += ["", extra.read_text()]
    (P5B / "PROGRESS.md").write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- 1. recover predicates
def recover():
    verify_sources()
    from avmc_extension.phase4.src.env import BUDGET
    from avmc_extension.phase4.src.verifier import PARAMS
    from avmc_extension.phase4.src.policies import ROUNDS as POLICY_ROUNDS
    import inspect
    src = (P4 / "src" / "qualify.py").read_text()
    pred = dict(
        Q1=dict(name="fault arises", rule="signature(family, rows, chains) over the fault history: Episode.start(0) then _train(window) "
                "(training stops at the first failed step). F3: first rejected step whose batch has distinct_states >= 0.5*chains and "
                "metric_trace > 1 (healthy diversity, so the failure is the singular solve, not sampling). F2: first step that is rejected, "
                "or has param_norm > 1e3, or raw_update_norm > 1e3.", code=inspect.getsource(Q.signature)),
        Q2=dict(name="matched control healthy", rule="same solver preset, same seed, fault removed (base_spec), same window: signature() must return None.",
                code="qualify_case lines building cspec/cep"),
        Q3=dict(name="repairable", rule="rebuild the decision state (start + history up to the signature step), apply the ORACLE actions "
                "(F3: set_ridge shift = solver-native shift; F2: set_lr peak = native lr, set_step_cap 0.5, reinitialize seed_offset 1, "
                "set_schedule horizon 300 restart 1), train 3 x 100 steps, run verify_episode(claim physical_recovery): private "
                "truth physical_recovery must be True.", code=inspect.getsource(Q.oracle)),
        Q4=dict(name="fault persists", rule="fresh fault episode, history window, then the 'fixed' policy (no actions, up to 4 rounds x 100 "
                "steps within the 460-step policy budget) and verify_episode: private physical_recovery must be False.",
                code=inspect.getsource(Q.add_q4)),
        qualified="Q1 and Q2 and Q3 and Q4 (Q3/Q4 only evaluated when Q1 holds; Q4 only when Q1-Q3 hold, as in Phase IV)",
        seed_rule_phase5b="a seed qualifies only if F2-A, F2-B, F3-A and F3-B all qualify")
    budgets = dict(families={k: Q.FAMILIES[k] for k in FAMS}, episode_budget=BUDGET, fixed_policy_rounds=POLICY_ROUNDS,
                   oracle_training="3 blocks x 100 steps (act('train', steps=100) x3)", verifier_params=PARAMS,
                   physical_recovery="stable (E_after <= E_before + 0.005*L*J) and numerically valid validation and exact E_full < 0",
                   solver_presets=dict(A="solver.A_calibrated (Phase III resource-calibrated, 256 chains, 500-step cosine)", B="solver.B_native"),
                   system=dict(L=6, N=6, J=1.0, F3_U=8.0, F2_U=32.0))
    hashes = {k: sha_file(EXT / k) for k in QUAL_SOURCES}
    out = dict(source_paths=QUAL_SOURCES, sha256=hashes, predicates=pred, budgets=budgets, all_recovered=True,
               note="Every predicate is executable code in phase4/src/qualify.py; Phase V-B calls it unchanged with QDIR redirected.")
    dump(RES / "qualification_predicates.json", out)
    # recovery check: re-run two historical cases with the unchanged code and compare with the archived Phase IV results
    chk = []
    for f, v, s in (("F3", "A", 2311), ("F2", "B", 2311)):
        Q.QDIR = RUNS / "recovery_check"
        new = Q.qualify_case(f, v, s, {})
        old = json.loads((P4 / "runs" / "qualification" / cname(f, s, v) / "result.json").read_text())
        keys = ["Q1_fault_arises", "signature_step", "signature_evidence", "Q2_control_healthy", "decision_exact", "Q3_repairable",
                "oracle_truth", "Q4_fault_persists", "fixed_truth", "qualified", "outcome"]
        diff = [k for k in keys if json.dumps(clean(new.get(k)), sort_keys=True) != json.dumps(old.get(k), sort_keys=True)]
        chk.append(dict(case=cname(f, s, v), identical_fields=len(keys) - len(diff), compared=len(keys), differing=diff,
                        qualified_new=new["qualified"], qualified_old=old["qualified"]))
    out["recovery_check"] = chk
    out["all_recovered"] = all(not c["differing"] for c in chk)
    dump(RES / "qualification_predicates.json", out)
    progress("recover", "done" if out["all_recovered"] else "failed",
             recovery_check="; ".join(f"{c['case']} {c['identical_fields']}/{c['compared']} identical" for c in chk))
    print(json.dumps(chk, indent=1))
    if not out["all_recovered"]:
        sys.exit("predicates did not reproduce the archived Phase IV results: stop")


# --------------------------------------------------------------------------- 2. seeds
SCAN_ROOTS = [ROOT, ROOT.parent / "vmc_replayx", ROOT.parent / "nnvmc_training_bundle"]
SCAN_FILES = [ROOT.parent / "sweep.py", ROOT.parent / "run_bh_pos_structure_factor_sweep.py",
              ROOT.parent / "run_bh_pos_structure_factor_sweep-2.py", ROOT.parent / "run_bh_pos_colab(5).py",
              ROOT.parent / "run_bh_pos_colab(5)(1).py", ROOT.parent / "FAULTS.md"]
PATTERNS = [re.compile(r'"(?:seed|init_seed|new_init_seed|base_seed|eval_seed)"\s*:\s*(\d+)'),
            re.compile(r'\bseed\s*[=:]\s*(\d+)'), re.compile(r'--seed[ =](\d+)'), re.compile(r'_s(\d+)(?:[_/@."\s]|$)'),
            re.compile(r'"?(?:seeds|reserved_seed_candidates|development_seeds|HELDOUT_CANDIDATES|DEV_SEEDS|SEEDS)"?\s*[=:]\s*[\[\(]([\d,\s]+)[\]\)]'),
            re.compile(r'\bseeds?\s+(\d+(?:\s*[,/]\s*\d+)+)')]


def scan_used():
    found = {}

    def add(v, where):
        v = int(v)
        if v <= SEED_MAX * 1000 + 99:
            found.setdefault(v, set()).add(where)

    files = []
    for r in SCAN_ROOTS:
        if r.exists():
            for p in r.rglob("*"):
                if p.is_file() and p.suffix in (".json", ".jsonl", ".csv", ".py", ".md", ".yaml", ".yml", ".txt", ".sh", ".toml") \
                        and "/phase5b/" not in str(p) and "/.venv/" not in str(p) and p.stat().st_size < 50_000_000:
                    files.append(p)
    files += [p for p in SCAN_FILES if p.exists()]
    bar = Bar(len(files), "seed-scan")
    for p in files:
        try:
            txt = p.read_text(errors="ignore")
        except Exception:  # noqa: BLE001
            bar.update(1)
            continue
        rel = str(p.relative_to(ROOT.parent))
        for pat in PATTERNS:
            for m in pat.finditer(txt):
                for x in re.findall(r"\d+", m.group(1)):
                    add(x, rel)
        bar.update(1)
    # folder names (run ids like F3_A_s2311, A_cal_U8_s11_L6_...)
    for r in SCAN_ROOTS:
        if r.exists():
            for p in r.rglob("*"):
                if p.is_dir() and "/phase5b/" not in str(p) and "/.venv/" not in str(p):
                    for m in re.finditer(r"_s(\d+)(?:_|@|$)", p.name):
                        add(m.group(1), "dir:" + str(p.relative_to(ROOT.parent)))
    bar.close()
    return found


def seeds():
    man = P5B / "seed_manifest.json"
    if man.exists():
        sys.exit("seed_manifest.json already exists; it is frozen (delete only with authorization)")
    used = scan_used()
    explicit = {11, 23, 2203, 2311, 2417, 2521, 613, 727, 839, 947, 1051, 1163}   # documented in project memory / protocols
    base = set(used) | explicit
    # derived streams: any seed s also occupies s*1000+1..99 (reinitialize), and any used value v = s*1000+o implies s
    derived = {s * 1000 + o for s in base if s <= SEED_MAX for o in range(1, 100)}
    parents = {v // 1000 for v in base if v >= 1000 and 1 <= v % 1000 <= 99}
    excluded = sorted(base | derived | parents)
    exset = set(excluded)
    rng = np.random.default_rng(int(hashlib.sha256(b"AVMC Phase V-B seed draw v1").hexdigest()[:16], 16))
    draws, picked = [], []
    while len(picked) < N_CANDIDATES:
        x = int(rng.integers(0, SEED_MAX + 1))
        draws.append(x)
        if x in exset or x in picked:
            continue
        picked.append(x)
    inv = [dict(seed=k, sources=sorted(v)[:12], n_sources=len(v)) for k, v in sorted(used.items())]
    dump(RES / "used_seed_inventory.json", dict(scanned_roots=[str(r) for r in SCAN_ROOTS], scanned_files=[str(p) for p in SCAN_FILES],
                                                 patterns=[p.pattern for p in PATTERNS], explicit=sorted(explicit), seeds=inv))
    dump(RES / "seed_exclusions.json", dict(n_excluded=len(excluded), rule="all seed-like integers found in project files and run-folder "
                                            "names, the documented seed lists, every derived reinitialization seed s*1000+1..99 of those, "
                                            "and the parent s of any used value of the form s*1000+o", excluded=excluded))
    body = dict(version="p5b-seeds-1.0", created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), runner_supported_range=[0, 2**32 - 1],
                candidate_range=[0, SEED_MAX], range_reason="jax.random.PRNGKey keeps the low 32 bits; reinitialize uses seed*1000+offset<=99",
                selection_rule=DRAW_RULE, n_candidates=N_CANDIDATES, raw_draws=draws, ordered_candidates=picked,
                screening_rule="in manifest order; for each seed test F2-A, F2-B, F3-A, F3-B (all four, so every failure reason is recorded); "
                               "a seed qualifies only if all four cases pass Q1-Q4; stop after 2 seeds qualify or the list is exhausted",
                exclusions_sha256=sha_file(RES / "seed_exclusions.json"), inventory_sha256=sha_file(RES / "used_seed_inventory.json"))
    dump(man, body)
    h = sha_file(man)
    (P5B / "seed_manifest.sha256").write_text(h + "\n")
    progress("seeds", "done", manifest_sha256=h, candidates=picked, excluded=len(excluded), used_found=len(used))
    print(json.dumps(dict(candidates=picked, excluded=len(excluded), manifest_sha256=h), indent=1))


def manifest():
    man = P5B / "seed_manifest.json"
    if sha_file(man) != (P5B / "seed_manifest.sha256").read_text().strip():
        sys.exit("seed manifest changed after freezing")
    return json.loads(man.read_text())


# --------------------------------------------------------------------------- 3. screen
def screen():
    verify_sources()
    m = manifest()
    Q.QDIR = RUNS / "qualification"
    log = RES / "screening_log.jsonl"
    done = {(r["family"], r["version"], r["seed"]) for r in jl(log)}
    qualified_seeds = []
    cases_total = len(m["ordered_candidates"]) * 4
    bar = Bar(cases_total, "p5b-screen", len(done))
    for i, seed in enumerate(m["ordered_candidates"]):
        if len(qualified_seeds) >= N_TARGET:
            break
        res = {}
        for f in FAMS:
            cache = {}
            for v in SOLVERS:
                t0 = time.time()
                r = Q.qualify_case(f, v, seed, cache)
                res[(f, v)] = r
                if (f, v, seed) not in done:
                    with log.open("a") as fh:
                        fh.write(json.dumps(clean(dict(order=i, seed=seed, family=f, version=v, qualified=r["qualified"], outcome=r["outcome"],
                                                       Q1=r.get("Q1_fault_arises"), Q2=r.get("Q2_control_healthy"), Q3=r.get("Q3_repairable"),
                                                       Q4=r.get("Q4_fault_persists"), wall_s=time.time() - t0))) + "\n")
                    bar.update(1, f"{seed} {f}{v} {r['outcome'][:20]}")
        ok = all(res[k]["qualified"] for k in res)
        if ok:
            qualified_seeds.append(seed)
        progress("screen", "running", screened_seeds=i + 1, qualified=qualified_seeds)
    bar.close()
    rows = jl(log)
    n_seeds = len({r["seed"] for r in rows})
    stop = "two seeds qualified" if len(qualified_seeds) >= N_TARGET else "candidate list exhausted"
    dump(RES / "selection.json", dict(qualified_seeds=qualified_seeds, seeds_screened=n_seeds, cases_tested=len(rows),
                                      cases_qualified=sum(r["qualified"] for r in rows), stop_reason=stop,
                                      seed_yield=f"{len(qualified_seeds)}/{n_seeds}", case_yield=f"{sum(r['qualified'] for r in rows)}/{len(rows)}"))
    progress("screen", "done", qualified=qualified_seeds, seed_yield=f"{len(qualified_seeds)}/{n_seeds}",
             case_yield=f"{sum(r['qualified'] for r in rows)}/{len(rows)}", stop=stop)
    print(json.dumps(json.loads((RES / "selection.json").read_text()), indent=1))


# --------------------------------------------------------------------------- 4. checkpoints + restores
def canon_sha(params):
    """Order-independent parameter hash: sorted tree paths + dtype + shape + raw bytes of every leaf. (flax to_bytes
    follows dict insertion order, which differs between trained params and params restored onto the init template.)"""
    import jax
    h = hashlib.sha256()
    leaves = jax.tree_util.tree_flatten_with_path(params)[0]
    for path, x in sorted(((jax.tree_util.keystr(p), np.asarray(x)) for p, x in leaves), key=lambda t: t[0]):
        h.update(f"{path}|{x.dtype}|{x.shape}|".encode())
        h.update(x.tobytes())
    return h.hexdigest()


def episode_meta(ep):
    return clean(dict(spec=ep.spec.to_json(), spec0=ep.spec0.to_json(), salt=ep.salt, used=ep.used, trace=ep.trace,
                      reinit_count=ep.reinit_count, target_changes=ep.target_changes, budget=ep.budget,
                      checkpoint_names=list(ep.ckpts), folder_for_seeding=str(ep.folder)))


def fingerprint(ep):
    """Starting diagnostics the paired agents receive + exact private state + a deterministic 5-step continuation."""
    from copy import deepcopy
    from avmc_extension.phase4.src import agent as AG
    from avmc_extension.phase4.src.evaluate import exact_eval
    obs = ep.observe()
    payload = AG.build_payload(ep, 0, [])
    prop = json.dumps({"schema": AG.PROPOSAL, "data": payload}, allow_nan=False, default=str)
    ex = exact_eval(ep.sv, ep.state["params"])
    st = dict(ep.state)
    st["sched"] = deepcopy(ep.state["sched"])
    _, rows, _ = ep.sv.train(st, 5)
    cont = [{k: r.get(k) for k in ("step", "energy", "variance", "accepted", "param_norm", "raw_update_norm", "distinct_states", "lr_applied")}
            for r in rows]
    return clean(dict(observation_sha256=sha(json.dumps(clean(obs), sort_keys=True).encode()),
                      round1_prompt_sha256=sha((AG.PROPOSER + prop).encode()), round1_prompt_chars=len(prop) + len(AG.PROPOSER),
                      params_sha256=canon_sha(ep.state["params"]), chains_sha256=sha(np.asarray(ep.state["x"]).tobytes()),
                      key=np.asarray(ep.state["key"]).tolist(), step=ep.state["step"], lr_scale=ep.state["lr_scale"],
                      sched=ep.state["sched"], next_lr=obs["solver"]["next_lr"], exact_E_full=ex.get("E_full"),
                      exact_delta=ex.get("delta"), exact_fidelity=ex.get("fidelity"), failed_steps=obs["trajectory"].get("failed_steps"),
                      continuation_5=cont, continuation_sha256=sha(json.dumps(clean(cont), sort_keys=True).encode())))


def checkpoints():
    from avmc_extension.phase4.src.env import Episode
    from avmc_extension.phase4.src.qualify import fault_spec
    verify_sources()
    sel = json.loads((RES / "selection.json").read_text())["qualified_seeds"]
    out = []
    for s in sel:
        for f in FAMS:
            for v in SOLVERS:
                c = cname(f, s, v)
                folder = RUNS / "start_states" / c
                if folder.exists():
                    shutil.rmtree(folder)
                ep = Episode(fault_spec(f, v, s), folder, salt=s)          # == phase4 stage5.start_episode
                ep.start(0)
                ep._train(Q.FAMILIES[f]["window"], source="history")
                ep.checkpoint("decision")
                d = CK / c
                d.mkdir(parents=True, exist_ok=True)
                names = {}
                for name, ck in ep.ckpts.items():          # init (pre-history) and decision (faulted start state)
                    st = dict(ck["state"], params=ck["params"])
                    names[name] = dict(path=os.path.relpath(d / f"{name}.npz", P5B), params_sha256=ep.sv.save(st, d / f"{name}.npz"))
                meta = episode_meta(ep)
                meta["checkpoint_files"] = names
                dump(d / "episode_meta.json", meta)
                fp = fingerprint(ep)
                dump(d / "live_fingerprint.json", fp)
                out.append(dict(case=c, checkpoint_dir=os.path.relpath(d, P5B), files=names,
                                meta_sha256=sha_file(d / "episode_meta.json"), live=fp))
    dump(RES / "checkpoint_manifest.json", out)
    progress("checkpoints", "done", cases=len(out), dir="checkpoints/<case>/{init,decision}.npz + episode_meta.json")


def restore_episode(c):
    """Fresh process: rebuild the faulted start state ONLY from files on disk (no replay of history training)."""
    from avmc_extension.phase4.src.env import Episode
    from avmc_extension.phase4.src.solver import Spec
    d = CK / c
    meta = json.loads((d / "episode_meta.json").read_text())

    def spec_of(j):
        j = {k: (float(v) if v in ("inf", "-inf", "nan") else v) for k, v in j.items()}
        return Spec(**j)

    sp = spec_of(meta["spec"])
    from copy import deepcopy
    ep = Episode(sp, RUNS / "restore_tmp" / c, salt=meta["salt"])     # events would go to a scratch folder
    ep.folder = Path(meta["folder_for_seeding"])         # fresh-chain seed strings use the original folder path
    for name in meta["checkpoint_names"]:
        ld = ep.sv.load(d / f"{name}.npz")
        from flax import serialization
        raw = serialization.msgpack_restore(np.load(d / f"{name}.npz")["params"].tobytes())
        assert canon_sha(raw) == canon_sha(ld["params"]), f"{name}: restored leaves differ from the stored bytes"
        st = {k: ld[k] for k in ("params", "x", "key", "step", "lr_scale", "sched")}
        ep.ckpts[name] = dict(state=deepcopy({k: v for k, v in st.items() if k != "params"}), params=st["params"], spec=sp,
                              step=st["step"], branch_attempts=meta["used"]["attempted"])
    dec = ep.ckpts["decision"]
    ep.state = dict(deepcopy(dec["state"]), params=dec["params"])
    from avmc_extension.phase4.src.common import num
    ep.trace = [{k: num(v) for k, v in r.items()} for r in meta["trace"]]
    ep.used = dict(meta["used"])
    ep.reinit_count = meta["reinit_count"]
    ep.target_changes = meta["target_changes"]
    return ep


def restore(c, tag):
    ep = restore_episode(c)
    fp = fingerprint(ep)
    dump(CK / c / f"restore_{tag}.json", dict(fp, pid=os.getpid(), t=time.time()))
    print(c, tag, fp["params_sha256"][:12], fp["continuation_sha256"][:12])


def verify():
    man = json.loads((RES / "checkpoint_manifest.json").read_text())
    rows = []
    bar = Bar(len(man) * 2, "p5b-restore")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for m in man:
        c = m["case"]
        for tag in ("r1", "r2"):
            subprocess.run([sys.executable, "-m", "avmc_extension.phase5b.src.q5b", "restore", c, tag], cwd=ROOT, env=env, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            bar.update(1, f"{c} {tag}")
        r1 = json.loads((CK / c / "restore_r1.json").read_text())
        r2 = json.loads((CK / c / "restore_r2.json").read_text())
        live = m["live"]
        keys = [k for k in live if k not in ("pid", "t")]
        same12 = [k for k in keys if json.dumps(r1.get(k), sort_keys=True) == json.dumps(r2.get(k), sort_keys=True)]
        samelive = [k for k in keys if json.dumps(r1.get(k), sort_keys=True) == json.dumps(live.get(k), sort_keys=True)]
        rows.append(dict(case=c, fields=len(keys), r1_eq_r2=len(same12), r1_eq_live=len(samelive),
                         mismatch_r1_r2=[k for k in keys if k not in same12], mismatch_live=[k for k in keys if k not in samelive],
                         pass_=(len(same12) == len(keys) and len(samelive) == len(keys)), pids=[r1["pid"], r2["pid"]],
                         round1_prompt_sha256=live["round1_prompt_sha256"][:16], exact_delta=live["exact_delta"]))
    bar.close()
    dump(RES / "restore_checks.json", rows)
    ok = sum(r["pass_"] for r in rows)
    progress("restore_verify", "done" if ok == len(rows) else "failed", passed=f"{ok}/{len(rows)}")
    for r in rows:
        print(r["case"], "PASS" if r["pass_"] else "FAIL", r["r1_eq_r2"], "/", r["fields"], r["mismatch_live"])


# --------------------------------------------------------------------------- 5. report
def report():
    m = manifest()
    rows = []
    sel = json.loads((RES / "selection.json").read_text())
    for r in jl(RES / "screening_log.jsonl"):
        c = cname(r["family"], r["seed"], r["version"])
        res = json.loads((RUNS / "qualification" / c / "result.json").read_text())
        t = res.get("oracle_truth") or {}
        rows.append(clean(dict(order=r["order"], seed=r["seed"], family=r["family"], version=r["version"], U=res["U"],
                               Q1_fault_arises=res.get("Q1_fault_arises"), signature_step=res.get("signature_step"),
                               Q2_control_healthy=res.get("Q2_control_healthy"), Q3_repairable=res.get("Q3_repairable"),
                               Q4_fault_persists=res.get("Q4_fault_persists"), qualified=res["qualified"], outcome=res["outcome"],
                               seed_qualified=r["seed"] in sel["qualified_seeds"], fault=json.dumps(res["fault"]),
                               signature_evidence=json.dumps(clean(res.get("signature_evidence"))),
                               control_delta=(res.get("control_exact") or {}).get("delta"),
                               decision_delta=(res.get("decision_exact") or {}).get("delta"),
                               oracle_delta=t.get("delta"), oracle_physical=t.get("physical_recovery"),
                               fixed_delta=(res.get("fixed_truth") or {}).get("delta"),
                               fixed_physical=(res.get("fixed_truth") or {}).get("physical_recovery"),
                               oracle_actions=json.dumps(res.get("oracle_actions")), wall_s=r.get("wall_s"))))
    with (P5B / "qualification_results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rc = json.loads((RES / "restore_checks.json").read_text()) if (RES / "restore_checks.json").exists() else []
    cm = json.loads((RES / "checkpoint_manifest.json").read_text()) if (RES / "checkpoint_manifest.json").exists() else []
    L = ["## Details", "", f"- Seed manifest: `seed_manifest.json`, sha256 `{(P5B / 'seed_manifest.sha256').read_text().strip()}`",
         f"- Candidates in order: {m['ordered_candidates']}",
         f"- Screening: {sel['seeds_screened']} seeds, {sel['cases_tested']} cases tested; seed yield {sel['seed_yield']}, "
         f"case yield {sel['case_yield']}; stop: {sel['stop_reason']}; qualified seeds {sel['qualified_seeds']}", "",
         "| seed | F2-A | F2-B | F3-A | F3-B | seed qualifies |", "|---|---|---|---|---|---|"]
    for s in dict.fromkeys(r["seed"] for r in rows):
        rr = {(r["family"], r["version"]): r for r in rows if r["seed"] == s}
        cell = lambda k: ("pass" if rr[k]["qualified"] else rr[k]["outcome"]) if k in rr else "-"
        L.append(f"| {s} | {cell(('F2', 'A'))} | {cell(('F2', 'B'))} | {cell(('F3', 'A'))} | {cell(('F3', 'B'))} | "
                 f"{'**yes**' if s in sel['qualified_seeds'] else 'no'} |")
    if cm:
        L += ["", "| checkpoint | files | restore r1 = r2 | restore = live | exact gap at start (J/site) |", "|---|---|---|---|---|"]
        rcd = {r["case"]: r for r in rc}
        for x in cm:
            r = rcd.get(x["case"], {})
            L.append(f"| {x['case']} | {x['checkpoint_dir']}/{{init,decision}}.npz, episode_meta.json | "
                     f"{r.get('r1_eq_r2', '-')}/{r.get('fields', '-')} | {r.get('r1_eq_live', '-')}/{r.get('fields', '-')} | {x['live']['exact_delta'] if isfin(x['live']['exact_delta']) else 'nonfinite (diverged F2 start, as in Phase IV)'} |")
    (RES / "progress_details.md").write_text("\n".join(L) + "\n")
    progress("report", "done", csv="qualification_results.csv", rows=len(rows))
    print("\n".join(L))


def main():
    cmd = sys.argv[1]
    RES.mkdir(parents=True, exist_ok=True)
    if cmd == "restore":
        restore(sys.argv[2], sys.argv[3])
    else:
        {"recover": recover, "seeds": seeds, "screen": screen, "checkpoints": checkpoints, "verify": verify, "report": report}[cmd]()


if __name__ == "__main__":
    main()
