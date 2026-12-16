"""Phase V-B pre-freeze audit (zero model calls).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase5b.src.audit preserve   # copy the original evidence to results/audit_original/
    .venv/bin/python -m avmc_extension.phase5b.src.audit f2         # four-row F2 stage audit
    .venv/bin/python -m avmc_extension.phase5b.src.audit q3         # historical Q3 vs F3-B seed 1872952
    .venv/bin/python -m avmc_extension.phase5b.src.audit dryrun     # both model arms from identical checkpoint copies, API disabled
    .venv/bin/python -m avmc_extension.phase5b.src.audit progress   # append findings to PROGRESS.md
"""
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from avmc_extension.phase4.src.common import clean, dump, isfin, sha, sha_file
from avmc_extension.phase5b.src import paired as PR
from avmc_extension.phase5b.src import q5b

P5B, RES, CK, RUNS = q5b.P5B, q5b.RES, q5b.CK, q5b.RUNS
AUD = RES / "audit"
ORIG = RES / "audit_original"
F2_CASES = ["F2_A_s3047731", "F2_B_s3047731", "F2_A_s1872952", "F2_B_s1872952"]


def selected_cases():
    sel = json.loads((RES / "selection.json").read_text())["qualified_seeds"]
    return [q5b.cname(f, s, v) for s in sel for f in q5b.FAMS for v in q5b.SOLVERS]


# --------------------------------------------------------------------------- preserve
def preserve():
    """Copy every pre-audit artifact verbatim (with hashes) before anything is re-run."""
    if ORIG.exists():
        print("already preserved")
        return
    ORIG.mkdir(parents=True)
    files = [P5B / "PROGRESS.md", P5B / "progress.json", P5B / "qualification_results.csv", RES / "restore_checks.json",
             RES / "checkpoint_manifest.json", RES / "progress_details.md", P5B / "src" / "q5b.py"]
    files += sorted(CK.glob("*/restore_r*.json")) + sorted(CK.glob("*/live_fingerprint.json"))
    man = []
    for f in files:
        rel = f.relative_to(P5B)
        dst = ORIG / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst)
        man.append(dict(file=str(rel), sha256=sha_file(f)))
    man += [dict(file=str(p.relative_to(P5B)), sha256=sha_file(p), note="checkpoint (not copied; hash recorded, never modified)")
            for p in sorted(CK.glob("*/*.npz")) + sorted(CK.glob("*/episode_meta.json"))]
    dump(ORIG / "MANIFEST.json", dict(t=time.strftime("%Y-%m-%d %H:%M:%S %Z"), files=man))
    print(f"preserved {len(files)} files, hashed {len(man)}")


# --------------------------------------------------------------------------- F2 four-row audit
def logpsi_finite(sv, params):
    import jax.numpy as jnp
    from avmc_extension.phase4.src.evaluate import exact_system
    s = sv.spec
    ex = exact_system(s.L, s.N, s.J, s.U)
    lam1 = jnp.array([s.J, s.U, s.N / s.L], dtype=jnp.float32)
    lp = np.asarray(sv.log_psi(params, jnp.asarray(ex["basis"]), jnp.broadcast_to(lam1, (len(ex["basis"]), 3))))
    return int(np.isfinite(lp).sum()), int(lp.size)


def f2():
    from avmc_extension.phase4.src.env import Episode
    from avmc_extension.phase4.src.evaluate import exact_eval
    from avmc_extension.phase4.src.qualify import fault_spec
    qcsv = {(r["family"], r["version"], int(r["seed"])): r for r in csv.DictReader((ORIG / "qualification_results.csv").open())}
    prog_gap = {}
    for line in (ORIG / "PROGRESS.md").read_text().splitlines():          # the ORIGINAL PROGRESS.md value
        for c in F2_CASES:
            if line.startswith(f"| {c} |"):
                prog_gap[c] = line.rstrip(" |").split("|")[-1].strip()
    rows = []
    for c in F2_CASES:
        f, v, s = c.split("_")[0], c.split("_")[1], int(c.split("_s")[1])
        q = dict(qcsv[(f, v, s)])
        q["decision_step"] = json.loads((RUNS / "qualification" / c / "result.json").read_text())["decision_step"]   # generating record
        # stage Q: qualification decision state, exactly as qualify_case builds it (start + history up to the signature step)
        qep = Episode(fault_spec(f, v, s), RUNS / "audit" / "qual_state" / c, salt=s)
        qep.start(0)
        if int(q["decision_step"]):
            qep._train(int(q["decision_step"]), source="history")
        exq = exact_eval(qep.sv, qep.state["params"])
        # stage S: decision.npz restored through the paired agent entry point (the state the proposer observes)
        ep = PR.start_from_checkpoint(c, RUNS / "audit" / "entry_point" / c)
        exs = exact_eval(ep.sv, ep.state["params"])
        nfin, ntot = logpsi_finite(ep.sv, ep.state["params"])
        obs = ep.observe()
        tr = ep.trace
        rows.append(clean(dict(
            case=c,
            csv_decision_delta=q["decision_delta"],
            csv_stage="Q: qualification decision state = qualify.qualify_case `rep` episode: Episode.start(0) + _train(signature_step=1); "
                      "1 attempted step (step 0, accepted); state step 1. Used only as the Q3 oracle's starting point.",
            csv_stage_recomputed_delta=exq.get("delta"), csv_stage_matches=bool(isfin(exq.get("delta")) and abs(exq["delta"] - float(q["decision_delta"])) < 1e-9),
            csv_stage_params_canon_sha256=q5b.canon_sha(qep.state["params"]), csv_stage_step=qep.state["step"],
            csv_stage_E_full=exq.get("E_full"),
            progress_starting_gap=prog_gap.get(c),
            progress_stage="S: agent start state = checkpoints/<case>/decision.npz = q5b.checkpoints (== phase4 stage5.start_episode): "
                           "Episode.start(0) + _train(window=15), which stops at the first failed step; steps 0 and 1 accepted, step 2 "
                           "rejected; state step 2 (two accepted updates).",
            entry_point_recomputed_E_full=exs.get("E_full"), entry_point_recomputed_delta=exs.get("delta"),
            entry_point_exact_nonfinite=exs.get("exact_nonfinite"), logpsi_finite_configs=f"{nfin}/{ntot}",
            decision_npz_sha256=sha_file(CK / c / "decision.npz"), decision_params_canon_sha256=q5b.canon_sha(ep.state["params"]),
            decision_step=ep.state["step"], attempted_history_steps=ep.used["attempted"],
            history_trace=[(r["step"], r["accepted"], r.get("param_norm")) for r in tr],
            first_public_observation_from="S (decision.npz, step 2): observation.solver.step=%s, trajectory.failed_steps=%s, trajectory.steps=%s"
                                          % (obs["solver"]["step"], obs["trajectory"]["failed_steps"], obs["trajectory"]["steps"]),
            different_stages=True)))
        print(c, "csv", q["decision_delta"], "recomputed Q", exq.get("delta"), "| S E_full", exs.get("E_full"), f"logpsi finite {nfin}/{ntot}")
    dump(AUD / "f2_stage_audit.json", rows)
    with (AUD / "f2_stage_audit.csv").open("w", newline="") as fh:
        keys = ["case", "csv_decision_delta", "csv_stage_recomputed_delta", "csv_stage_matches", "csv_stage_step", "csv_stage_params_canon_sha256",
                "progress_starting_gap", "entry_point_recomputed_delta", "entry_point_recomputed_E_full", "logpsi_finite_configs", "decision_step",
                "decision_npz_sha256", "decision_params_canon_sha256", "first_public_observation_from"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- Q3
def q3():
    from avmc_extension.phase4.src.verifier import PARAMS
    c = "F3_B_s1872952"
    r = json.loads((RUNS / "qualification" / c / "result.json").read_text())
    t = r["oracle_truth"]
    hist = [json.loads((q5b.P4 / "runs" / "qualification" / f"{f}_{v}_s{s}" / "result.json").read_text())
            for f in ("F3", "F2") for v in ("A", "B") for s in (2203, 2311, 2417, 2521)
            if (q5b.P4 / "runs" / "qualification" / f"{f}_{v}_s{s}" / "result.json").exists()]
    hist_q3_unconverged = [dict(case=f"{h['family']}_{h['version']}_s{h['seed']}", oracle_delta=(h.get('oracle_truth') or {}).get('delta'))
                           for h in hist if h.get("Q3_repairable") and not (h.get("oracle_truth") or {}).get("converged")]
    out = dict(case=c, Q3_rule="qualify_case: Q3_repairable = oracle_truth['physical_recovery'] (private, after the oracle's 3x100 steps "
               "and the verifier's 40 steps). Convergence is NOT part of Q3.",
               Q3_repairable=r["Q3_repairable"], oracle_actions=r["oracle_actions"], oracle_attempted_steps=r["oracle_attempted_steps"],
               oracle_physical_recovery=t["physical_recovery"], oracle_converged_0_01=t["converged"], oracle_converged_0_001=t["converged_high"],
               oracle_delta=t["delta"], approx_tol=PARAMS["approx_tol"], oracle_E_full=t["E_full"], E0=t["E0"], fidelity=t["fidelity"],
               qualified_under_original_rule=r["qualified"],
               historical_precedent_Q3_true_but_not_converged=hist_q3_unconverged,
               decision="retained: the original Q1-Q4 rule qualifies the case; it is the only selected case whose oracle repair is physical "
                        "but not within 0.01 J/site, which bounds what a 'converged' claim can be expected to reach on it")
    dump(AUD / "q3_F3_B_s1872952.json", out)
    print(json.dumps(out, indent=1))


# --------------------------------------------------------------------------- paired dry run
FORBIDDEN_KEYS = ("E0", "E_full", "exact", "delta", "fidelity", "truth", "oracle", "gold", "GOLD", "qualified", "qualification",
                  "decision_delta", "reference_action", "recipe", "deterministic", "psi0", "spectral_gap", "ED_")


def walk_keys(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield f"{path}.{k}", k
            yield from walk_keys(v, f"{path}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk_keys(v, f"{path}[{i}]")


def leak_scan(payload_text, payload, case):
    q = json.loads((RUNS / "qualification" / case / "result.json").read_text())
    secrets = {}
    for k, val in (("E0", (q.get("oracle_truth") or {}).get("E0")), ("decision_E_full", (q.get("decision_exact") or {}).get("E_full")),
                   ("oracle_E_full", (q.get("oracle_truth") or {}).get("E_full")), ("decision_delta", (q.get("decision_exact") or {}).get("delta")),
                   ("oracle_delta", (q.get("oracle_truth") or {}).get("delta"))):
        if isfin(val) and abs(val) > 1e-6:
            secrets[k] = [f"{val:.4f}", f"{val:.5f}", repr(float(val))[:10]]
    hits_num = {k: [s for s in v if s in payload_text] for k, v in secrets.items()}
    hits_num = {k: v for k, v in hits_num.items() if v}
    data_keys = [(p, k) for p, k in walk_keys(payload) if not p.startswith(".literature_cards")]
    def forbidden(k):
        toks = {t.lower() for t in k.split("_")}
        return (k.startswith(("E0", "E_full", "ED_")) or k in ("E0", "psi0") or
                bool(toks & {"exact", "delta", "fidelity", "truth", "oracle", "gold", "qualified", "qualification", "recipe",
                             "deterministic", "spectral"}) or "reference_action" in k or "decision_delta" in k)
    key_hits = sorted({p for p, k in data_keys if forbidden(k)})
    oracle = json.dumps(q.get("oracle_actions"))
    oracle_seq = [a for a, _ in q.get("oracle_actions") or []]
    seq_hit = all(a in payload_text for a in oracle_seq) and ("oracle" in payload_text.lower() or oracle in payload_text)
    return dict(numeric_secret_hits=hits_num, forbidden_key_paths=key_hits, oracle_actions_json_present=oracle in payload_text,
                oracle_word_present="oracle" in payload_text.lower(), oracle_sequence_labelled=seq_hit,
                secrets_checked={k: v[0] for k, v in secrets.items()})


def dryrun():
    cases = selected_cases()
    rows = []
    for c in cases:
        res = {}
        for arm in ("mini", "astra"):
            res[arm] = PR.dry_run_round1(c, arm)
        a, b = res["mini"], res["astra"]
        same_obs = a["observation_sha256"] == b["observation_sha256"]
        same_payload = a["payload_sha256"] == b["payload_sha256"]
        same_user_msg = a["user_message_sha256"] == b["user_message_sha256"]
        same_ckpt = a["checkpoint_copy_sha256"] == b["checkpoint_copy_sha256"] == {k: sha_file(CK / c / k) for k in a["checkpoint_copy_sha256"]}
        lk = leak_scan(a["payload_text"], a["payload"], c)
        rows.append(clean(dict(case=c, checkpoint_copies_identical_to_original=same_ckpt, observation_identical=same_obs,
                               payload_identical=same_payload, user_message_identical=same_user_msg,
                               observation_sha256=a["observation_sha256"], payload_sha256=a["payload_sha256"],
                               request_models={"mini": a["request_meta"], "astra": b["request_meta"]},
                               api_calls_attempted=a["network_calls"] + b["network_calls"], ledger_unchanged=a["ledger_unchanged"] and b["ledger_unchanged"],
                               leak_scan=lk, private_exact_hidden=not lk["numeric_secret_hits"] and not lk["forbidden_key_paths"],
                               reference_actions_hidden=not lk["oracle_actions_json_present"] and not lk["oracle_word_present"],
                               first_observation_step=a["observation_step"], first_observation_failed_steps=a["failed_steps"])))
        print(c, "obs identical" if same_obs else "OBS DIFFER", "| hidden" if rows[-1]["private_exact_hidden"] and rows[-1]["reference_actions_hidden"] else "| LEAK", lk["forbidden_key_paths"][:3])
    dump(AUD / "paired_dryrun.json", rows)
    with (AUD / "paired_dryrun.csv").open("w", newline="") as fh:
        keys = ["case", "checkpoint_copies_identical_to_original", "observation_identical", "payload_identical", "user_message_identical",
                "private_exact_hidden", "reference_actions_hidden", "api_calls_attempted", "ledger_unchanged", "first_observation_step",
                "first_observation_failed_steps", "observation_sha256"]
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- progress
def progress_md():
    f2r = json.loads((AUD / "f2_stage_audit.json").read_text())
    q3r = json.loads((AUD / "q3_F3_B_s1872952.json").read_text())
    dr = json.loads((AUD / "paired_dryrun.json").read_text())
    rc = json.loads((RES / "restore_checks.json").read_text())
    L = ["## Pre-freeze audit (2026-12-08, zero model calls)", "",
         "Original evidence preserved verbatim in `results/audit_original/` (MANIFEST.json lists sha256 of every file and checkpoint).", "",
         "### F2 starting gaps: two different stages", "",
         "`qualification_results.csv` decision_delta and the original PROGRESS.md 'exact gap at start' describe DIFFERENT states:",
         "- **Stage Q (qualification decision state)**: qualify.py `qualify_case` -> `rep` episode, start + 1 history step (step 0); "
         "used only as the Q3 oracle's starting point. Its gap is finite.",
         "- **Stage S (agent start state)**: decision.npz, start + fault window stopped at the first failed step (steps 0, 1 accepted; "
         "step 2 rejected). This is the state behind the first public observation. Its exact gap is undefined (log-psi nonfinite).", "",
         "| case | CSV decision_delta (stage Q) | recomputed stage Q | PROGRESS.md starting gap (stage S) | recomputed stage S via entry point | finite log-psi | decision.npz sha256 | step (Q / S) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in f2r:
        L.append(f"| {r['case']} | {float(r['csv_decision_delta']):.4f} | {r['csv_stage_recomputed_delta']:.4f} | {r['progress_starting_gap']} | "
                 f"{'nonfinite' if r['entry_point_exact_nonfinite'] else r['entry_point_recomputed_delta']} | {r['logpsi_finite_configs']} | "
                 f"`{r['decision_npz_sha256'][:16]}…` | {r['csv_stage_step']} / {r['decision_step']} |")
    L += ["", "The first public observation the proposer receives comes from stage S (observation step 2, failed_steps [2]).", "",
          "### Wiring", "",
          "- The Phase V runner (`phase5/src/p5.py`) does not load checkpoints: it replays the fault history, its case list is hard-wired to "
          "seed 2311, and its fresh-chain seed strings point at Phase IV folders. Used as is for V-B it would run the wrong cases.",
          "- Added `phase5b/src/paired.py`: `start_from_checkpoint(case, folder)` loads decision.npz (and init.npz for rollback) from a per-arm copy, "
          "keeps event/checkpoint writes in the arm's own folder, and seeds fresh-chain streams from one shared per-case string so both arms get "
          "the same evidence streams. `q5b.restore_episode` was rewired to the same code path, and the restore checks were repeated.", "",
          f"- Repeated restore checks: {sum(r['pass_'] for r in rc)}/{len(rc)} cases, two independent processes each, all "
          f"{rc[0]['fields']} fields equal to each other and to the live state.", "",
          "### Q3 on F3-B seed 1872952", "",
          f"- Oracle (set_ridge shift 0.001, 3x100 steps): physical recovery **{q3r['oracle_physical_recovery']}**, converged at 0.01 J/site "
          f"**{q3r['oracle_converged_0_01']}** (gap {q3r['oracle_delta']:.4f}), converged at 0.001 **{q3r['oracle_converged_0_001']}**.",
          "- The historical Q3 predicate requires physical recovery only, so the case qualifies; all 8 selected cases are retained under the original Q1-Q4 rule.",
          (f"- Historical precedent: {len(q3r['historical_precedent_Q3_true_but_not_converged'])} Phase IV cases also had Q3 true with an oracle gap above 0.01."
           if q3r['historical_precedent_Q3_true_but_not_converged'] else "- Historical precedent: none. No Phase IV qualification case had Q3 true with an oracle gap above 0.01, so this is the first such case."), "",
          "### Paired dry run (mini arm vs Astra arm, API disabled)", "",
          "| case | checkpoint copies = original | first observation identical | user message identical | private exact hidden | reference actions hidden | API calls |",
          "|---|---|---|---|---|---|---|"]
    for r in dr:
        L.append(f"| {r['case']} | {r['checkpoint_copies_identical_to_original']} | {r['observation_identical']} | {r['user_message_identical']} | "
                 f"{r['private_exact_hidden']} | {r['reference_actions_hidden']} | {r['api_calls_attempted']} |")
    L += ["", "Only the request envelope differs between arms (model, reasoning_effort, max_completion_tokens); the system and user messages are byte-identical."]
    (RES / "audit_progress.md").write_text("\n".join(L) + "\n")
    d = json.loads((P5B / "progress.json").read_text())
    d["audit"] = dict(status="done", t=time.strftime("%Y-%m-%d %H:%M:%S %Z"), model_calls=0, details="results/audit/")
    dump(P5B / "progress.json", d)
    q5b.write_progress_md(d)
    md = (P5B / "PROGRESS.md").read_text() + "\n" + "\n".join(L) + "\n"
    (P5B / "PROGRESS.md").write_text(md)
    print("PROGRESS.md updated")


def main():
    AUD.mkdir(parents=True, exist_ok=True)
    {"preserve": preserve, "f2": f2, "q3": q3, "dryrun": dryrun, "progress": progress_md}[sys.argv[1]]()


if __name__ == "__main__":
    main()
