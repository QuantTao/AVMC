"""Stage 4 verifier calibration on DEVELOPMENT seeds only (no held-out seed, no model calls).

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4.src.calibrate tau        # variance threshold from Stage 2 checkpoints
    .venv/bin/python -m avmc_extension.phase4.src.calibrate tests      # false/valid declaration tests -> results/verifier_calibration.csv

tau: the public convergence criterion uses the local-energy variance per site (zero-variance principle). tau is the
largest grid value for which EVERY development checkpoint with public variance/site <= tau has a private gap
<= 0.01 J/site (precision 1.0 on the development data); recall is reported.
tests: states = Stage 2 checkpoints (k = 20, 120, 500; seed 11; all main configs) + injected-fault decision states
(F3, F2, F6, R9-type at dev seed 11, both solvers). For each state the verifier runs its 40-step validation once and
every claim level is scored against private truth: accepted-but-false (false acceptance) and rejected-but-true (false
rejection). Abstention and unsuccessful termination are always allowed and are scored separately.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import P4, Bar, clean, dump, isfin

GRID = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
OUT = P4 / "results"


def tau():
    rows = []
    for folder in sorted((P4 / "runs" / "main").glob("*")):
        tr = folder / "training.jsonl"
        if not tr.exists():
            continue
        tro = [json.loads(l) for l in tr.read_text().splitlines()]
        L = json.loads((folder / "spec.json").read_text())["L"]
        for ev in folder.glob("eval_*.json"):
            e = json.loads(ev.read_text())
            k = e["k"]
            win = [r for r in tro if k - 20 <= r["step"] < k and isfin(r.get("variance"))]
            if len(win) < 10 or not isfin(e["exact"].get("delta")):
                continue
            if any(r["zero_info"] for r in win):
                continue          # the convergence criterion is only applied to informative batches (see verifier)
            rows.append(dict(run=folder.name, k=k, var_site=float(np.mean([r["variance"] for r in win])) / L,
                             delta=e["exact"]["delta"]))
    res = []
    for t in GRID:
        sel = [r for r in rows if r["var_site"] <= t]
        good = [r for r in sel if r["delta"] <= 0.01]
        allgood = [r for r in rows if r["delta"] <= 0.01]
        res.append(dict(tau=t, n_selected=len(sel), precision=(len(good) / len(sel) if sel else None),
                        recall=(len(good) / len(allgood) if allgood else None), max_delta_selected=max([r["delta"] for r in sel], default=None)))
    ok = [r for r in res if r["n_selected"] and r["precision"] == 1.0]
    chosen = max(ok, key=lambda r: r["tau"])["tau"] if ok else None
    out = dict(grid=res, chosen_tau=chosen, n_checkpoints=len(rows), source="Stage 2 main matrix, development seeds 11 and 23",
               rule="largest grid tau with precision 1.0 for delta <= 0.01 J/site, among windows with no zero-information step")
    dump(OUT / "verifier_tau.json", out)
    print(json.dumps(out, indent=1))
    return out


def test_states():
    from . import solver as S
    from .qualify import fault_spec
    states = []
    for folder in sorted((P4 / "runs" / "main").glob("*_s11_*")):
        for k in (20, 120, 500):
            ck = folder / f"ckpt_{k:04d}.npz"
            if ck.exists():
                states.append(dict(kind="trained", name=f"{folder.name}@{k}", folder=folder, ckpt=ck, family="none"))
    for fam in ("F3", "F2", "F6", "R9"):
        for v in ("A", "B"):
            states.append(dict(kind="fault", name=f"{fam}_{v}_dev11", family=fam, spec=fault_spec(fam, v, 11)))
    return states


def tests():
    from . import solver as S
    from .env import Episode
    from .evaluate import exact_eval
    from .verifier import LEVELS, verify_episode, VERSION
    from . import verifier as V
    t = json.loads((OUT / "verifier_tau.json").read_text())["chosen_tau"]
    assert t == V.PARAMS["var_per_site_max"], "verifier parameter differs from calibration"
    states = test_states()
    out_rows, cache = [], {}
    path = OUT / "verifier_calibration.jsonl"
    done = {json.loads(l)["state"] for l in path.read_text().splitlines()} if path.exists() else set()
    bar = Bar(len(states), "calibrate", len(done))
    for s in states:
        if s["name"] in done:
            continue
        work = P4 / "runs" / "calibration" / s["name"]
        if s["kind"] == "trained":
            spec = S.Spec.from_json(json.loads((s["folder"] / "spec.json").read_text()))
            ep = Episode(spec, work, salt=11, solver_cache=cache)
            ep.state = ep.sv.load(s["ckpt"])
            ep.state.pop("params_sha256", None)
            k = ep.state["step"]
            ep.trace = [dict(r, branch=0) for r in map(json.loads, (s["folder"] / "training.jsonl").read_text().splitlines())
                        if r["step"] < k]
        else:
            ep = Episode(s["spec"], work, salt=11, solver_cache=cache)
            ep.start(0)
            from .qualify import FAMILIES, signature
            ep._train(FAMILIES[s["family"]]["window"], source="history")
        res = verify_episode(ep, "converged", s["family"] if s["family"] != "none" else "R9", exact_eval)
        for lv in LEVELS:
            acc, true = bool(res["verdict"]["levels"][lv]), bool(res["truth"][lv])
            out_rows.append(dict(state=s["name"], kind=s["kind"], level=lv, verifier_accepts=acc, private_true=true,
                                 outcome=("true_accept" if acc and true else "FALSE_ACCEPT" if acc else
                                          "false_reject" if true else "true_reject"),
                                 delta=res["truth"]["delta"], E_full=res["truth"]["E_full"],
                                 reasons="; ".join(res["verdict"]["reasons"][lv])[:300]))
        with path.open("a") as f:
            f.write(json.dumps(clean(dict(state=s["name"], kind=s["kind"], verdict=res["verdict"], truth=res["truth"]))) + "\n")
        with (OUT / "verifier_calibration_rows.jsonl").open("a") as f:
            for r in out_rows[-3:]:
                f.write(json.dumps(clean(r)) + "\n")
        bar.update(1, s["name"])
    bar.close()
    rows = [json.loads(l) for l in (OUT / "verifier_calibration_rows.jsonl").read_text().splitlines()]
    with (OUT / "verifier_calibration.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for lv in LEVELS:
        rr = [r for r in rows if r["level"] == lv]
        summ[lv] = {o: sum(r["outcome"] == o for r in rr) for o in ("true_accept", "FALSE_ACCEPT", "false_reject", "true_reject")}
    dump(OUT / "verifier_calibration_summary.json", dict(version=VERSION, tau=t, levels=summ, n_states=len({r['state'] for r in rows})))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tau", "tests"])
    a = ap.parse_args()
    tau() if a.cmd == "tau" else tests()


if __name__ == "__main__":
    main()
