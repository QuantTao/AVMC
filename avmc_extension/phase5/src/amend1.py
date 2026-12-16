"""Protocol amendment 1 (approved by Taonga 2026-12-08 01:09 UTC): one re-run of F2 / VMC-B / seed 2311.

The first attempt's only call (ledger call 25) failed with a DNS error before reaching the API ($0, nothing returned).
Approved: re-run that episode once, up to 8 calls, total ledger cap 33. Nothing else changes: p5.py (frozen hash),
prompts, settings and protocol.json are untouched; this file only raises the cap and preserves the aborted attempt.

    cd ~/Downloads/vmc_replay && .venv/bin/python -m avmc_extension.phase5.src.amend1
"""
import json
import shutil
import time

from avmc_extension.phase5.src import p5

CASE = "F2_B_s2311"
AMEND = p5.P5 / "protocol_amendment_1.json"


def main():
    p5.check_frozen()
    if (p5.RUNS / "astra" / CASE / "result.json").exists() and not json.loads((p5.RUNS / "astra" / CASE / "result.json").read_text())["record"].get("aborted"):
        raise SystemExit(f"{CASE} already has a completed Astra episode; amendment allows only one re-run")
    keep = p5.RUNS / "astra_aborted_attempt1"
    if not (keep / CASE).exists():                       # preserve the aborted attempt (folder, checkpoints, start marker)
        keep.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p5.RUNS / "astra" / CASE), str(keep / CASE))
        if (p5.CK / "astra" / CASE).exists():
            shutil.move(str(p5.CK / "astra" / CASE), str(keep / f"{CASE}_checkpoints"))
        mark = p5.RUNS / "astra_started" / f"{CASE}.json"
        if mark.exists():
            shutil.move(str(mark), str(keep / f"{CASE}_started.json"))
    elif (p5.RUNS / "astra_started" / f"{CASE}.json").exists():
        raise SystemExit("re-run already started once; amendment allows a single re-run")
    p5.dump(AMEND, dict(
        amendment=1, approved_by="Taonga", approved_at="2026-12-08T01:09:31Z", protocol_sha256=(p5.P5 / "protocol.sha256").read_text().strip(),
        reason="ledger call 25 (F2_B_s2311 round 1 proposer) failed with URLError [Errno 8] nodename nor servname provided "
               "(DNS) after 3.8 ms; no request reached the API, cost $0, episode aborted as unresolved",
        change="re-run F2_B_s2311 once from the same reproduced fault state; call cap 32 -> 33 (failed call stays in the ledger and counts)",
        unchanged="model, reasoning effort, prompts, payloads, solver, budgets, verifier, scoring, other three episodes",
        aborted_attempt_preserved="runs/astra_aborted_attempt1/", started=time.strftime("%Y-%m-%d %H:%M:%S %Z")))
    p5.CAP = 33
    p5.progress("run", "running", note="amendment 1: F2_B_s2311 re-run, cap 33")
    p5.run(approved=True)


if __name__ == "__main__":
    main()
