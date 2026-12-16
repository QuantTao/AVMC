"""Machine-readable progress tracker. Counts are recomputed from files on disk each time.

    .venv/bin/python -m avmc_extension.src.analysis.progress
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def count(glob):
    return len(list(ROOT.glob(glob)))


def main():
    ledger = ROOT / "runs" / "model_call_ledger.jsonl"
    calls = [json.loads(l) for l in ledger.read_text().splitlines()] if ledger.exists() else []
    stages = [
        ("1 sweep inventory and reconciliation", "done", "results/sweep_inventory.csv, results/sweep_reconciliation.json"),
        ("1b Phase I verification", "done", "results/phase1_verification.json"),
        ("2 literature corpus v2", "done", "literature/"),
        ("3 architecture and minSR verification", "done", "literature/architecture_comparison.md, tests/test_minsr_equations.py"),
        ("4-5 qualification R9/F3/F6/F2", "done", f"{count('runs/qualification/*_s*/result.json')} case results"),
        ("6 verification layer", "done", "src/verification/gates.py (gates-1.2)"),
        ("7 independent resampling and no-op detection", "done", "src/agents/environment.py, tests/test_semantics.py"),
        ("8 matched live post-repair training (dev seeds)", "done" if count('runs/live_training/*/*/result.json') else "pending",
         f"{count('runs/live_training/*/*/result.json')} arm results"),
        ("7b architecture comparison", "done" if (ROOT / "results/architecture_results.csv").exists() else "running",
         f"{count('runs/architecture/*/result.json')} arm results"),
        ("9 offline (rule/random) episodes, dev", "done" if count('runs/development/*/private_score.json') else "pending",
         f"{count('runs/development/*/private_score.json')} episodes"),
        ("9b live-agent pilot (<=24 calls)", "done" if calls else "pending: API key not accessible to the orchestrator shell", f"{len(calls)} calls in ledger"),
        ("10 held-out plan and estimate", "done" if (ROOT / "reports/heldout_plan.md").exists() else "pending", "reports/heldout_plan.md"),
        ("11 held-out execution", "done" if count("runs/heldout/*/private_score.json") else "pending approval", f"{count('runs/heldout/*/private_score.json')} episodes"),
        ("12 synthesis", "done" if (ROOT / "reports/extension_results.md").exists() else "pending", "reports/"),
    ]
    prog = dict(updated_by="avmc_extension.src.analysis.progress", model_calls_used=len(calls), model_call_limit_pilot=24,
                stages=[dict(stage=s, status=st, artifacts=a) for s, st, a in stages])
    (ROOT / "progress.json").write_text(json.dumps(prog, indent=2) + "\n")
    md = ["# AVMC Phase II progress", "", f"Model calls used: {len(calls)} of 24 authorized for the pilot.", "",
          "| Stage | Status | Artifacts |", "|---|---|---|"] + [f"| {s} | {st} | {a} |" for s, st, a in stages]
    (ROOT / "PROGRESS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
