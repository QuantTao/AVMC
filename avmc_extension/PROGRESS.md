# AVMC Phase II progress

Model calls used: 253 of 24 authorized for the pilot.

| Stage | Status | Artifacts |
|---|---|---|
| 1 sweep inventory and reconciliation | done | results/sweep_inventory.csv, results/sweep_reconciliation.json |
| 1b Phase I verification | done | results/phase1_verification.json |
| 2 literature corpus v2 | done | literature/ |
| 3 architecture and minSR verification | done | literature/architecture_comparison.md, tests/test_minsr_equations.py |
| 4-5 qualification R9/F3/F6/F2 | done | 20 case results |
| 6 verification layer | done | src/verification/gates.py (gates-1.2) |
| 7 independent resampling and no-op detection | done | src/agents/environment.py, tests/test_semantics.py |
| 8 matched live post-repair training (dev seeds) | done | 80 arm results |
| 7b architecture comparison | done | 42 arm results |
| 9 offline (rule/random) episodes, dev | done | 63 episodes |
| 9b live-agent pilot (<=24 calls) | done | 253 calls in ledger |
| 10 held-out plan and estimate | done | reports/heldout_plan.md |
| 11 held-out execution | done | 120 episodes |
| 12 synthesis | done | reports/ |
