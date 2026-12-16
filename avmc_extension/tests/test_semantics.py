"""Intervention semantics: no-op detection, independent vs repeated evidence, stop creates no evidence.

Uses the qualification runs runs/qualification/F3_s81/{fault,control} (run qualify.py first).
"""
import json
import shutil
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT / "runs" / "qualification" / "F3_s81"


def case(folder, step):
    ec = json.loads((folder / "ext_config.json").read_text())
    return dict(ext_config=ec, run_folder=str(folder), decision_step=step)


@pytest.fixture(scope="module")
def tmp():
    d = Path(tempfile.mkdtemp()); yield d; shutil.rmtree(d)


def test_floor_below_effective_ridge_is_noop(tmp):
    from avmc_extension.src.agents.environment import Episode
    ep = Episode(case(Q / "control", 5), tmp / "a")
    assert ep.current["ridge_effective"] > 1e-4
    sem = ep.act("absolute_ridge_floor")
    assert sem["no_op"] and not sem["changed_calculation"] and sem["effective_ridge_unchanged"]
    assert sem["applied_update_unchanged"]
    s = ep.act("stop_success")
    assert not s["new_evidence"] and not s["changed_calculation"]


def test_fresh_batches_are_independent_and_recheck_is_not(tmp):
    from avmc_extension.src.agents.environment import Episode
    ep = Episode(case(Q / "control", 5), tmp / "b")
    b0 = ep.current["batch_id"]
    s1 = ep.act("fresh_batch"); b1 = ep.current["batch_id"]
    s2 = ep.act("fresh_batch"); b2 = ep.current["batch_id"]
    assert s1["evidence_independent"] and s2["evidence_independent"]
    assert len({b0, b1, b2}) == 3
    s3 = ep.act("recheck_current_batch")
    assert ep.current["batch_id"] == b2 and s3["evidence_independent"] is False and not s3["new_evidence"]


def test_restore_ridge_changes_calculation_on_ridge_free_case(tmp):
    from avmc_extension.src.agents.environment import Episode
    info = json.loads((Q / "fault" / "run.json").read_text())
    ep = Episode(case(Q / "fault", info["failure"]["step"]), tmp / "c")
    assert ep.current["ridge_effective"] == 0.0 and ep.current["nonfinite_solve"] > 0
    sem = ep.act("restore_trace_ridge")
    assert sem["changed_calculation"] and not sem["no_op"]
    assert ep.current["ridge_effective"] > 0 and ep.current["nonfinite_solve"] == 0
    assert ep.current["batch_id"] == sem["before"]["batch_id"]  # same evidence source, new calculation


def test_gate_rejects_success_without_continuation_and_impossible_energy():
    from avmc_extension.src.verification import gates
    step = dict(nonfinite_local=0, nonfinite_solve=0, nonfinite_direction=0, nonfinite_weights=0, energy=-1.0,
                applied_update_norm=0.1, raw_update_norm=0.1, solve64_residual_rel=1e-15, cond_T_plus_ridge=1e3, distinct_states=30)
    g = gates.public_gate(step, 32)
    assert not g["pass"] and any("continuation" in f for f in g["failed"])
    rows = [dict(step, pre_update_index=i) for i in range(20)]
    bad = dict(E_mc=-165955.0, se=10.0, frozen_eval_chains=0, chains=16)
    assert not gates.public_gate(step, 32, rows, bad, 0.0, 20, gates.ring_lower_bound(1.0, 6))["pass"]
    above = dict(E_mc=87.0, se=2.5, frozen_eval_chains=0, chains=16)
    g = gates.public_gate(step, 32, rows, above, 0.0, 20, -12.0)
    assert not g["pass"] and any("trial-state bound" in f for f in g["failed"])
    ok = dict(E_mc=-2.3, se=0.05, frozen_eval_chains=9, chains=16)  # concentrated state: frozen chains are a warning only
    assert gates.public_gate(step, 32, rows, ok, 0.0, 20, -12.0)["pass"]


def test_level_a_rejects_finite_roundoff_solve():
    from avmc_extension.src.verification import gates
    step = dict(nonfinite_local=0, nonfinite_solve=0, nonfinite_direction=0, nonfinite_weights=0, energy=1.0,
                applied_update_norm=0.3, raw_update_norm=0.3, solve64_residual_rel=1e-9, cond_T_plus_ridge=6.8e13)
    assert not gates.level_a(step)["pass"]
