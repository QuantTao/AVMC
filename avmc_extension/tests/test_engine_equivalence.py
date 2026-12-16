"""Default ExtConfig must reproduce faultlab training bit for bit (trace + checkpoint)."""
import json, shutil, tempfile
from pathlib import Path


def test_default_equals_faultlab():
    from faultlab.lab import LabConfig, train
    from avmc_extension.src.fault_lab.engine import Engine, ExtConfig
    d = Path(tempfile.mkdtemp())
    lab = LabConfig(steps=12, U=8.0, seed=81)
    train(lab, d / "fl")
    info, rows, _ = Engine(ExtConfig(lab=lab)).run(d / "ext")
    a = [json.loads(l) for l in (d / "fl/training.jsonl").read_text().splitlines()]
    keys = ["energy", "variance", "acceptance", "distinct_states", "metric_trace", "ridge", "raw_update_norm", "applied_update_norm"]
    assert len(a) == len(rows)
    assert all(x[k] == y[k] for x, y in zip(a, rows) for k in keys)
    assert json.loads((d / "fl/run.json").read_text())["checkpoint"] == info["checkpoint"]
    shutil.rmtree(d)


def test_snapshot_continuation_matches_uninterrupted():
    from faultlab.lab import LabConfig
    from avmc_extension.src.fault_lab.engine import Engine, ExtConfig
    d = Path(tempfile.mkdtemp())
    eng = Engine(ExtConfig(lab=LabConfig(steps=10, U=8.0, seed=91)))
    info_full, rows_full, _ = eng.run(d / "full")
    st = eng.load_snapshot(d / "full", 5)
    info_c, rows_c, _ = eng.run(d / "cont", state=st)
    assert [r["energy"] for r in rows_c] == [r["energy"] for r in rows_full[5:]]
    assert info_c["checkpoint"] == info_full["checkpoint"]
    shutil.rmtree(d)
