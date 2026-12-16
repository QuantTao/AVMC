"""Recompute public level C for every live-training arm with the current gate version (no numerics).

    python3 avmc_extension/src/analysis/recompute_level_c.py
"""
import csv, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
from avmc_extension.src.verification import gates

rows = []
for res in sorted((ROOT / "runs/live_training").glob("*/*/result.json")):
    r = json.loads(res.read_text())
    run = res.parent / "run"
    tr = [json.loads(l) for l in (run / "training.jsonl").read_text().splitlines()] if (run / "training.jsonl").exists() else []
    au = json.loads((run / "audit.json").read_text())["public"] if (run / "audit.json").exists() else None
    if r["arm"] == "stop_retain":
        c = dict(failed=["no training"], checked={}); c["pass"] = None
    else:
        c = gates.level_c_public(tr, au if au and "E_mc" in au else None, r["trial"], r["total_steps"] - r["start_step"],
                                  gates.ring_lower_bound(1.0, 5 if "fill" in res.parent.parent.name else 6))
    r["level_c_public_v1_0"] = r.pop("level_c_public"); r["level_c_failed_v1_0"] = r.pop("level_c_failed")
    r.update(level_c_public=c["pass"], level_c_failed=c["failed"], level_c_warnings=c["checked"].get("warnings"), gates_version=gates.VERSION)
    rows.append(r)
keys = list(dict.fromkeys(k for r in rows for k in r))
with (ROOT / "results/training_results.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader()
    w.writerows({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in rows)
print(len(rows), "arms;", sum(r["level_c_public"] is True for r in rows), "pass level C (", gates.VERSION, ")")
for r in rows:
    if r["total_steps"] == 60 and r["arm"] != "stop_retain":
        print(r["family"], r["seed"], r["arm"], r["level_c_public"], r["level_c_failed"][:2])
