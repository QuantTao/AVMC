"""Hash sources, protocols, literature and checkpoints; write protocol/experiment_manifest.csv and results/hash_manifest.json.

    python3 avmc_extension/src/analysis/manifest.py
"""
import csv, hashlib, json, platform
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; REPO = ROOT.parent
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
out = {"platform": platform.platform(), "python": platform.python_version(),
       "original_sources": {str(p.relative_to(REPO)): h(p) for p in sorted(list((REPO / "solver").glob("*.py")) + list((REPO / "replay").glob("*.py")) + list((REPO / "faultlab").glob("*.py")) + [REPO / "position_episode.py", REPO / "protocol/study.json", REPO / "corpus/claims.json"])},
       "extension_sources": {str(p.relative_to(ROOT)): h(p) for p in sorted(ROOT.glob("src/**/*.py")) + sorted(ROOT.glob("tests/*.py"))},
       "protocol": {str(p.relative_to(ROOT)): h(p) for p in sorted(ROOT.glob("protocol/*")) if p.name != "experiment_manifest.csv"},
       "literature": {str(p.relative_to(ROOT)): h(p) for p in sorted(ROOT.glob("literature/*")) if p.is_file()}}
rows = []
for kind, pat in (("qualification", "runs/qualification/*_s*/*/run.json"), ("live_training", "runs/live_training/*/*/run/run.json"),
                  ("architecture", "runs/architecture/*/run/run.json"), ("episode_continuation", "runs/development/*/cont_*/run.json"), ("heldout_continuation", "runs/heldout/*/cont_*/run.json")):
    for p in sorted(ROOT.glob(pat)):
        info = json.loads(p.read_text())
        lab = p.parent / "lab_config.json"
        cfg = json.loads(lab.read_text()) if lab.exists() else {}
        rows.append(dict(kind=kind, path=str(p.parent.relative_to(ROOT)), seed=cfg.get("seed"), L=cfg.get("sites"), N=cfg.get("particles"), U=cfg.get("U"),
                         config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() if cfg else "",
                         checkpoint_sha256=info.get("checkpoint"), failure_step=(info.get("failure") or {}).get("step"),
                         wall_seconds=info.get("wall_seconds"), live_numerical=True, model_calls=False))
with (ROOT / "protocol/experiment_manifest.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
(ROOT / "results/hash_manifest.json").write_text(json.dumps(out, indent=1) + "\n")
print(len(rows), "runs in manifest;", sum(float(r["wall_seconds"] or 0) for r in rows) / 3600, "h training wall (excl. audits)")
