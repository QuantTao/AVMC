"""Phase IV shared helpers: paths, archived-source loading, JSON, hashing, a dependency-free progress bar.

Phase I-III files are only read. Everything Phase IV writes lives under avmc_extension/phase4/.
"""
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

P4 = Path(__file__).resolve().parents[1]
EXT = P4.parent
ROOT = EXT.parent
SRC = P4 / "sources"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Files the adapters execute, with the SHA-256 they must have (checked on import).
EXPECTED = {
    "A/vmc.py": "bfa3422b57b74f691a2dcef38298060d82e13421a18243532994e5a0f647ff56",
    "A/bose_qstage.py": "6715fb4774d5c393794e660d45cb35fc389e93d732d6655ddd4ed96054058207",
    "A/bose_lattice.py": "0c73d8add10689aad8f6469c69e4fd4e510bdf44f85edaf1f55cee08eacf6430",
    "B/vmc.py": "cb2da300b1082004f9515ebf18b40b0231469db5ee55082f01a88484841f4b7b",
    "B/bose_qstage.py": "6715fb4774d5c393794e660d45cb35fc389e93d732d6655ddd4ed96054058207",
    "B/bose_lattice.py": "0c73d8add10689aad8f6469c69e4fd4e510bdf44f85edaf1f55cee08eacf6430",
    "B/run_bh_pos_colab.py": "60b35e6274d2e2de79d133a0e600db5db7d782257cd4d3bb13a244b9d0833c62",
}
# Live Phase I-III files VMC-A imports through faultlab (must equal the archived A copies).
LIVE_A = {"solver/vmc.py": "A/vmc.py", "solver/bose_qstage.py": "A/bose_qstage.py",
          "solver/bose_lattice.py": "A/bose_lattice.py"}


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def verify_sources():
    bad = {k: sha_file(SRC / k) for k, v in EXPECTED.items() if sha_file(SRC / k) != v}
    bad.update({k: sha_file(ROOT / k) for k, a in LIVE_A.items() if sha_file(ROOT / k) != EXPECTED[a]})
    if bad:
        raise RuntimeError(f"source hash mismatch: {bad}")
    return True


_MODS = {}
def load(version, name):
    """Import an archived source file as a uniquely named module (p4A_vmc, p4B_vmc, ...)."""
    key = f"p4{version}_{name}"
    if key not in _MODS:
        spec = importlib.util.spec_from_file_location(key, SRC / version / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
        _MODS[key] = mod
    return _MODS[key]


def clean(v):
    """JSON-safe scalar: nonfinite floats become the strings 'nan'/'inf'/'-inf' (never sanitized away)."""
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return v if math.isfinite(v) else repr(v)
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


def num(v):
    """Inverse of clean for numbers ('nan' -> nan)."""
    if isinstance(v, str) and v in {"nan", "inf", "-inf"}:
        return float(v)
    return v


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=2, sort_keys=False) + "\n")
    tmp.replace(path)


def isfin(v):
    return isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool) and math.isfinite(float(v))


class Bar:
    """Minimal resumable-friendly progress bar on stderr (tqdm is not installed in .venv)."""

    def __init__(self, total, desc="", done=0):
        self.total, self.desc, self.n, self.t0, self.start = total, desc, done, time.time(), done
        self.show()

    def show(self, note=""):
        frac = self.n / max(self.total, 1)
        el = time.time() - self.t0
        rate = (self.n - self.start) / el if el > 0 and self.n > self.start else 0
        eta = (self.total - self.n) / rate if rate else float("nan")
        bar = "#" * int(30 * frac) + "-" * (30 - int(30 * frac))
        sys.stderr.write(f"\r{self.desc} [{bar}] {self.n}/{self.total} {el/60:5.1f}m eta {eta/60:5.1f}m {note[:40]:40s}")
        sys.stderr.flush()

    def update(self, k=1, note=""):
        self.n += k
        self.show(note)

    def close(self):
        sys.stderr.write("\n")
