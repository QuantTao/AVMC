"""python -m faultlab.table OUTDIR [--filter SUBSTR]  -> markdown table of every run in OUTDIR/*/summary.json"""
import json
import sys
from pathlib import Path


def fmt(v, p=3):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    if isinstance(v, float):
        return f"{v:.{p}g}" if abs(v) < 1e4 else f"{v:.3e}"
    return str(v)


def rows(out, filt=None):
    for f in sorted(Path(out).glob("*/summary.json")):
        if filt and filt not in f.parent.name:
            continue
        s = json.loads(f.read_text())["summary"]
        yield f.parent.name, s


def main():
    out = sys.argv[1]
    filt = sys.argv[3] if len(sys.argv) > 3 and sys.argv[2] == "--filter" else None
    cols = ["U/J", "L", "N", "E0", "E_full", "E_mc ± se", "(mc-full)/se", "acc", "distinct", "frozen",
            "train min distinct", "trace min..max", "max lr|dθ|", "fail@", "flags"]
    print("| run | " + " | ".join(cols) + " |")
    print("|" + "---|" * (len(cols) + 1))
    for name, s in rows(out, filt):
        vals = [fmt(s["U_over_J"]), s["L"], s["N"], fmt(s["E0"], 4), fmt(s["E_full"], 4),
                f"{fmt(s['E_mc'], 4)} ± {fmt(s['se'], 2)}", fmt(s["mc_minus_full_se"], 2),
                fmt(s["eval_acceptance"], 2), s["eval_distinct"], s["frozen_eval_chains"],
                s["train_distinct_min"], f"{fmt(s['trace_min'], 2)}..{fmt(s['trace_max'], 2)}",
                fmt(s["raw_update_max"], 2), fmt(s["failure_step"]), " ".join(s["flags"]) or "ok"]
        print(f"| {name} | " + " | ".join(str(v) for v in vals) + " |")


if __name__ == "__main__":
    main()
