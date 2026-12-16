#!/bin/zsh
# Amendment 1: single re-run of F2/VMC-B seed 2311 (<= 8 calls, ledger cap 33). Needs OPENAI_API_KEY.
set -e
cd ~/Downloads/vmc_replay
export PYTHONDONTWRITEBYTECODE=1
export SSL_CERT_FILE="$(.venv/bin/python -c 'import certifi; print(certifi.where())')"
.venv/bin/python - <<'PY'
import json, os, sys, urllib.request
req = urllib.request.Request("https://api.openai.com/v1/models/gpt-6.2-astra",
                             headers={"Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "")})
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        print("preflight OK:", json.load(r).get("id"))
except Exception as e:
    body = e.read().decode()[:400] if hasattr(e, "read") else ""
    print("preflight FAILED:", type(e).__name__, getattr(e, "code", ""), getattr(e, "reason", ""), body)
    sys.exit(1)
PY
.venv/bin/python -m avmc_extension.phase5.src.amend1 2>&1 | tee -a avmc_extension/phase5/runs/run.log
.venv/bin/python -m avmc_extension.phase5.src.p5 collect
# system python: it has matplotlib, .venv does not (an activated .venv shadows plain python3)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 avmc_extension/phase5/src/report5.py
tail -4 avmc_extension/phase5/PROGRESS.md
