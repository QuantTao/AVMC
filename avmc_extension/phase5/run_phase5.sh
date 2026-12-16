#!/bin/zsh
# AVMC Phase V paid run. Run ONLY after approving protocol.json and the cost estimate.
# Needs OPENAI_API_KEY in this shell. Stops on the first error. Never exceeds 32 model calls.
set -e
cd ~/Downloads/vmc_replay
export PYTHONDONTWRITEBYTECODE=1
# Transport fix (2026-12-07): this python.org Python has no CA bundle, so TLS to api.openai.com failed with
# CERTIFICATE_VERIFY_FAILED. Point OpenSSL at the certifi bundle already in .venv. No protocol/request change.
export SSL_CERT_FILE="$(.venv/bin/python -c 'import certifi; print(certifi.where())')"
# Free preflight that prints the underlying reason for any failure (no model call, nothing ledgered)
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
.venv/bin/python -m avmc_extension.phase5.src.p5 check            # records results/model_check.json
python3 -c "import json,sys; sys.exit(0 if json.load(open('avmc_extension/phase5/results/model_check.json'))['ok'] else 1)"
.venv/bin/python -m avmc_extension.phase5.src.p5 run --approved 2>&1 | tee -a avmc_extension/phase5/runs/run.log
.venv/bin/python -m avmc_extension.phase5.src.p5 collect
# system python: it has matplotlib, .venv does not (an activated .venv shadows plain python3)
/Library/Frameworks/Python.framework/Versions/3.13/bin/python3 avmc_extension/phase5/src/report5.py
