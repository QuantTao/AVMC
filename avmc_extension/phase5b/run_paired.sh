#!/bin/zsh
# Phase V-B PAID paired run (<= 128 calls). Run ONLY after Taonga confirms the budget. Needs OPENAI_API_KEY.
set -e
cd ~/Downloads/vmc_replay
export PYTHONDONTWRITEBYTECODE=1
export SSL_CERT_FILE="$(.venv/bin/python -c 'import certifi; print(certifi.where())')"
.venv/bin/python -m avmc_extension.phase5b.src.paired_run run --approved 2>&1 | tee -a avmc_extension/phase5b/runs/paired_run.log
