#!/bin/zsh
# Phase IV-B numerical pipeline (zero model calls). Resumable: rerun after any interruption.
cd ~/Downloads/vmc_replay
L=avmc_extension/phase4b/logs
P=.venv/bin/python
M=avmc_extension.phase4b.src.cf
echo "start $(date)" >> $L/pipeline.log
$P -m $M provenance > $L/provenance.log 2>&1; echo "provenance $? $(date)" >> $L/pipeline.log
[ -f avmc_extension/phase4b/protocol.json ] || $P -m $M freeze >> $L/pipeline.log 2>&1
[ -f avmc_extension/phase4b/results/repro_check.json ] || $P -m $M repro > $L/repro.log 2>&1
$P -m $M run > $L/run_BC.log 2>&1; echo "arms B,C $? $(date)" >> $L/pipeline.log
$P -m $M drerun > $L/drerun.log 2>&1; echo "arm D rerun $? $(date)" >> $L/pipeline.log
$P -m $M sens > $L/sens.log 2>&1; echo "sensitivity $? $(date)" >> $L/pipeline.log
$P -m $M recheck > $L/recheck.log 2>&1; echo "recheck $? $(date)" >> $L/pipeline.log
python3 avmc_extension/phase4b/src/collect.py > $L/collect.log 2>&1
python3 avmc_extension/phase4b/src/figures.py > $L/figures.log 2>&1
python3 avmc_extension/phase4b/src/audit.py > $L/audit.log 2>&1
echo "done $(date)" >> $L/pipeline.log
