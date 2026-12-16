#!/bin/zsh
# Phase IV numerical pipeline (no model calls). Resumable: rerun after any interruption.
cd ~/Downloads/vmc_replay
L=avmc_extension/phase4/logs
P=.venv/bin/python
echo "start $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.native_check runner > $L/native_check_runner.log 2>&1; echo "runner check $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.baselines run --group main > $L/stage2_main2.log 2>&1; echo "main $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.tests.test_env > $L/test_env.log 2>&1; echo "env tests $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.baselines run --group ablation > $L/stage2_ablation.log 2>&1; echo "ablation $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.baselines collect --group main ablation > $L/collect.log 2>&1
$P -m avmc_extension.phase4.src.calibrate tau > $L/calibrate_tau.log 2>&1; echo "tau $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.calibrate tests > $L/calibrate_tests.log 2>&1; echo "calibration $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.qualify > $L/qualify.log 2>&1; echo "qualify $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.agent dryrun > $L/dryrun.log 2>&1; echo "dryrun $? $(date)" >> $L/pipeline.log
echo "done $(date)" >> $L/pipeline.log
