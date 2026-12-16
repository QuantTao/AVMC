#!/bin/zsh
cd ~/Downloads/vmc_replay
L=avmc_extension/phase4/logs; R=avmc_extension/phase4/results; P=.venv/bin/python
until grep -q "^done" $L/pipeline.log; do sleep 30; done
$P -m avmc_extension.phase4.src.native_check runner > $L/native_check_runner.log 2>&1; echo "runner check(2) $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.tests.test_env > $L/test_env.log 2>&1; echo "env tests(2) $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.calibrate tau > $L/calibrate_tau.log 2>&1; echo "tau(2) $? $(date)" >> $L/pipeline.log
mkdir -p $R/calibration_v0_untuned; mv $R/verifier_calibration* $R/calibration_v0_untuned/ 2>/dev/null; rm -rf avmc_extension/phase4/runs/calibration
$P -m avmc_extension.phase4.src.calibrate tests > $L/calibrate_tests2.log 2>&1; echo "calibration(2) $? $(date)" >> $L/pipeline.log
echo "followup done $(date)" >> $L/pipeline.log
