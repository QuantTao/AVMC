#!/bin/zsh
cd ~/Downloads/vmc_replay; L=avmc_extension/phase4/logs; P=.venv/bin/python
$P -m avmc_extension.phase4.src.qualify > $L/qualify2.log 2>&1; echo "qualify(2) $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.src.native_check runner > $L/native_check_runner.log 2>&1; echo "runner check(3) $? $(date)" >> $L/pipeline.log
$P -m avmc_extension.phase4.tests.test_env > $L/test_env.log 2>&1; echo "env tests(3) $? $(date)" >> $L/pipeline.log
echo "qual2 done $(date)" >> $L/pipeline.log
