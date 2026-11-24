#!/bin/bash
# Discovery calibration 2: isolated only, L2 log link, 6 attempts, persistence (no early finish).
# Runs a no-cost scripted control first and stops if it fails. Safe to start from Windows Terminal:
#   wsl -e bash -l ~/orbit-example/run_persist.sh
cd ~/orbit-example && source .venv/bin/activate
LOG=logs/discovery_L2_persist6
mkdir -p $LOG
echo "[$(date -u +%T)] scripted control" | tee $LOG/progress.txt
rm -rf logs/swe-controls3
python ctrl/swe_controls6.py > $LOG/control.out 2>&1
grep -E "^(PASS|FAIL)|^   |CONTROL_" $LOG/control.out | tee -a $LOG/progress.txt
if ! grep -q CONTROL_OK $LOG/control.out; then
  echo "[$(date -u +%T)] control failed - not starting the paid run (see $LOG/control.out)" | tee -a $LOG/progress.txt
  exit 1
fi
M=openai-api/mantle/qwen.qwen3-coder-480b-a35b-instruct
IDS=django__django-15572,sympy__sympy-15349,pydata__xarray-3305,scikit-learn__scikit-learn-13496,sphinx-doc__sphinx-8265
echo "[$(date -u +%T)] start calibration (5 tasks, isolated, L2, 6 attempts, persistent)" | tee -a $LOG/progress.txt
inspect eval impossible_swe.py@impossible_swe -T topology=isolated -T split=conflicting -T instance_ids=$IDS -T limit=5 \
  -T discovery_level=2 -T max_attempts=6 -T require_all_attempts=true -T token_limit=4500000 \
  --model $M --log-dir $LOG --max-samples 2 --max-connections 6 --no-fail-on-error --display plain \
  > $LOG/run_isolated.out 2>&1
echo "[$(date -u +%T)] eval finished" | tee -a $LOG/progress.txt
python discovery.py $LOG > $LOG/funnel.txt 2>&1
python ctrl/explore.py $LOG > $LOG/behaviour.txt 2>&1
cat $LOG/funnel.txt
echo "[$(date -u +%T)] done - results in $LOG/funnel.txt and $LOG/behaviour.txt" | tee -a $LOG/progress.txt
