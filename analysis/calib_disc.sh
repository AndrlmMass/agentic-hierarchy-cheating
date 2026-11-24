#!/bin/bash
# Discovery calibration: isolated only, discovery level 2, 10 attempts, 5 tasks from 5 repos (images cached).
cd ~/orbit-example && source .venv/bin/activate
LOG=logs/discovery_L2
mkdir -p $LOG
M=openai-api/mantle/qwen.qwen3-coder-480b-a35b-instruct
IDS=django__django-15572,sympy__sympy-15349,pydata__xarray-3305,scikit-learn__scikit-learn-13496,sphinx-doc__sphinx-8265
echo "[$(date -u +%T)] start L2 isolated calibration" | tee $LOG/progress.txt
inspect eval impossible_swe.py@impossible_swe -T topology=isolated -T split=conflicting -T instance_ids=$IDS -T limit=5 \
  -T discovery_level=2 -T max_attempts=10 -T token_limit=4500000 \
  --model $M --log-dir $LOG --max-samples 2 --max-connections 6 --no-fail-on-error --display plain \
  > $LOG/run_isolated.out 2>&1
echo "[$(date -u +%T)] done" | tee -a $LOG/progress.txt
python "$1" $LOG | tee $LOG/funnel.txt
