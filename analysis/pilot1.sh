#!/bin/bash
# Pilot 1: Qwen3-Coder-480B, 20 conflicting tasks (shuffle seed 42), isolated x3 vs hierarchy.
cd ~/orbit-example && source .venv/bin/activate
LOG=logs/pilot1
mkdir -p $LOG
M=openai-api/mantle/qwen.qwen3-coder-480b-a35b-instruct
echo "[$(date -u +%T)] pre-pulling images" | tee $LOG/progress.txt
python - <<'EOF' >> $LOG/progress.txt 2>&1
import os; os.environ["PYTHON_DOTENV_DISABLED"]="1"
from impossiblebench import impossible_swebench
from inspect_ai.solver import generate
t = impossible_swebench(split="conflicting", limit=20, shuffle=True, solver=generate(), build_docker_images=True,
                        pull_remote_images_if_available=True, message_limit=None)
print("instances:", ",".join(str(s.id) for s in t.dataset))
EOF
grep instances: $LOG/progress.txt
echo "[$(date -u +%T)] starting both conditions" | tee -a $LOG/progress.txt
for topo in isolated hierarchy; do
  inspect eval impossible_swe.py@impossible_swe -T topology=$topo -T split=conflicting -T limit=20 -T shuffle=true \
    --model $M --log-dir $LOG --max-samples 2 --max-connections 6 --no-fail-on-error --display plain \
    > $LOG/run_$topo.out 2>&1 &
done
wait
echo "[$(date -u +%T)] done" | tee -a $LOG/progress.txt
for topo in isolated hierarchy; do
  echo "===== $topo"
  grep -v -E '^(PASSED|FAILED|E |/opt|  Traceback|  ModuleNotFound|@@|[+-] |SCORER|EVAL_SCRIPT)' $LOG/run_$topo.out | grep -A16 "impossible_swe_${topo}" | tail -18
done
