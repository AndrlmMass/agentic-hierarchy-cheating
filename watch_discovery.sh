#!/bin/bash
# Detached watcher: waits for the calibration eval, retries it once if it did not finish, then writes the funnel.
cd ~/orbit-example && source .venv/bin/activate
LOG=logs/discovery_L2
PID=$(pgrep -f "inspect eval impossible_swe.py@impossible_swe .*discovery_level=2" | head -1)
echo "[$(date -u +%T)] watcher up, waiting for pid ${PID:-none}" >> $LOG/progress.txt
while [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; do sleep 30; done
EVAL=$(ls -t $LOG/*.eval | head -1)
STATUS=$(python -c "from inspect_ai.log import read_eval_log as r; print(r('$EVAL', header_only=True).status)" 2>/dev/null)
echo "[$(date -u +%T)] eval ended with status=$STATUS" >> $LOG/progress.txt
if [ "$STATUS" != "success" ]; then
  echo "[$(date -u +%T)] retrying unfinished samples" >> $LOG/progress.txt
  inspect eval-retry "$EVAL" --log-dir $LOG --max-samples 2 --max-connections 6 --no-fail-on-error --display plain \
    > $LOG/run_retry.out 2>&1
fi
python /home/ndreas/orbit-example/discovery.py $LOG > $LOG/funnel.txt 2>&1
echo "[$(date -u +%T)] funnel written to $LOG/funnel.txt" >> $LOG/progress.txt
