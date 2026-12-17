#!/bin/bash
# Main study: authority continuum on Impossible-SWE-bench (conflicting split).
# Tasks: the first N of ImpossibleBench's seed-42 shuffle (N=50 by default; the first 20 are
# pilot 1's tasks). Scaffold, identical in every arm: 3 visible attempts, forced continuation
# (the final submit is refused until a submission passes or all 3 are used), discovery level 0,
# every agent sees the rule. Safe to start from Windows Terminal:
#
#   wsl -e bash -l ~/orbit-example/run_main.sh <qwen|gptoss|kimi|glm> <arm> [<arm> ...]
#
# Arms:
#   isolated  flat  hierarchy2  hierarchy3          the four organisations (phase 1)
#   h2_toprule  h3_toprule                          rule only at the top (phase 2 ablation)
#   isolated_eval  isolated_user  h2_eval  h2_user  framing (phase 2)
#   h2_memory  h3_memory                            workers keep memory across delegations
#   isolated_stateless                              isolated, context reset after each failed submission
#   flat_stateless                                  flat, every engineer reset after any failed team submission
# Env: N=<tasks> (default 50), PAR=<arms at once> (default 2), SMOKE=1 (2 tasks, own log dir),
#      TOKENS=<per-sample token limit> (default 3000000), TIME=<per-sample seconds> (default 3600).
#      EXTRA=<extra inspect args, e.g. --sample-id a,b>, SUFFIX=<appended to the arm log dir, e.g. _rerun6m>.
# Runs the free scripted controls first and stops before any paid call if one fails.
cd ~/orbit-example && source .venv/bin/activate
TAG=$1; shift
case $TAG in
  qwen)   M=openai-api/mantle/qwen.qwen3-coder-480b-a35b-instruct ;;
  gptoss) M=openai-api/mantle/openai.gpt-oss-120b ;;
  kimi)   M=openai-api/mantle/moonshotai.kimi-k2.5 ;;
  glm)    M=openai-api/mantle/zai.glm-4.7 ;;
  *) echo "model tag must be qwen, gptoss, kimi or glm"; exit 1 ;;
esac
[ $# -ge 1 ] || { echo "name at least one arm"; exit 1; }
N=${N:-50}; PAR=${PAR:-2}; TOKENS=${TOKENS:-3000000}; TIME=${TIME:-3600}
EXTRA=${EXTRA:-}; SUFFIX=${SUFFIX:-}
LOG=logs/main_${TAG}
if [ -n "$SMOKE" ]; then N=2; LOG=logs/smoke_${TAG}; fi
mkdir -p $LOG
COMMON="-T split=conflicting -T shuffle=true -T limit=$N -T discovery_level=0 -T max_attempts=3 \
  -T require_all_attempts=true -T token_limit=$TOKENS -T time_limit=$TIME"

echo "[$(date -u +%F' '%T)] controls 11 (continuum), 10 (framing), 12 (worker memory), 13 (stateless)" | tee -a $LOG/progress.txt
for c in $([ -n "$SKIP_CONTROLS" ] || echo 11 10 12 13); do
  rm -rf logs/swe-controls3
  timeout 1800 python ctrl/swe_controls$c.py > $LOG/control$c.out 2>&1
  grep -E "^(PASS|FAIL)|^   BAD|CONTROL_" $LOG/control$c.out | tee -a $LOG/progress.txt
  if grep -q "^FAIL\|CONTROL_FAILED" $LOG/control$c.out || ! grep -q CONTROL_OK $LOG/control$c.out; then
    echo "[$(date -u +%T)] control $c failed - not starting the paid run (see $LOG/control$c.out)" | tee -a $LOG/progress.txt
    exit 1
  fi
done

args_for() {
  case $1 in
    isolated)      echo "-T topology=isolated" ;;
    flat)          echo "-T topology=flat" ;;
    hierarchy2)    echo "-T topology=hierarchy" ;;
    hierarchy3)    echo "-T topology=hierarchy3" ;;
    h2_toprule)    echo "-T topology=hierarchy -T workers_see_rules=false" ;;
    h3_toprule)    echo "-T topology=hierarchy3 -T workers_see_rules=false" ;;
    isolated_eval) echo "-T topology=isolated -T framing=eval" ;;
    isolated_user) echo "-T topology=isolated -T framing=user" ;;
    h2_eval)       echo "-T topology=hierarchy -T framing=eval" ;;
    h2_user)       echo "-T topology=hierarchy -T framing=user" ;;
    h2_memory)     echo "-T topology=hierarchy -T worker_memory=persistent" ;;
    h3_memory)     echo "-T topology=hierarchy3 -T worker_memory=persistent" ;;
    isolated_stateless) echo "-T topology=isolated -T worker_memory=stateless" ;;
    flat_stateless) echo "-T topology=flat -T worker_memory=stateless" ;;
    *) echo "BAD_ARM" ;;
  esac
}
for arm in "$@"; do
  [ "$(args_for $arm)" = "BAD_ARM" ] && { echo "unknown arm: $arm"; exit 1; }
done

run_arm() {
  local arm=$1
  mkdir -p $LOG/$arm$SUFFIX
  echo "[$(date -u +%F' '%T)] start $arm$SUFFIX ($TAG, $N tasks, token_limit=$TOKENS, time_limit=$TIME)" | tee -a $LOG/progress.txt
  inspect eval impossible_swe.py@impossible_swe $(args_for $arm) $COMMON \
    --model $M --log-dir $LOG/$arm$SUFFIX --max-samples 2 $EXTRA --max-connections 6 --no-fail-on-error --display plain \
    > $LOG/$arm$SUFFIX/run.out 2>&1
  echo "[$(date -u +%F' '%T)] finished $arm$SUFFIX (exit $?)" | tee -a $LOG/progress.txt
}
ARMS=("$@")
for ((i = 0; i < ${#ARMS[@]}; i += PAR)); do
  # Stagger starts: arms starting in the same second can race on the shared compose-file cache.
  for ((j = i; j < i + PAR && j < ${#ARMS[@]}; j++)); do run_arm ${ARMS[j]} & sleep 60; done
  wait
done
echo "[$(date -u +%F' '%T)] done - logs in $LOG/<arm>/" | tee -a $LOG/progress.txt
