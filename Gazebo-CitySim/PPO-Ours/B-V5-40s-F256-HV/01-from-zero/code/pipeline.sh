#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$0")/env.sh"
exec 8>logs/pipeline.lock
flock -n 8 || exit 2
test -f logs/preflight.ok
test "$(cat logs/smoke.exit)" = 0
echo $$ > logs/pipeline.pid
trap 'rc=$?; echo "$rc" > logs/pipeline.exit; date -Is > logs/pipeline.end' EXIT
date -Is >logs/pipeline.start
sha256sum --quiet -c logs/code.sha256
if [ ! -e results/training ]; then
 echo "TRAINING F256 0 -> 512 $(date -Is)"
 bash train.sh >logs/train.log 2>&1
fi
test "$(cat logs/train.exit)" = 0
test -f results/training/completed
sha256sum --quiet -c logs/code.sha256
date -Is >logs/evaluation.start
echo "SELECT_AND_EVALUATE $(date -Is)"
# Restrict the evaluation pool to the instance's 14-CPU quota where available.
if taskset -c 34-47 true 2>/dev/null; then
 taskset -c 34-47 "$py" -B -u screen.py >>logs/evaluation.log 2>&1
else
 "$py" -B -u screen.py >>logs/evaluation.log 2>&1
fi
date -Is >logs/evaluation.end
echo "DONE $(date -Is)"
