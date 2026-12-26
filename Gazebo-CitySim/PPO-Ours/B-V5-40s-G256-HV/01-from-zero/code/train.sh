#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$0")/env.sh"
exec 9>logs/run.lock
flock -n 9 || exit 2
test ! -d results/training
test "$(cat logs/smoke.exit)" = 0
echo $$ > logs/runner.pid
trap 'rc=$?; printf "%s\n" "$rc" > logs/train.exit; date -Is > logs/ended_at' EXIT
date -Is >logs/started_at
sha256sum --quiet -c logs/code.sha256
"$py" -B -u train40.py &
pid=$!
echo "$pid" > logs/train.pid
wait "$pid"
