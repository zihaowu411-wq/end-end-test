#!/bin/bash
set -euo pipefail
set -C
source "$(dirname -- "${BASH_SOURCE[0]}")/runtime.sh"
mode="$1"; name="$2"; shift 2
[[ "$name" =~ ^bcc8[a-z0-9_-]*$ && ! -e "$R/$name" && ! -e "$R/$name.log" && ! -e "$R/$name.pid" ]]
echo "$$" > "$R/$name.pid"
exec >"$R/$name.log" 2>&1
date -Is
echo "Phase $mode $name"
df -h "$R"
"$PY" -u "$R/bcc-control/job.py" "$mode" "$R/$name" "$@" &
child=$!
echo "$child" > "$R/$name.driver-pid"
echo "local_time,driver_pid,mem_bytes,pids,free_kb,gpu_mib" > "$R/$name-resources.csv"
while kill -0 "$child" 2>/dev/null; do
    echo "$(date -Is),$child,$(cat /sys/fs/cgroup/memory.current),$(cat /sys/fs/cgroup/pids.current),$(df -Pk "$R"|awk 'NR==2{print $4}'),$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|head -n1)" >> "$R/$name-resources.csv"
    sleep 5
done
rc=0
wait "$child" || rc=$?
echo "$rc" > "$R/$name.exit"
date -Is
exit "$rc"
