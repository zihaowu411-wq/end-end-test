#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/citysim-dvat-b-v5-40s-20261223
source ./env_v5.sh
trap 'rc=$?; echo "$rc" > dot-b-continuous.exit; echo "EXIT $rc $(date -Is)"' EXIT
echo "CONTINUOUS_STARTED $(date -Is)"
"$vpy" -B parity_city.py --stage B --envs 6 --steps 100000000 --checkpoint-every 100320 --seed 17 --save-replay --resume formal-v5-dot-resume10752/step-0000521088 --output /root/formal-v5-dot-continuous-20261223 --device cuda
