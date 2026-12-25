#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/citysim-dvat-b-v5-40s-20261223
source ./env_v5.sh
trap 'rc=$?; echo "$rc" > dot-val100-9028800.exit; echo "EXIT $rc $(date -Is)"' EXIT
echo "VALIDATION_STARTED $(date -Is)"
"$vpy" -B evaluate_v5_val100.py --dataset val --weights /root/formal-v5-dot-continuous-20261223/step-0009028800/actor.pt --output eval-val-B-dot-continuous9028800 --device cuda
"$vpy" -B score_v5_val100.py --capture eval-val-B-dot-continuous9028800 --output B-val-dot-continuous9028800-scores.json
echo "VALIDATION_DONE $(date -Is)"
