#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/citysim-dvat-b-v5-40s-20261223
source ./env_v5.sh
trap 'rc=$?; echo "$rc" > dot-val100-7022400.exit; echo "EXIT $rc $(date -Is)"' EXIT
echo "VALIDATION_STARTED $(date -Is)"
"$vpy" -B evaluate_v5_val100.py --dataset val --weights /root/formal-v5-dot-continuous-20261223/step-0007022400/actor.pt --output eval-val-B-dot-continuous7022400 --device cuda
"$vpy" -B score_v5_val100.py --capture eval-val-B-dot-continuous7022400 --output B-val-dot-continuous7022400-scores.json
echo "VALIDATION_DONE $(date -Is)"
