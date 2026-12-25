#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/citysim-dvat-b-v5-40s-20261223
source ./env_v5.sh
trap 'rc=$?; echo "$rc" > dot-first512.exit; echo "EXIT $rc $(date -Is)"' EXIT
echo "A_VALIDATION_STARTED $(date -Is)"
"$vpy" -B evaluate_v5.py --dataset val --weights "$TDIR/formal/step-0001048560/actor.pt" --output eval-val-A-dot-first512 --device cuda
"$vpy" -B score_v5.py --capture eval-val-A-dot-first512 --output A-val-dot-first512-scores.json
echo "A_VALIDATION_DONE $(date -Is)"
echo "B_TRAIN_STARTED $(date -Is)"
"$vpy" -B parity_city.py --stage B --envs 6 --steps 24864 --checkpoint-every 24864 --seed 17 --save-replay --output formal-v5-dot-first512 --device cuda
"$vpy" -c 'import json; from pathlib import Path; s=json.loads(Path("formal-v5-dot-first512/step-0000024864/state.json").read_text()); assert s["updates"]==512 and s["steps"]==24864 and s["replay"]==True; print("VERIFIED",s["updates"],s["steps"])'
echo "B_TRAIN_DONE $(date -Is)"
echo "B_VALIDATION_STARTED $(date -Is)"
"$vpy" -B evaluate_v5.py --dataset val --weights formal-v5-dot-first512/step-0000024864/actor.pt --output eval-val-B-dot-first512 --device cuda
"$vpy" -B score_v5.py --capture eval-val-B-dot-first512 --output B-val-dot-first512-scores.json
echo "B_VALIDATION_DONE $(date -Is)"
