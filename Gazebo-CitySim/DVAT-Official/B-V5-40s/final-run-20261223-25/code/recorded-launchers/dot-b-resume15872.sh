#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/citysim-dvat-b-v5-40s-20261223
source ./env_v5.sh
trap 'rc=$?; echo "$rc" > dot-b-resume15872.exit; echo "EXIT $rc $(date -Is)"' EXIT
echo "B_RESUME_STARTED $(date -Is)"
"$vpy" -B parity_city.py --stage B --envs 6 --steps 496224 --checkpoint-every 200640 --seed 17 --save-replay --resume formal-v5-dot-resume5632/step-0000273024 --output formal-v5-dot-resume15872 --device cuda
"$vpy" -c 'import json; from pathlib import Path; s=json.loads(Path("formal-v5-dot-resume15872/step-0000769248/state.json").read_text()); assert s["updates"]==15872 and s["steps"]==769248 and s["replay"]==True; print("VERIFIED",s["updates"],s["steps"])'
echo "B_RESUME_DONE $(date -Is)"
echo "B_VALIDATION_STARTED $(date -Is)"
"$vpy" -B evaluate_v5.py --dataset val --weights formal-v5-dot-resume15872/step-0000769248/actor.pt --output eval-val-B-dot-resume15872 --device cuda
"$vpy" -B score_v5.py --capture eval-val-B-dot-resume15872 --output B-val-dot-resume15872-scores.json
echo "B_VALIDATION_DONE $(date -Is)"
