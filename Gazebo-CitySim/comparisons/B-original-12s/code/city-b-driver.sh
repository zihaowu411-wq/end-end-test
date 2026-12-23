#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/root/autodl-tmp/results/gz-citysim-curriculum-20261222
cd "$root"
exec 9>city-b.lock
flock -n 9
trap "echo \$? > city-b.exit" EXIT
test -s SMOKE_PASSED.json
old=/root/autodl-tmp/results/gz-f5-zeroshot-2KITAM
up=/root/autodl-tmp/repos/dvat-official-p72UTN5t
exp=/root/autodl-tmp/results/dvat-official-b-native-20261221-seed17/projects/d-vat-official-c2
export work="$old" src="$old/snapshot/gazebo-occlusion-one-pillar/visual-tracking"
export PYTHONPATH="$root:$src:$old:$exp:$up/vendor" TORCH_HOME="$up/torch" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=0
sha256sum -c PROVENANCE.sha256
sha256sum {train,val,test}.npz cityb.py train_{ppo,dvat}_city.py > CITY_B_FROZEN.sha256
py=/opt/gazebo-visual-tracking/venv/bin/python
ppo=(--stage B --vehicle quad --ideal-velocity --free-flight-3d --observation rgb --tracking-reward safe-effective-tracking --camera-resolution 256 144 --target-gap-m 2 --rollout-steps 256 --learning-rate .0001 --seed 17 --rtf 30 --device cuda)
timeout 5m "$py" -B -u train_dvat_city.py --stage B --smoke --output pilot-dvat >pilot-dvat.log 2>&1
grep -F "Smoke passed. No performance estimate." pilot-dvat.log
timeout 5m "$py" -B -u train_ppo_city.py "${ppo[@]}" --environments 2 --steps 512 --output pilot-ppo >pilot-ppo.log 2>&1
test -s pilot-ppo/final.zip
date -Is > PILOTS_PASSED
free=$(df --output=avail -B M . | tail -1 | tr -cd "0-9")
test "$free" -ge 3000
date -Is > PPO_STARTED
"$py" -B -u train_ppo_city.py "${ppo[@]}" --environments 8 --steps 1048576 --output train-ppo > train-ppo.log 2>&1
test -s train-ppo/final.zip
date -Is > PPO_FINISHED
date -Is > DVAT_STARTED
"$py" -B -u train_dvat_city.py --stage B --envs 6 --seed 17 --steps 1048560 --checkpoint-every 174768 --output train-dvat > train-dvat.log 2>&1
test -s train-dvat/step-0001048560/actor.pt
date -Is > BOTH_TRAINING_FINISHED
