#!/usr/bin/env bash
set -eu
umask 077
root=/root/autodl-tmp/results/dvat-official-b-native-20261221-seed17
base=/root/autodl-tmp/repos/dvat-official-p72UTN5t
ppo=/root/autodl-tmp/repos/end-end-test/projects/3d-to-3d/history/2026-11-27/3d-c1-c2/stage-b-512/final.zip
export PYTHONPATH="$base/vendor" TORCH_HOME="$base/torch" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=0
py=/opt/gazebo-visual-tracking/venv/bin/python
cd "$root/projects/d-vat-official-c2"
exec 9>"$root/driver.lock"
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > "$root/driver.exit"' EXIT
grep -Fx "Smoke passed. No performance estimate." "$root/smoke2.log"
test ! -e "$root/training"
test ! -e "$root/preflight-eval"
"$py" -B -u evaluate_b.py --mode preflight --root "$root" --ppo "$ppo" >"$root/preflight-eval.log" 2>&1
test -s "$root/preflight-eval/PASSED.json"
printf "%s\n" "$(date -Is)" > "$root/TRAIN_STARTED"
"$py" -B -u train.py --stage B --envs 6 --steps 1048560 --checkpoint-every 174768 --seed 17 --device cuda --output "$root/training" >"$root/training.log" 2>&1
printf "%s\n" "$(date -Is)" > "$root/TRAIN_FINISHED"
"$py" -B -u evaluate_b.py --mode compare --root "$root" --ppo "$ppo" >"$root/benchmark.log" 2>&1
test -s "$root/benchmark/COMPARISON.json"
