#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/root/autodl-tmp/results/gz-citysim-curriculum-20261222
cd "$root"
exec 9>city-b-eval.lock
flock -n 9
trap "echo \$? > city-b-eval.exit" EXIT
test -s eval-smoke/COMPARISON.json
while [ ! -s BOTH_TRAINING_FINISHED ]; do
    kill -0 "$(cat city-b-attempt2.pid)" 2>/dev/null || exit 31
    sleep 30
done
old=/root/autodl-tmp/results/gz-f5-zeroshot-2KITAM
up=/root/autodl-tmp/repos/dvat-official-p72UTN5t
exp=/root/autodl-tmp/results/dvat-official-b-native-20261221-seed17/projects/d-vat-official-c2
export work="$old" src="$old/snapshot/gazebo-occlusion-one-pillar/visual-tracking"
export PYTHONPATH="$root:$src:$old:$exp:$up/vendor" TORCH_HOME="$up/torch" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 LIBGL_ALWAYS_SOFTWARE=0
sha256sum -c PROVENANCE.sha256
sha256sum -c CITY_B_FROZEN_ATTEMPT2.sha256
date -Is > EVAL_STARTED
/opt/gazebo-visual-tracking/venv/bin/python -B -u evaluate_cityb.py --device cuda --output eval-formal
test -s eval-formal/COMPARISON.json
date -Is > EVAL_FINISHED
