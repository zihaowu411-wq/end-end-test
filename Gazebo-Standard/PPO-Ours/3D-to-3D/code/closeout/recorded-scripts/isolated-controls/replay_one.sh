#!/usr/bin/env bash
set -eu
run=$(cd "$(dirname "$0")" && pwd)
repo=/root/autodl-tmp/repos/end-end-test
arch="$repo/artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2"
cd "$repo/gazebo-occlusion-one-pillar/visual-tracking"
export PYTHONPATH="$PWD" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/opt/gazebo-visual-tracking/venv/bin/python
mode=$1
seed=$2
window=$3
name="seed-$seed-$mode"
mkdir -p "$run/$name"
exec >>"$run/$name/log" 2>&1
common=(--stage C2 --vehicle quad --ideal-velocity --free-flight-3d --observation rgb
        --tracking-reward safe-effective-tracking --target-gap-m 2 --target-visual-scale 1
        --camera-resolution 256 144 --transverse-clearance-shaping --c2-route mixed --rtf 30
        --first-seed "$seed" --episodes 1)
primary=$arch/final.zip
export C2_DIAG_KIND="$mode" C2_DIAG_WINDOW="$window" C2_DIAG_SHADOW="$arch/round-173.zip"
if [[ "$mode" == "173" || "$mode" == "140" ]]; then
  primary="$arch/round-$mode.zip"
  unset C2_DIAG_SHADOW
fi
if [[ "$mode" == "reverse-lateral" ]]; then
  primary="$arch/round-173.zip"
  export C2_DIAG_SHADOW="$arch/final.zip"
fi
for a in 1 2 3; do
  echo "attempt=$a started=$(date -Is)"
  if timeout 420 "$py" -u "$run/replay_compare.py" "${common[@]}" --model "$primary" --output "$run/$name/attempt-$a"; then
    echo "$a" >"$run/$name/succeeded"
    exit 0
  fi
  sleep 2
done
echo error >"$run/$name/failed"
exit 1

