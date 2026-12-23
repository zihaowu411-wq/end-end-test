#!/usr/bin/env bash
set -Eeuo pipefail
run=$(cd "$(dirname "$0")" && pwd)
repo=/root/autodl-tmp/repos/end-end-test
ref="$repo/artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2"
cd "$repo/gazebo-occlusion-one-pillar/visual-tracking"
export PYTHONPATH="$PWD:$run" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/opt/gazebo-visual-tracking/venv/bin/python
trap 'echo error >"$run/training.status"' ERR
printf '%s  %s\n' 315180ffd6ddda09c1f188b36b1a8b24b5bb8ddb039a9dbcca83ca945896e6fb "$ref/round-173.zip" | sha256sum -c
for lr in 1e-4 5e-5; do
  printf 'training %s\n' "$lr" >"$run/training.status"
  export C2_BRANCH_OUTPUT="$run/lr-$lr"
  "$py" -u "$run/train_continuation.py" --stage C2 --vehicle quad --ideal-velocity --free-flight-3d \
     --observation rgb --tracking-reward safe-effective-tracking --target-gap-m 2 \
     --camera-resolution 256 144 --transverse-clearance-shaping --c2-route mixed --rtf 30 \
     --seed 17 --device cuda --environments 8 --rollout-steps 256 --steps 65536 \
     --learning-rate "$lr" --resume "$ref/round-173.zip" --output "$C2_BRANCH_OUTPUT" > "$run/train-$lr.log" 2>&1
  "$py" - "$C2_BRANCH_OUTPUT" "$ref/train-config.json" "$lr" <<'PY'
import hashlib,json,sys
from pathlib import Path
out,source,lr=Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3])
d=json.loads((out/'config.json').read_text()); r=json.loads(source.read_text())
fields={'output','steps','learning_rate','resume'}
assert {k:v for k,v in d.items() if k not in fields}=={k:v for k,v in r.items() if k not in fields},(d,r)
assert d['steps']==65536 and d['learning_rate']==lr and d['resume'].endswith('/round-173.zip')
for n in (8,16,24,32):
    dat=json.loads((out/f'post-round-{n:02d}.json').read_text())
    assert dat['environment_steps_added']==2048*n and dat['learning_rates']==[lr]
    assert (out/f'post-round-{n:02d}.zip').stat().st_size>1000000
def weights(path):
    import zipfile
    with zipfile.ZipFile(path) as f:
        return hashlib.sha256(f.read('policy.pth')).hexdigest()
assert weights(out/'final.zip')==weights(out/'post-round-32.zip')
PY
  echo complete >"$C2_BRANCH_OUTPUT/verified"
done
echo complete >"$run/training.status"

