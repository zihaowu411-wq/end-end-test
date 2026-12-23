#!/usr/bin/env bash
set -Eeuo pipefail
run=$(cd "$(dirname "$0")" && pwd)
ref=$1
repo=/root/autodl-tmp/repos/end-end-test
model="$repo/artifacts/2026-12-11/3d-vertical-centering-c1-c2/c2/round-173.zip"
cd "$repo/gazebo-occlusion-one-pillar/visual-tracking"
export PYTHONPATH="$run:$PWD" PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=/opt/gazebo-visual-tracking/venv/bin/python
trap 'echo error >"$run/status"' ERR
echo recording >"$run/status"
for attempt in 1 2 3; do
    recording="$run/recording-$attempt"
    if timeout 720 "$py" -u -c 'import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); import side_camera; runpy.run_path("evaluate.py",run_name="__main__")' "$run" \
        --stage C2 --vehicle quad --ideal-velocity --free-flight-3d --observation rgb --tracking-reward safe-effective-tracking \
        --target-gap-m 2 --camera-resolution 256 144 --transverse-clearance-shaping --c2-route mixed --rtf 30 \
        --model "$model" --video --first-seed 28400 --episodes 1 --output "$recording" >"$run/recording-$attempt.log" 2>&1; then
        break
    fi
    if [[ "$attempt" == 3 ]]; then false; fi
done
"$py" - "$ref" "$recording" <<'PY'
import csv,sys,json,math
from pathlib import Path
ref,replay=map(Path,sys.argv[1:])
a=[r for r in csv.DictReader((ref/'part-00'/'trace.csv').open()) if int(r['seed'])==28400]
b=list(csv.DictReader((replay/'trace.csv').open()))
assert len(a)==len(b)==3000
keys='time x y z target_x target_y target_z v lateral omega vz'.split()
largest=max(abs(float(x[k])-float(y[k])) for x,y in zip(a,b) for k in keys)
assert largest<1e-5,largest
x=next(e for e in json.loads((ref/'c2-round-173-evaluation.json').read_text())['results'] if e['seed']==28400)
y=json.loads((replay/'evaluation.json').read_text())['results'][0]
assert y['route_mode']=='figure-eight' and y['route_checkpoints_reached']==4 and not y['collision']
for k in ('seed','steps','valid','collision','route_checkpoints_reached','altitude_mae_m'):
    assert x[k]==y[k] or math.isclose(x[k],y[k],abs_tol=1e-8),(k,x[k],y[k])
print('Figure-eight replay matches original trace; maximum difference',largest,flush=True)
PY
echo encoding >"$run/status"
output="$run/c2-round-173-figure-eight-seed-28400-oblique-4x.mp4"
ffmpeg -nostdin -hide_banner -loglevel error -i "$recording/tracking.mp4" \
   -vf 'setpts=PTS/4,fps=40' -c:v libx264 -preset fast -threads 4 -crf 18 -pix_fmt yuv420p -movflags +faststart "$output"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames:format=duration -of json \
   "$output" >"$run/output-probe.json"
ffmpeg -nostdin -hide_banner -loglevel error -ss 12 -i "$output" -frames:v 1 "$run/preview.png"
echo complete >"$run/status"
sha256sum "$output"

