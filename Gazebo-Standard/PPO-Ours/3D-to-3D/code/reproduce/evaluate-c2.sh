#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 3 )); then
    echo "Usage: $0 OUTPUT_DIRECTORY [FIRST_SEED] [EPISODES]" >&2
    exit 2
fi

project=$(cd "$(dirname "$0")/.." && pwd)
repository=$(cd "$project/../.." && pwd)
engine="$project/source/gazebo-occlusion-one-pillar/visual-tracking"
if [[ ! -f "$engine/evaluate.py" ]]; then
    engine="$repository/gazebo-occlusion-one-pillar/visual-tracking"
fi
if [[ ! -f "$engine/evaluate.py" ]]; then
    echo "Extract source/gazebo-tracking-92cf323.zip into source/ first." >&2
    exit 2
fi

output=$1
seed=28451
episodes=1
if (( $# >= 2 )); then seed=$2; fi
if (( $# >= 3 )); then episodes=$3; fi
if [[ "$output" != /* ]]; then output="$PWD/$output"; fi
python=/opt/gazebo-visual-tracking/venv/bin/python
if [[ -v C2_PYTHON ]]; then python=$C2_PYTHON; fi
model="$project/history/2026-12-11/3d-vertical-centering-c1-c2/c2/round-173.zip"
if [[ -v C2_MODEL ]]; then
    model=$C2_MODEL
    if [[ "$model" != /* ]]; then model="$PWD/$model"; fi
fi

cd "$engine"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
exec "$python" -u evaluate.py --stage C2 --vehicle quad --ideal-velocity --free-flight-3d \
    --observation rgb --tracking-reward safe-effective-tracking --target-gap-m 2 \
    --camera-resolution 256 144 --transverse-clearance-shaping --c2-route mixed --rtf 30 \
    --model "$model" --first-seed "$seed" --episodes "$episodes" --video --output "$output"
