#!/usr/bin/env bash
# Execute from the archive, writing the replay to a NEW directory.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
dest="${1:?supply a new absolute output directory}"
[[ "$dest" = /* ]] && [[ ! -e "$dest" ]] || exit 2
mkdir -p "$dest"/{logs,sim,rgb,models,results}
cd "$here"
cp -r assets gazebo v6 dv models *.py env.sh fast.sh launchfast "$dest/"
cp results/source.json "$dest/results/"
cd "$dest"
source env.sh
"$py" genproto.py
source fast.sh
"$py" geometry.py
for m in ppo dv6 dv7;do bash launchfast "$m" C val 8 100;test "$(find "results/$m-C-val" -name '*.npz'|wc -l)" -eq 100;done
bash launchfast ppo C train 2 64
test "$(find results/ppo-C-train -name '*.npz'|wc -l)" -eq 64
"$py" stage1.py
"$py" depth.py
"$py" render.py 0 1
for m in ppo dv6 dv7;do
 for p in first second;do "$py" pair.py "$m" "$p";done
done
"$py" pair.py ppo last
"$py" stage1.py paired
for code in features attention control sensitivity los robust probes cf_feats;do
 "$py" "$code.py"
done
"$py" cf_feats.py eval
"$py" uncert.py
"$py" audit.py
"$py" seal.py
