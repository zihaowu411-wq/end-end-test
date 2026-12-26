#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export G="$PWD"
test ! -e logs/pipeline.pid
test ! -d results/training
test ! -f logs/train.pid
source ./runtime/setup.sh
python_step() {
 local name="$1"
 shift
 local rc=0
 "$@" > "logs/$name.log" 2>&1 || rc="$?"
 echo "$rc" > "logs/$name.exit"
 tail -5 "logs/$name.log"
 return "$rc"
}
python_step cuda-check /usr/bin/python3 -B -u check_cuda.py
"$py" -B -u make_g.py base
sed -i '1c source "$(dirname "${BASH_SOURCE[0]}")/runtime/setup.sh"' env.sh
source ./env.sh
python_step runtime "$py" -B -u logs/verify_setup.py
python_step preflight "$py" -B -u v5ppo.py
"$py" -B -u make_g.py build
bash -n train.sh
bash -n pipeline.sh
"$py" -B -c 'import screen;assert len(screen.ROUNDS)==32 and screen.IDS==list(range(100,128)) and len(screen.ev.hashes)==128'
python_step smoke "$py" -B -u smoke.py
"$py" -B -u make_g.py verify
sha256sum --quiet -c logs/code.sha256
exec bash ./pipeline.sh
