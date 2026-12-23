#!/usr/bin/env bash
set -euo pipefail
base=/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA
root=/root/autodl-tmp/citysim-b-dvat-official-parity-20261222
cd "$base"
source env.sh
cd "$root"
export PYTHONPATH="$root:$root/deps:$PYTHONPATH"
export TORCH_HOME="$base/extra/repos/dvat-official-p72UTN5t/torch"
test ! -e formal
test ! -e smoke
test -f scenes/MANIFEST.json
test -f camera-preflight/world.sdf
test -f PROTOCOL_FINAL.json
for i in $(seq 1 90); do
    if "$vpy" -c 'from scipy.integrate import odeint' >/dev/null 2>&1; then break; fi
    sleep 20
done
"$vpy" -c 'import scipy; from scipy.integrate import odeint; print("SCIPY_READY",scipy.__version__,flush=True)'
date -Is > DEPENDENCY_READY
timeout 8m "$vpy" -u parity_city.py --stage B --smoke --output "$root/smoke" --device cuda > "$root/smoke.log" 2>&1
grep -q 'Smoke passed' "$root/smoke.log"
date -Is > SMOKE_PASSED
date -Is > FORMAL_STARTED
timeout 18h "$vpy" -u parity_city.py --stage B --steps 1048560 --envs 6 --device cuda --seed 17 --checkpoint-every 174768 --save-replay --output "$root/formal" > "$root/formal.log" 2>&1
date -Is > FORMAL_FINISHED
