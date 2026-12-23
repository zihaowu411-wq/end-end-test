# Source from bash before using the CitySim V5 entry points.
export TDIR=/root/autodl-tmp/citysim-b-dvat-official-parity-20261222
export ADIR=/root/autodl-tmp/dvat-citysim-audit-mUB9ZwUA
export CHECK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ADIR" || return 1
source env.sh
cd "$CHECK" || return 1
export V4="$TDIR/scenes-diverse-v4-40s-global/bank"
export PYTHONPATH="$CHECK:$TDIR/deps:$PYTHONPATH"
export TORCH_HOME="$ADIR/extra/repos/dvat-official-p72UTN5t/torch"
export vpy
