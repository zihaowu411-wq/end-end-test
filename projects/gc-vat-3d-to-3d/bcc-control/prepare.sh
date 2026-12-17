#!/usr/bin/env bash
# Reconstruct the run layout from a verified checkout, without touching earlier runs.
set -euo pipefail
umask 077
if [[ $# -ne 1 || -z "$1" ]]; then
    echo "Usage: bash bcc-control/prepare.sh NEW_RUN_DIRECTORY" >&2
    exit 2
fi
run=$(realpath -m -- "$1")
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
# Training starts from scratch. A sparse checkout may skip the published weights.
grep -v '  models/' SHA256SUMS | sha256sum --quiet -c -
mkdir -- "$run"
mkdir -p -- "$run"/bcc-control/{tmp,home,xdg,cache}
manifest="$run/bcc-control/code.sha256"
while read -r hash path; do
    case "$path" in
        bcc-control/*.py|bcc-control/*.sh|bcc-control/plan.json)
            dest="$path" ;;
        train.py|gcvat/*.py|tests/*.py|LICENSE.DAT)
            dest="src-bcc8/projects/gc-vat-3d-to-3d/$path" ;;
        ../3d-to-3d/source/gazebo-tracking-92cf323.zip|../3d-to-3d/closeout/evaluations/c2-round-173-evaluation.json)
            dest="src-bcc8/projects/${path#../}" ;;
        *) continue ;;
    esac
    install -D -m 600 -- "$path" "$run/$dest"
    printf '%s  %s\n' "$hash" "$dest" >> "$manifest"
done < SHA256SUMS
(cd -- "$run" && sha256sum --quiet -c bcc-control/code.sha256)
printf 'Prepared %s\n' "$run"
