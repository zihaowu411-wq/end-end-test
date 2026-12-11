#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
while read -r mode seed window; do
  printf '%s\0%s\0%s\0' "$mode" "$seed" "$window"
done < "$1" | xargs -0 -n3 -P6 ./replay_one.sh
