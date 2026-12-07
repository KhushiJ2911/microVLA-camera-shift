#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"

seed=${1:?Usage: scripts/distill_seed.sh SEED}
dir=$(seed_path "$seed")
mkdir -p "$dir"
"$PYTHON" -m modal run modal_sft.py "${recipe[@]}" --seed "$seed" \
    --robot-rows 64 --aux-rows 0 --phase distill --out "$dir/distill" \
    "${launch_flags[@]}" > "$dir/distill.log" 2>&1
