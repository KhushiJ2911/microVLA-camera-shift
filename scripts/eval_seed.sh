#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"

seed=${1:?Usage: scripts/eval_seed.sh SEED}
dir=$(seed_path "$seed")
mkdir -p "$dir"
policies=("tiny:$dir/A/latest.pt" "tiny:$dir/V/latest.pt" "tiny:$dir/E/latest.pt")
lock=results/camera-lock-20.json
if (( seed < 2 )); then
    policies=("tiny:$dir/B/latest.pt" "${policies[@]}")
    lock=results/fresh-camera-lock.json
fi
"$PYTHON" evaluate.py --backend modal --policy "${policies[@]}" \
    --camera-lock "$lock" --native-per-task 10 --camera-shifts native 0.061,0,0 \
    --shard-size 10 --max-containers 8 --group cotrain --out "$dir/test" \
    "${launch_flags[@]}" > "$dir/test.log" 2>&1
