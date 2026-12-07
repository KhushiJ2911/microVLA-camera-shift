#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"

seed=${1:?Usage: scripts/train_arm.sh SEED ARM}
arm=${2:?Use A, B, V, or E}
dir=$(seed_path "$seed")
case "$arm" in
    A) mix=(--robot-rows 64 --aux-rows 0) ;;
    V|E) mix=(--robot-rows 48 --aux-rows 16 --aux-pack "$AUX_DIR/aux-$arm.npz") ;;
    B)
        if (( seed > 1 )); then
            printf 'Arm B was run for seeds 0 and 1.\n' >&2
            exit 1
        fi
        mix=(--robot-rows 48 --aux-rows 16 --aux-pack "$AUX_DIR/aux-B.npz")
        ;;
    *) printf 'Use A, B, V, or E.\n' >&2; exit 1 ;;
esac
mkdir -p "$dir"
"$PYTHON" -m modal run modal_sft.py "${recipe[@]}" --seed "$seed" "${mix[@]}" \
    --phase fm --out "$dir/$arm" --init-from "$dir/distill/distill.pt" \
    --norm-from "$dir/distill/distill.pt" "${launch_flags[@]}" > "$dir/$arm.log" 2>&1
