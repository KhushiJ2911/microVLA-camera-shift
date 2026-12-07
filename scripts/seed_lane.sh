#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"

seed=${1:?Usage: scripts/seed_lane.sh SEED}
dir=$(seed_path "$seed")
mkdir -p "$dir"

retry() {
    local log=$1 donefile=$2
    shift 2
    local attempt rc
    for ((attempt=1; attempt<=60; attempt++)); do
        [[ -f $donefile ]] && return 0
        if "$@"; then
            rc=0
        else
            rc=$?
        fi
        [[ -f $donefile ]] && return 0
        if [[ -n ${SPEND_CAP:-} ]] && grep -q SpendRefused "$log"; then
            printf 'seed %s %s refused, attempt %s\n' "$seed" "${log##*/}" "$attempt"
            mv "$log" "$log.refused$attempt"
            sleep 120
            continue
        fi
        printf 'seed %s %s failed, exit %s\n' "$seed" "${log##*/}" "$rc" >&2
        return 1
    done
    return 1
}

retry "$dir/distill.log" "$dir/distill/distill.pt" scripts/distill_seed.sh "$seed"
arms=(A V E)
if (( seed < 2 )); then
    arms+=(B)
fi
pids=()
for arm in "${arms[@]}"; do
    retry "$dir/$arm.log" "$dir/$arm/latest.pt" scripts/train_arm.sh "$seed" "$arm" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
(( status == 0 )) || exit "$status"
retry "$dir/test.log" "$dir/test/summary.json" scripts/eval_seed.sh "$seed"
