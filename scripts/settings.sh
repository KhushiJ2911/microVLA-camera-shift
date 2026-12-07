# Shared by the stage scripts. Resolve relative paths from the repository root.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON=${PYTHON:-python}
RUN_ROOT=${RUN_ROOT:-runs/cotrain}
DEMO_CACHE=${MICROVLA_DEMO_CACHE:-runs/libero_cache_128}
WANDB_MODE=${WANDB_MODE:-disabled}
AUX_DIR="$RUN_ROOT/aux"

launch_flags=(--wandb "$WANDB_MODE")
if [[ -n ${SPEND_CAP:-} ]]; then
    launch_flags+=(--spend-cap "$SPEND_CAP")
fi

recipe=(--cache "$DEMO_CACHE" --demos-per-task 30 --demo-seed 0 --gpu L4
        --distill-steps 3000 --distill-batch-size 32 --steps 10000 --batch-size 64
        --lr 3e-4 --ema 0.999 --color-jitter)

seed_path() {
    case "$1" in
        0) printf '%s/gate1-seed0\n' "$RUN_ROOT" ;;
        1|2|3|4|5) printf '%s/seed%s\n' "$RUN_ROOT" "$1" ;;
        *) printf 'Use a recorded training seed from 0 through 5.\n' >&2; return 1 ;;
    esac
}
