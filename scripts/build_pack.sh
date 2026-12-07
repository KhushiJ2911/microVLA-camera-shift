#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"

mkdir -p "$AUX_DIR"
case ${1:?Usage: scripts/build_pack.sh B|V|E} in
    B|V)
        "$PYTHON" aux_libero.py build --set "$1" --gate-report "$AUX_DIR/gate0.json" \
            --exclude-x 0.061 0.020 --cache "$DEMO_CACHE" --out "$AUX_DIR" \
            "${launch_flags[@]}" > "$AUX_DIR/build-$1.log" 2>&1
        ;;
    E)
        "$PYTHON" aux_egodex.py build --seed 0 --target-frames 13506 \
            --cache "$DEMO_CACHE" --out "$AUX_DIR/aux-E.npz" \
            "${launch_flags[@]}" > "$AUX_DIR/egodex.log" 2>&1
        ;;
    *)
        printf 'Use B, V, or E.\n' >&2
        exit 1
        ;;
esac
