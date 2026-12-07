#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"

mkdir -p "$AUX_DIR"
"$PYTHON" aux_libero.py gate0 --cache "$DEMO_CACHE" --out "$AUX_DIR" \
    "${launch_flags[@]}" > "$AUX_DIR/gate0.log" 2>&1
