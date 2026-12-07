#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/settings.sh"

export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-"$RUN_ROOT/libero-config"}
"$PYTHON" - <<'PY'
from importlib.util import find_spec
import json
import os
from pathlib import Path

config = Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
if not config.exists():
    package = Path(next(iter(find_spec("libero").submodule_search_locations))) / "libero"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps(dict(
        benchmark_root=str(package), assets=str(package / "assets"),
        init_states=str(package / "init_files"), bddl_files=str(package / "bddl_files"),
        datasets=str(package.parent / "datasets"),
    )))
PY
"$PYTHON" model.py --stream --cache "$DEMO_CACHE"
