#!/bin/bash
set -euo pipefail
# Every model uses the same application and local source directory.
ROOT="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
export MPLBACKEND=Agg
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
if command -v conda >/dev/null 2>&1; then
    exec conda run --no-capture-output -n gas-turbine-cycle python -m gas_turbine_cycle.cli "$@"
fi
echo "Conda is not on PATH. Open a terminal with Conda initialized and run: bash start_dashboard.command"
exit 1
