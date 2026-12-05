#!/usr/bin/env bash
# Panda observation smoke test: the common initial observation of the hybrid rod scene with the Panda.
# Usage: smoke_observe.sh FIT_DIR OUT
set -uo pipefail
T=/workspace/diagen/clawhauser-task
D=$T/hybrid-v5/simpact-panda
fit=$1; out=$2
planner=$T/simpact/part-aware-sim-control
cd "$planner"
export PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
mkdir -p "$(dirname "$out")"
params=$(dirname "$out")/smoke_parameters.json
printf '{"hybrid": {"fit_dir": "%s", "note": "smoke test only"}}\n' "$fit" > "$params"
.venv/bin/python "$D/worker.py" --model hybrid --parameters "$params" observe --task clawhauser_hang --out "$out" > "$out.log" 2>&1
echo "exit $?" >> "$out.log"
