#!/usr/bin/env bash
# The same fixed-action rod hang with the stock AIRBOT, for comparison. Usage: hang_airbot.sh FIT_DIR OUT [args]
fit=$1; out=$2; shift 2
cd /workspace/diagen/clawhauser-task/simpact/part-aware-sim-control
export PYTHONPATH=$PWD:$PWD/examples/10_heterogeneous ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
mkdir -p "$(dirname "$out")"
.venv/bin/python /workspace/diagen/clawhauser-task/genesis/examples/validation/clawhauser/calibration/run_hybrid_hang.py --fit "$fit" --out "$out" "$@" > "$out.log" 2>&1
echo "exit $?" >> "$out.log"
