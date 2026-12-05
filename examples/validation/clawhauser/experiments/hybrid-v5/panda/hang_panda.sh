#!/usr/bin/env bash
# Fixed-action Clawhauser rod hang with the Panda. Usage: hang_panda.sh FIT_DIR OUT [--grasp tail|loop]
V5=/workspace/diagen/clawhauser-task/hybrid-v5
fit=$1; out=$2; shift 2
cd /workspace/diagen/clawhauser-task/simpact/part-aware-sim-control
export PYTHONPATH=$PWD:$PWD/examples/10_heterogeneous ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
mkdir -p "$(dirname "$out")"
.venv/bin/python $V5/simpact-panda/../panda/run_hang_panda.py --fit "$fit" --out "$out" "$@" > "$out.log" 2>&1
echo "exit $?" >> "$out.log"
