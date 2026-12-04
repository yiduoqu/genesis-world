#!/usr/bin/env bash
# record_newton.sh MODEL PLAN OUT : re-execute one SIMPACT plan on the calibrated Newton model and record it for Genesis.
set -eo pipefail
T=/workspace/diagen/clawhauser-task
planner=$T/simpact/part-aware-sim-control
here=$T/genesis/examples/validation/clawhauser/simpact
export PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
cd $planner
exec .venv/bin/python $here/transfer_record.py --model "$1" --parameters $T/transfer/inputs/sel.json --video worker --index 0 --task-config $T/transfer/inputs/task.json --plan "$2" --out "$3"
