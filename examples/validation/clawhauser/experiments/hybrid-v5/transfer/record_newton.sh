#!/usr/bin/env bash
# record_newton.sh PLAN TASK_JSON OUT: re-execute one SIMPACT plan on the repaired hybrid model with the Panda, recording for Genesis.
set -eo pipefail
T=/workspace/diagen/clawhauser-task
planner=$T/simpact/part-aware-sim-control
export PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
cd $T/hybrid-v5
exec $planner/.venv/bin/python $T/hybrid-v5/simpact-panda/transfer_record_panda.py --model hybrid --parameters $T/simpact-campaign-v5-hybrid-panda/selected_parameters.json worker --task clawhauser_hang --video --index 0 --task-config "$2" --plan "$1" --out "$3"
