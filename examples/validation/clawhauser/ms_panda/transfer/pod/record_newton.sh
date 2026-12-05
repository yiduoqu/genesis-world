#!/usr/bin/env bash
# record_newton.sh PLAN OUT [TASK_JSON]: re-execute one SIMPACT plan on the fixed mass-spring model with the Panda, recording for Genesis.
set -eo pipefail
T=/workspace/diagen/clawhauser-task
planner=$T/simpact/part-aware-sim-control
here=$T/genesis/examples/validation/clawhauser/ms_panda/simpact
task=${3:-$T/simpact-campaign-v5-ms-panda/trials/mass_spring/trial-1/task.json}
export PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
cd $planner
exec .venv/bin/python $here/transfer_record.py --model mass_spring --parameters $T/simpact-campaign-v5-ms-panda/selected_parameters.json --video worker --index 0 --task-config $task --plan "$1" --out "$2"
