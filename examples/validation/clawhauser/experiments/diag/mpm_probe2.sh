#!/usr/bin/env bash
# Diagnostic only: the MPM rod task with the plush at YOUNG Pa and POISSON, through a stand-in receipt.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
young=$1; poisson=$2
d=$task/calibration-v2/diag-mpm-$young${TAG:-}
mkdir -p $d
cat > $d/receipt.json <<J
{"status": "complete", "method": "offline_adamw", "empm_revision": "diagnostic", "selected_iteration": null,
 "winner": {"young_pa": $young, "poisson_ratio": $poisson}, "diagnostic_only": true}
J
planner=$task/simpact/part-aware-sim-control
cd $planner
rm -rf $d/hang
PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
    .venv/bin/python ${RUNNER:-$task/genesis/examples/validation/clawhauser/calibration/run_empm_hang.py} --fit $d/receipt.json --out $d/hang > $task/logs/diag-mpm-$young${TAG:-}.log 2>&1
echo $? > $task/logs/diag-mpm-$young${TAG:-}.exit
