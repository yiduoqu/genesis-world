#!/usr/bin/env bash
# Short settle replays (no change to replay code): does the rigid loop stay up?
# Use: loop_diag.sh NAME TICKS [export_variant args...]
set -uo pipefail
V5=/workspace/diagen/clawhauser-task/hybrid-v5
T=/workspace/diagen/clawhauser-task
name=$1; ticks=$2; shift 2
clip=$T/recordings-v4/calibration-4-tail-lift
out=$V5/diag/$name; mkdir -p $out
PY=$T/venv-newton/bin/python
export PYTHONDONTWRITEBYTECODE=1
code=$V5/handoff/code
export PYTHONPATH=$code/newton:$code/planner:$code/calibration:$T/planner-e0b8091:$T/planner-e0b8091/examples/10_heterogeneous
$PY $V5/export_variant.py --handoff $V5/handoff --planner $T/planner-e0b8091 --clip-dir $clip --out $out/asset "$@" > $out/export.json 2> $out/export.err || { echo "$name export failed"; tail -5 $out/export.err; exit 1; }
start=$(date +%s)
$PY $code/calibration/backend.py replay --asset-root $T/planner-e0b8091 --clip-dir $clip --model-dir $out/asset --out $out/predictions.npz --device cuda:0 --limit-ticks $ticks > $out/replay.log 2>&1 || { echo "$name replay failed"; tail -5 $out/replay.log; exit 1; }
echo "$name ($(( $(date +%s)-start ))s): $($PY $V5/loop_drop.py $out/predictions.npz $clip/observations/sensors.npz)"
