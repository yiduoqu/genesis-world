#!/usr/bin/env bash
# Official hybrid fit (fit_newton.py, unchanged) on the v4 GT recordings. Only the handoff's clip names differ.
set -uo pipefail
T=/workspace/diagen/clawhauser-task; V5=$T/hybrid-v5
mkdir -p $V5/logs
cd $T/hanson-genesis
echo "start $(date -u +%FT%TZ)" > $V5/logs/fit01.status
PYTHONDONTWRITEBYTECODE=1 $T/venv-newton/bin/python examples/validation/calibration/fit_newton.py \
  --profile examples/validation/clawhauser/calibration/profile-v4.json \
  --handoff $V5/handoff --planner $T/planner-e0b8091 --out $V5/calibration/newton/fit01 >> $V5/logs/fit01.log 2>&1
echo "exit $? $(date -u +%FT%TZ)" >> $V5/logs/fit01.status
