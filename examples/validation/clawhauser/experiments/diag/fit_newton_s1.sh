#!/usr/bin/env bash
# Hybrid Newton fit of the shared calibration workflow (fit_newton.py) on the final Clawhauser recordings.
# Use: [RESULTS=dir] [LOG=dir] [FIT=name] fit_newton_s1.sh
set -uo pipefail
task=/workspace/diagen/clawhauser-task
out=${RESULTS:-$task/calibration}
log=${LOG:-$task/logs/calibration-s1}
fit=${FIT:-fit01}
scripts=examples/validation/calibration
profile=examples/validation/clawhauser/calibration/profile.json
mkdir -p "$log"
cd "$task/hanson-genesis"
rm -f "$log/newton.done"
start=$(date +%s)
echo "start $(date -u +%FT%TZ) scripts $(git rev-parse --short=10 HEAD) profile $(sha256sum $profile | cut -c1-16) solver $(grep -n 'SOLVER_PRESETS =' "$task/clawhauser-handoff/code/calibration/replay_model.py" | cut -c1-140)" > "$log/newton-status.txt"
PYTHONDONTWRITEBYTECODE=1 "$task/venv-newton/bin/python" $scripts/fit_newton.py --profile $profile \
    --handoff "$task/clawhauser-handoff" --planner "$task/planner-e0b8091" --out "$out/newton/$fit" \
    >> "$log/newton-fit.log" 2>&1
echo "newton exit $? after $(( $(date +%s) - start )) s" >> "$log/newton-status.txt"
touch "$log/newton.done"
