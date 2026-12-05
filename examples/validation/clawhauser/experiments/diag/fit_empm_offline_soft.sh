#!/usr/bin/env bash
# Offline EMPM fit of the shared calibration workflow (fit_empm_offline.py) on the Clawhauser clips.
# Use: [RECORDINGS=dir] [RESULTS=dir] [LOG=dir] [NAME=dir] [FRAMES=n] [INITIAL_YOUNG_PA=value] [RESUME=1] fit_empm_offline_soft.sh
set -uo pipefail
task=/workspace/diagen/clawhauser-task
recordings=${RECORDINGS:-$task/recordings}
out=${RESULTS:-$task/calibration}
log=${LOG:-$task/logs/calibration-soft}
name=${NAME:-official-offline-fit}
scripts=examples/validation/calibration
profile=examples/validation/clawhauser/calibration/profile.json
mkdir -p "$log"
cd "$task/hanson-genesis"
rm -f "$log/empm-offline.done"
start=$(date +%s)
extra=()
[[ -n "${INITIAL_YOUNG_PA:-}" ]] && extra+=(--initial-young-pa "$INITIAL_YOUNG_PA")
[[ -n "${RESUME:-}" ]] && extra+=(--resume)
[[ -n "${FRAMES:-}" ]] && extra+=(--frames "$FRAMES")
echo "start $(date -u +%FT%TZ) scripts $(git rev-parse --short=10 HEAD) profile $(sha256sum $profile | cut -c1-16) recordings $recordings out $name options ${extra[*]:-none}" > "$log/empm-offline-status.txt"
MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true \
    "$task/venv-empm/bin/python" $scripts/fit_empm_offline.py --profile $profile --empm third-party/empm \
    --recordings "$recordings" --prepared "$out/contact-data" --out "$out/empm/$name" "${extra[@]}" \
    >> "$log/empm-offline-fit.log" 2>&1
echo "empm offline exit $? after $(( $(date +%s) - start )) s" >> "$log/empm-offline-status.txt"
touch "$log/empm-offline.done"
