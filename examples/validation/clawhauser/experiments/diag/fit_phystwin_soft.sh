#!/usr/bin/env bash
# PhysTwin (mass-spring) fit of the shared calibration workflow on the Clawhauser clips.
# Use: [RESULTS=dir] [LOG=dir] fit_phystwin_soft.sh
set -uo pipefail
task=/workspace/diagen/clawhauser-task
out=${RESULTS:-$task/calibration}
log=${LOG:-$task/logs/calibration-soft}
scripts=examples/validation/calibration
profile=examples/validation/clawhauser/calibration/profile.json
mkdir -p "$log"
cd "$task/hanson-genesis"
rm -f "$log/phystwin.done"
start=$(date +%s)
echo "start $(date -u +%FT%TZ) scripts $(git rev-parse --short=10 HEAD) profile $(sha256sum $profile | cut -c1-16)" > "$log/phystwin-status.txt"
MPLBACKEND=Agg PYOPENGL_PLATFORM=egl PYGLET_SHADOW_WINDOW=0 PYGLET_HEADLESS=true \
    "$task/venv-phystwin/bin/python" $scripts/run_phystwin.py --profile $profile --phystwin third-party/phystwin \
    --data "$out/contact-data" --out "$out/phystwin/official-fit" > "$log/phystwin-fit.log" 2>&1
echo "phystwin exit $? after $(( $(date +%s) - start )) s" >> "$log/phystwin-status.txt"
touch "$log/phystwin.done"
