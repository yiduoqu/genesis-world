#!/usr/bin/env bash
# Wide PhysTwin fit on prepared contact data. Use: fit_phystwin_v2.sh RUN_NAME CONTACT_DATA PROFILE_NAME [driver args...]
set -uo pipefail
task=/workspace/diagen/clawhauser-task
name=$1; data=$2; profile=examples/validation/clawhauser/calibration/$3; shift 3
out=$task/calibration-v2/phystwin/$name
log=$task/logs/phystwin-$name.log
mkdir -p "$task/calibration-v2/phystwin"
cd "$task/hanson-genesis"
start=$(date +%s)
echo "$(date -u +%FT%TZ) start $name data $data args $*" > "$log"
MPLBACKEND=Agg PYOPENGL_PLATFORM=egl PYGLET_SHADOW_WINDOW=0 PYGLET_HEADLESS=true PYTHONDONTWRITEBYTECODE=1 \
    "$task/venv-phystwin/bin/python" examples/validation/calibration/run_phystwin_wide.py --profile $profile \
    --phystwin third-party/phystwin --data "$data" --out "$out" "$@" >> "$log" 2>&1
code=$?
echo "$(date -u +%FT%TZ) exit $code after $(( $(date +%s) - start )) s" >> "$log"
echo $code > "$task/logs/phystwin-$name.exit"
