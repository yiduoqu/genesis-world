#!/usr/bin/env bash
# The fixed-motion Clawhauser rod runs (as Hanson's run_*_drape.py) for the mass-spring and MPM fits
# that the SIMPACT campaign selected. Usage: run_hang_fixed.sh phystwin|empm
set -uo pipefail
T=/workspace/diagen/clawhauser-task
hang=$T/genesis/examples/validation/clawhauser/calibration
planner=$T/simpact/part-aware-sim-control
results=$T/calibration
model=$1
out=$results/hang/$model
log=$T/logs/hang-$model.log
mkdir -p "$results/hang" "$T/logs"
[[ -e $out ]] && { echo "refused: $out exists" >> "$log"; exit 1; }
cd "$planner"
export PYTHONPATH="$PWD:$PWD/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
echo "$(date -u +%FT%TZ) start $model" >> "$log"
case $model in
    phystwin)
        .venv/bin/python "$hang/run_phystwin_hang.py" --fit "$results/phystwin/official-fit" \
            --prepared "$results/contact-data" \
            --observations "$T/recordings/calibration-1-tail-bend/observations" --out "$out" >> "$log" 2>&1 ;;
    empm)
        .venv/bin/python "$hang/run_empm_hang.py" --fit "$results/empm/offline-fit-20-frames/result.json" \
            --out "$out" >> "$log" 2>&1 ;;
    *) echo "unknown model $model" >> "$log"; exit 2 ;;
esac
code=$?
echo "$(date -u +%FT%TZ) exit $code" >> "$log"
echo "$code" > "$T/logs/hang-$model.exit"
