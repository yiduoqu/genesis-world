#!/usr/bin/env bash
# Rod task for a snapshot of the mass-spring fit. Use: phystwin_hang.sh NAME  (snapshot of calibration-v2/phystwin/official)
set -uo pipefail
task=/workspace/diagen/clawhauser-task
R=$task/${RV:-calibration-v2}
name=$1
snap=$R/phystwin/snap-$name
out=$R/hang/phystwin-$name
log=$task/logs/hang-phystwin-${RV:-v2}-$name.log
mkdir -p $R/hang
rm -rf "$snap"; cp -a $R/phystwin/official "$snap"
python3 - "$snap/result.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
if r.get("status") != "complete":
    r["status"], r["interim_snapshot"] = "complete", True
json.dump(r, open(sys.argv[1], "w"))
PY
planner=$task/simpact/part-aware-sim-control
hang=$task/genesis/examples/validation/clawhauser/calibration
cd $planner
echo "$(date -u +%FT%TZ) start $name winner $(python3 -c 'import json,sys; w=json.load(open(sys.argv[1]))["winner"]; print(w["epoch"], round(w["mean_mm"],3))' $snap/result.json)" > "$log"
PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
    .venv/bin/python $hang/run_phystwin_hang.py --fit "$snap" --prepared $R/v2/contact-data \
    --observations $task/${REC:-recordings-v2}/calibration-2-tail-swing/observations --out "$out" >> "$log" 2>&1
code=$?
echo "$(date -u +%FT%TZ) exit $code" >> "$log"; echo $code > $task/logs/hang-phystwin-${RV:-v2}-$name.exit
