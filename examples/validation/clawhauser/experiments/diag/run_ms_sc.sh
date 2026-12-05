#!/usr/bin/env bash
# run_ms.sh ROUTE RADIUS TAG [extra args]  -> calibration-v4/hang/ms-TAG
set -uo pipefail
T=/workspace/diagen/clawhauser-task
P=$T/simpact/part-aware-sim-control
route=$1; radius=$2; tag=$3; shift 3
out=$T/calibration-v4/hang/ms-$tag
[[ -e $out ]] && { echo "exists $out"; exit 1; }
cd $P
PYTHONPATH="$P:$P/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python $T/diag/hang_ms_sc.py --route $route --radius $radius "$@" --fit $T/calibration-v4/phystwin/official \
  --prepared $T/calibration-v4/v2/contact-data \
  --observations $T/recordings-v4/calibration-2-tail-swing/observations --out $out > $T/logs/ms-$tag.log 2>&1
echo $? > $T/logs/ms-$tag.exit
