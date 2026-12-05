#!/usr/bin/env bash
set -uo pipefail
T=/workspace/diagen/clawhauser-task
P=$T/simpact/part-aware-sim-control
out=$T/calibration-v4/hang/phystwin-final-podA
mkdir -p $T/calibration-v4/hang $T/logs
[[ -e $out ]] && { echo "exists $out"; exit 1; }
cd $P
PYTHONPATH="$P:$P/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python $T/genesis/examples/validation/clawhauser/calibration/run_phystwin_hang.py --fit $T/calibration-v4/phystwin/official \
  --prepared $T/calibration-v4/v2/contact-data \
  --observations $T/recordings-v4/calibration-2-tail-swing/observations --out $out > $T/logs/hang-finalA.log 2>&1
echo $? > $T/logs/hang-finalA.exit
