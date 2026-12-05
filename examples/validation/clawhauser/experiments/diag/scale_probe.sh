#!/usr/bin/env bash
# Diagnostic only: the interim mass-spring snapshot with every spring scaled by K, through the rod task.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
R=$task/calibration-v2
K=$1
src=$R/phystwin/snap-e20
snap=$R/phystwin/diag-scale-$K
out=$R/hang/diag-scale-$K
rm -rf "$snap" "$out"; cp -a "$src" "$snap"
$task/venv-phystwin/bin/python - "$snap/best_model.npz" "$K" <<'PY'
import sys, numpy as np
path, k = sys.argv[1], float(sys.argv[2])
d = dict(np.load(path))
d["log_spring_y"] = d["log_spring_y"] + np.log(k)
np.savez_compressed(path, **d)
PY
planner=$task/simpact/part-aware-sim-control
cd $planner
PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 \
    .venv/bin/python $task/genesis/examples/validation/clawhauser/calibration/run_phystwin_hang.py --fit "$snap" --prepared $R/v2/contact-data \
    --observations $task/recordings-v2/calibration-2-tail-swing/observations --out "$out" > $task/logs/diag-scale-$K.log 2>&1
echo $? > $task/logs/diag-scale-$K.exit
