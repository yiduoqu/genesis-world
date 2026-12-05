#!/usr/bin/env bash
# Mass-spring line on this pod with the official driver, unmodified: run_phystwin.py at PhysTwin's own
# counts (optimize_cma.py max_iter 20, real.yaml iterations 200) on profile-v2's three calibration clips.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
L=$task/logs/phystwin-chain-v4.log
R=$task/calibration-v4
say() { echo "$(date -u +%FT%TZ) $*" >> "$L"; }
say "chain start"
until [[ -e $R/v2/READY ]]; do sleep 20; done
cd "$task/hanson-genesis"
say "run_phystwin.py --cma-generations 20 --epochs 200"
MPLBACKEND=Agg PYOPENGL_PLATFORM=egl PYGLET_SHADOW_WINDOW=0 PYGLET_HEADLESS=true PYTHONDONTWRITEBYTECODE=1 \
    "$task/venv-phystwin/bin/python" examples/validation/calibration/run_phystwin.py \
    --profile examples/validation/clawhauser/calibration/profile-v4.json --phystwin third-party/phystwin \
    --data $R/v2/contact-data --out $R/phystwin/official --cma-generations 20 --epochs 200 >> $task/logs/phystwin-official-v4.log 2>&1
say "run_phystwin exit $?"
