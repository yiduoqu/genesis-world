#!/usr/bin/env bash
# On a fresh container: rebuild the checkouts and environments, prepare the fit data, then start the three fits
# as in the earlier run (the hybrid fit, and next to it PhysTwin followed by the 20-frame offline EMPM fit).
set -uo pipefail
task=/workspace/diagen/clawhauser-task
L=$task/logs/calibration-s1
mkdir -p "$L"
log=$task/logs/rebuild-and-fit.txt
echo "start $(date -u +%FT%TZ)" > "$log"
bash "$task/diag/rebuild_pod.sh"; echo "rebuild done $(date -u +%T)" >> "$log"
bash "$task/diag/setup_calibration_envs.sh"; echo "envs done $(date -u +%T)" >> "$log"
bash "$task/diag/fits_s1_prepare.sh" >> "$log" 2>&1; echo "prepare done $(date -u +%T)" >> "$log"
for f in venv-newton/bin/python venv-phystwin/bin/python venv-empm/bin/python calibration/contact-data/manifest.json \
         clawhauser-handoff/code/calibration/replay_model.py; do
    [[ -e $task/$f ]] || { echo "refused: $f is missing" >> "$log"; exit 1; }
done
RESULTS=$task/calibration LOG=$L setsid "$task/diag/fit_newton_s1.sh" < /dev/null > /dev/null 2>&1 &
setsid bash -c "RESULTS=$task/calibration LOG=$L $task/diag/fit_phystwin_soft.sh; \
    NAME=offline-fit-20-frames FRAMES=20 RESULTS=$task/calibration LOG=$L $task/diag/fit_empm_offline_soft.sh" \
    < /dev/null > /dev/null 2>&1 &
echo "fits started $(date -u +%T)" >> "$log"
