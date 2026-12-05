#!/usr/bin/env bash
# Progress of the two running fits: EMPM iterations (objective per clip) and hybrid candidates (errors, contact, time).
task=/workspace/diagen/clawhauser-task
L=$task/logs/calibration-s1
date -u +%FT%TZ
echo "== EMPM"
cat $L/empm-offline-status.txt
grep -E "iteration [0-9]+, calibration-.*: [0-9.e-]+$" $L/empm-offline-fit.log | awk '{it=$3; sub(",","",it); v[it]=v[it]" "$NF} END{for(i=0;i<200;i++) if(i in v) print i, v[i]}' | tail -n 40
grep -vE "starting rollout|iteration [0-9]+, calibration-.*: [0-9.e-]+$" $L/empm-offline-fit.log | tail -n 12 | cut -c1-300
ls -la $task/calibration/empm/offline-fit-20-frames/ 2>/dev/null
echo "== hybrid"
cat $L/newton-status.txt
grep -nE "^hybrid|^Traceback|Error" $L/newton-fit.log | cut -c1-200
ls -la --time-style=+%FT%TZ $task/calibration/newton/fit01/search/hybrid/ 2>/dev/null
for d in $task/calibration/newton/fit01/search/hybrid/*/; do
  echo "-- $d"; ls -la --time-style=+%T $d | cut -c1-160
done
tail -c 600 $L/newton-fit.log
