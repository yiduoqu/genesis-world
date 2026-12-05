#!/bin/bash
# Exit when either calibration finishes or fails, printing the state of both.
S=$(dirname "$0")/pa.sh
while true; do
  a=$($S A 'cat /workspace/diagen/clawhauser-task/hybrid-v5/logs/fit01.status 2>/dev/null; pgrep -fc "fit_newton.py --profile examples/validation/clawhauser/calibration/profile-v4" ' 2>/dev/null)
  b=$($S B 'grep -c "\"status\"" /workspace/diagen/clawhauser-task/hybrid-v5/logs/fit2d.log 2>/dev/null; pgrep -fc "[f]it2d.py --out"' 2>/dev/null)
  ts=$(date -u +%H:%MZ)
  if echo "$a" | grep -q '^exit'; then echo "$ts pod A fit01 finished"; echo "$a"; echo "pod B: $b"; exit 0; fi
  nb=$(echo "$b" | tail -n 1)
  if [ "$nb" = "0" ]; then echo "$ts pod B fit2d process gone"; echo "pod A: $a"; echo "pod B results: $b"; exit 0; fi
  sleep 600
done
