#!/bin/bash
# Wait for hybrid-v5/transfer chain NAME on pod A to finish (or die), max MAX_H hours.
P=$(dirname "$0")/pa.sh; n=$1; MAX_H=${MAX_H:-5}
end=$(( $(date +%s) + MAX_H*3600 ))
while [ $(date +%s) -lt $end ]; do
  s=$($P A "X=/workspace/diagen/clawhauser-task/hybrid-v5/transfer; cat \$X/$n.chain.out; pgrep -f '[c]hain.sh $n' >/dev/null && echo RUNNING || echo DONE")
  echo "$s" | grep -q DONE && { date -u; echo "$s"; exit 0; }
  sleep 600
done
date -u; echo timeout; echo "$s"
