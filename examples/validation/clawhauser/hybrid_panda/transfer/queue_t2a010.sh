#!/bin/bash
X=/workspace/diagen/clawhauser-task/hybrid-v5/transfer
while pgrep -f '[c]hain.sh t1a011' >/dev/null; do sleep 60; done
$X/chain.sh t2a010 $X/inputs/t2a010/plan.json $X/inputs/t2a010/task.json > $X/t2a010.chain.out 2>&1
