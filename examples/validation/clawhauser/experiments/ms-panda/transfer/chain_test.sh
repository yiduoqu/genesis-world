#!/usr/bin/env bash
# Pipeline test: trial-2 attempt_000 -> Newton re-record -> Genesis Panda replay (first 600 ticks).
T=/workspace/diagen/clawhauser-task; X=$T/ms-panda/transfer
rm -rf $X/newton/t2a0 $X/genesis/t2a0-smoke
$X/record_newton.sh /workspace/diagen/clawhauser-task/simpact-campaign-v5-ms-panda/trials/mass_spring/trial-2/rollouts/attempt_000/plan.json $X/newton/t2a0 /workspace/diagen/clawhauser-task/simpact-campaign-v5-ms-panda/trials/mass_spring/trial-2/task.json > $X/newton/t2a0.log 2>&1; echo "newton rc=$?"
ls $X/newton/t2a0/transfer || exit 1
$X/replay_genesis.sh $X/newton/t2a0 $X/genesis/t2a0-smoke --steps 240 > $X/genesis/t2a0-smoke.log 2>&1; echo "genesis rc=$?"
