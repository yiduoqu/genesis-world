#!/usr/bin/env bash
# Successful SIMPACT rollout trial-4 attempt_010 -> Newton re-record -> full Genesis Panda replay.
X=/workspace/diagen/clawhauser-task/ms-panda/transfer
rm -rf $X/newton/t4a10 $X/replays/t4a10
$X/record_newton.sh /workspace/diagen/clawhauser-task/simpact-campaign-v5-ms-panda/trials/mass_spring/trial-4/rollouts/attempt_010/plan.json $X/newton/t4a10 /workspace/diagen/clawhauser-task/simpact-campaign-v5-ms-panda/trials/mass_spring/trial-4/task.json > $X/newton/t4a10.log 2>&1; echo "newton rc=$?"
ls $X/newton/t4a10/transfer || exit 1
$X/replay_genesis.sh $X/newton/t4a10 $X/replays/t4a10 > $X/replays/t4a10.log 2>&1; echo "genesis rc=$?"
