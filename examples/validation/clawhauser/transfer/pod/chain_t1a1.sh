#!/usr/bin/env bash
# After the Newton re-record of v4b trial-2 attempt_002 finishes, replay it in Genesis and render it.
T=/workspace/diagen/clawhauser-task
N=$T/transfer/newton/mpm-t1a1
G=$T/transfer/genesis/mpm-t1a1
/workspace/diagen/clawhauser-task/transfer/record_newton.sh mpm /workspace/diagen/clawhauser-task/transfer/inputs/t1a1-plan.json $N > /workspace/diagen/clawhauser-task/transfer/newton/mpm-t1a1.log 2>&1
echo "newton done $(date)"; ls $N $N/transfer
[ -f $N/transfer/commands.npz ] || { echo "NO COMMANDS"; exit 1; }
rm -rf $G
$T/transfer/replay_genesis.sh $N $G
cd $T/hanson-genesis/examples/validation/clawhauser/transfer
$T/venv-hanson/bin/python render_replay.py $G
echo CHAIN_DONE $(date)
