#!/usr/bin/env bash
# After the Newton re-record of v4b trial-2 attempt_002 finishes, replay it in Genesis and render it.
T=/workspace/diagen/clawhauser-task
N=$T/transfer/newton/mpm-t2a2
G=$T/transfer/genesis/mpm-t2a2
while pgrep -f "transfer_record.py --model mpm" >/dev/null; do sleep 30; done
echo "newton done $(date)"; ls $N $N/transfer
[ -f $N/transfer/commands.npz ] || { echo "NO COMMANDS"; exit 1; }
rm -rf $G
$T/transfer/replay_genesis.sh $N $G
cd $T/hanson-genesis/examples/validation/clawhauser/transfer
$T/venv-hanson/bin/python render_replay.py $G
echo CHAIN_DONE $(date)
