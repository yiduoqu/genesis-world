#!/usr/bin/env bash
# chain.sh NAME PLAN TASK_JSON [genesis args]: Newton re-record of one hybrid SIMPACT plan, then the Genesis Panda replay.
X=/workspace/diagen/clawhauser-task/hybrid-v5/transfer
n=$1; rm -rf $X/newton/$n $X/replays/$n
$X/record_newton.sh "$2" "$3" $X/newton/$n > $X/newton/$n.log 2>&1; echo "newton rc=$?"
ls $X/newton/$n/transfer || exit 1
$X/replay_genesis.sh $X/newton/$n $X/replays/$n "${@:4}" > $X/replays/$n.log 2>&1; echo "genesis rc=$?"
