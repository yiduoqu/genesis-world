#!/usr/bin/env bash
# Successful SIMPACT rollout trial-4 attempt_010 -> Newton re-record -> full Genesis Panda replay.
# chain_t4a10.sh [extra genesis args]; the diagnostic run of results/ used --diagnostic-continue (out t4a10-diag).
T=/workspace/diagen/clawhauser-task
pod=$T/genesis/examples/validation/clawhauser/ms_panda/transfer/pod
X=$T/ms-panda/transfer
C=$T/simpact-campaign-v5-ms-panda/trials/mass_spring/trial-4
mkdir -p $X/newton $X/replays
[ -d $X/newton/t4a10/transfer ] || { $pod/record_newton.sh $C/rollouts/attempt_010/plan.json $X/newton/t4a10 $C/task.json > $X/newton/t4a10.log 2>&1; echo "newton rc=$?"; }
ls $X/newton/t4a10/transfer || exit 1
r=${GENESIS_RUN:-t4a10}
$pod/replay_genesis.sh $X/newton/t4a10 $X/replays/$r "$@" > $X/replays/$r.log 2>&1; echo "genesis rc=$?"
