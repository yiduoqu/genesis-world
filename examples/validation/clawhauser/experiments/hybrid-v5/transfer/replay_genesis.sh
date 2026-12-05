#!/usr/bin/env bash
# replay_genesis.sh NEWTON_RUN OUT [extra genesis_replay_panda.py args]
set -eo pipefail
T=/workspace/diagen/clawhauser-task
export GENESIS_FEM_SPARSE_DIRECT_BACKEND=cudss GENESIS_FEM_CUDSS_GPU_ASSEMBLY=1 GENESIS_CONTACT_FULL_H_CUDSS=1
cd $T/hanson-genesis/examples/validation/clawhauser/transfer
exec $T/venv-hanson/bin/python $T/hybrid-v5/transfer/genesis_replay_panda.py --newton "$1" --out "$2" "${@:3}"
