#!/usr/bin/env bash
# replay_genesis.sh NEWTON_RUN OUT [extra genesis_replay_panda.py args, e.g. --diagnostic-continue]
# Genesis is hanson/usb-hub-guanxiong (0204e5b) in venv-hanson (../../transfer/setup_venv_hanson.sh).
set -eo pipefail
T=/workspace/diagen/clawhauser-task
here=$T/genesis/examples/validation/clawhauser/ms_panda/transfer
export GENESIS_FEM_SPARSE_DIRECT_BACKEND=cudss GENESIS_FEM_CUDSS_GPU_ASSEMBLY=1 GENESIS_CONTACT_FULL_H_CUDSS=1
cd $here
exec $T/venv-hanson/bin/python $here/genesis_replay_panda.py --newton "$1" --out "$2" "${@:3}"
