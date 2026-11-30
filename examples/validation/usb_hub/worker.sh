#!/usr/bin/env bash
set -eo pipefail
source /etc/profile
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
task=$(dirname "$repo")
export PYTHONPATH="$task/runtime:$repo:$task/inputs/hag4r:$PYTHONPATH"
export LD_LIBRARY_PATH="$task/gl/lib:$task/runtime/nvidia/cu12/lib:$LD_LIBRARY_PATH"
export GENESIS_FEM_SPARSE_DIRECT_BACKEND=cudss GENESIS_FEM_CUDSS_GPU_ASSEMBLY=1 GENESIS_CONTACT_FULL_H_CUDSS=1
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$task/cache/$WORKER_INDEX"
mkdir -p "$XDG_CACHE_HOME"
cd "$task"
entry="$1"
shift
case "$entry" in
    record|video|validate) exec python "$here/$entry.py" "$@" ;;
    *) echo "Use record, video, or validate" >&2; exit 2 ;;
esac
