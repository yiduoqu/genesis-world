#!/usr/bin/env bash
set -eo pipefail
source /etc/profile
module load GPU/PyTorch/2.9.1-CUDA-12.9.1-eb
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
task=$(dirname "$repo")
base="$(dirname "$task")/usb-hub-full-fem"
if [[ "$1" == video ]]; then
    # The archived calibrated optical instrument is shared by every physics engine.
    export PYTHONPATH="$base/runtime:$base/genesis:$task/inputs/hag4r:$PYTHONPATH"
else
    export PYTHONPATH="$task/runtime:$base/runtime:$repo:$task/inputs/hag4r:$PYTHONPATH"
fi
# The cluster supplies versioned GL libraries. Resolve PyOpenGL's unversioned lookups
# to the same system GLVND implementation that owns the EGL context.
gl_links="$task/cache/$WORKER_INDEX/system-gl"
mkdir -p "$gl_links"
for lib in GLU.so.1 GL.so.1 OpenGL.so.0 EGL.so.1 GLX.so.0; do
    ln -sfn "/lib64/lib$lib" "$gl_links/lib${lib%.*}"
done
export LD_LIBRARY_PATH="$gl_links:$base/runtime/nvidia/cu12/lib:$LD_LIBRARY_PATH"
export GENESIS_FEM_SPARSE_DIRECT_BACKEND=cudss GENESIS_FEM_CUDSS_GPU_ASSEMBLY=1 GENESIS_CONTACT_FULL_H_CUDSS=1
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$task/cache/$WORKER_INDEX"
mkdir -p "$XDG_CACHE_HOME"
cd "$task"
entry="$1"
shift
case "$entry" in
    record|video|validate|package) exec python "$here/$entry.py" "$@" ;;
    *) echo "Use record, video, validate, or package" >&2; exit 2 ;;
esac
