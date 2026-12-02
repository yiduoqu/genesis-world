#!/usr/bin/env bash
# worker.sh for a Linux GPU machine without the Arrhenius modules. The runtime lives in a
# uv virtual environment beside the checkout, built once with `venv-worker.sh setup`.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
task=$(dirname "$repo")
if [[ "$1" == "setup" ]]; then
    # Versions follow ../usb_hub/runtime-arrhenius.txt: CPython 3.13 and PyTorch 2.9.1.
    uv venv --python 3.13 "$task/venv"
    source "$task/venv/bin/activate"
    uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
    uv pip install -e "$repo"
    uv pip install numpy==2.3.5 scipy==1.18.1 cupy-cuda12x==13.6.0 nvidia-cudss-cu12==0.8.0.10 nvmath-python==1.0.0
    exit
fi
source "$task/venv/bin/activate"
site=$(python -c "import site; print(site.getsitepackages()[0])")
export PYTHONPATH="$repo:$PYTHONPATH"
export LD_LIBRARY_PATH="$site/nvidia/cu12/lib:$LD_LIBRARY_PATH"
export GENESIS_FEM_SPARSE_DIRECT_BACKEND=cudss GENESIS_FEM_CUDSS_GPU_ASSEMBLY=1 GENESIS_CONTACT_FULL_H_CUDSS=1
export PYOPENGL_PLATFORM=egl MUJOCO_GL=egl OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="$task/cache/${WORKER_INDEX:-0}"
mkdir -p "$XDG_CACHE_HOME"
cd "$task"
entry="$1"
shift
case "$entry" in
    record|video|observations) exec python "$here/$entry.py" "$@" ;;
    *) echo "Use setup, record, observations or video" >&2; exit 2 ;;
esac
