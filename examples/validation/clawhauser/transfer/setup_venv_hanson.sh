#!/usr/bin/env bash
# The merged Genesis of hanson/usb-hub-guanxiong (quadrants 1.4.0) in an environment of its own,
# built the way venv-worker.sh builds the recorder environment.
set -eo pipefail
T=/workspace/diagen/clawhauser-task
uv venv --python 3.13 $T/venv-hanson
source $T/venv-hanson/bin/activate
uv pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e $T/hanson-genesis
uv pip install numpy==2.3.5 scipy==1.18.1 cupy-cuda12x==13.6.0 nvidia-cudss-cu12==0.8.0.10 nvmath-python==1.0.0 imageio-ffmpeg trimesh
python -c "import genesis, quadrants; print(genesis.__file__)"
echo SETUP_DONE
