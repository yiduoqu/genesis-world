#!/usr/bin/env bash
# PhysTwin fit environment on this pod, as setup_calibration_envs.sh made it on the first pod.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
log=$task/logs/phystwin-env.log
export UV_CACHE_DIR=$task/.uv-cache UV_LINK_MODE=hardlink
cd "$task"
{
  echo "start $(date -u +%FT%TZ)"
  DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libgl1-mesa-dri libgbm1 libglib2.0-0 > /dev/null
  echo "apt exit $?"
  uv venv -q --python 3.10 venv-phystwin
  uv pip install -q --python venv-phystwin/bin/python torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
  uv pip install -q --python venv-phystwin/bin/python numpy==1.26.4 warp-lang==1.8.1 cma open3d opencv-python-headless \
      pyrender trimesh rtree "pyglet<2" matplotlib termcolor pyyaml tqdm scipy
  echo "pip exit $?"
  venv-phystwin/bin/python -c 'import torch, warp, cma, open3d; print("torch", torch.__version__, torch.cuda.is_available(), "warp", warp.__version__)'
  echo "end $(date -u +%FT%TZ)"
} > "$log" 2>&1
echo done >> "$log"
