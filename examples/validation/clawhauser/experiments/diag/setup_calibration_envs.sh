#!/usr/bin/env bash
# One Python 3.10 environment per baseline, following each project's own install files.
# Only the packages the headless fit drivers import are installed.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
log=$task/logs/calibration-envs
mkdir -p "$log"
export UV_CACHE_DIR=$task/.uv-cache UV_LINK_MODE=hardlink
cd "$task"
{
    echo "start $(date -u +%FT%TZ) free $(df -h / | tail -1 | awk '{print $4}')"
    # PhysTwin env_install.sh: numpy 1.26.4, PyTorch 2.4.0 for CUDA 12.1; warp-lang is unpinned there,
    # so it takes the version EMPM pins.
    uv venv -q --python 3.10 venv-phystwin
    uv pip install -q --python venv-phystwin/bin/python torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
    uv pip install -q --python venv-phystwin/bin/python numpy==1.26.4 warp-lang==1.8.1 cma open3d opencv-python-headless \
        pyrender trimesh rtree "pyglet<2" matplotlib termcolor pyyaml tqdm scipy
    echo "phystwin env exit $? free $(df -h / | tail -1 | awk '{print $4}')"
    uv cache clean -q
    # EMPM env_setup.sh and requirements.txt: PyTorch 2.8.0 for CUDA 12.8 and the pinned packages.
    uv venv -q --python 3.10 venv-empm
    uv pip install -q --python venv-empm/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
    uv pip install -q --python venv-empm/bin/python warp-lang==1.8.1 trimesh==4.7.4 pyvista==0.49.0 cma==4.3.0 \
        opencv-python-headless==4.10.0.84 jaxtyping matplotlib tqdm scipy numpy
    echo "empm env exit $? free $(df -h / | tail -1 | awk '{print $4}')"
    uv cache clean -q
    for env in phystwin empm; do
        venv-$env/bin/python - <<'PY'
import sys, numpy, scipy, torch, warp, cma, trimesh
print(sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "torch", torch.__version__,
      "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
      "warp", warp.__version__, "cma", cma.__version__, "trimesh", trimesh.__version__)
PY
    done
    du -sh venv-phystwin venv-empm
    echo "end $(date -u +%FT%TZ) free $(df -h / | tail -1 | awk '{print $4}')"
} > "$log/status.txt" 2>&1
touch "$log/done"
