#!/usr/bin/env bash
# Rebuild the Clawhauser calibration workspace on a fresh container: the two checkouts at their pinned commits,
# the system library PhysTwin's renderer import needs, and the Newton environment.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
log=$task/logs/rebuild
fork=https://github.com/yiduoqu/genesis-world.git
hanson=0204e5b37b4d07b1b2473ebb7b9a786b86dc9d8d
ours=5735028c35d25e93f58ffb9cb8a72d98335f73c6
mkdir -p "$log"
cd "$task"
rm -f "$log/done"
pin() {
    # pin DIR BRANCH COMMIT: shallow clone of the branch, moved to the commit if the branch has gone on.
    [[ -d $1 ]] || git clone -q --depth 1 --filter=blob:none --no-recurse-submodules --branch "$2" $fork "$1"
    if [[ $(git -C "$1" rev-parse HEAD) != "$3" ]]; then
        git -C "$1" fetch -q --depth 1 origin "$3" && git -C "$1" checkout -q --detach "$3"
    fi
    echo "$1 $(git -C "$1" rev-parse HEAD) status lines $(git -C "$1" status --porcelain | wc -l)"
}
{
    echo "start $(date -u +%FT%TZ) free $(df -h / | tail -1 | awk '{print $4}')"
    pin hanson-genesis hanson/usb-hub-guanxiong $hanson
    git -C hanson-genesis submodule update -q --init --depth 1 third-party/phystwin third-party/empm
    git -C hanson-genesis submodule status third-party/phystwin third-party/empm
    pin genesis yingxuan/clawhauser-full-fem $ours
    rm -rf hanson-genesis/examples/validation/clawhauser
    cp -r genesis/examples/validation/clawhauser hanson-genesis/examples/validation/clawhauser
    echo "clawhauser example copied into the calibration checkout"
    export DEBIAN_FRONTEND=noninteractive
    apt-get install -y --no-install-recommends libglu1-mesa > "$log/apt.log" 2>&1 ||
        { apt-get update -qq >> "$log/apt.log" 2>&1; apt-get install -y --no-install-recommends libglu1-mesa >> "$log/apt.log" 2>&1; }
    echo "apt exit $? libGLU entries $(ldconfig -p | grep -c libGLU)"
    export UV_CACHE_DIR=$task/.uv-cache UV_LINK_MODE=hardlink
    uv venv -q --python 3.12 venv-newton && uv pip install -q --python venv-newton/bin/python -r usb-hub-handoff/code/requirements.txt
    echo "newton env exit $?"
    venv-newton/bin/python -c 'import sys, numpy, scipy, warp, trimesh; print(sys.version.split()[0], numpy.__version__, scipy.__version__, warp.__version__, trimesh.__version__)'
    du -sh hanson-genesis genesis venv-newton recordings usb-hub-handoff planner-e0b8091
    echo "end $(date -u +%FT%TZ) free $(df -h / | tail -1 | awk '{print $4}')"
} > "$log/status.txt" 2>&1
touch "$log/done"
