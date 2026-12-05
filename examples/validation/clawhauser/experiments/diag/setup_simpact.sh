#!/usr/bin/env bash
# The SIMPACT planner's environments on the pod, as part_aware_control/PLANNER_SETUP.md describes them:
#   simpact/part-aware-sim-control   planner branch hanson/model-representation-integration @ 29bc158 (uploaded archive)
#   simpact/newton                   its sibling Newton, yiduoqu/newton hanson/merge-upstream-newton @ f46f596
#   simpact/part-aware-sim-control/.venv   the simulator (worker) environment from that checkout's pyproject
#   simpact/venv-planner             the separate planner environment with SIMPACT pinned at 692aab2b
#   simpact/node                     Node.js LTS from nodejs.org and the Codex CLI the planner calls
set -uo pipefail
task=/workspace/diagen/clawhauser-task
root=$task/simpact
log=$task/logs/simpact-setup
newton_rev=f46f596d089da8e762b847e69d3ee2f05f1b1360
mkdir -p "$log"
rm -f "$log/done"
export UV_CACHE_DIR=$task/.uv-cache UV_LINK_MODE=hardlink
{
    echo "start $(date -u +%FT%TZ) free $(df -h / | tail -1 | awk '{print $4}')"
    [[ -d $root/newton ]] || git clone -q --filter=blob:none https://github.com/yiduoqu/newton.git "$root/newton"
    git -C "$root/newton" checkout -q --detach $newton_rev
    echo "newton $(git -C "$root/newton" rev-parse HEAD)"
    cd "$root/part-aware-sim-control"
    echo "planner checkout $(cat ARCHIVE_COMMIT)"
    uv sync -q --no-group rtx > "$log/uv-sync.log" 2>&1
    echo "simulator env exit $? lock $(sha256sum uv.lock | cut -c1-16)"
    .venv/bin/python - <<'PY'
import sys, numpy, warp, newton, mujoco, robosimstudio
print(sys.version.split()[0], "numpy", numpy.__version__, "warp", warp.__version__, "newton", newton.__version__,
      "mujoco", mujoco.__version__, "newton from", newton.__file__)
PY
    .venv/bin/python -m pip --version > /dev/null 2>&1 || true
    uv pip freeze --python .venv/bin/python > "$log/simulator-freeze.txt"
    uv venv -q --python 3.12 "$root/venv-planner"
    uv pip install -q --python "$root/venv-planner/bin/python" -r part_aware_control/planner-requirements.txt
    uv pip install -q --python "$root/venv-planner/bin/python" --no-deps -r part_aware_control/upstream-requirement.txt
    echo "planner env exit $?"
    PYTHONPATH="$root/part-aware-sim-control" "$root/venv-planner/bin/python" -c 'from part_aware_control.planner import _require_pinned_simpact; _require_pinned_simpact(); import simpact; print("simpact ok", simpact.__file__)'
    PYTHONPATH="$root/part-aware-sim-control" "$root/venv-planner/bin/python" -m unittest tests.test_simpact_planner tests.test_simpact_hanging > "$log/planner-tests.log" 2>&1
    echo "planner unit tests exit $? ($(tail -n 1 "$log/planner-tests.log"))"
    # Node.js 22 LTS from nodejs.org, checked against its published SHA-256, then the Codex CLI.
    base=https://nodejs.org/dist/latest-v22.x
    file=$(curl -fsSL $base/SHASUMS256.txt | awk '/linux-x64.tar.xz$/ {print $2}')
    sum=$(curl -fsSL $base/SHASUMS256.txt | awk '/linux-x64.tar.xz$/ {print $1}')
    curl -fsSL -o "/tmp/$file" "$base/$file"
    echo "$sum  /tmp/$file" | sha256sum -c - && rm -rf "$root/node" && mkdir -p "$root/node" &&
        tar -xJf "/tmp/$file" -C "$root/node" --strip-components 1 && rm -f "/tmp/$file"
    export PATH=$root/node/bin:$PATH
    echo "node $(node --version) npm $(npm --version)"
    npm install -g -s @openai/codex > "$log/codex-install.log" 2>&1
    echo "codex install exit $? version $(codex --version 2>&1 | tail -1)"
    codex exec --help 2>&1 | grep -oE -- "--(ephemeral|ignore-user-config|skip-git-repo-check|output-schema|output-last-message|image)" | sort -u | tr '\n' ' '; echo
    du -sh "$root/part-aware-sim-control/.venv" "$root/venv-planner" "$root/node" "$root/newton" | cat
    echo "end $(date -u +%FT%TZ) free $(df -h / | tail -1 | awk '{print $4}')"
} > "$log/status.txt" 2>&1
touch "$log/done"
