#!/usr/bin/env bash
# The planner checkout's .venv for the simulator side (the hanging workers), built without the stale uv.lock.
# 29bc158 moved to the upstream-merged Newton 1.9 (6b94dae) but its uv.lock still records Newton 1.8, and a relock
# fails on coacd (the project pins 1.0.11, newton[importers] wants >=1.0.14). The calibration README runs the
# runners with `uv run --no-sync`, so the checkout only needs a .venv holding the project and the sibling Newton.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
root=$task/simpact
log=$task/logs/simpact-setup
mkdir -p "$log"
rm -f "$log/sim-env.done"
status=$log/sim-env-status.txt
cd "$root/part-aware-sim-control"
{
    echo "start $(date -u +%FT%TZ) newton $(git -C "$root/newton" rev-parse HEAD) planner $(cat ARCHIVE_COMMIT 2>/dev/null)"
    rm -rf .venv
    uv venv -q --python 3.12 .venv
    uv pip install --python .venv/bin/python -e "$root/newton[sim]" -e . imageio-ffmpeg > "$log/sim-pip.log" 2>&1
    echo "pip exit $?"
    uv pip freeze --python .venv/bin/python > "$log/simulator-freeze.txt" 2>&1
    export PYTHONPATH="$PWD:$PWD/examples/10_heterogeneous"
    .venv/bin/python - <<'EOF' 2>&1 | tail -15
import importlib, numpy, warp, newton, mujoco, mujoco_warp, scipy
print("python ok numpy", numpy.__version__, "warp", warp.__version__, "newton", newton.__version__,
      "mujoco", mujoco.__version__, "mujoco_warp", getattr(mujoco_warp, "__version__", "?"))
for name in ("part_aware_control.rollout", "part_aware_control.hanging", "clawhauser_on_rod", "clawhauser_scene",
             "representations.mass_spring.tasks.clawhauser_on_rod", "representations.mpm.tasks.clawhauser_on_rod",
             "representations.hybrid_hetero.mesh_quality"):
    try:
        importlib.import_module(name)
        print("import ok", name)
    except Exception as error:
        print("import FAIL", name, type(error).__name__, str(error)[:300])
EOF
    echo "end $(date -u +%FT%TZ)"
} > "$status" 2>&1
touch "$log/sim-env.done"
