#!/usr/bin/env bash
# Build the hybrid line's workspace under T from a bundle made by make_hybrid_bundle.sh, then check it:
#   recordings, usb-hub-handoff, planner-e0b8091   the hybrid calibration's inputs, from the bundle
#   hanson-genesis      genesis-world hanson/usb-hub-guanxiong @ 0204e5b3 (the calibration scripts), with this
#                       Clawhauser example directory copied in
#   venv-newton         the hybrid fit's environment, from the USB hub handoff's requirements.txt
#   simpact/part-aware-sim-control   the planner at 29bc158 (from the bundle, made a one-commit git repository
#                       because the rollouts record its revision), with .venv: the simulator environment, Newton
#                       f46f596 installed editable, versions pinned by simulator-constraints.txt
#   simpact/newton      yiduoqu/newton @ f46f596
#   simpact/venv-planner  the planner environment with SIMPACT 692aab2b
#   simpact/node        Node.js and the Codex CLI the planner calls
# The checks at the end run a two-tick hybrid fit smoke and one SIMPACT observation of the smoke asset, so
# an environment problem shows now rather than after the five-hour fit.
#
# Needs Linux x86_64, an NVIDIA GPU with a CUDA 12 driver, git, curl, xz and uv (https://docs.astral.sh/uv/).
# Use: [T=/path/to/workspace] setup_hybrid_line.sh [BUNDLE]   (BUNDLE defaults to the directory holding this
# Clawhauser example, which is where the bundle's own copy lives). Rerunning skips what is already in place.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
example=$(dirname "$here")
bundle=$(cd "${1:-$(dirname "$example")}" && pwd)
T=${T:-/workspace/diagen/clawhauser-task}
fork=https://github.com/yiduoqu/genesis-world.git
hanson_branch=hanson/usb-hub-guanxiong
hanson_rev=0204e5b37b4d07b1b2473ebb7b9a786b86dc9d8d
newton_repo=https://github.com/yiduoqu/newton.git
newton_rev=f46f596d089da8e762b847e69d3ee2f05f1b1360
planner_rev=29bc158433bce12f864e9eecdcf5661ab4712cf2
node_version=v22.23.5
codex_version=0.173.0
root=$T/simpact
planner=$root/part-aware-sim-control
genesis=$T/hanson-genesis
mkdir -p "$T/logs" "$root"
T=$(cd "$T" && pwd)
log=$T/logs/setup-hybrid-line.log
exec > >(tee -a "$log") 2>&1
step() { echo; echo "== $(date -u +%FT%TZ) $*"; }
export UV_CACHE_DIR=${UV_CACHE_DIR:-$T/.uv-cache} UV_LINK_MODE=${UV_LINK_MODE:-hardlink}
export PYTHONDONTWRITEBYTECODE=1

step "machine and bundle (T=$T, bundle=$bundle)"
for tool in git uv curl tar xz sha256sum nvidia-smi; do
    command -v $tool > /dev/null || { echo "missing: $tool"; exit 1; }
done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
uv --version
# The bundle's copy of this example may have been edited; its data files may not.
(cd "$bundle" && grep -v ' \./clawhauser/' SHA256SUMS | sha256sum --quiet -c -)
echo "bundle data files match SHA256SUMS"

step "inputs"
[[ -d $T/recordings ]] || cp -a "$bundle/recordings" "$T/recordings"
[[ -d $T/usb-hub-handoff ]] || cp -a "$bundle/usb-hub-handoff" "$T/usb-hub-handoff"
if [[ ! -d $T/planner-e0b8091 ]]; then
    rm -rf "$T/planner-e0b8091.partial"
    mkdir "$T/planner-e0b8091.partial"
    tar -xf "$bundle/planner-e0b8091.tar" -C "$T/planner-e0b8091.partial"
    mv "$T/planner-e0b8091.partial" "$T/planner-e0b8091"
fi
if [[ ! -f $planner/ARCHIVE_COMMIT ]]; then
    rm -rf "$planner"
    mkdir -p "$planner"
    tar -xzf "$bundle/part-aware-sim-control-29bc158.tar.gz" -C "$planner"
    echo $planner_rev > "$planner/ARCHIVE_COMMIT"
    git -C "$planner" init -q
    git -C "$planner" add -A
    git -C "$planner" -c user.name="hybrid line" -c user.email=hybrid-line@localhost commit -q \
        -m "archive of yiduoqu/part-aware-sim-control $planner_rev"
fi
ls "$T/recordings"
echo "planner $(cat "$planner/ARCHIVE_COMMIT")"

step "calibration scripts: genesis-world $hanson_branch @ ${hanson_rev:0:10} with this Clawhauser example"
if [[ ! -d $genesis/.git ]]; then
    git clone -q --depth 1 --filter=blob:none --no-recurse-submodules --branch $hanson_branch $fork "$genesis"
fi
if [[ $(git -C "$genesis" rev-parse HEAD) != "$hanson_rev" ]]; then
    git -C "$genesis" fetch -q --depth 1 origin $hanson_rev
    git -C "$genesis" checkout -q --detach $hanson_rev
fi
if [[ $example != "$genesis/examples/validation/clawhauser" ]]; then
    rm -rf "$genesis/examples/validation/clawhauser"
    cp -a "$example" "$genesis/examples/validation/clawhauser"
    find "$genesis/examples/validation/clawhauser" -name __pycache__ -prune -exec rm -rf {} +
fi
# An archive tool may drop the execute bits; run_hybrid_line.sh runs run_campaign.sh directly.
chmod +x "$genesis/examples/validation/clawhauser/simpact/"*.sh
echo "hanson-genesis $(git -C "$genesis" rev-parse HEAD)"

step "hybrid fit environment"
[[ -x $T/venv-newton/bin/python ]] || uv venv -q --python 3.12 "$T/venv-newton"
uv pip install -q --python "$T/venv-newton/bin/python" -r "$T/usb-hub-handoff/code/requirements.txt"
"$T/venv-newton/bin/python" -c 'import sys, numpy, scipy, warp, trimesh; print("python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__, "warp", warp.__version__, "trimesh", trimesh.__version__)'

step "simulator environment: Newton ${newton_rev:0:10} and the planner checkout"
[[ -d $root/newton/.git ]] || git clone -q --filter=blob:none $newton_repo "$root/newton"
if [[ $(git -C "$root/newton" rev-parse HEAD) != "$newton_rev" ]]; then
    git -C "$root/newton" fetch -q origin $newton_rev 2> /dev/null || true
    git -C "$root/newton" checkout -q --detach $newton_rev
fi
[[ -x $planner/.venv/bin/python ]] || uv venv -q --python 3.12 "$planner/.venv"
# 29bc158's uv.lock still records Newton 1.8 and cannot be relocked (coacd), so the checkout is installed into
# its .venv directly, with the versions of the pod's environment.
(cd "$planner" && uv pip install -q --python .venv/bin/python -c "$here/simulator-constraints.txt" \
    -e "$root/newton[sim]" -e . imageio-ffmpeg)
PYTHONPATH="$planner:$planner/examples/10_heterogeneous" "$planner/.venv/bin/python" - <<'EOF'
import importlib, numpy, warp, newton, mujoco
print("numpy", numpy.__version__, "warp", warp.__version__, "newton", newton.__version__, "mujoco", mujoco.__version__)
for name in ("part_aware_control.rollout", "part_aware_control.hanging", "clawhauser_on_rod", "clawhauser_scene",
             "representations.hybrid_hetero.mesh_quality"):
    importlib.import_module(name)
print("simulator imports ok")
EOF

step "planner environment: SIMPACT"
[[ -x $root/venv-planner/bin/python ]] || uv venv -q --python 3.12 "$root/venv-planner"
uv pip install -q --python "$root/venv-planner/bin/python" -c "$here/planner-constraints.txt" \
    -r "$planner/part_aware_control/planner-requirements.txt"
uv pip install -q --python "$root/venv-planner/bin/python" --no-deps -r "$planner/part_aware_control/upstream-requirement.txt"
(cd "$planner" && PYTHONPATH="$planner" "$root/venv-planner/bin/python" -c \
    'from part_aware_control.planner import _require_pinned_simpact; _require_pinned_simpact(); print("SIMPACT pinned ok")')
(cd "$planner" && PYTHONPATH="$planner" "$root/venv-planner/bin/python" -m unittest -q \
    tests.test_simpact_planner tests.test_simpact_hanging 2>&1 | tail -n 3)

step "Node.js $node_version and Codex CLI $codex_version"
if [[ ! -x $root/node/bin/node ]]; then
    base=https://nodejs.org/dist/$node_version
    file=node-$node_version-linux-x64.tar.xz
    tmp=$(mktemp -d)
    curl -fsSL -o "$tmp/$file" "$base/$file"
    curl -fsSL "$base/SHASUMS256.txt" | grep " $file\$" | (cd "$tmp" && sha256sum --quiet -c -)
    mkdir -p "$root/node"
    tar -xJf "$tmp/$file" -C "$root/node" --strip-components 1
    rm -rf "$tmp"
fi
export PATH=$root/node/bin:$PATH
[[ $(codex --version 2> /dev/null) == *"$codex_version"* ]] || npm install -g -s "@openai/codex@$codex_version"
echo "node $(node --version) $(codex --version)"

step "hybrid fit smoke: export the asset at the prior and replay two control ticks"
smoke=$T/smoke
rm -rf "$smoke"
mkdir -p "$smoke"
[[ -d $T/clawhauser-handoff/code/calibration ]] ||
    bash "$genesis/examples/validation/clawhauser/calibration/handoff/assemble.sh" "$T/usb-hub-handoff" "$T/recordings" "$T/clawhauser-handoff"
(cd "$genesis" && "$T/venv-newton/bin/python" examples/validation/calibration/fit_newton.py --smoke \
    --profile examples/validation/clawhauser/calibration/profile.json --handoff "$T/clawhauser-handoff" \
    --planner "$T/planner-e0b8091" --out "$smoke/newton") 2>&1 | tail -n 2

step "SIMPACT smoke: one observation of the hybrid rod scene with the smoke asset"
# A receipt shaped like fit_newton.py's, naming the smoke asset as the only, winning attempt.
"$T/venv-newton/bin/python" - "$smoke" <<'EOF'
import json, shutil, sys
from pathlib import Path

smoke = Path(sys.argv[1])
fitted = json.loads((smoke / "newton/asset/model.json").read_text())
case = smoke / "fit/search/hybrid" / format(fitted["value"], ".9g")
case.mkdir(parents=True)
shutil.copytree(smoke / "newton/asset", case / "asset")
winner = {"model": "hybrid", "value": fitted["value"], "status": "ok", "mean_mm": None, "smoke_only": True}
(smoke / "fit/result.json").write_text(json.dumps({"attempts": [winner], "winner": winner, "smoke_only": True}))
EOF
export PYTHONPATH="$planner:$planner/examples/10_heterogeneous" ROBOSIMSTUDIO_RENDERER=tiled MPLBACKEND=Agg
"$planner/.venv/bin/python" "$here/select_parameters.py" --calibration "$smoke" --hybrid fit --hybrid-attempts 1 \
    --models hybrid --out "$smoke/parameters.json"
start=$(date +%s)
"$planner/.venv/bin/python" "$here/worker.py" --model hybrid --parameters "$smoke/parameters.json" \
    observe --task clawhauser_hang --out "$smoke/observe" > "$smoke/observe.log" 2>&1 ||
    { tail -n 20 "$smoke/observe.log"; echo "SIMPACT smoke failed, see $smoke/observe.log"; exit 1; }
"$planner/.venv/bin/python" - "$smoke/observe/observation.json" <<'EOF'
import json, sys

data = json.load(open(sys.argv[1]))
geometry = data["geometry"]
print("observation ok: representation", geometry["representation"], "weight", round(geometry["weight_n"], 4), "N,",
      "controller", data["revisions"]["controller"][:10], "newton", data["revisions"]["newton"][:10],
      "local changes", data["controller_has_local_changes"])
EOF
echo "observe took $(( $(date +%s) - start )) s"

step "Codex"
if codex login status > /dev/null 2>&1; then
    echo "Codex is logged in"
else
    echo "Codex is not logged in. Log in with your own account before the SIMPACT trials (the fit does not need it):"
    echo "  export PATH=$root/node/bin:\$PATH && codex login --device-auth"
fi
step "done. Next: nohup setsid $genesis/examples/validation/clawhauser/simpact/run_hybrid_line.sh > /dev/null 2>&1 &"
