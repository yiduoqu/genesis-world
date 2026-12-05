#!/usr/bin/env bash
# Adapter outputs of the shared calibration workflow for the final Clawhauser recordings, then the handoff layout.
set -uo pipefail
task=/workspace/diagen/clawhauser-task
out=$task/calibration
log=$task/logs/calibration-s1
py=$task/venv-phystwin/bin/python
scripts=examples/validation/calibration
profile=examples/validation/clawhauser/calibration/profile.json
mkdir -p "$log"
cd "$task/hanson-genesis"
if [[ -e "$out/data" || -e "$out/contact-data" ]]; then
    echo "refused: $out already holds adapter outputs"
    exit 1
fi
if ! diff -r -x __pycache__ examples/validation/clawhauser/calibration "$task/genesis/examples/validation/clawhauser/calibration"; then
    echo "refused: the calibration directory differs from the committed one"
    exit 1
fi
echo "scripts $(git rev-parse HEAD) clawhauser $(git -C "$task/genesis" rev-parse HEAD) profile $(sha256sum $profile | cut -c1-16)"
for clip in "$task"/recordings/*; do
    echo "$(basename "$clip") recorded at $($py -c "import json,sys; print(json.load(open(sys.argv[1]))['git_commit'])" "$clip/evaluator/run.json")"
done
mkdir -p "$out"
PYTHONDONTWRITEBYTECODE=1 $py $scripts/prepare_data.py --profile $profile --recordings "$task/recordings" --out "$out/data" > "$log/prepare_data.log" 2>&1
echo "prepare_data exit $?"
PYTHONDONTWRITEBYTECODE=1 $py $scripts/prepare_contact.py --profile $profile --recordings "$task/recordings" \
    --prepared "$out/data" --out "$out/contact-data" > "$log/prepare_contact.log" 2>&1
echo "prepare_contact exit $?"
$py - <<'PY'
import json
from pathlib import Path

m = json.loads(Path("/workspace/diagen/clawhauser-task/calibration/contact-data/manifest.json").read_text())
for c in m["clips"]:
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items() if k in ("clip", "frames", "minimum_pad_load_n", "initial_min_tet_jacobian", "initial_max_landmark_component_error_m")})
PY
bash examples/validation/clawhauser/calibration/handoff/assemble.sh "$task/usb-hub-handoff" "$task/recordings" "$task/clawhauser-handoff"
echo "assemble exit $?"
ls -la "$task/clawhauser-handoff" "$task/clawhauser-handoff/code/calibration" | cut -c1-160
grep -n "SOLVER_PRESETS =" "$task/clawhauser-handoff/code/calibration/replay_model.py"
