#!/usr/bin/env bash
# Adapter outputs (prepare_data, prepare_contact) for a profile over the new recordings.
# Use: prepare_v2.sh PROFILE_NAME OUT_NAME   (profile under the Clawhauser calibration dir; out under $T/calibration-v2)
set -uo pipefail
task=/workspace/diagen/clawhauser-task
profile=examples/validation/clawhauser/calibration/$1
out=$task/calibration-v2/$2
py=$task/venv-phystwin/bin/python
scripts=examples/validation/calibration
cd "$task/hanson-genesis"
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1
$py $scripts/prepare_data.py --profile $profile --recordings "$task/${REC:-recordings-v2}" --out "$out/data" > "$out/prepare_data.log" 2>&1 || { echo "prepare_data failed"; tail -5 "$out/prepare_data.log"; exit 1; }
$py $scripts/prepare_contact.py --profile $profile --recordings "$task/${REC:-recordings-v2}" --prepared "$out/data" --out "$out/contact-data" > "$out/prepare_contact.log" 2>&1 || { echo "prepare_contact failed"; tail -5 "$out/prepare_contact.log"; exit 1; }
$py - "$out/contact-data/manifest.json" <<'PY'
import json, sys
for c in json.load(open(sys.argv[1]))["clips"]:
    print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in c.items() if k in ("clip", "frames", "minimum_pad_load_n", "initial_min_tet_jacobian")})
PY
echo prepared "$out"
