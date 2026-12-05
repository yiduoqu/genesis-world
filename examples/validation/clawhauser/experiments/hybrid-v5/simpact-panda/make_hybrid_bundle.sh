#!/usr/bin/env bash
# Pack everything the hybrid line needs on another machine into one directory and one zip file:
#   clawhauser/                          this example directory as it is now (calibration, SIMPACT adapter, scripts)
#   recordings/                          every recording in RECORDINGS: the profile's three calibration clips, which
#                                        the hybrid fit reads, and the held-out one (videos, 3D landmarks, sensors)
#   usb-hub-handoff/code/                the USB hub handoff code the hybrid fit's replay loop reuses
#   planner-e0b8091.tar                  the planner files the calibration exports the hybrid asset with
#   part-aware-sim-control-29bc158.tar.gz  the planner checkout SIMPACT runs (private repository)
#   README.md, AI_PROMPT.md              HYBRID_LINE.md and HYBRID_LINE_AI_PROMPT.md: the instructions for whoever
#                                        runs the line, and a prompt for an AI assistant running it for them
#   SHA256SUMS                           checked by setup_hybrid_line.sh
# Use: make_hybrid_bundle.sh RECORDINGS USB_HUB_HANDOFF_CODE PLANNER_REPO OUT_DIR
# PLANNER_REPO is a local clone of yiduoqu/part-aware-sim-control holding both commits; only `git archive` reads it.
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo "Use: make_hybrid_bundle.sh RECORDINGS USB_HUB_HANDOFF_CODE PLANNER_REPO OUT_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
example=$(dirname "$here")
recordings=$(cd "$1" && pwd)
hub=$(cd "$2" && pwd)
repo=$(cd "$3" && pwd)
name=clawhauser-hybrid-line
out=$(mkdir -p "$4" && cd "$4" && pwd)/$name
calibration_planner=e0b809192aea5a838a11253d4a2b4441fc19d764
simpact_planner=29bc158433bce12f864e9eecdcf5661ab4712cf2
clips=$(python3 -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["clips"]))' "$example/calibration/profile.json")
if [[ -e $out ]]; then
    echo "refused: $out exists" >&2
    exit 1
fi
mkdir -p "$out/recordings" "$out/usb-hub-handoff"
export COPYFILE_DISABLE=1
rsync -a --exclude __pycache__ --exclude .DS_Store "$example/" "$out/clawhauser/"
for clip in $clips; do
    [[ -s $recordings/$clip/observations/sensors.npz ]] || { echo "missing training recording $clip" >&2; exit 1; }
done
# Every recording, the held-out one too: the fit reads only the profile's three.
rsync -a --exclude .DS_Store "$recordings/" "$out/recordings/"
rsync -a --exclude __pycache__ --exclude .DS_Store "$hub/" "$out/usb-hub-handoff/code/"
cp "$here/HYBRID_LINE.md" "$out/README.md"
cp "$here/HYBRID_LINE_AI_PROMPT.md" "$out/AI_PROMPT.md"
git -C "$repo" archive --format=tar -o "$out/planner-e0b8091.tar" $calibration_planner \
    examples/10_heterogeneous/rigid_part_body.py robosimstudio_materials robosimstudio
git -C "$repo" archive --format=tar.gz -o "$out/part-aware-sim-control-29bc158.tar.gz" $simpact_planner
{
    echo "made $(date -u +%FT%TZ)"
    echo "calibration planner $calibration_planner"
    echo "simpact planner $simpact_planner"
    echo "clawhauser code from $(git -C "$example" rev-parse HEAD 2>/dev/null || echo unknown)" \
        "with $(git -C "$example" status --porcelain -- . 2>/dev/null | wc -l | tr -d ' ') changed paths"
    echo "training clips (profile) $clips"
    echo "recordings $(ls "$out/recordings" | tr '\n' ' ')"
} > "$out/BUNDLE.txt"
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS)
(cd "$(dirname "$out")" && zip -qrX "$name.zip" "$name")
du -sh "$out" "$out.zip"
echo "bundle: $out.zip"
