#!/usr/bin/env bash
# Lay out the directory that `fit_newton.py --handoff` reads, for the Clawhauser:
#   code/newton, code/planner       the Newton and planner sources of the USB hub handoff
#   code/usb-hub-calibration        the hub's calibration modules, reused for the replay loop and contact
#   code/calibration                a copy of this directory, which replaces the object-specific modules
#   recordings                      the Clawhauser recordings
# The modules here are copied rather than linked: Python resolves the link of the script it runs, and
# they find the hub's modules next to their own directory.
set -euo pipefail
if [[ $# -ne 3 ]]; then
    echo "Use: assemble.sh USB_HUB_HANDOFF RECORDINGS OUT" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
hub=$(cd "$1" && pwd)
recordings=$(cd "$2" && pwd)
mkdir -p "$3/code"
out=$(cd "$3" && pwd)
ln -sfn "$hub/code/newton" "$out/code/newton"
ln -sfn "$hub/code/planner" "$out/code/planner"
ln -sfn "$hub/code/calibration" "$out/code/usb-hub-calibration"
rm -rf "$out/code/calibration"
mkdir "$out/code/calibration"
cp "$here"/{backend.py,replay_model.py,fit_campaign.py,rgb_probes.json} "$out/code/calibration/"
ln -sfn "$recordings" "$out/recordings"
