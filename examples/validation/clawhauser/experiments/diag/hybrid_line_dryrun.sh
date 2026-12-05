#!/usr/bin/env bash
# Dry run of run_hybrid_line.sh in a test workspace: a stand-in fit receipt (the smoke asset, marked as meeting the
# target) and a done marker skip the five-hour fit, so the line goes through parameter selection and the common
# observation to the Codex login wait, where it is stopped.
# Use: hybrid_line_dryrun.sh WS
set -uo pipefail
export T=$1
fit=$T/calibration/newton/fit01
rm -rf "$fit" "$T/simpact-campaign"
mkdir -p "$(dirname "$fit")" "$T/logs/calibration-s1"
cp -r "$T/smoke/fit" "$fit"
"$T/venv-newton/bin/python" - "$fit/result.json" <<'EOF'
import json, sys
path = sys.argv[1]
r = json.load(open(path))
for row in [r["winner"], *r["attempts"]]:
    row.update(mean_mm=0.0, target_met=True)
json.dump(r, open(path, "w"))
EOF
touch "$T/logs/calibration-s1/newton.done"
start=$(date +%s)
setsid "$T/hanson-genesis/examples/validation/clawhauser/simpact/run_hybrid_line.sh" > "$T/dryrun.out" 2>&1 < /dev/null &
pid=$!
until grep -q "waiting for Codex login\|failed\|refused" "$T/simpact-campaign/campaign.log" 2> /dev/null || ! kill -0 $pid 2> /dev/null; do
    sleep 10
done
kill -- -$pid 2> /dev/null
echo "stopped after $(( $(date +%s) - start )) s"
cat "$T/simpact-campaign/campaign.log"
ls "$T/simpact-campaign" "$T/simpact-campaign/observations"
rm -f "$T/logs/calibration-s1/newton.done"
