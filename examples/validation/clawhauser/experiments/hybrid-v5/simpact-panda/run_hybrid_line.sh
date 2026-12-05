#!/usr/bin/env bash
# The hybrid line end to end, after setup_hybrid_line.sh: the hybrid calibration on the three recordings
# (fit_newton.py: up to five plush Young's moduli, about an hour each on an RTX A5000; it stops early once a
# value is within 5 mm on every clip), then the SIMPACT hanging campaign on the winner (run_campaign.sh with
# MODELS=hybrid: TRIALS planner runs, then summary.{json,csv,md}). Rerunning resumes both: finished fit values
# and finished trials are kept.
#
# Environment: T [/workspace/diagen/clawhauser-task], OUT [$T/simpact-campaign], and run_campaign.sh's
# TRIALS [5], PER_MODEL [1], VLM_MODEL [gpt-6-sol], RETRY_ERRORS [1].
# Use, detached:  nohup setsid run_hybrid_line.sh > /dev/null 2>&1 &   then  tail -f $OUT/campaign.log
set -uo pipefail
T=${T:-/workspace/diagen/clawhauser-task}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
example=$(dirname "$here")
genesis=$T/hanson-genesis
logs=$T/logs/calibration-s1
fit=$T/calibration/newton/fit01
export OUT=${OUT:-$T/simpact-campaign}
mkdir -p "$logs" "$OUT"
log=$OUT/campaign.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }

# The fit runs the profile and handoff in the calibration checkout; the campaign reads this directory's.
for part in calibration/profile.json calibration/handoff; do
    if ! diff -r -x __pycache__ "$genesis/examples/validation/clawhauser/$part" "$example/$part" > /dev/null; then
        say "refused: $genesis/examples/validation/clawhauser/$part differs from $example/$part; rerun setup_hybrid_line.sh"
        exit 1
    fi
done

if [[ ! -e $logs/newton.done ]]; then
    [[ -d $T/clawhauser-handoff/code/calibration ]] ||
        bash "$genesis/examples/validation/clawhauser/calibration/handoff/assemble.sh" "$T/usb-hub-handoff" "$T/recordings" "$T/clawhauser-handoff"
    say "hybrid fit start -> $fit (log $logs/newton-fit.log)"
    start=$(date +%s)
    (cd "$genesis" && PYTHONDONTWRITEBYTECODE=1 "$T/venv-newton/bin/python" examples/validation/calibration/fit_newton.py \
        --profile examples/validation/clawhauser/calibration/profile.json --handoff "$T/clawhauser-handoff" \
        --planner "$T/planner-e0b8091" --out "$fit") >> "$logs/newton-fit.log" 2>&1
    code=$?
    say "hybrid fit exit $code after $(( ($(date +%s) - start) / 60 )) min"
    if [[ $code != 0 ]]; then
        say "the hybrid fit failed, see $logs/newton-fit.log; running this again resumes it"
        exit 3
    fi
    touch "$logs/newton.done"
fi
say "hybrid fit $("$T/venv-newton/bin/python" -c '
import json, sys
r = json.load(open(sys.argv[1]))
w = r["winner"]
print("winner", w["value"], "Pa, mean", round(w["mean_mm"], 2), "mm, tried", [a["value"] for a in r["attempts"]])' "$fit/result.json")"

MODELS=hybrid WAIT_FOR_FITS=0 exec "$here/run_campaign.sh"
