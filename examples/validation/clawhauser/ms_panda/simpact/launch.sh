#!/usr/bin/env bash
# Mass-spring SIMPACT x5 with the Franka Panda and the ms_patch.py model fixes, through the shared
# ../../simpact/run_campaign.sh with this directory's worker, plan.py and prompts.
# Usage: launch.sh "FIRSTS"  (as run: pod A "1 2", pod B "3"; FIRSTS picks which trial chains run here)
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export T=${T:-/workspace/diagen/clawhauser-task}
export OUT=${OUT:-$T/simpact-campaign-v5-ms-panda} MODELS=mass_spring TRIALS=5 PARALLEL=1 PER_MODEL=3 WAIT_FOR_FITS=0
export FIRSTS="$1" CAMPAIGN_DIR="$here"
exec "$here/../../simpact/run_campaign.sh"
